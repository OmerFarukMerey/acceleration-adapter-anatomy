"""Study 20: do rank 1 and the constant per layer hold in function on transformer models?

Study 8 compared the few-step adapters of Stable Diffusion 3 Medium and FLUX.1-dev in weight
space only. Here they are run: one image per COCO caption at 1024 px, saved at 512 px under
runs/study/quality_<model>/. Each adapter runs with the steps, guidance, LoRA scale and sampler of
its release (HOSTS below). Arms:
  ref_base            the base model with its own settings, 28 steps
  <host>_none         the base model with the host's settings and no adapter
  <host>_full         the adapter as released
  <host>_rank1        only its top direction per layer
  <host>_const_step   one fixed vector per layer and step added to the layer's output
  <host>_const        one fixed vector per layer, the same at every step
The fixed vectors are the mean coefficient of the top direction over positions and the 16
development prompts, with the rank-1 adapter running.

SD3 Medium runs in float32 without its T5 text encoder, as Flash Diffusion's release does.
FLUX.1-dev runs in bfloat16; its transformer is spread over the visible GPUs and the prompts are
encoded before it is loaded. Both base models are gated on Hugging Face.

`sd3t5` is SD3 Medium with its T5 text encoder (plan 1.9): the same three adapters and settings,
in a folder and with constants of their own (quality_sd3t5, constants_sd3t5_<host>.pt). The
prompts are encoded first, with the text encoders in half precision, and the encoders are
dropped before the transformer is loaded, so that the two never share the GPU.

`sd35` is Stable Diffusion 3.5 Medium with its three text encoders (plan 1.7 and 2.2). Its
adapters and their settings are read from the list that study 8 uses (runs/study/sd35.json, or
the proposal sd35_default.json beside the scripts): the entries marked `run`, each with its own
steps, guidance scale, image size and, if its card gives them, time points. A PEFT adapter is
run at its alpha over its rank; a file in another naming goes through the conversion of
diffusers' own loader. Nothing of this setting could be tried where it was written.

    python scripts/study/s20_transformers.py <sd3|sd3t5|flux|sd35> [n_captions] [block]   # n_captions 0: only fit the constants
    python scripts/study/s20_transformers.py sd35 [n_captions] [block] --blockdiff
        Adds <host>_blockdiff: nothing of the adapter's weights is used. At the output of every
        transformer block, for the image tokens and for the text tokens, a fixed vector per step
        is added: the block's mean output with the adapter minus its mean output without it,
        both on the development prompts, each on its own path. This is the mean difference at
        the block outputs that work on reward-trained models uses.
    python scripts/study/s20_transformers.py sd3t5 [n_captions] [block] --per-pass
        Adds, for the hosts that run with guidance (Hyper-SD at 3.0, PCM at 1.2):
          <host>_const_pass   one fixed vector per layer, step and pass. With guidance a step has
                              two passes, the unprompted and the prompted one; the other constants
                              are one mean over both. (Plan 1.3 names the shared constant as the
                              first reading and this one as the second.)
        Written on the laptop, where SD3 Medium does not run: only its two hooks were tried, on
        small layers.
    python scripts/study/s20_transformers.py <setting> [n_captions] [block] --arms PATTERNS
        Only the arms whose names match one of the comma-separated patterns (fnmatch), for
        example --arms 'hyper4_*,ref_base'. The setting sd3t5 has two more reference arms:
          ref_base4g5         the base model at 4 steps with guidance 5
          ref_base4g7         the same with guidance 7
    python scripts/study/s7_score.py --no-fid --sd3                                  # or --sd3t5, --flux

    python scripts/study/s20_transformers.py sd3t5 [n_captions] [block] --split
        Study 22's question on a flow transformer: is the bias of all ranks enough, and is it
        needed? A change of rank r adds U (s * (V x)) to a layer's output. The bias is, per layer
        and step, U (s * m), with m the mean of the coefficient V x over samples, positions and
        both halves of a guided batch (one mean serves the unprompted and the prompted pass), read
        on COCO items 10,000 to 10,031 with the adapter running. The remainder's own mean is
        measured again with the bias subtracted, on its own path, until a round moves it by less
        than 1% of its size (at most 6 rounds; the summary says whether it settled). Arms, in
        runs/study/quality_sd3split/, on the captions and seeds of the other arms:
          <host>_b64          the bias of all ranks on the base weights
          <host>_nc64         the adapter with its bias (the remainder's own mean) subtracted
          <host>_rand64       per layer and step a random direction at the size of the bias
        <host>_none and <host>_full are linked from quality_sd3t5 with their cached scores. Before
        anything else, each host's full adapter draws caption 0 again and must give the image of
        quality_sd3t5. n_captions 0: only the means, into runs/study/means_sd3t5_<host>_split.pt,
        and their summary into results/study/s20_sd3split.json.
    python scripts/study/s7_score.py --no-fid --sd3split
    python scripts/study/s20_transformers.py table --split
        Per host the full adapter's gain over <host>_none and the share of it each arm keeps,
        with intervals over captions, and the reading of the rule, into s20_sd3split.json.

With WSP_SHARE=1, copies of the command divide the blocks between them. Fit the constants with
one copy first. WSP_SMOKE=1 is a quick pass of --split only: means from two captions in at most
two rounds and two images per arm, into files of their own (quality_sd3split_smoke,
means_sd3t5_<host>_split_smoke.pt, runs/study/s20_sd3split_smoke.json). The split was written on
the laptop, where SD3 Medium does not run: its hooks, its fit loop, its arms and its table were
tried on small layers and made-up scores, nothing of it on the model.
"""
from __future__ import annotations

import gc
import json
import os
import re
import sys
import time
import zlib
from collections import defaultdict
from dataclasses import dataclass
from fnmatch import fnmatch
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from adapters import factorize, rank1  # noqa: E402
from s3_mechanism import coefficient, shaped  # noqa: E402
from s7_quality import coco_items  # noqa: E402
from s8_other_models import MODELS, SD35, located, peft_scale, read, to_diffusers_names  # noqa: E402

from wspd import config  # noqa: E402
from wspd.splits import dev_items  # noqa: E402
from wspd.store import claim  # noqa: E402

torch.set_grad_enabled(False)
STUDY = config.RUNS / "study"
REPOS = {"sd3": "stabilityai/stable-diffusion-3-medium-diffusers", "flux": "black-forest-labs/FLUX.1-dev"}
REFERENCE = {"sd3": (28, 7.0), "flux": (28, 3.5)}  # steps and guidance of the base model
BASE = {"sd3t5": "sd3"}  # a setting that shares another's weights and adapter files
FEATS = STUDY / "quality_features"
SMOKE = "_smoke" if os.environ.get("WSP_SMOKE") else ""  # a quick pass, only with --split
SPLIT_ROOT = STUDY / f"quality_sd3split{SMOKE}"
SPLIT_TAG = "sd3split" + SMOKE.replace("_", "")  # under a quick pass a tag the scorer does not know
SPLIT_RESULT = (STUDY if SMOKE else config.RESULTS / "study") / f"s20_sd3split{SMOKE}.json"
SPLIT_ARMS = ("b64", "nc64", "rand64")
SPLIT_SOURCE, SPLIT_SOURCE_TAG = STUDY / "quality_sd3t5", "sd3t5_"  # where <host>_none and <host>_full come from (job wait/03)
FIT = (10_000, 2 if SMOKE else 32)  # COCO items the split's means are read from: 32 from item 10,000 on
SETTLED = 0.01  # a round that moves the remainder's mean by less than this share of its size ends its fit
MAX_ROUNDS = 2 if SMOKE else 6  # times the remainder's own mean is measured and subtracted again, at most
REPRODUCE = 4.0  # mean absolute difference (8-bit levels, 512 px) above which wait/03's image counts as not drawn again
ROOM = 0.5  # PickScore points a host's adapter must gain over <host>_none for the host to count
RULE = {"remainder_at_most": 0.25, "remainder_upper_end_at_most": 0.35, "bias_at_least": 0.85, "bias_lower_end_at_least": 0.75, "random_at_most": 0.10, "remainder_fails_above": 0.50, "hosts": 2}


@dataclass(frozen=True)
class Host:
    file: str  # key in study 8's list of files
    scale: float  # LoRA scale of the release
    steps: int
    guidance: float
    sampler: str = "euler"  # "lcm": the release re-noises after every step
    sigmas: tuple | None = None  # time points before the scheduler's shift, when the release sets its own
    tokens: int = 512  # FLUX only: length of the T5 prompt
    size: int = 1024  # pixels a side at which the release samples (sd35 only; the others sample at 1024)


# Settings from each release's instructions.
HOSTS = {
    "sd3": {
        "hyper4": Host("hyper4", 0.125, 4, 3.0),
        # PCM's deterministic sampler: Euler steps on 4 of 50 evenly spaced time points, shift 3.
        "pcm4": Host("pcm4", 1.0, 4, 1.2, sigmas=(1.0, 0.76, 0.5, 0.26)),
        # Flash Diffusion's file is a PEFT adapter with alpha 8 and rank 64.
        "flash": Host("flash", 0.125, 4, 0.0, sampler="lcm"),
    },
    "flux": {
        "hyper8": Host("hyper8", 0.125, 8, 3.5),
        "turbo": Host("turbo", 1.0, 8, 3.5),
        "tdd": Host("tdd_adv", 0.125, 8, 2.0, tokens=256),
    },
}


def pass_recorder(v: torch.Tensor, total: dict, count: dict, name: str, state: dict):
    """A hook that sums the coefficient v . x per step and pass. The pipeline runs a step's two
    passes as one batch, the unprompted half first."""
    def hook(module, args, output):
        c = coefficient(module, args[0].float(), v)
        assert c.shape[0] == 2, f"{name}: expected a step's two passes in one call, got a batch of {c.shape[0]}"
        for i in (0, 1):
            total[name, state["step"], i] += float(c[i].sum())
            count[name, state["step"], i] += c[i].numel()
    return hook


def pass_shift(module, direction: torch.Tensor, strengths: list, state: dict):
    """A hook that adds strengths[step][i] * direction to pass i of the layer's output."""
    vecs = [[shaped(module, direction * v) for v in pair] for pair in strengths]

    def hook(m, a, out):
        first, second = vecs[min(state["step"], len(vecs) - 1)]
        assert out.shape[0] == 2, f"expected a step's two passes in one call, got a batch of {out.shape[0]}"
        return out + torch.cat([first.expand_as(out[:1]), second.expand_as(out[:1])])
    return hook


SIZE = {}  # the reference arm's image size, where it is not 1024
if any(h.get("run") for h in SD35["hosts"].values()):
    REPOS["sd35"], SIZE["sd35"] = SD35["repo"], SD35["reference"].get("size", 1024)
    REFERENCE["sd35"] = (SD35["reference"]["steps"], SD35["reference"]["guidance"])
    HOSTS["sd35"] = {
        k: Host(k, h.get("scale"), h["steps"], h["guidance"], sigmas=tuple(h["sigmas"]) if h.get("sigmas") else None, size=h.get("size", 1024))
        for k, h in SD35["hosts"].items() if h.get("run")
    }


def block_recorder(total: dict, count: dict, index: int, state: dict):
    """A hook on a transformer block that sums, per step, the mean of each of its outputs over
    samples and tokens. A joint block gives the text tokens and the image tokens (the last
    block gives no text tokens)."""
    def hook(module, args, output):
        for j, x in enumerate(output if isinstance(output, tuple) else (output,)):
            if x is not None:
                key = (index, state["step"], j)
                total[key] = total.get(key, 0) + x.float().mean((0, 1)).cpu()
                count[key] = count.get(key, 0) + 1
    return hook


def block_shift(vectors: dict, index: int, state: dict, steps: int):
    """A hook that adds vectors[index, step, j] to output j of a transformer block."""
    def hook(module, args, output):
        step = min(state["step"], steps - 1)
        outs = output if isinstance(output, tuple) else (output,)
        moved = tuple(x if x is None or (index, step, j) not in vectors else x + vectors[index, step, j].to(x.device, x.dtype) for j, x in enumerate(outs))
        return moved if isinstance(output, tuple) else moved[0]
    return hook


def coefficients(module, x: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """V x at every output position of the layer, as rows of r numbers (v is V, r x the flattened input)."""
    if isinstance(module, torch.nn.Conv2d):
        c = F.conv2d(x, v.view(len(v), *module.weight.shape[1:]), stride=module.stride, padding=module.padding, dilation=module.dilation).movedim(1, -1)
    else:
        c = F.linear(x, v)
    return c.reshape(-1, c.shape[-1])


def mean_recorder(v: torch.Tensor, total: dict, count: dict, name: str, state: dict):
    """A hook that sums the coefficients V x (r numbers) per step over everything but the last
    dimension: samples, positions and both halves of a guided batch, so that one mean serves the
    unprompted and the prompted pass."""
    def hook(module, args, output):
        c = coefficients(module, args[0].float(), v)
        key = (name, state["step"])
        total[key] = total.get(key, 0) + c.double().sum(0)
        count[key] = count.get(key, 0) + c.shape[0]
    return hook


def change_check(u: torch.Tensor, s: torch.Tensor, v: torch.Tensor, base: torch.Tensor, worst: dict, name: str):
    """A hook that compares, on the layer's first call, the mean change of its output (its output
    minus what its base weight `base` gives on the same input) with U (s * mean of V x). It guards
    the installed change, the factors' orientation and that the hook's input is what the layer reads."""
    def hook(module, args, output):
        if name in worst:
            return None
        x = args[0].float()
        w = base.to(x.device, torch.float32)
        bias = None if module.bias is None else module.bias.float()
        if isinstance(module, torch.nn.Conv2d):
            plain = F.conv2d(x, w, bias, module.stride, module.padding, module.dilation, module.groups).movedim(1, -1)
            moved = output.float().movedim(1, -1)
        else:
            plain, moved = F.linear(x, w, bias), output.float()
        change = (moved - plain).reshape(-1, moved.shape[-1])
        c = coefficients(module, x, v).mean(0)
        # Measured against the change's size at one position, not against its mean: a layer whose
        # change averages out would otherwise fail on rounding alone.
        worst[name] = float((change.mean(0) - u @ (s * c)).norm() / change.norm(dim=1).mean().clamp_min(1e-12))
        return None
    return hook


def vector_shift(vectors, state: dict, steps: int, sign: float = 1.0):
    """A hook that adds sign * vectors[step] to the layer's output, the same vector for every sample,
    position and pass. vectors: steps x width, on the layer's device and in its precision."""
    def hook(module, args, output):
        return output + sign * shaped(module, vectors[min(state["step"], steps - 1)])
    return hook


def bias_vectors(parts: dict, mean: dict) -> dict:
    """The bias U (s * mean) per layer: steps x width."""
    return {n: (mean[n] * s) @ u.T for n, (u, s, _) in parts.items()}


def random_vectors(vectors: dict) -> dict:
    """Per layer and step a random unit direction, from a generator seeded by the layer's name and the
    step, at the size of the given vector."""
    out = {}
    for n, vec in vectors.items():
        rows = []
        for k in range(len(vec)):
            gen = torch.Generator().manual_seed(zlib.crc32(f"{n}|{k}".encode()))
            rows.append(F.normalize(torch.randn(vec.shape[-1], generator=gen), dim=0) * vec[k].norm())
        out[n] = torch.stack(rows)
    return out


def energy(parts: dict, mean: dict, other: dict | None = None) -> float:
    """Summed squared size of the bias over layers and steps (of the difference of two biases if
    `other` is given). U has orthonormal columns, so the size is that of s * mean."""
    return sum(float((((mean[n] - (other[n] if other else 0)) * s).double() ** 2).sum()) for n, (_, s, _) in parts.items())


def add_vectors(net, vectors: dict, state: dict, steps: int, sign: float = 1.0) -> list:
    """Hooks that add sign * vectors[layer][step] at every layer named in `vectors`."""
    handles = []
    try:
        for n, vec in vectors.items():
            weight = net.get_submodule(n).weight
            handles.append(net.get_submodule(n).register_forward_hook(vector_shift(vec.to(weight.device, weight.dtype), state, steps, sign)))
    except BaseException:
        for h in handles:
            h.remove()
        raise
    return handles


def measure_means(net, parts: dict, minus: dict | None, run, steps: int, state: dict, base: dict | None = None) -> dict:
    """Mean of the coefficient V x per layer and step, as steps x r on the CPU, over what run() draws,
    with the bias U (s * minus) subtracted from every layer's output if `minus` is given. The caller
    installs the weights; run() resets state["step"] before each image. With `base` (layer -> its
    weight without the adapter), each layer's first call checks the coefficient path against the
    change the installed weights make; the check reads the output before any bias is subtracted,
    so it is meant for a measurement without `minus`."""
    total, count, worst, handles = {}, {}, {}, []
    tf32 = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    if base is not None:
        # TF32 (on by default for cuDNN convolutions) rounds the base weight and the changed one to
        # 10-bit mantissas apart; against a small change such as the patch embedding's that error
        # can exceed the check's limit. The checked measurement therefore runs in full float32.
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    try:
        for n, (u, s, vh) in parts.items():
            module = net.get_submodule(n)
            d = module.weight.device
            if base is not None:
                handles.append(module.register_forward_hook(change_check(u.to(d).float(), s.to(d).float(), vh.to(d).float(), base[n], worst, n)))
            handles.append(module.register_forward_hook(mean_recorder(vh.to(d).float(), total, count, n, state)))
        if minus is not None:
            handles += add_vectors(net, bias_vectors(parts, minus), state, steps, sign=-1.0)
        run()
    finally:
        for h in handles:
            h.remove()
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf32
    if base is not None:
        assert len(worst) == len(parts) and max(worst.values()) < 1e-2, f"the coefficient path disagrees with the installed change: {len(worst)} of {len(parts)} layers checked, largest relative error {max(worst.values(), default=None)}"
        print(f"   coefficient path against the installed change, largest relative error {max(worst.values()):.1e}", flush=True)
    out = {}
    for n in parts:
        seen = sorted(k for m, k in total if m == n)
        assert seen == list(range(steps)), f"{n}: read at steps {seen}, expected 0 to {steps - 1}"
        out[n] = torch.stack([total[n, k] / count[n, k] for k in range(steps)]).float().cpu()
    return out


def settle(parts: dict, measure, max_rounds: int | None = None, tol: float | None = None) -> dict:
    """The bias read with the adapter running ("on") and the remainder's own mean ("off").
    measure(minus) returns the mean coefficients per layer and step with the bias of `minus`
    subtracted (None: nothing subtracted). Subtracting a bias changes what later layers and steps
    receive, so the remainder's mean is measured again on its own path until a round moves it by
    less than `tol` of its size, or `max_rounds` times."""
    max_rounds = MAX_ROUNDS if max_rounds is None else max_rounds
    tol = SETTLED if tol is None else tol
    on = measure(None)
    seq, moved = [on], []
    while len(moved) < max_rounds and (not moved or moved[-1] >= tol):
        seq.append(measure(seq[-1]))
        moved.append((energy(parts, seq[-1], seq[-2]) / energy(parts, seq[-2])) ** 0.5)
    off = seq[-1]
    summary = {"moved_per_round": moved, "rounds": len(moved), "settled": bool(moved) and moved[-1] < tol, "off_against_on": (energy(parts, off, on) / energy(parts, on)) ** 0.5}
    return {"on": on, "off": off, "summary": summary}


def split_arms(net, hosts: dict, factors: dict, means: dict, state: dict) -> dict:
    """The split's arms as name -> (host, steps, guidance, weight change, hook factory), the form of
    main()'s arms."""
    arms = {}
    for k, h in hosts.items():
        on, off = bias_vectors(factors[k], means[k]["on"]), bias_vectors(factors[k], means[k]["off"])
        arms[f"{k}_b64"] = (h, h.steps, h.guidance, None, lambda v=on, h=h: add_vectors(net, v, state, h.steps))
        arms[f"{k}_nc64"] = (h, h.steps, h.guidance, factors[k], lambda v=off, h=h: add_vectors(net, v, state, h.steps, sign=-1.0))
        arms[f"{k}_rand64"] = (h, h.steps, h.guidance, None, lambda v=random_vectors(on), h=h: add_vectors(net, v, state, h.steps))
    return arms


def pick_arms(arms: dict, patterns: list) -> dict:
    """The arms whose names match one of the fnmatch patterns."""
    out = {name: arm for name, arm in arms.items() if any(fnmatch(name, p) for p in patterns)}
    assert out, f"no arm matches {patterns}; the arms are {list(arms)}"
    return out


def split_rule(rows: dict) -> dict:
    """The rule of the split on the table's rows: which hosts count, which pass, which fail."""
    counted = [k for k, r in rows.items() if r["counts"]]

    def passes(r: dict) -> bool:
        if not all(v in r["arms"] for v in SPLIT_ARMS):
            return False
        b, nc, rnd = (r["arms"][v]["gain_kept"] for v in SPLIT_ARMS)
        return nc["share"] <= RULE["remainder_at_most"] and nc["hi"] <= RULE["remainder_upper_end_at_most"] and b["share"] >= RULE["bias_at_least"] and b["lo"] >= RULE["bias_lower_end_at_least"] and rnd["share"] <= RULE["random_at_most"]

    passing = [k for k in counted if passes(rows[k])]
    over = [k for k in counted if "nc64" in rows[k]["arms"] and rows[k]["arms"]["nc64"]["gain_kept"]["share"] > RULE["remainder_fails_above"]]
    if len(passing) >= RULE["hosts"]:
        outcome = "holds"
    elif len(over) >= RULE["hosts"]:
        outcome = "fails"
    elif len(counted) < RULE["hosts"]:
        outcome = "too few hosts"
    else:
        outcome = "neither"
    return {"thresholds": RULE, "room": ROOM, "counted": counted, "passing": passing, "remainder_over_half": over, "outcome": outcome}


def split_table() -> None:
    """Per host the full adapter's gain over <host>_none and the share of it each arm of the split
    keeps, from the scorer's cached PickScores, with the rule's reading. Works on whatever is scored."""
    from s22_necessity import kept  # here: that study imports more than this table needs

    from wspd.metrics import paired_bootstrap

    results = json.loads(SPLIT_RESULT.read_text()) if SPLIT_RESULT.exists() else {}
    fits = results.get("fit", {})
    have = {p.stem.split("__")[1]: p for p in FEATS.glob(f"{SPLIT_TAG}_pick__*.npy")}
    rows = {}
    for k in HOSTS["sd3"]:
        names = [f"{k}_{v}" for v in ("none", "full", *SPLIT_ARMS) if f"{k}_{v}" in have]
        if f"{k}_none" not in names or f"{k}_full" not in names or len(names) == 2:
            continue
        n = min(len(np.load(have[a], mmap_mode="r")) for a in names)
        load = lambda a, n=n: np.load(have[a])[:n].astype(np.float64)  # noqa: E731
        floor, full = load(f"{k}_none"), load(f"{k}_full")
        gain = paired_bootstrap(full - floor)
        settled = fits.get(k, {}).get("settled")
        rows[k] = row = {"n_captions": n, "none": float(floor.mean()), "full": float(full.mean()), "gain": gain, "settled": settled, "counts": bool(gain["mean"] >= ROOM and settled is True), "arms": {}}
        print(f"\n{k}: no adapter {row['none']:.2f} | full {row['full']:.2f} | gain {gain['mean']:+.2f} [{gain['lo']:+.2f}, {gain['hi']:+.2f}] | remainder's mean settled: {settled} | counts: {row['counts']}   ({n} captions)", flush=True)
        for v in SPLIT_ARMS:
            if f"{k}_{v}" not in names:
                continue
            x = load(f"{k}_{v}")
            r = row["arms"][v] = {"pick": float(x.mean()), "minus_full": paired_bootstrap(x - full), "gain_kept": kept(x, floor, full)}
            g, d = r["gain_kept"], r["minus_full"]
            print(f"  {k + '_' + v:14s} pick {r['pick']:.2f} | minus full {d['mean']:+.2f} [{d['lo']:+.2f}, {d['hi']:+.2f}] | gain kept {100 * g['share']:5.1f}% [{100 * g['lo']:.0f}, {100 * g['hi']:.0f}]", flush=True)
    results["n_captions"] = min((r["n_captions"] for r in rows.values()), default=0)
    results["hosts"] = rows
    results["rule"] = split_rule(rows)
    print(f"\nrule: {results['rule']['outcome']} | counted {results['rule']['counted']} | passing {results['rule']['passing']} | remainder over half {results['rule']['remainder_over_half']}", flush=True)
    SPLIT_RESULT.write_text(json.dumps(results, indent=1))


def load_factors(model: str, key: str, host: Host, net) -> dict:
    """An adapter at its release scale, factorized per dotted module name of the transformer."""
    model = BASE.get(model, model)
    cache = STUDY / f"factors_{model}fn_{key}.pt"
    if cache.exists():
        return torch.load(cache)
    a = MODELS[model][host.file]
    raw, scale = to_diffusers_names(read(located(a))), host.scale
    if scale is None:  # a PEFT adapter states its scale beside the weights
        scale = peft_scale(a) or 1.0
    out = {}
    for k in sorted(raw):
        m = re.fullmatch(r"(?:transformer|base_model\.model)\.(.+)\.lora_A\.weight", k)
        if not m:
            assert k.endswith(".lora_B.weight"), f"unrecognised key {k}"
            continue
        down, up = raw[k].float(), raw[k.replace(".lora_A.", ".lora_B.")].float()
        weight = net.get_submodule(m.group(1)).weight
        assert (weight.shape[0], weight[0].numel()) == (up.shape[0], down[0].numel()), m.group(1)
        u, s, vh = factorize(up, down, scale)
        if float(s[0]) > 0:  # some files hold untrained, all-zero layers
            out[m.group(1)] = (u, s, vh)
    part = cache.with_name(f"{cache.name}.part{os.getpid()}")
    torch.save(out, part)
    os.replace(part, cache)
    return out


def load_sd3(prompts: list[str]):
    from diffusers import FlowMatchLCMScheduler, StableDiffusion3Pipeline

    device = "cuda" if torch.cuda.is_available() else "mps"
    pipe = StableDiffusion3Pipeline.from_pretrained(REPOS["sd3"], text_encoder_3=None, tokenizer_3=None, torch_dtype=torch.float32).to(device)
    pipe.set_progress_bar_config(disable=True)
    samplers = {"euler": pipe.scheduler, "lcm": FlowMatchLCMScheduler.from_config(pipe.scheduler.config)}

    def draw(prompt: str, seed: int, steps: int, guidance: float, host: Host | None = None) -> Image.Image:
        pipe.scheduler = samplers[host.sampler if host else "euler"]
        torch.manual_seed(seed + 1)  # the re-noising sampler draws from the global generator
        extra = {"sigmas": list(host.sigmas)} if host and host.sigmas else {}
        return pipe(prompt=prompt, num_inference_steps=steps, guidance_scale=guidance, height=1024, width=1024, generator=torch.Generator("cpu").manual_seed(seed), **extra).images[0]

    return pipe.transformer, draw


def load_sd3_t5(prompts: list[str], repo: str | None = None, reference_size: int = 1024):
    """SD3 Medium (or, with `repo`, another model of its pipeline) with all three text encoders. The
    prompts are encoded first, in half precision (the T5 encoder alone is 19 GB in float32), and
    the encoders are freed before the transformer loads."""
    from diffusers import FlowMatchLCMScheduler, StableDiffusion3Pipeline

    repo = repo or REPOS["sd3"]
    # The half-precision files of the three encoders: 11 GB to fetch instead of 21 GB.
    text = StableDiffusion3Pipeline.from_pretrained(repo, transformer=None, vae=None, torch_dtype=torch.float16, variant="fp16").to("cuda")
    encoded = {}
    for p in dict.fromkeys([*prompts, ""]):  # the empty prompt is the unprompted side of guidance
        embeds, _, pooled, _ = text.encode_prompt(prompt=p, prompt_2=None, prompt_3=None, do_classifier_free_guidance=False)
        encoded[p] = (embeds.float().cpu(), pooled.float().cpu())
    del text
    gc.collect()
    torch.cuda.empty_cache()
    pipe = StableDiffusion3Pipeline.from_pretrained(
        repo, text_encoder=None, text_encoder_2=None, text_encoder_3=None, tokenizer=None, tokenizer_2=None, tokenizer_3=None, torch_dtype=torch.float32
    ).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    samplers = {"euler": pipe.scheduler, "lcm": FlowMatchLCMScheduler.from_config(pipe.scheduler.config)}

    def draw(prompt: str, seed: int, steps: int, guidance: float, host: Host | None = None) -> Image.Image:
        pipe.scheduler = samplers[host.sampler if host else "euler"]
        torch.manual_seed(seed + 1)  # the re-noising sampler draws from the global generator
        extra = {"sigmas": list(host.sigmas)} if host and host.sigmas else {}
        (embeds, pooled), (none, none_pooled) = encoded[prompt], encoded[""]
        size = host.size if host else reference_size
        return pipe(
            prompt_embeds=embeds.to("cuda"), pooled_prompt_embeds=pooled.to("cuda"), negative_prompt_embeds=none.to("cuda"), negative_pooled_prompt_embeds=none_pooled.to("cuda"),
            num_inference_steps=steps, guidance_scale=guidance, height=size, width=size, generator=torch.Generator("cpu").manual_seed(seed), **extra,
        ).images[0]

    return pipe.transformer, draw


def load_flux(prompts: list[str]):
    from diffusers import FluxPipeline, FluxTransformer2DModel

    # The prompts are encoded first, so that the T5 encoder and the transformer never share the GPUs.
    lengths = sorted({h.tokens for h in HOSTS["flux"].values()} | {512})
    text = FluxPipeline.from_pretrained(REPOS["flux"], transformer=None, vae=None, torch_dtype=torch.bfloat16).to("cuda:0")
    encoded = {}
    for length in lengths:
        for p in prompts:
            embeds, pooled, _ = text.encode_prompt(prompt=p, prompt_2=None, max_sequence_length=length)
            encoded[p, length] = (embeds.cpu(), pooled.cpu())
    del text
    gc.collect()
    torch.cuda.empty_cache()

    # The transformer needs 22 GiB in bfloat16. Each GPU keeps 7 GiB free for activations and the VAE.
    memory = {i: f"{int(torch.cuda.mem_get_info(i)[0] / 2**30) - 7}GiB" for i in range(torch.cuda.device_count())}
    net = FluxTransformer2DModel.from_pretrained(REPOS["flux"], subfolder="transformer", torch_dtype=torch.bfloat16, device_map="auto", max_memory=memory)
    pipe = FluxPipeline.from_pretrained(REPOS["flux"], transformer=net, text_encoder=None, text_encoder_2=None, tokenizer=None, tokenizer_2=None, torch_dtype=torch.bfloat16)
    pipe.vae.to("cuda:0")
    pipe.set_progress_bar_config(disable=True)

    def draw(prompt: str, seed: int, steps: int, guidance: float, host: Host | None = None) -> Image.Image:
        embeds, pooled = encoded[prompt, host.tokens if host else 512]
        return pipe(prompt_embeds=embeds.to("cuda:0"), pooled_prompt_embeds=pooled.to("cuda:0"), num_inference_steps=steps, guidance_scale=guidance, height=1024, width=1024, generator=torch.Generator("cpu").manual_seed(seed)).images[0]

    return net, draw


def main() -> None:
    if sys.argv[1] == "table":
        assert "--split" in sys.argv, "only the split has a table here; the scorer's file is the table of the other arms"
        split_table()
        return
    model = sys.argv[1]
    per_pass = "--per-pass" in sys.argv
    split = "--split" in sys.argv
    assert not SMOKE or split, "a quick pass (WSP_SMOKE=1) exists only for --split"
    assert not split or (model == "sd3t5" and not per_pass and "--blockdiff" not in sys.argv), "--split runs alone, on SD3 Medium with T5 (sd3t5)"
    rest = [a for a in sys.argv[2:] if a.isdigit()]  # the value of --arms is not a number
    n = int(rest[0]) if rest else 100
    n = min(n, 2) if SMOKE else n
    block = int(rest[1]) if len(rest) > 1 else 50
    hosts, root = HOSTS[BASE.get(model, model)], SPLIT_ROOT if split else STUDY / f"quality_{model}"
    items, dev = coco_items(n), dev_items(16)
    fit_items = coco_items(sum(FIT))[FIT[0] :] if split else []
    first = coco_items(1) if split else []  # caption 0, drawn again to check that wait/03's image comes back
    loaders = {"sd3": load_sd3, "sd3t5": load_sd3_t5, "flux": load_flux, "sd35": lambda prompts: load_sd3_t5(prompts, REPOS["sd35"], SIZE["sd35"])}
    net, draw = loaders[model]([it.prompt for it in dev] + [it["caption"] for it in items + fit_items + first])
    state = {"step": 0}
    net.register_forward_hook(lambda m, a, out: state.update(step=state["step"] + 1))
    pristine: dict[str, torch.Tensor] = {}
    changed: set[str] = set()

    def install(parts) -> None:
        """Set the transformer to base + change; None restores the base."""
        for name in changed:
            net.get_submodule(name).weight.copy_(pristine[name])
        changed.clear()
        for name, (u, s, vh) in (parts or {}).items():
            target = net.get_submodule(name).weight
            if name not in pristine:
                pristine[name] = target.detach().cpu().clone()
            d = target.device
            target.add_(((u.to(d) * s.to(d)) @ vh.to(d)).view_as(target).to(target.dtype))
            changed.add(name)

    def sample(prompt: str, seed: int, steps: int, guidance: float, host: Host | None = None) -> Image.Image:
        state["step"] = 0
        return draw(prompt, seed, steps, guidance, host)

    factors = {k: load_factors(model, k, h, net) for k, h in hosts.items()}
    for k, f in factors.items():
        top = sum(float(s[0] ** 2) for _, s, _ in f.values()) / sum(float((s**2).sum()) for _, s, _ in f.values())
        print(f"{k:8s} {len(f)} layers | top-1 energy {top:.3f}", flush=True)

    def reproduce(key: str) -> None:
        """Caption 0 drawn with the full adapter gives the image that job wait/03 saved: same
        pipeline, seed, scale and sampler, so that its <host>_none and <host>_full can be compared
        with the arms made here."""
        ref = SPLIT_SOURCE / f"{key}_full" / "00000.png"
        assert ref.exists(), f"{ref} is not there: the split needs the images of job wait/03"
        it, h, t0 = first[0], hosts[key], time.time()
        install(factors[key])
        try:
            image = sample(it["caption"], it["image_id"], h.steps, h.guidance, h).resize((512, 512), Image.LANCZOS)
        finally:
            install(None)
        diff = float(np.abs(np.asarray(image.convert("RGB"), dtype=np.float32) - np.asarray(Image.open(ref).convert("RGB"), dtype=np.float32)).mean())
        print(f"{key:8s} caption 0 drawn again against {ref.parent.name}: mean absolute difference {diff:.3f} of 255 | {time.time() - t0:4.0f} s", flush=True)
        assert diff <= REPRODUCE, f"{key}: wait/03's image is not drawn again (difference {diff:.2f}); the split would compare arms made under other settings"

    def fit_split(key: str) -> dict:
        """The bias with the adapter running and the remainder's own mean, per layer and step, read on
        the captions of FIT (see settle)."""
        cache = STUDY / f"means_{model}_{key}_split{SMOKE}.pt"
        if cache.exists():
            out = torch.load(cache)
            results = json.loads(SPLIT_RESULT.read_text()) if SPLIT_RESULT.exists() else {}
            if key not in results.get("fit", {}):  # a run stopped between the cache and the summary: the table needs the summary
                results.setdefault("fit", {})[key] = out["summary"]
                SPLIT_RESULT.write_text(json.dumps(results, indent=1))
            return out
        f, h, t0 = factors[key], hosts[key], time.time()

        def draw_all() -> None:
            for it in fit_items:
                sample(it["caption"], it["image_id"], h.steps, h.guidance, h)

        def measure(minus):
            install(f)
            try:
                return measure_means(net, f, minus, draw_all, h.steps, state, base=pristine if minus is None else None)
            finally:
                install(None)

        out = settle(f, measure)
        out["summary"]["captions"] = list(FIT)
        s = out["summary"]
        print(f"{key:8s} split means | moved per round {', '.join(f'{m:.4f}' for m in s['moved_per_round'])} | settled {s['settled']} | own-path bias against the running adapter's {s['off_against_on']:.3f} | {time.time() - t0:4.0f} s", flush=True)
        part = cache.with_name(f"{cache.name}.part{os.getpid()}")
        torch.save(out, part)
        os.replace(part, cache)
        results = json.loads(SPLIT_RESULT.read_text()) if SPLIT_RESULT.exists() else {}
        results.setdefault("fit", {})[key] = s
        SPLIT_RESULT.write_text(json.dumps(results, indent=1))
        return out

    if split:
        for k in hosts:
            reproduce(k)

    def fit_constants(key: str) -> dict:
        """Mean of v.x per layer and step over positions and the development prompts, with the rank-1 adapter running."""
        cache = STUDY / f"constants_{model}_{key}.pt"
        if cache.exists():
            return torch.load(cache)
        f, h, t0 = factors[key], hosts[key], time.time()
        total, count = defaultdict(float), defaultdict(int)

        def record(name, v):
            def hook(module, args, output):
                c = coefficient(module, args[0].float(), v)
                total[name, state["step"]] += float(c.sum())
                count[name, state["step"]] += c.numel()
            return hook

        install(rank1(f))
        handles = [net.get_submodule(name).register_forward_hook(record(name, f[name][2][0].to(net.get_submodule(name).weight.device))) for name in f]
        for it in dev:
            sample(it.prompt, it.seed, h.steps, h.guidance, h)
        for handle in handles:
            handle.remove()
        install(None)
        out = {name: [total[name, k] / count[name, k] for k in range(h.steps)] for name in f}
        part = cache.with_name(f"{cache.name}.part{os.getpid()}")
        torch.save(out, part)
        os.replace(part, cache)
        print(f"constants {key} | {time.time() - t0:4.0f} s", flush=True)
        return out

    def fit_pass_constants(key: str) -> dict:
        """The same mean with a value of its own for each of a step's two passes: per layer a list
        over steps of [unprompted, prompted]."""
        cache = STUDY / f"constants_pass_{model}_{key}.pt"
        if cache.exists():
            return torch.load(cache)
        f, h, t0 = factors[key], hosts[key], time.time()
        total, count = defaultdict(float), defaultdict(int)
        install(rank1(f))
        handles = [net.get_submodule(name).register_forward_hook(pass_recorder(f[name][2][0].to(net.get_submodule(name).weight.device), total, count, name, state)) for name in f]
        try:
            for it in dev:
                sample(it.prompt, it.seed, h.steps, h.guidance, h)
        finally:
            for handle in handles:
                handle.remove()
            install(None)
        out = {name: [[total[name, k, i] / count[name, k, i] for i in (0, 1)] for k in range(h.steps)] for name in f}
        part = cache.with_name(f"{cache.name}.part{os.getpid()}")
        torch.save(out, part)
        os.replace(part, cache)
        print(f"constants per pass {key} | {time.time() - t0:4.0f} s", flush=True)
        return out

    consts = {} if split else {k: fit_constants(k) for k in hosts}  # the split's arms use no constant of the top direction
    means = {k: fit_split(k) for k in hosts} if split else {}
    guided = [k for k, h in hosts.items() if h.guidance > 1.0] if per_pass else []  # the pipeline runs one pass at a scale of 1 or less
    pass_consts = {k: fit_pass_constants(k) for k in guided}

    def fit_block_shift(key: str) -> dict:
        """(block, step, output) -> the block's mean output with the adapter minus without it."""
        cache = STUDY / f"blockdiff_{model}_{key}.pt"
        if cache.exists():
            return torch.load(cache)
        h, t0 = hosts[key], time.time()

        def means(parts) -> dict:
            total, count = {}, {}
            install(parts)
            handles = [blk.register_forward_hook(block_recorder(total, count, i, state)) for i, blk in enumerate(net.transformer_blocks)]
            try:
                for it in dev:
                    sample(it.prompt, it.seed, h.steps, h.guidance, h)
            finally:
                for handle in handles:
                    handle.remove()
                install(None)
            return {k: total[k] / count[k] for k in total}

        on, off = means(factors[key]), means(None)
        out = {k: on[k] - off[k] for k in on}
        part = cache.with_name(f"{cache.name}.part{os.getpid()}")
        torch.save(out, part)
        os.replace(part, cache)
        print(f"block differences {key} | {len(out)} vectors | {time.time() - t0:4.0f} s", flush=True)
        return out

    block_diffs = {k: fit_block_shift(k) for k in hosts} if "--blockdiff" in sys.argv else {}
    if n == 0:  # only the fits were asked for
        return

    def block_hooks(key: str) -> list:
        return [blk.register_forward_hook(block_shift(block_diffs[key], i, state, hosts[key].steps)) for i, blk in enumerate(net.transformer_blocks)]

    def pass_hooks(key: str) -> list:
        handles = []
        for name, (u, s, _) in factors[key].items():
            module = net.get_submodule(name)
            weight = module.weight
            direction = (u[:, 0].to(weight.device) * float(s[0])).to(weight.dtype)
            handles.append(module.register_forward_hook(pass_shift(module, direction, pass_consts[key][name], state)))
        return handles

    def shift_hooks(key: str, per_step: bool) -> list:
        handles = []
        for name, (u, s, _) in factors[key].items():
            module = net.get_submodule(name)
            weight = module.weight
            values = consts[key][name] if per_step else [sum(consts[key][name]) / len(consts[key][name])]
            vecs = [(shaped(module, u[:, 0].to(weight.device)) * (float(s[0]) * v)).to(weight.dtype) for v in values]
            handles.append(module.register_forward_hook(lambda m, a, out, vecs=vecs: out + vecs[min(state["step"], len(vecs) - 1)]))
        return handles

    # name -> (host, steps, guidance, weight change, hook factory)
    arms = {"ref_base": (None, *REFERENCE[BASE.get(model, model)], None, None)}
    if model == "sd3t5":  # the base model at the adapters' step count, with guidance as strong as its own
        arms["ref_base4g5"] = (None, 4, 5.0, None, None)
        arms["ref_base4g7"] = (None, 4, 7.0, None, None)
    for k, h in hosts.items():
        arms[f"{k}_none"] = (h, h.steps, h.guidance, None, None)
        arms[f"{k}_full"] = (h, h.steps, h.guidance, factors[k], None)
        arms[f"{k}_rank1"] = (h, h.steps, h.guidance, rank1(factors[k]), None)
        arms[f"{k}_const_step"] = (h, h.steps, h.guidance, None, lambda k=k: shift_hooks(k, True))
        arms[f"{k}_const"] = (h, h.steps, h.guidance, None, lambda k=k: shift_hooks(k, False))
        if k in guided:
            arms[f"{k}_const_pass"] = (h, h.steps, h.guidance, None, lambda k=k: pass_hooks(k))
        if k in block_diffs:
            arms[f"{k}_blockdiff"] = (h, h.steps, h.guidance, None, lambda k=k: block_hooks(k))
    if split:
        from s22_necessity import link_references  # here: that study imports more than the other settings need

        refs = [f"{k}_{v}" for k in hosts for v in ("none", "full")]
        missing = [r for r in refs if not (SPLIT_SOURCE / r / f"{n - 1:05d}.png").exists()]
        assert not missing, f"job wait/03 has not made {n} images of {missing}"
        link_references(root, SPLIT_TAG, refs, n, source=SPLIT_SOURCE, source_tag=SPLIT_SOURCE_TAG)
        arms = split_arms(net, hosts, factors, means, state)
    if "--arms" in sys.argv:
        arms = pick_arms(arms, sys.argv[sys.argv.index("--arms") + 1].split(","))

    for start in range(0, n, block):
        for name, (h, steps, guidance, parts, hooks) in arms.items():
            folder = root / name
            folder.mkdir(parents=True, exist_ok=True)
            todo = [(i, it) for i, it in enumerate(items[start : start + block], start) if not (folder / f"{i:05d}.png").exists()]
            if not todo or not claim(folder, start):
                continue
            t0 = time.time()
            install(parts)
            handles = hooks() if hooks else []
            try:
                for i, it in todo:
                    part = folder / f"{i:05d}.part"  # renamed when complete, so a killed run leaves no half image
                    sample(it["caption"], it["image_id"], steps, guidance, h).resize((512, 512), Image.LANCZOS).save(part, format="PNG")
                    os.replace(part, folder / f"{i:05d}.png")
            finally:
                for handle in handles:
                    handle.remove()
                install(None)
            print(f"block {start:5d} | {name:18s} | {len(todo)} images | {time.time() - t0:5.0f} s", flush=True)


if __name__ == "__main__":
    main()
