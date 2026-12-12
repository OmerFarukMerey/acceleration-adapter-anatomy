"""Study 58: do the few-step adapters agree more than unrelated public LoRAs of Stable Diffusion 1.5 agree among themselves? (weights only)

Studies 1 and 48 measured the agreement of the few-step adapters against three style LoRAs and
one trained LoRA. Shared output directions among independent LoRAs of one base model are
reported as generic, so the reference here is a pool of 29 public LoRAs of SD 1.5, chosen by a
rule fixed before any of them was opened (the list and the rule are in lora_pool_default.json
beside this script, with the date the hub's listing was read). Three parts:

  pool     every pair of files (pool, the five few-step adapters of study 22 and YOSO, the style
           LoRAs of study 1) on the layers they share, if at least 50:
             out, in   energy-weighted |cosine| of the top output (input) directions, as study 1
             topk      overlap of the top-4 output subspaces
             mismatched  the same three with layers of equal shape paired wrongly (study 1's control)
             bias      signed cosine of the biases on the base model's path: the weight change
                       times the base model's mean input per layer and step, read once on 64
                       COCO captions from item 10,000 on (4 steps of the LCM sampler, no guidance)
           then the methods' cosines after the pool's four most shared output directions per
           layer are projected out of every method (and, as a control, four random directions),
           read on the layers that two or more pool files change (on all layers beside it),
           and the rank that holds 99% of the energy of the methods' output factors stacked
           side by side (each file's change scaled to unit size), over their summed own ranks,
           against random subsets of the pool of the same size
  groups   more few-step groups on other base models (SDXL: SLAM, TLCM; SD3 Medium: TDM;
           FLUX.1-dev: TLCM) against the few-step files of study 8 of other families
  wadi     the statistics of WaDi (arXiv 2603.08258, journal version 2612.12549, Appendix B-B,
           read by an automated reader on 12 December 2026) for each few-step adapter of SD 1.5:
           W = V diag(eta) with eta the norms of the columns of W (columns of length out, one per
           input; a convolution flattened to out x in*k*k); norm change = mean over columns of
           |eta' - eta| / eta; direction change = mean over columns of ||V'_i - V_i||; both
           averaged over layers; and the share of the energy (squared singular values) of the
           residual V' - V in its top 30% of singular values. The same with rows in place of
           columns is given beside, since the paper's layout is not the network's
The rules, with the numbers the table reads, are at the end of `table`.

    python scripts/study/s58_lora_pool.py keys
        Prints, for every listed file that is on this machine, its first keys, shapes and dtypes,
        and what the readers here make of it; nothing is written. Run it first.
    python scripts/study/s58_lora_pool.py means
        The base model's mean input per layer and step (GPU, minutes), checked once against
        study 22's coefficient path. Into runs/study/pool_inputs_lcm4.pt.
    python scripts/study/s58_lora_pool.py pool
    python scripts/study/s58_lora_pool.py groups
    python scripts/study/s58_lora_pool.py wadi
        Weights only, on the CPU. Each writes its part of results/study/s58_lora_pool.json; a
        part whose files are missing is reported, not filled in.
    python scripts/study/s58_lora_pool.py table
        The rules on what the three parts wrote.

The files are listed in runs/study/lora_pool.json if that file exists, else in the proposal
lora_pool_default.json beside this script; none is fetched here (HF_HUB_OFFLINE). Every measure
is unchanged by one scale for a whole file, so a file without its alpha is read at scale 1. Pool
files are cached as runs/study/lorapool_<name>.pt, files of other base models as study 8 caches
them. WSP_SMOKE=1 is a quick pass (two pool files of each kind, two captions, five subsets, two
adapters and ten layers for WaDi) into files of its own. Nothing of this could be run where it
was written: the code was tried on made-up LoRA files, a made-up UNet file and a small stand-in
network only.
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
import time
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
import s8_other_models as S8  # noqa: E402
from adapters import BASE, BASE_REV, STYLE, factorize, load_factors  # noqa: E402
from s1_weights import layer_agreement, summarize  # noqa: E402
from s22_necessity import measure, reads_prompt  # noqa: E402
from s48_weight_map import parse  # noqa: E402

from wspd import config  # noqa: E402

STUDY = config.RUNS / "study"
SMOKE = "_smoke" if os.environ.get("WSP_SMOKE") else ""  # a quick pass through every code path, kept apart from the real run
RESULT = (STUDY if SMOKE else config.RESULTS / "study") / f"s58_lora_pool{SMOKE}.json"
LIST_FILE = next((p for p in (STUDY / "lora_pool.json", Path(__file__).with_name("lora_pool_default.json")) if p.exists()), None)
LIST = json.loads(LIST_FILE.read_text()) if LIST_FILE else {"pool": {}, "groups": {}, "optional": {}}
METHODS = ["lcm", "tcd", "pcm", "hyper4", "flash", "yoso"]  # the five of study 22 and YOSO (study 36)
FIVE = METHODS[:5]  # WaDi's reading is decided on these
KINDS = ("style", "subject", "concept")
UNET = None  # path of the base model's UNet weights; None: the hub cache's copy of study 1's revision
READ = (10_000, 2 if SMOKE else 64)  # captions the mean inputs are read from: never below item 10,000
SAMPLER, STEPS = "lcm", 4  # the base model's path: 4 steps of the LCM sampler without guidance, as study 7's none_lcm
INPUTS = STUDY / f"pool_inputs_{SAMPLER}{STEPS}{SMOKE}.pt"
MIN_FILE_LAYERS = 100  # a pool file that changes fewer layers of SD 1.5 is left out (the selection rule)
MIN_PAIR_LAYERS = 50  # a pair that shares fewer layers is not compared
PROJECT = 4  # shared output directions of the pool projected out per layer
SUBSETS = 5 if SMOKE else 100  # random subsets of the pool for the stacked rank
STACK_ENERGY = 0.99  # the stacked rank holds this share of the energy
TOP_SHARE = 0.30  # WaDi: share of the singular values whose energy is reported
POOL_PCT, FAIL_LEVEL, FAIL_PCT, KEEP = 95, 0.29, 75, 0.8  # rule (1): above the pool's 95th percentile; fails if one kind reaches 0.29 at its 75th; projection keeps 80%
GROUP_LEVEL, GROUP_TIMES = 0.10, 3.0  # rule (2): each pair of a new group at 0.10 or more and three times its control
WADI_RATIO = 5.0  # rule (3): direction change over norm change for "direction, not norm"
UNET_ROOTS = ("down_blocks.", "mid_block.", "up_blocks.", "conv_in.", "conv_out.", "time_embedding.")  # how the UNet's own layer names begin


def located(repo: str, file: str, rev: str | None) -> str | None:
    """The local path of a hub file, or None if it is not on this machine."""
    from huggingface_hub import hf_hub_download

    try:
        return hf_hub_download(repo, file, revision=rev, local_files_only=True)
    except Exception:  # not in the cache (or the revision is not): reported by the caller
        return None


def unet_path() -> str:
    from huggingface_hub import hf_hub_download

    return UNET or hf_hub_download(BASE, "unet/diffusion_pytorch_model.safetensors", revision=BASE_REV)


_SHAPES: dict = {}


def unet_shapes() -> dict:
    """Dotted name -> weight shape of every layer of the base model's UNet with a weight of two or
    more dimensions, read from the file's header (no model is built)."""
    path = unet_path()
    if path not in _SHAPES:
        from safetensors import safe_open

        with safe_open(path, "pt") as h:
            _SHAPES[path] = {k[: -len(".weight")]: tuple(h.get_slice(k).get_shape()) for k in h.keys() if k.endswith(".weight") and len(h.get_slice(k).get_shape()) >= 2}
    return _SHAPES[path]


def sd15_factors(raw: dict, shapes: dict) -> tuple:
    """A LoRA file of SD 1.5 as factors per dotted layer name, through study 48's reader, keeping
    only layers whose shape is the base model's; and how many layers were dropped for their shape."""
    raw = {k[len("base_model.model."):] if k.startswith("base_model.model.") else k: v for k, v in raw.items()}  # PEFT's wrapper prefix, as study 8 reads it
    # unet.save_attn_procs writes study 48's namings without their "unet.": the same naming, so it is read
    raw = {"unet." + k if k.startswith(UNET_ROOTS) else k: v for k, v in raw.items()}
    names = {n.replace(".", "_"): n for n in shapes}
    try:
        f = parse(raw, names)
    except Exception as e:  # one file that cannot be read (no naming known here, a matrix missing) is reported, not the end of the run
        return {}, 0, f"{type(e).__name__}: {str(e)[:200]}"
    kept = {n: v for n, v in f.items() if v[0].shape[0] == shapes[n][0] and v[2].shape[1] == math.prod(shapes[n][1:]) and float(v[1][0]) > 0}
    return kept, len(f) - len(kept), ""


def atomic_save(obj, path: Path) -> None:
    part = path.with_name(f"{path.name}.part{os.getpid()}")
    torch.save(obj, part)
    os.replace(part, path)


def pool_factors(name: str, entry: dict, shapes: dict) -> tuple:
    """(factors, note) of one listed SD 1.5 file, cached with the file it came from."""
    cache = STUDY / f"lorapool_{name}.pt"
    source = {"repo": entry["repo"], "file": entry["file"], "rev": entry.get("rev")}
    if cache.exists():
        c = torch.load(cache)
        if c["source"] == source:
            return c["factors"], c["note"]
    path = located(**source)
    if path is None:
        return {}, "not on this machine"
    try:
        raw = S8.read(path)
    except Exception as e:  # a damaged file is reported and left out, as one in an unknown naming is
        return {}, f"not readable ({type(e).__name__}: {str(e)[:120]})"
    f, dropped, why = sd15_factors(raw, shapes)
    note = why or (f"{dropped} layers of another shape dropped" if dropped else "")
    STUDY.mkdir(parents=True, exist_ok=True)
    atomic_save({"source": source, "factors": f, "note": note}, cache)
    return f, note


def method_factors() -> dict:
    from s36_yoso import yoso_factors  # here: that study loads more than this one needs

    return {**{h: load_factors(h) for h in METHODS if h != "yoso"}, **({"yoso": yoso_factors()} if "yoso" in METHODS else {})}


def reference_factors() -> dict:
    """Study 1's style LoRAs, and the LoRA of study 51 where it was trained (the only references on all 278 layers)."""
    out = {k: load_factors(k) for k in STYLE}
    if (STUDY / "factors_style_trained.pt").exists():
        out["style_trained"] = load_factors("style_trained")
    return out


def all_sd15(shapes: dict, optional: bool = True) -> tuple:
    """Every file of SD 1.5 this study compares: name -> factors, name -> role, and what was found per pool file."""
    sets, roles, info = {}, {}, {}
    for k, f in method_factors().items():
        sets[k], roles[k] = f, "method"
    for k, f in reference_factors().items():
        sets[k], roles[k] = f, "reference"
    taken = defaultdict(int)
    for name, e in LIST.get("pool", {}).items():
        if SMOKE and taken[e["kind"]] >= 2:
            continue
        taken[e["kind"]] += 1
        f, note = pool_factors(name, e, shapes)
        used = len(f) >= MIN_FILE_LAYERS
        info[name] = {"kind": e["kind"], "repo": e["repo"], "file": e["file"], "layers": len(f), "rank": int(max((len(v[1]) for v in f.values()), default=0)), "note": note, "used": used}
        if used:
            sets[name], roles[name] = f, "pool"
        print(f"pool {name:14s} {e['kind']:8s} {len(f):4d} layers{'' if used else ' LEFT OUT'} {note}", flush=True)
    for name, e in (LIST.get("optional", {}).items() if optional and not SMOKE else ()):
        if e.get("base") == "sd15":
            f, note = pool_factors(name, e, shapes)
            if len(f) >= MIN_PAIR_LAYERS:
                sets[name], roles[name] = f, "optional"
            print(f"optional {name:14s} {len(f):4d} layers {note}", flush=True)
    return sets, roles, info


def agreement(fa: dict, fb: dict, only: set | None = None) -> dict | None:
    """Study 1's agreement of two files on the layers they share (and, if given, that are in `only`),
    with its mismatched-layer control for the output, input and top-4 measures; None under MIN_PAIR_LAYERS."""
    shared = [n for n in fa if n in fb and (only is None or n in only) and fa[n][0].shape[0] == fb[n][0].shape[0] and fa[n][2].shape[1] == fb[n][2].shape[1]]
    if len(shared) < MIN_PAIR_LAYERS:
        return None
    s = summarize([layer_agreement(fa[n], fb[n]) for n in shared])
    out = {"layers": len(shared), "out": s["out_cos_weighted"], "in": s["in_cos_weighted"], "topk": s["out_topk_weighted"], "random_out": s["random_out_cos"], "delta_cos_global": s["delta_cos_global"]}
    by_shape = defaultdict(list)
    for n in shared:
        by_shape[(fa[n][0].shape[0], fa[n][2].shape[1])].append(n)
    wrong = [layer_agreement(fa[n], fb[g[(i + 1) % len(g)]]) for g in by_shape.values() if len(g) > 1 for i, n in enumerate(g)]
    if wrong:
        w = summarize(wrong)
        out.update(mismatched_out=w["out_cos_weighted"], mismatched_in=w["in_cos_weighted"], mismatched_topk=w["out_topk_weighted"])
    return out


def biases(f: dict, inputs: dict) -> dict:
    """The bias of a weight change on the base model's path, per layer one vector over steps: the
    change times the mean input. Where a layer reads the prompt, the start token and the other 76
    carry weights so that the squared size counts each token once."""
    out = {}
    for n, (u, s, vh) in f.items():
        if n not in inputs:
            continue
        v = ((inputs[n] @ vh.T) * s) @ u.T  # steps x out, or steps x 2 x out
        if reads_prompt(n):
            v = v * torch.tensor([1 / 77, 76 / 77]).sqrt()[:, None]
        out[n] = v.flatten().double()
    return out


def bias_cos(ba: dict, bb: dict) -> tuple:
    """Signed cosine of two biases, layers weighted by the product of their sizes (sum of inner
    products over the sum of size products); and the number of layers."""
    shared = [n for n in ba if n in bb and ba[n].shape == bb[n].shape]
    num = sum(float(ba[n] @ bb[n]) for n in shared)
    den = sum(float(ba[n].norm() * bb[n].norm()) for n in shared)
    return (num / den if den > 0 else None), len(shared)


def record_inputs(b, layers: list, items: list, run, steps: int) -> dict:
    """The mean input of each layer per step on the base model's path, in the layout of the layer's
    flattened weight: a convolution's patches (channels x kernel), a linear layer's input averaged
    over positions; for a layer that reads the prompt, the start token and the other tokens apart.
    The mean of V x is then V times this, exactly, for every factor V of that layer."""
    mods = {n: b.unet.get_submodule(n) for n in layers}
    state = {"step": 0}
    total, calls = {}, defaultdict(lambda: torch.zeros(steps, dtype=torch.float64))

    def hook(n):
        def fn(module, args, output):
            x = args[0]
            if isinstance(module, torch.nn.Conv2d):
                assert module.groups == 1 and module.padding_mode == "zeros", n
                m = F.unfold(x, module.kernel_size, dilation=module.dilation, padding=module.padding, stride=module.stride).mean((0, 2))
            elif reads_prompt(n):
                m = torch.stack([x[:, 0].mean(0), x[:, 1:].mean((0, 1))])
            else:
                m = x.flatten(0, -2).mean(0)
            if n not in total:
                total[n] = torch.zeros(steps, *m.shape, dtype=torch.float64)
            total[n][state["step"]] += m.detach().cpu().double()
            calls[n][state["step"]] += 1
        return fn

    handles = [m.register_forward_hook(hook(n)) for n, m in mods.items()]
    try:
        for it in items:
            run(it, lambda step: state.update(step=step))
    finally:
        for h in handles:
            h.remove()
    return {n: (t / calls[n].view(-1, *[1] * (t.dim() - 1))).float() for n, t in total.items()}


def check_inputs(b, f: dict, items: list, run, steps: int) -> float:
    """Largest relative difference between study 22's mean coefficient on the base model's path and
    the mean input times V: guards the shapes, strides and token split of record_inputs."""
    coeff = measure(b, f, None, items, run, steps=steps, install=False)
    mine = record_inputs(b, list(f), items, run, steps)
    return max(float((mine[n] @ f[n][2].T - coeff[n]).norm() / coeff[n].norm().clamp_min(1e-12)) for n in f)


def means() -> dict:
    if INPUTS.exists():
        return torch.load(INPUTS)
    from adapters import bench
    from s7_quality import coco_items
    from s12_ablation import sample

    from wspd.store import device_lock

    shapes = unet_shapes()
    sets, _, _ = all_sd15(shapes)
    layers = sorted({n for f in sets.values() for n in f})
    items = coco_items(sum(READ))[READ[0]:]
    with device_lock():
        b = bench()
        run = lambda it, before: sample(b, it, SAMPLER, steps=STEPS, before=before)  # noqa: E731
        t0 = time.time()
        worst = check_inputs(b, sets["lcm"], items[:1], run, STEPS)
        print(f"mean input times V against study 22's coefficient path on one caption: largest relative difference {worst:.1e} | {time.time() - t0:4.0f} s", flush=True)
        assert worst < 1e-2, f"the mean inputs disagree with study 22's coefficient path: {worst}"
        inputs = record_inputs(b, layers, items, run, STEPS)
    missing = [n for n in layers if n not in inputs]
    assert not missing, f"layers the sampler never called: {missing[:4]}"
    out = {"inputs": inputs, "captions": list(READ), "sampler": SAMPLER, "steps": STEPS}
    atomic_save(out, INPUTS)
    print(f"mean inputs of {len(inputs)} layers on {READ[1]} captions from item {READ[0]:,} | {time.time() - t0:4.0f} s", flush=True)
    return out


def spread(values: list) -> dict:
    v = np.array([x for x in values if x is not None], dtype=float)
    return {"n": int(len(v)), "median": float(np.median(v)), "p75": float(np.percentile(v, 75)), "p95": float(np.percentile(v, 95)), "min": float(v.min()), "max": float(v.max())} if len(v) else {"n": 0}


def shared_directions(pool: list, k: int) -> dict:
    """Per layer, the k output directions that the pool's files hold most of their energy in
    together: the top left singular vectors of their output factors side by side, each file's
    change scaled to unit size (layers held by fewer than two files are skipped)."""
    by_layer = defaultdict(list)
    for f in pool:
        for n, (u, s, _) in f.items():
            by_layer[n].append(u * (s / s.norm()))
    out = {}
    for n, cols in by_layer.items():
        if len(cols) >= 2:
            q = torch.linalg.svd(torch.cat(cols, 1).double(), full_matrices=False)[0]
            out[n] = q[:, : min(k, q.shape[1])].float()
    return out


def project(f: dict, P: dict) -> dict:
    """The change with the given output directions removed (I - P P^T) dW, factorized again."""
    out = {}
    for n, (u, s, vh) in f.items():
        if n not in P:
            out[n] = (u, s, vh)
            continue
        m = (u - P[n] @ (P[n].T @ u)) * s
        q, sig, w = torch.linalg.svd(m.double(), full_matrices=False)
        out[n] = (q.float(), sig.float(), (w.float() @ vh))
    return out


def random_directions(like: dict, k: int, seed: int = 0) -> dict:
    g = torch.Generator().manual_seed(seed)
    return {n: torch.linalg.qr(torch.randn(p.shape[0], p.shape[1], generator=g))[0] for n, p in sorted(like.items())}


def rank_at(energy: torch.Tensor, share: float = STACK_ENERGY) -> int:
    """How many leading values (sorted, largest first) hold `share` of the summed energy."""
    c = torch.cumsum(energy.double(), 0) / energy.double().sum()
    return int((c < share - 1e-12).sum()) + 1


def stacked(group: list, layers: list) -> dict:
    """Per layer: the rank that holds 99% of the energy of the group's output factors side by side
    (each file's change scaled to unit size), the sum of the files' own such ranks, and the first
    over the second capped at the layer's width."""
    out = {}
    for n in layers:
        cols = [f[n][0] * (f[n][1] / f[n][1].norm()) for f in group]
        own = sum(rank_at(f[n][1] ** 2) for f in group)
        r = rank_at(torch.linalg.svdvals(torch.cat(cols, 1).double()) ** 2)
        out[n] = {"rank": r, "own": own, "ratio": r / min(own, cols[0].shape[0])}
    return out


def pool() -> None:
    t0 = time.time()
    shapes = unet_shapes()
    sets, roles, info = all_sd15(shapes)
    inputs = torch.load(INPUTS)["inputs"] if INPUTS.exists() else None
    if inputs is None:
        print(f"{INPUTS.name} is not there: run the mode means first; the biases are left out", flush=True)
    bias = {k: biases(f, inputs) for k, f in sets.items()} if inputs is not None else {}
    kind = {k: LIST["pool"][k]["kind"] for k in sets if roles[k] == "pool"}
    methods = [k for k in METHODS if k in sets]
    used = [k for k in sets if roles[k] == "pool"]
    # Layers that at least half of the pool's files change: the method pairs are given there too, like with like.
    count = defaultdict(int)
    for k in used:
        for n in sets[k]:
            count[n] += 1
    common = {n for n, c in count.items() if c >= max(1, len(used) / 2)}
    pairs, skipped = {}, 0
    for a, b in combinations(sets, 2):
        r = agreement(sets[a], sets[b])
        if r is None:
            skipped += 1
            continue
        if bias:
            r["bias"], r["bias_layers"] = bias_cos(bias[a], bias[b])
        r["between"] = "|".join(sorted((roles[a], roles[b])))
        if roles[a] == roles[b] == "pool":
            r["kinds"] = kind[a] if kind[a] == kind[b] else "mixed"
        if roles[a] == roles[b] == "method":
            c = agreement(sets[a], sets[b], common)
            r["out_on_common_layers"] = c["out"] if c else None
        pairs[f"{a}|{b}"] = r
    print(f"{len(pairs)} pairs compared, {skipped} with fewer than {MIN_PAIR_LAYERS} shared layers left out | {time.time() - t0:4.0f} s", flush=True)
    metrics = [m for m in ("out", "in", "topk", "mismatched_out", "mismatched_in", "mismatched_topk", "bias") if m != "bias" or bias]
    rows = lambda between, kinds=None: [r for r in pairs.values() if r["between"] == between and (kinds is None or r.get("kinds") == kinds)]  # noqa: E731
    summary = {"methods": {m: spread([r.get(m) for r in rows("method|method")]) for m in metrics}, "pool": {}, "pool_method": {m: spread([r.get(m) for r in rows("method|pool")]) for m in metrics},
               "reference_method": {m: spread([r.get(m) for r in rows("method|reference")]) for m in metrics}}
    summary["methods"]["out_on_common_layers"] = spread([r.get("out_on_common_layers") for r in rows("method|method")])
    summary["methods"]["layers"] = spread([r["layers"] for r in rows("method|method")])
    for label, kinds in (("all", None), *((k, k) for k in KINDS)):
        rs = rows("pool|pool", kinds)
        if rs:
            summary["pool"][label] = {m: spread([r.get(m) for r in rs]) for m in metrics}
            summary["pool"][label]["layers"] = spread([r["layers"] for r in rs])
    for label, block in (("methods", summary["methods"]), *((f"pool {k}", v) for k, v in summary["pool"].items())):
        o = block["out"]
        if o["n"]:
            print(f"{label:16s} {o['n']:4d} pairs | out median {o['median']:.3f}, 75th {o['p75']:.3f}, 95th {o['p95']:.3f} (mismatched median {block['mismatched_out'].get('median', float('nan')):.3f}) | in median {block['in']['median']:.3f} | top-4 median {block['topk']['median']:.3f}" + (f" | bias median {block['bias']['median']:+.3f}, 95th {block['bias']['p95']:+.3f}" if "bias" in block and block["bias"]["n"] else ""), flush=True)

    # The methods with the pool's most shared output directions removed, and with random ones as a control.
    P = shared_directions([sets[k] for k in used], PROJECT)
    R = random_directions(P, PROJECT)
    gone = {k: project(sets[k], P) for k in methods}
    rand = {k: project(sets[k], R) for k in methods}
    # The rule reads the layers where something was projected out: on a layer the pool does not
    # change nothing is removed, and the cosine there would count as kept. All layers are given beside.
    proj, proj_all = {}, {}
    for target, only in ((proj, set(P)), (proj_all, None)):
        for a, b in combinations(methods, 2):
            before, after, after_r = (agreement(x[a], x[b], only) for x in (sets, gone, rand))
            if before and after and after_r:
                target[f"{a}|{b}"] = {"layers": before["layers"], "before": before["out"], "after": after["out"], "after_random": after_r["out"]}
    med = {k: float(np.median([v[k] for v in proj.values()])) for k in ("before", "after", "after_random")} if proj else {}
    projection = {"k": PROJECT, "layers": len(P), "pairs": proj, "pairs_all_layers": proj_all}
    if proj_all:
        projection["kept_all_layers"] = float(np.median([v["after"] for v in proj_all.values()]) / np.median([v["before"] for v in proj_all.values()]))
    if med:
        projection.update(median_before=med["before"], median_after=med["after"], median_after_random=med["after_random"], kept=med["after"] / med["before"], kept_random=med["after_random"] / med["before"],
                          kept_per_pair_median=float(np.median([v["after"] / v["before"] for v in proj.values()])))
        print(f"projection of the pool's {PROJECT} most shared directions on the {len(P)} layers that two or more pool files change: method pairs {med['before']:.3f} -> {med['after']:.3f} (keeps {100 * projection['kept']:.0f}%; random directions keep {100 * projection['kept_random']:.0f}%; on all their layers {100 * projection.get('kept_all_layers', float('nan')):.0f}%)", flush=True)

    # Stacked rank of the methods, against random subsets of the pool of the same size.
    stack = {}
    if len(methods) >= 2:
        layers = [n for n in sets[methods[0]] if all(n in sets[k] for k in methods)]
        per = stacked([sets[k] for k in methods], layers)
        stack["methods"] = {"files": methods, "layers": len(layers), "rank_median": float(np.median([v["rank"] for v in per.values()])), "own_median": float(np.median([v["own"] for v in per.values()])), "ratio_median": float(np.median([v["ratio"] for v in per.values()]))}
        rng, subs = np.random.default_rng(0), []
        for _ in range(SUBSETS if len(used) >= len(methods) else 0):
            pick = sorted(rng.choice(len(used), len(methods), replace=False))
            group = [sets[used[i]] for i in pick]
            on = [n for n in group[0] if all(n in g for g in group) and n in per]
            if len(on) < MIN_PAIR_LAYERS:
                continue
            mine = stacked(group, on)
            subs.append({"files": [used[i] for i in pick], "layers": len(on), "ratio_median": float(np.median([v["ratio"] for v in mine.values()])), "methods_ratio_median": float(np.median([per[n]["ratio"] for n in on]))})
        if subs:
            stack["pool_subsets"] = {"n": len(subs), "size": len(methods), "ratio": spread([s["ratio_median"] for s in subs]), "methods_on_same_layers": spread([s["methods_ratio_median"] for s in subs]),
                                     "methods_lower_share": float(np.mean([s["methods_ratio_median"] < s["ratio_median"] for s in subs])), "subsets": subs}
        print(f"stacked rank (99% of the energy) over summed own ranks: methods {stack['methods']['ratio_median']:.3f} on {len(layers)} layers" + (f"; {len(subs)} pool subsets of {len(methods)}: median {stack['pool_subsets']['ratio']['median']:.3f}, methods lower on the same layers in {100 * stack['pool_subsets']['methods_lower_share']:.0f}%" if subs else ""), flush=True)

    results = json.loads(RESULT.read_text()) if RESULT.exists() else {}
    results["list"] = {"file": str(LIST_FILE), "listing": LIST.get("listing", {})}
    results["pool"] = {"files": info, "roles": roles, "methods": methods, "common_layers": len(common), "inputs": INPUTS.name if inputs is not None else None,
                       "skipped_pairs": skipped, "pairs": pairs, "summary": summary, "projection": projection, "stacked": stack}
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(json.dumps(results, indent=1))
    print(f"pool written to {RESULT} | {time.time() - t0:4.0f} s", flush=True)


def read_other(raw: dict, base: str) -> dict:
    """A LoRA file of another base model as factors per flattened layer name, in study 8's three
    namings; for SD3 and FLUX, a file in none of them goes through diffusers' own conversion first."""
    def scan(raw):
        out = {}
        for k in sorted(raw):
            for pattern, up_name, alpha_name in S8._PATTERNS:
                m = re.fullmatch(pattern, k)
                if not m:
                    continue
                prefix = k[: m.start(1)] + m.group(1)
                up = raw.get(up_name.format(prefix))
                if up is None:
                    continue
                alpha = raw.get(alpha_name.format(prefix)) if alpha_name else None
                out[S8.layer_id(m.group(1))] = factorize(up.float(), raw[k].float(), float(alpha) / raw[k].shape[0] if alpha is not None else 1.0)
        return out

    # diffusers' newer files name a UNet's PEFT matrices unet.<layer>.lora_A.weight: the naming study 48
    # reads for SD 1.5, here put in the form of study 8's PEFT pattern.
    raw = {"base_model.model." + k[len("unet."):] if k.startswith("unet.") and re.search(r"\.lora_[AB]\.weight$", k) else k: v for k, v in raw.items()}
    out = scan(raw)
    if not out and base in ("sd3", "flux"):
        try:
            from diffusers import FluxPipeline, StableDiffusion3Pipeline

            conv = (StableDiffusion3Pipeline if base == "sd3" else FluxPipeline).lora_state_dict(raw)
            out = scan(conv[0] if isinstance(conv, tuple) else conv)
        except Exception as e:  # reported by the caller with the file's first keys
            print(f"  diffusers could not convert it ({type(e).__name__}: {str(e)[:80]})", flush=True)
    return {n: f for n, f in out.items() if float(f[1][0]) > 0}


def other_factors(base: str, key: str, entry: dict) -> tuple:
    """(factors, note) of a listed file of another base model, cached as study 8 caches its files."""
    cache = STUDY / f"factors_{base}_{key}.pt"
    if cache.exists():
        return {n: f for n, f in torch.load(cache).items() if float(f[1][0]) > 0}, ""
    path = located(entry["repo"], entry["file"], entry.get("rev"))
    if path is None:
        return {}, "not on this machine"
    try:
        raw = S8.read(path)
        f = read_other(raw, base)
    except Exception as e:  # one file that cannot be read is reported; the other groups go on
        return {}, f"not read ({type(e).__name__}: {str(e)[:120]})"
    if not f:
        return {}, f"no LoRA layer recognised; first keys {sorted(raw)[:3]}"
    STUDY.mkdir(parents=True, exist_ok=True)
    atomic_save(f, cache)
    return f, ""


def old_groups(base: str) -> dict:
    """Study 8's few-step files of one base model that are on this machine: key -> (factors, family)."""
    out = {}
    for k, a in S8.MODELS.get(base, {}).items():
        if a.method == "style":
            continue
        try:
            f = S8.load(base, k)
        except Exception as e:  # a file that is not on this machine
            print(f"{base} {k}: not read ({type(e).__name__})", flush=True)
            continue
        if f:
            out[k] = (f, a.method)
    return out


def extends(new: dict, family: str, old: dict) -> dict:
    """Rule (2) for one new file: its pairs with every file of study 8 of another family."""
    rows = {}
    for k, (g, fam) in old.items():
        if fam == family:
            continue
        c = S8.compare(new, g)
        if c is None:
            continue
        rows[k] = {"family": fam, "layers": c["layers"], "out": c["out_cos_weighted"], "mismatched_out": c["mismatched_out_cos_weighted"]}
        rows[k]["passes"] = bool(rows[k]["out"] >= GROUP_LEVEL and rows[k]["out"] >= GROUP_TIMES * rows[k]["mismatched_out"])
    # Without a single pair (its layers named or shaped unlike study 8's files) nothing was compared:
    # the rule leaves such a file out instead of reading it as disagreement.
    return {"with": rows, "compared": bool(rows), "min_out": min((r["out"] for r in rows.values()), default=None), "extends": bool(rows) and all(r["passes"] for r in rows.values())}


def groups() -> None:
    t0 = time.time()
    results = json.loads(RESULT.read_text()) if RESULT.exists() else {}
    out = {}
    news = defaultdict(dict)
    for key, e in LIST.get("groups", {}).items():
        news[e["base"]][key] = e
    for base, entries in news.items():
        old = old_groups(base)
        out[base] = {"study8_files": {k: fam for k, (_, fam) in old.items()}, "new": {}}
        for key, e in entries.items():
            f, note = other_factors(base, key, e)
            if not f:
                out[base]["new"][key] = {"family": e["family"], "read": False, "note": note}
                print(f"{base} {key}: {note}", flush=True)
                continue
            r = extends(f, e["family"], old)
            out[base]["new"][key] = {"family": e["family"], "read": True, "layers": len(f), **r}
            print(f"{base} {key:10s} {len(f)} layers | with {len(r['with'])} files of study 8: lowest {r['min_out'] if r['min_out'] is None else round(r['min_out'], 3)} | " + ", ".join(f"{k} {v['out']:.3f} ({v['mismatched_out']:.3f})" for k, v in r["with"].items()) + f" | {('extends' if r['extends'] else 'does not extend') if r['compared'] else 'NOT COMPARED: no layer shared with a file of study 8 of another family'}", flush=True)
    # The optional files of other base models: among themselves only, as no study has their groups yet.
    extra = defaultdict(dict)
    for key, e in (LIST.get("optional", {}).items() if not SMOKE else ()):
        if e.get("base") not in (None, "sd15"):
            f, note = other_factors(e["base"], key, e)
            extra[e["base"]][key] = (f, e.get("family", ""), note)
    for base, files in extra.items():
        read = {k: v for k, v in files.items() if v[0]}
        out.setdefault(base, {})["optional"] = {"not_read": {k: v[2] for k, v in files.items() if not v[0]}, "pairs": {}}
        for a, b in combinations(read, 2):
            c = S8.compare(read[a][0], read[b][0])
            if c is not None:
                out[base]["optional"]["pairs"][f"{a}|{b}"] = {"layers": c["layers"], "out": c["out_cos_weighted"], "mismatched_out": c["mismatched_out_cos_weighted"]}
        print(f"optional {base}: {len(read)} of {len(files)} files read; " + ", ".join(f"{p} {v['out']:.3f} ({v['mismatched_out']:.3f})" for p, v in out[base]["optional"]["pairs"].items()), flush=True)
    results["groups"] = out
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(json.dumps(results, indent=1))
    print(f"groups written to {RESULT} | {time.time() - t0:4.0f} s", flush=True)


def top_share(sq: torch.Tensor, size: int) -> float:
    """Share of the energy in the top TOP_SHARE of `size` singular values, from the squared values."""
    sq = sq.double().clamp_min(0).sort(descending=True).values
    return float(sq[: math.ceil(TOP_SHARE * size)].sum() / sq.sum()) if float(sq.sum()) > 0 else float("nan")


def wadi_stats(W: torch.Tensor, dW: torch.Tensor, s: torch.Tensor | None = None) -> dict:
    """WaDi's statistics of one layer, for columns (the paper's) and rows: the mean relative change
    of the norms, the mean distance of the unit directions, and the energy share of the residual
    V' - V in its top 30% of singular values (and of dW's for comparison, from its singular values
    s where they are known)."""
    w = W.reshape(W.shape[0], -1).double()
    d = dW.reshape(w.shape).double()
    out = {}
    for label, dim in (("columns", 0), ("rows", 1)):
        eta, eta2 = w.norm(dim=dim, keepdim=True), (w + d).norm(dim=dim, keepdim=True)
        ok = ((eta > 0) & (eta2 > 0)).flatten()
        v, v2 = w / eta.clamp_min(1e-30), (w + d) / eta2.clamp_min(1e-30)
        out[f"norm_change_{label}"] = float(((eta2 - eta).abs() / eta.clamp_min(1e-30)).flatten()[ok].mean())
        out[f"direction_change_{label}"] = float((v2 - v).norm(dim=dim).flatten()[ok].mean())
        if label == "columns":
            r = v2 - v
            out["residual_top_energy"] = top_share(torch.linalg.eigvalsh(r @ r.T if r.shape[0] <= r.shape[1] else r.T @ r), min(r.shape))
    out["delta_top_energy"] = top_share((s if s is not None else torch.linalg.svdvals(d)) ** 2, min(d.shape))
    return out


def wadi() -> None:
    t0 = time.time()
    from safetensors import safe_open

    from adapters import dense

    shapes = unet_shapes()
    every = method_factors()
    hosts = {h: every[h] for h in (METHODS[:2] if SMOKE else METHODS) if h in every}
    out = {}
    with safe_open(unet_path(), "pt") as fh:
        for h, f in hosts.items():
            layers = [n for n in f if n in shapes][: 10 if SMOKE else None]
            rows = [wadi_stats(fh.get_tensor(f"{n}.weight").float(), dense(*f[n]), f[n][1]) for n in layers]
            if not rows:
                print(f"{h}: none of its layers is in the base model's UNet file", flush=True)
                continue
            mean = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
            std = {k: float(np.std([r[k] for r in rows])) for k in ("norm_change_columns", "direction_change_columns")}
            out[h] = {"layers": len(rows), **mean, "std_over_layers": std, "ratio": mean["direction_change_columns"] / mean["norm_change_columns"], "ratio_rows": mean["direction_change_rows"] / mean["norm_change_rows"]}
            print(f"{h:7s} {len(rows)} layers | direction change {100 * mean['direction_change_columns']:.2f}%, norm change {100 * mean['norm_change_columns']:.3f}%, ratio {out[h]['ratio']:.1f} (rows {out[h]['ratio_rows']:.1f}) | residual's top {100 * TOP_SHARE:.0f}% of singular values hold {100 * mean['residual_top_energy']:.0f}% of its energy | {time.time() - t0:4.0f} s", flush=True)
    results = json.loads(RESULT.read_text()) if RESULT.exists() else {}
    results["wadi"] = {"hosts": out, "top_share": TOP_SHARE, "definitions": "W = V diag(eta), eta the norms of W's columns (length out, one per input; a convolution as out x in*k*k). norm_change: mean over columns of |eta' - eta| / eta. direction_change: mean over columns of ||V'_i - V_i||. Both averaged over layers without weights. residual_top_energy: share of the squared singular values of V' - V in the top 30% of min(out, in) of them. The _rows entries are the same with rows. From WaDi's journal version, Appendix B-B, eqs. 14 and 15; the layer average and the meaning of energy as squared singular values are not spelled out there."}
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(json.dumps(results, indent=1))


def verdicts(results: dict) -> dict:
    """The three rules on what the parts wrote (each part only if it is there)."""
    rule = {}
    if "pool" in results:
        s, p = results["pool"]["summary"], results["pool"]["projection"]
        m, a = s["methods"], s["pool"].get("all", {})
        r = {"methods_out_median": m["out"].get("median"), "pool_out_p95": a.get("out", {}).get("p95"), "methods_bias_median": m.get("bias", {}).get("median"), "pool_bias_p95": a.get("bias", {}).get("p95"),
             "projection_kept": p.get("kept"), "kind_out_p75": {k: s["pool"][k]["out"]["p75"] for k in KINDS if k in s["pool"] and s["pool"][k]["out"]["n"]}}
        known = all(r[k] is not None for k in ("methods_out_median", "pool_out_p95", "methods_bias_median", "pool_bias_p95", "projection_kept"))
        r["fails"] = any(v >= FAIL_LEVEL for v in r["kind_out_p75"].values())
        r["holds"] = bool(known and not r["fails"] and r["methods_out_median"] > r["pool_out_p95"] and r["methods_bias_median"] > r["pool_bias_p95"] and r["projection_kept"] >= KEEP)
        r["outcome"] = "fails" if r["fails"] else ("holds" if r["holds"] else ("open" if known else "incomplete"))
        rule["pool"] = r
    if "groups" in results:
        rule["groups"] = {k: v["extends"] for base in results["groups"].values() for k, v in base.get("new", {}).items() if v.get("read") and v.get("compared")}
    if "wadi" in results:
        ratios = {h: v["ratio"] for h, v in results["wadi"]["hosts"].items()}
        five = [h for h in FIVE if h in ratios]
        rule["wadi"] = {"ratios": ratios, "direction_not_norm": bool(len(five) == len(FIVE) and all(ratios[h] >= WADI_RATIO for h in five))}
    return rule


def table() -> None:
    results = json.loads(RESULT.read_text())
    rule = verdicts(results)
    if "pool" in rule:
        r = rule["pool"]
        fmt = lambda x: "not measured" if x is None else f"{x:+.3f}"  # noqa: E731
        kept = "nothing" if r["projection_kept"] is None else f"{100 * r['projection_kept']:.0f}%"
        print(f"(1) methods' median pair {fmt(r['methods_out_median'])} against the pool's {POOL_PCT}th percentile {fmt(r['pool_out_p95'])}; biases {fmt(r['methods_bias_median'])} against {fmt(r['pool_bias_p95'])}; the projection keeps {kept}; the kinds' 75th percentiles " + ", ".join(f"{k} {v:.3f}" for k, v in r["kind_out_p75"].items()) + f" -> {r['outcome']}", flush=True)
    if "groups" in rule:
        apart = [k for base in results["groups"].values() for k, v in base.get("new", {}).items() if v.get("read") and not v.get("compared")]
        print("(2) " + (", ".join(f"{k} {'extends' if v else 'does not extend'}" for k, v in rule["groups"].items()) or "no new group was compared") + (f"; read but without a pair, so not compared: {', '.join(apart)}" if apart else ""), flush=True)
    if "wadi" in rule:
        print("(3) direction over norm change " + ", ".join(f"{h} {v:.1f}" for h, v in rule["wadi"]["ratios"].items()) + f" -> {'direction, not norm' if rule['wadi']['direction_not_norm'] else 'not on all five'}", flush=True)
    results["rule"] = {**rule, "thresholds": {"pool_percentile": POOL_PCT, "fail_level": FAIL_LEVEL, "fail_percentile": FAIL_PCT, "projection_keeps": KEEP, "group_level": GROUP_LEVEL, "group_times_control": GROUP_TIMES, "wadi_ratio": WADI_RATIO}}
    RESULT.write_text(json.dumps(results, indent=1))


def files(optional: bool = False) -> list:
    """(repo, revision, file, what needs it) of every listed file, for the download list; with
    optional=True the optional files only."""
    if optional:
        return [(e["repo"], e.get("rev"), e["file"], f"study 58, optional ({e.get('base')}, {k})") for k, e in LIST.get("optional", {}).items()]
    out = [(e["repo"], e.get("rev"), e["file"], f"study 58 pool ({e['kind']}, {k})") for k, e in LIST.get("pool", {}).items()]
    out += [(e["repo"], e.get("rev"), e["file"], f"study 58, a new few-step group ({e['base']}, {k})") for k, e in LIST.get("groups", {}).items()]
    out += [(a.repo, a.rev, a.file, f"study 58, study 8's {base} file {k}") for base in sorted({e["base"] for e in LIST.get("groups", {}).values()}) for k, a in S8.MODELS.get(base, {}).items() if a.method != "style"]
    return out


def keys() -> None:
    """Prints what each listed file holds; writes nothing."""
    shapes = unet_shapes()
    print(f"list {LIST_FILE}; base model's UNet: {len(shapes)} layers", flush=True)
    found = 0
    every = [(k, e, "pool") for k, e in LIST.get("pool", {}).items()] + [(k, e, "group") for k, e in LIST.get("groups", {}).items()] + [(k, e, "optional") for k, e in LIST.get("optional", {}).items()]
    for name, e, part in every:
        path = located(e["repo"], e["file"], e.get("rev"))
        if path is None:
            print(f"{part} {name}: {e['repo']}/{e['file']} is not on this machine", flush=True)
            continue
        found += 1
        try:
            raw = S8.read(path)
        except Exception as err:  # a damaged file is shown; the others are still listed
            print(f"{part} {name}: NOT READABLE ({type(err).__name__}: {str(err)[:120]})", flush=True)
            continue
        first = ", ".join(f"{k} {tuple(raw[k].shape)} {str(raw[k].dtype).removeprefix('torch.')}" for k in sorted(raw)[:6])
        print(f"{part} {name}: {len(raw)} tensors; first {first}", flush=True)
        if e.get("base", "sd15") == "sd15":
            f, dropped, why = sd15_factors(raw, shapes)
            print(f"   read as SD 1.5: {len(f)} layers, {dropped} of another shape dropped, ranks {sorted({len(v[1]) for v in f.values()})[:6]} {why}", flush=True)
        else:
            try:
                f = read_other(raw, e["base"])
            except Exception as err:  # shown with the keys above, which say what naming it is
                print(f"   read as {e['base']}: NOT READ ({type(err).__name__}: {str(err)[:120]})", flush=True)
                continue
            print(f"   read as {e['base']}: {len(f)} layers, ranks {sorted({len(v[1]) for v in f.values()})[:6]}", flush=True)
    assert found, "no listed file is on this machine"


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "table"
    if mode == "keys":
        keys()
    elif mode == "means":
        means()
    elif mode == "pool":
        pool()
    elif mode == "groups":
        groups()
    elif mode == "wadi":
        wadi()
    elif mode == "table":
        table()
    else:
        raise SystemExit(f"unknown mode {mode}: keys, means, pool, groups, wadi or table")


if __name__ == "__main__":
    main()
