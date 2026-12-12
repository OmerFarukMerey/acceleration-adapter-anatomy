"""Study 55: is the bias the base model's own guidance, a moved timestep, or a constant that could sit outside the layers?

Studies 7 and 22 show that a few-step adapter works as a vector added per layer and step. Three
ready readings of such a vector are open: it is the part of guidance that does not depend on the
caption; it is a timestep the network should have been given instead; it mends something at the
network's input or output and could as well sit there. Study 28 answers the first with trained
vectors and study 44 with adapters that leave guidance outside, but no study adds the base model's
own guidance mean, changes the timestep the network is given, or moves the start latent. Here
that is done without any training, on Stable Diffusion 1.5. Everything that is read or fitted
uses COCO items from 10,000 on (study 28's teacher paths start there); images are made for the
first captions of study 7 with its seeds.

Mode read: readings at the layers and at the output, no image. A subject is one of the five hosts
(its bias from study 40's COCO means), the pixel-art LoRA (a LoRA of another kind, its bias read
here on its own 4-step path), or one of study 28's trained vectors, whose job is known: g_to_20
(guidance only), u_to_4 (fewer steps only), g_to_4 (both). The inputs of the subject's own path
are stored and given to the base weights; per layer and step, as a mean over captions and
positions (start token apart where the layer reads the prompt):
  G           the layer's output with the caption minus its output with the empty prompt
  T50, T150   its output with the timestep lowered by 50, by 150, minus its output as it is
  S           its output at the guided 20-step teacher's state minus its output at the base
              model's own 4-step state at the same timestep of the DDIM grid (hosts and the
              pixel-art LoRA; LCM's and TCD's timesteps are not on that grid, so S is compared
              with them step by step; a trained vector sees the teacher's states, so it has no S)
The numbers of a subject. A cell is a layer at a step (the start token and the other 76 tokens
are two cells, weighted 1/77 and 76/77, where the layer reads the prompt):
  cos2_g            the share of the bias's energy that lies along G, cell by cell: the squared
                    cosine of the bias with G, weighted by the bias's energy
  cos2_t50, cos2_t150, cos2_s   the same for the other responses
  span              the share of its energy in the span of all the responses of a cell
  span_without_s    the same without S
  g_units_per_step  how many times G fits the bias best over the layers of a step (a guidance
                    scale minus one, if the bias were G); its sign says which way the bias points
  null              cos2_g and span with every layer's bias replaced by that of another layer of
                    equal shape, mean and highest of 20 exchanges: what a few vectors explain
                    of any vector that lives in these layers
At the output, per host, for the full adapter, its bias alone (b64) and the adapter without it
(nc64), on the full adapter's own path:
  cos_own, cos_next   the cosine of the form's change of the output with the guidance direction
                      (prompted minus unprompted output of the base model) of the same caption,
                      and of the next caption, per step
  own_minus_next      their difference, mean over steps, with an interval over captions
  prompt_effect       the size of prompted minus unprompted output under the form, against the
                      base model's, per step: above 1 the form makes the caption count for more

Mode fit: numbers for the base model, none of them trained, on study 28's guided teacher paths
(items 10,000 to 10,199) with its loss (from the teacher's state, land on the teacher's state at
the next of the 4 student timesteps):
  tmap      per step, the timestep out of eight around the student's own that gives the lowest loss
  tscale    the timestep and one factor on the prediction, chosen together (the factor in closed form)
  outfit    per step, one offset per channel of the prediction, in closed form
  leak      the start latent as the noise schedule leaves it at its last timestep: the noise times
            sqrt(1 - a), plus sqrt(a) times the mean of the teacher's final latents per channel
  gcout     per step, the mean over 512 captions of prompted minus unprompted output on the base
            model's 4-step path with guidance at a scale w (3, 5, 7.5); share says how much of
            the guidance difference that mean is
The loss of each fitted form is recorded beside the base model's and beside that of study 28's
g_to_4 vector, which was trained with this loss on these captions.

    python scripts/study/s55_guidance_time.py read [--hosts lcm,tcd]
        The readings above. Into runs/study/guidancetime_<subject>.pt, guidancetime_base.pt and
        the result file. Needs study 40's means_<host>_captions.pt and study 28's teacher paths
        and trained vectors (a vector that is not there is left out).
    python scripts/study/s55_guidance_time.py fit
        The fitted numbers above, into runs/study/guidancetime_fit.pt and the result file.
    python scripts/study/s55_guidance_time.py images [n_captions] [block] [--hosts lcm,tcd] [--arms PATTERNS]
        First COCO captions of study 7, same seeds, 4 steps, one network evaluation per step.
        On the base weights with the DDIM sampler:
          base_gcout3, base_gcout5, base_gcout7.5   the prediction plus (w - 1) times gcout of
                           that scale, smoothed over 8 by 8 latent pixels: guidance with the
                           caption-averaged difference in place of the caption's own
          base_gcoutc5     the same at scale 5 with one number per channel
          base_tmap        the network is given the fitted timestep; the sampler keeps its own
          base_tscale      the fitted timestep and the factor on the prediction
          base_outfit      the fitted offset per channel added to the prediction
          base_leak        the start latent moved as fitted
          base_text        a trained constant shift of the text embedding (only once mode train has run)
        Per host on the base weights with the host's sampler:
          <host>_projg     the part of its bias along G, cell by cell
          <host>_residg    its bias without that part (the two add up to the bias)
        The base model, with and without guidance, and the full adapters are linked from study 7.
        Before any image is made, the sampling function without an insertion has to give study
        7's image of the first caption, or the job stops.
    python scripts/study/s7_score.py --no-fid --guidancetime --pruned
    python scripts/study/s55_guidance_time.py table
        Per base_ arm the share of each adapter's gain over the base model (none_ddim), with
        study 28's g_to_4 vector as the yardstick trained with the same loss (beside it study 28's
        base model on its own sampling loop minus none_ddim: that loop's last step lands on the
        clean latent, the DDIM sampler's does not); per host the two parts of the bias; and the
        rules. base_text is read on its own captions. Into results/study/s55_guidance_time.json.
    python scripts/study/s55_guidance_time.py train
        One tensor of 77 by 768 added to every prompt's text embedding, trained as study 28's
        cell g_to_4 is (guided 20-step teacher, 4 student steps without guidance, the same
        captions, passes and optimiser); the learning rate out of three by the loss after one
        pass over 100 captions. Into runs/study/guidancetime_text.pt; the arm is base_text.

Sizes follow study 28's S28_TRAIN, S28_TRAIN20 and S28_TRAIN4G, which name its teacher files.
WSP_SMOKE=1 is a quick pass through every code path (2 captions, a few updates) with files of
its own. A low base_gcout arm does not exclude guidance in a form that a mean cannot reach, and
tmap is a search over eight values under a loss that starts from the teacher's states, not a
trained timestep. The functions were tried on a small stand-in network and the table on made-up
scores; nothing of this study has met the real model where it was written.
"""
from __future__ import annotations

import fnmatch
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import s28_factorial as S28  # noqa: E402
from adapters import ADAPTERS, SAMPLERS, bench, load_factors  # noqa: E402
from s7_quality import ROOT as QUALITY  # noqa: E402
from s7_quality import STEPS, coco_items  # noqa: E402
from s12_ablation import sample  # noqa: E402
from s22_necessity import FEATS, bias_hooks, bias_vectors, kept, link_references, measure, reads_prompt, run_arms, vector_hooks  # noqa: E402

from wspd import config  # noqa: E402
from wspd.metrics import paired_bootstrap  # noqa: E402
from wspd.store import device_lock  # noqa: E402

STUDY = config.RUNS / "study"
SMOKE = "_smoke" if os.environ.get("WSP_SMOKE") else ""  # a quick pass through every code path, kept apart from the real run
ROOT = STUDY / f"quality_guidancetime{SMOKE}"  # the scorer looks for runs/study/quality_<tag>
TAG = "guidancetimesmoke" if SMOKE else "guidancetime"
RESULT = (STUDY if SMOKE else config.RESULTS / "study") / f"s55_guidance_time{SMOKE}.json"
HOSTS = ["lcm", "tcd", "pcm", "hyper4", "flash"]
CONTROL = "style_pixel"  # a LoRA that is no few-step adapter, read the same way
KNOWN = {"g_to_20": S28.GUIDANCE, "u_to_4": 1.0, "g_to_4": S28.GUIDANCE}  # study 28's trained vector -> the guidance of the teacher whose states it was trained on
FIRST = S28.FIRST  # whatever is read or fitted starts at this item of the fixed order (10,000), where study 28's teacher paths start
READ = 2 if SMOKE else 128  # captions a host's and the pixel-art LoRA's responses are read from
KNOWN_READ = 2 if SMOKE else 64  # captions the responses on a trained vector's path are read from
FIT = 2 if SMOKE else 200  # teacher paths the timestep, the factor, the offset and the start latent are fitted on
GC_READ = 2 if SMOKE else 512  # captions the mean guidance difference is read from
MOVES = (-50, -150)  # the timestep is lowered: 999 is the highest one the network knows, and a path starts there
OFFSETS = (-200, -150, -100, -50, 0, 50, 100, 150)  # the eight candidates around the student's own timestep
T_MAX = 999  # Stable Diffusion 1.5's last training timestep
SCALES = (3.0, 5.0, 7.5)  # guidance scales the mean guidance difference is read and added at
POOL = 8  # latent pixels a side that the mean guidance difference is smoothed over
NULLS = 20  # exchanges of layers of equal shape
FLOOR = 1e-4  # a response below this share of the layer's mean output is rounding, not a direction
SAME = 1.0  # mean pixel difference (of 255) under which two images count as the same
OUTSIDE = ("base_gcout3", "base_gcout5", "base_gcout7.5", "base_gcoutc5", "base_tmap", "base_tscale", "base_outfit", "base_leak")
TEXT_ARM = "base_text"
VECTOR = "factorial_pick__g_to_4.npy"  # study 28's scores of its g_to_4 vector: the yardstick trained with the loss the fitted arms use
LOOP = "factorial_pick__base4_g1.npy"  # study 28's base model at 4 steps without guidance, on the loop its vector was sampled with
LRS = (1e-4, 3e-4, 1e-3)  # learning rates tried for the shift of the text embedding
SEARCH = 2 if SMOKE else 100  # captions of the one pass that chooses among them
WEIGHTS = torch.tensor([1 / 77, 76 / 77], dtype=torch.float64)  # the start token and the other 76, as study 22's energy() weighs them
assert FIRST >= 10_000, "items below 10,000 are evaluation and held-out captions"


def keep(cache: Path, out):
    """Stores under another name first: a killed run leaves no half file."""
    part = cache.with_name(f"{cache.name}.part{os.getpid()}")
    torch.save(out, part)
    os.replace(part, cache)
    return out


def read_items(n: int) -> list:
    """The first n captions from item 10,000 on, in the order of study 28's teacher paths."""
    return coco_items(FIRST + n)[FIRST:]


def teacher_data(b, guidance: float, n: int) -> list:
    """The first n of study 28's teacher paths at a guidance scale. Its file is named by the number
    of captions its cells train on; where that file is not there, one of n captions is made."""
    # Every reading and fit here takes the teacher's state at every stride-th grid point as the state at the student's timestep.
    stride = S28.GRID // STEPS
    assert [int(S28.grid(b, S28.GRID)[0][k * stride]) for k in range(STEPS)] == [int(t) for t in S28.grid(b, STEPS)[0]], "the teacher's grid does not contain the 4 student timesteps"
    full = max(c[3] for c in S28.CELLS.values() if c[0] == guidance)
    cache = S28.STUDY / f"teacher_g{guidance:g}_s{S28.GRID}_from{S28.FIRST}_n{full}.pt"
    return S28.teacher(b, guidance, full if cache.exists() and full >= n else n)[:n]


def sampled_path(b, items: list, sampler: str) -> list:
    """The sampling path of whatever is installed now, without guidance: per caption its encoding
    and, per step, the network's input, the timestep and the output."""
    out = []
    for it in items:
        cond = b.encode(it["caption"])
        sched = SAMPLERS[sampler](b.sched_cfg)
        sched.set_timesteps(STEPS, device=b.device)
        seed = it["image_id"]
        z = torch.randn((1, 4, 64, 64), generator=torch.Generator("cpu").manual_seed(seed)).to(b.device) * sched.init_noise_sigma
        noise = torch.Generator("cpu").manual_seed(seed + 1)
        rows = []
        for t in sched.timesteps:
            zin = sched.scale_model_input(z, t)
            eps = b.unet(zin, t, encoder_hidden_states=cond).sample
            rows.append((zin.cpu(), t, eps.cpu()))
            extra = {"generator": noise} if sampler != "ddim" else {}
            z = sched.step(eps, t, z, **extra, return_dict=False)[0]
        out.append((cond.cpu(), rows))
    return out


def teacher_path(b, data: list, steps: int) -> list:
    """Study 28's teacher states at the timesteps of a student with `steps` steps, in the form of sampled_path()."""
    timesteps, _ = S28.grid(b, steps)
    stride = S28.GRID // steps
    return [(ex["cond"], [(ex["states"][k * stride][None].float(), timesteps[k], None) for k in range(steps)]) for ex in data]


def outputs(b, path: list, state: dict) -> list:
    """The network's output on the stored inputs of a path, with whatever is installed and hooked now."""
    out = []
    for cond, rows in path:
        cond = cond.to(b.device)
        per = []
        for step, (zin, t, _) in enumerate(rows):
            state["step"] = step
            per.append(b.unet(zin.to(b.device), t, encoder_hidden_states=cond).sample.cpu())
        out.append(per)
    return out


def layer_means(b, names: list, path: list, cond=None, dt: int = 0) -> dict:
    """Per layer and step, the mean over captions and positions of the layer's output on the stored
    inputs of a path, in the shape study 22's bias_vectors() gives: steps x width, or
    steps x 2 x width (start token, other tokens) where the layer reads the prompt. With `cond`
    every caption's encoding is replaced by it; `dt` is added to the timestep the network is given."""
    steps = len(path[0][1])
    state = {"step": 0}
    total = dict.fromkeys(names)
    # Summed where the network runs: a copy to the CPU in every hook would make the device wait for each of some hundred layers.
    acc = torch.float32 if str(b.device).startswith("mps") else torch.float64  # MPS has no float64

    def record(n):
        split = reads_prompt(n)

        def hook(module, args, out):
            if isinstance(module, torch.nn.Conv2d):
                v = out.mean((0, 2, 3), dtype=acc)
            else:
                v = torch.stack([out[:, 0].mean(0, dtype=acc), out[:, 1:].mean((0, 1), dtype=acc)]) if split else out.flatten(0, -2).mean(0, dtype=acc)
            if total[n] is None:
                total[n] = torch.zeros(steps, *v.shape, dtype=acc, device=v.device)
            total[n][state["step"]] += v
        return hook

    handles = [b.unet.get_submodule(n).register_forward_hook(record(n)) for n in names]
    try:
        for own, rows in path:
            text = (own if cond is None else cond).to(b.device)
            for step, (zin, t, _) in enumerate(rows):
                state["step"] = step
                b.unet(zin.to(b.device), t if dt == 0 else (t + dt).clamp(0, T_MAX), encoder_hidden_states=text)
    finally:
        for h in handles:
            h.remove()
    return {n: (v / len(path)).cpu().float() for n, v in total.items()}


def minus(a: dict, b: dict) -> dict:
    return {n: a[n] - b[n] for n in a}


def responses(b, names: list, path: list) -> dict:
    """The base model's mean output per layer on a path ("mean") and how it answers to the caption
    ("g") and to a lowered timestep ("t50", "t150"). The weights have to be the base model's."""
    own = layer_means(b, names, path)
    out = {"mean": own, "g": minus(own, layer_means(b, names, path, cond=b.empty))}
    for dt in MOVES:
        out[f"t{-dt}"] = minus(layer_means(b, names, path, dt=dt), own)
    return out


def fold(e: torch.Tensor) -> torch.Tensor:
    """Sums over the two token groups of a layer that reads the prompt, with their weights: one number per step."""
    return (e * WEIGHTS).sum(-1) if e.dim() == 2 else e


def basis(given: list, ref: dict | None = None) -> dict:
    """Per layer, an orthonormal basis of what the given responses span in every cell:
    steps x (2 x) k x width, with rows of zeros where they span fewer than k dimensions. With
    `ref` (the layer's mean output) a response smaller than FLOOR times it counts as zero."""
    out = {}
    for n in given[0]:
        r = torch.stack([x[n].double() for x in given], -2)
        if ref is not None:
            r = r * (r.norm(dim=-1, keepdim=True) > FLOOR * ref[n].double().norm(dim=-1, keepdim=True).unsqueeze(-2))
        _, sv, vh = torch.linalg.svd(r, full_matrices=False)
        out[n] = vh * ((sv > 1e-6 * sv.amax(-1, keepdim=True)) & (sv > 0)).unsqueeze(-1)
    return out


def along(bias: dict, q: dict) -> tuple[dict, dict]:
    """The share of a bias's energy that lies in a span, cell by cell (all cells and per step),
    and that part of the bias, in the bias's own shape."""
    steps = len(next(iter(bias.values())))
    inside, total = torch.zeros(steps, dtype=torch.float64), torch.zeros(steps, dtype=torch.float64)
    part = {}
    for n, v in bias.items():
        x = v.double()
        assert x.shape == q[n].shape[:-2] + q[n].shape[-1:], (n, x.shape, q[n].shape)
        p = ((q[n] @ x.unsqueeze(-1)).transpose(-1, -2) @ q[n]).squeeze(-2)
        inside += fold(p.pow(2).sum(-1))
        total += fold(x.pow(2).sum(-1))
        part[n] = p.float()
    return {"share": float(inside.sum() / total.sum()), "per_step": (inside / total.clamp_min(1e-300)).tolist()}, part


def units(bias: dict, g: dict) -> list:
    """Per step, how many times a response fits the bias best over all layers (least squares, the cells weighted as above)."""
    steps = len(next(iter(bias.values())))
    num, den = torch.zeros(steps, dtype=torch.float64), torch.zeros(steps, dtype=torch.float64)
    for n, v in bias.items():
        num += fold((v.double() * g[n].double()).sum(-1))
        den += fold(g[n].double().pow(2).sum(-1))
    return (num / den.clamp_min(1e-300)).tolist()


def exchanged(bias: dict, seed: int) -> dict:
    """Every layer's bias replaced by that of another layer of equal shape (a layer that has no
    equal keeps its own)."""
    rng = np.random.default_rng(seed)
    groups: dict = {}
    for n, v in bias.items():
        groups.setdefault(tuple(v.shape), []).append(n)
    out = {}
    for names in groups.values():
        order = [names[i] for i in rng.permutation(len(names))]
        out.update(dict(zip(order, (bias[d] for d in order[1:] + order[:1]))))
    return out


def reading(bias: dict, resp: dict) -> dict:
    """The numbers of one bias against the responses on its path (see the top of the file)."""
    assert all(bias[n].shape == resp["g"][n].shape for n in bias), "the bias and the responses differ in layers, steps or width"
    names = [k for k in resp if k != "mean"]
    q = {f"cos2_{k}": basis([resp[k]], resp["mean"]) for k in names}
    q["span"] = basis([resp[k] for k in names], resp["mean"])
    if "s" in names:
        q["span_without_s"] = basis([resp[k] for k in names if k != "s"], resp["mean"])
    out = {"layers": len(bias), "steps": len(next(iter(bias.values()))), "span_of": names}
    for k, v in q.items():
        share, _ = along(bias, v)
        out[k], out[f"{k}_per_step"] = share["share"], share["per_step"]
    out["g_units_per_step"] = units(bias, resp["g"])
    null = {k: [along(exchanged(bias, seed), q[k])[0]["share"] for seed in range(NULLS)] for k in ("cos2_g", "span")}
    out["null"] = {**{k: float(np.mean(v)) for k, v in null.items()}, **{f"{k}_max": float(max(v)) for k, v in null.items()}}
    return out


def at_output(base_c: list, base_u: list, form_c: list, form_u: list) -> dict:
    """A form's change of the output against the guidance direction of the same and of the next
    caption, and how much the caption counts under the form. Each argument is a list over captions
    of a list over steps of outputs: the base model's and the form's, prompted and unprompted."""
    n, steps = len(base_c), len(base_c[0])
    flat = lambda x: x.double().flatten()  # noqa: E731
    cos = lambda x, y: float(x @ y / (x.norm() * y.norm()).clamp_min(1e-30))  # noqa: E731
    own, nxt, num, den = np.zeros((n, steps)), np.zeros((n, steps)), np.zeros(steps), np.zeros(steps)
    for i in range(n):
        j = (i + 1) % n
        for s in range(steps):
            change = flat(form_c[i][s] - base_c[i][s])
            own[i, s], nxt[i, s] = cos(change, flat(base_c[i][s] - base_u[i][s])), cos(change, flat(base_c[j][s] - base_u[j][s]))
            num[s] += float(flat(form_c[i][s] - form_u[i][s]).pow(2).sum())
            den[s] += float(flat(base_c[i][s] - base_u[i][s]).pow(2).sum())
    return {
        "cos_own": own.mean(0).tolist(), "cos_next": nxt.mean(0).tolist(),
        "own_minus_next": paired_bootstrap((own - nxt).mean(1)), "own_minus_next_per_step": (own - nxt).mean(0).tolist(),
        "prompt_effect": ((num / den) ** 0.5).tolist(),
    }


def output_forms(b, f: dict, mean: dict, path: list) -> dict:
    """at_output() for the full adapter, its bias alone and the adapter without it, on the full adapter's path."""
    state = {"step": 0}
    empty = [(b.empty.cpu(), rows) for _, rows in path]
    stored = [[row[2] for row in rows] for _, rows in path]
    b.install(f)
    again = outputs(b, path[:1], state)[0]
    b.install(None)
    err = max(float((x - y).abs().max() / y.abs().max()) for x, y in zip(again, stored[0]))
    assert err < 1e-3, f"the stored inputs do not give the stored outputs again: {err}"
    base_c, base_u = outputs(b, path, state), outputs(b, empty, state)
    forms = {  # name -> (weight change, hook factory)
        "full": (f, None),
        "b64": (None, lambda: bias_hooks(b, f, mean, state)),
        "nc64": (f, lambda: bias_hooks(b, f, mean, state, sign=-1.0)),
    }
    out = {}
    for name, (parts, hooks) in forms.items():
        b.install(parts)
        handles = hooks() if hooks else []
        try:
            got_c = stored if name == "full" else outputs(b, path, state)
            got_u = outputs(b, empty, state)
        finally:
            for h in handles:
                h.remove()
            b.install(None)
        out[name] = at_output(base_c, base_u, got_c, got_u)
    return out


def coco_mean(host: str) -> dict:
    """Study 40's mean of the coefficient with the adapter running, read from COCO captions."""
    path = STUDY / f"means_{host}_captions.pt"
    assert path.exists(), f"{path.name} is not there: study 40 reads it (s40_caption_means.py fit)"
    return torch.load(path)["on"]


def gap(b, items: list) -> dict:
    """S: per layer and step, the base model's mean output at the guided teacher's state minus its
    mean output at its own 4-step state, same captions, noise and timesteps (zero at the first step)."""
    cache = STUDY / f"guidancetime_base{SMOKE}.pt"
    if cache.exists():
        return torch.load(cache)["s"]
    t0 = time.time()
    names = sorted(set().union(*(load_factors(k) for k in [*HOSTS, CONTROL])))
    data = teacher_data(b, S28.GUIDANCE, len(items))
    theirs, own = teacher_path(b, data, STEPS), sampled_path(b, items, "ddim")
    # The teacher file names no caption: its order has to be the order of the items read here.
    for (cond, rows), (other, mine) in zip(theirs, own):
        assert float((cond - other).abs().max()) < 1e-3, "the teacher's captions are not the captions read here"
        assert float((rows[0][0] - mine[0][0]).abs().max()) < 1e-2, "the teacher's start noise is not the noise used here"
    s = minus(layer_means(b, names, theirs), layer_means(b, names, own))
    for v in s.values():  # both paths start from the same noise; the teacher's copy of it is stored in half precision
        v[0] = 0
    print(f"S on the DDIM grid | {len(items)} captions, {len(names)} layers | {time.time() - t0:4.0f} s", flush=True)
    return keep(cache, {"s": s, "captions": len(items)})["s"]


def host_reading(b, host: str, items: list) -> dict:
    """A host's bias (study 40's means), the base model's responses on the host's own path, and the forms at the output."""
    cache = STUDY / f"guidancetime_{host}{SMOKE}.pt"
    if cache.exists():
        return torch.load(cache)
    f, mean = load_factors(host), coco_mean(host)
    b.install(f)
    path = sampled_path(b, items, ADAPTERS[host].sampler)
    b.install(None)
    out = responses(b, sorted(f), path)
    out["bias"] = bias_vectors(f, mean)
    out["output"] = output_forms(b, f, mean, path)
    return keep(cache, out)


def control_reading(b, items: list) -> dict:
    """The same for the pixel-art LoRA at 4 DDIM steps without guidance; its bias is read here, on that path."""
    cache = STUDY / f"guidancetime_{CONTROL}{SMOKE}.pt"
    if cache.exists():
        return torch.load(cache)
    f = load_factors(CONTROL)
    mean = measure(b, f, None, items, lambda it, before: sample(b, it, "ddim", before=before), check=True)
    b.install(f)
    path = sampled_path(b, items, "ddim")
    b.install(None)
    out = responses(b, sorted(f), path)
    out["bias"] = bias_vectors(f, mean)
    return keep(cache, out)


def known_reading(b, cell: str) -> dict | None:
    """One of study 28's trained vectors and the base model's responses on the teacher states it was trained on."""
    cache, trained = STUDY / f"guidancetime_{cell}{SMOKE}.pt", STUDY / f"factorial_{cell}.pt"
    if cache.exists():
        return torch.load(cache)
    if not trained.exists():
        print(f"{cell}: {trained.name} is not there (study 28 trains it); left out", flush=True)
        return None
    vectors = {n: v.float() for n, v in torch.load(trained).items()}
    out = responses(b, sorted(vectors), teacher_path(b, teacher_data(b, KNOWN[cell], KNOWN_READ), S28.CELLS[cell][1]))
    # A trained vector is one vector for all 77 tokens: written twice where the layer reads the prompt, as bias_vectors() would give it.
    out["bias"] = {n: v[:, None].expand(-1, 2, -1).clone() if reads_prompt(n) else v for n, v in vectors.items()}
    return keep(cache, out)


def read(b, hosts: list) -> None:
    assert set(hosts) <= set(HOSTS), hosts
    results = json.loads(RESULT.read_text()) if RESULT.exists() else {}
    out = results.setdefault("read", {})
    out.update(captions=READ, captions_known=KNOWN_READ, first_item=FIRST, timestep_moves=list(MOVES), exchanges=NULLS)
    subjects, output = out.setdefault("subjects", {}), out.setdefault("output", {})
    items = read_items(READ)
    s = gap(b, items)

    def record(name: str, kind: str, got: dict) -> None:
        resp = {k: got[k] for k in ("mean", "g", *(f"t{-dt}" for dt in MOVES))}
        if kind != "known":
            resp["s"] = {n: s[n] for n in got["bias"]}
        subjects[name] = r = {"kind": kind, **reading(got["bias"], resp)}
        print(f"{name:12s} | along G {r['cos2_g']:.3f} (exchanged layers {r['null']['cos2_g']:.3f}, at most {r['null']['cos2_g_max']:.3f}) | " + " ".join(f"{k[5:]} {r[k]:.3f}" for k in r if k.startswith("cos2_") and not k.endswith(("_g", "_per_step"))) + f" | span {r['span']:.3f} (exchanged {r['null']['span']:.3f}) | units of G per step " + " ".join(f"{x:+.2f}" for x in r["g_units_per_step"][:STEPS]) + f" | {time.time() - t0:4.0f} s", flush=True)
        RESULT.write_text(json.dumps(results, indent=1))

    for h in hosts:
        t0 = time.time()
        got = host_reading(b, h, items)
        record(h, "host", got)
        output[h] = got["output"]
        for form, r in got["output"].items():
            d = r["own_minus_next"]
            print(f"{h:12s} at the output, {form:5s} | cosine with its caption's guidance " + " ".join(f"{x:+.2f}" for x in r["cos_own"]) + " | the next caption's " + " ".join(f"{x:+.2f}" for x in r["cos_next"]) + f" | difference {d['mean']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}] | prompted minus unprompted against the base model's " + " ".join(f"{x:.2f}" for x in r["prompt_effect"]), flush=True)
    t0 = time.time()
    record(CONTROL, "other LoRA", control_reading(b, items))
    for cell in KNOWN:
        t0 = time.time()
        got = known_reading(b, cell)
        if got is not None:
            record(cell, "known", got)
    RESULT.write_text(json.dumps(results, indent=1))


def step_losses(b, data: list, t_net=None, scale=None, out=None, shift=None, state: dict | None = None) -> list:
    """Study 28's loss per student step on teacher paths, without gradient: from the teacher's
    state, how far the step lands from the teacher's state at the next student timestep. The
    insertions are those of draw(); `state` is told the step for hooks that add a vector per step."""
    device = b.device
    timesteps, move = S28.grid(b, STEPS)
    stride = S28.GRID // STEPS
    total = np.zeros(STEPS)
    for ex in data:
        cond = ex["cond"].to(device)
        if shift is not None:
            cond = cond + shift
        for k in range(STEPS):
            if state is not None:
                state["step"] = k
            z, target = (ex["states"][j * stride][None].float().to(device) for j in (k, k + 1))
            eps = b.unet(z, timesteps[k] if t_net is None else t_net[k], encoder_hidden_states=cond).sample
            if scale is not None:
                eps = scale[k] * eps
            if out is not None:
                eps = eps + out[k]
            total[k] += float((move(z, eps, k) - target).pow(2).mean())
    return (total / len(data)).tolist()


def fit_time(b, data: list) -> list:
    """Per student step: the loss at each candidate timestep, with and without the best factor on
    the prediction, the choices `tmap` and `tscale`, and the offset per channel `outfit`. The step
    is affine in the prediction (a z + c eps), so the factor and the offset have closed forms."""
    device = b.device
    timesteps, move = S28.grid(b, STEPS)
    stride = S28.GRID // STEPS
    rows = []
    for k in range(STEPS):
        one, zero = torch.ones(1, device=device), torch.zeros(1, device=device)
        a, c, t = float(move(one, zero, k)), float(move(zero, one, k)), int(timesteps[k])
        cands = sorted({min(max(t + o, 0), T_MAX) for o in OFFSETS})
        see, ser, srr, count = np.zeros(len(cands)), np.zeros(len(cands)), 0.0, 0
        dsum, dsq = torch.zeros(4, dtype=torch.float64), 0.0
        for ex in data:
            cond = ex["cond"].to(device)
            z, target = (ex["states"][j * stride][None].float().to(device) for j in (k, k + 1))
            r = (target - a * z).cpu().double()  # what c times the prediction would have to be
            srr += float(r.pow(2).sum())
            count += r.numel()
            for i, tc in enumerate(cands):
                e = c * b.unet(z, torch.tensor(tc, device=device), encoder_hidden_states=cond).sample.cpu().double()
                see[i] += float(e.pow(2).sum())
                ser[i] += float((e * r).sum())
                if tc == t:
                    dsum += (r - e).sum((0, 2, 3))
                    dsq += float((r - e).pow(2).sum())
        loss, factor, scaled, per = (see - 2 * ser + srr) / count, ser / see, (srr - ser**2 / see) / count, count / 4
        best, best_scaled = int(loss.argmin()), int(scaled.argmin())
        rows.append({
            "timestep": t, "candidates": cands, "loss": loss.tolist(), "loss_with_factor": scaled.tolist(), "factors": factor.tolist(),
            "tmap": cands[best], "tscale": [cands[best_scaled], float(factor[best_scaled])], "outfit": (dsum / per / c).tolist(),
            "loss_base": float(loss[cands.index(t)]), "loss_tmap": float(loss[best]), "loss_tscale": float(scaled[best_scaled]),
            "loss_outfit": float((dsq - float((dsum**2).sum()) / per) / count),
        })
    return rows


def leak(b, data: list) -> dict:
    """The start latent as the noise schedule leaves it at its last timestep: `gain` times the
    noise plus `offset` per channel, with the mean of the teacher's final latents as the image."""
    timesteps, _ = S28.grid(b, STEPS)
    a = float(SAMPLERS["ddim"](b.sched_cfg).alphas_cumprod[int(timesteps[0])])
    mu = torch.stack([ex["states"][-1].float() for ex in data]).mean((0, 2, 3))
    return {"alpha": a, "gain": (1 - a) ** 0.5, "offset": (a**0.5 * mu).tolist(), "mean_final_latent": mu.tolist()}


def smooth(x: torch.Tensor) -> torch.Tensor:
    """A map per step and channel averaged over blocks of POOL latent pixels a side, and drawn out to its size again without edges."""
    return F.interpolate(F.avg_pool2d(x, POOL), size=x.shape[-2:], mode="bilinear", align_corners=False)


def channel(x: torch.Tensor) -> torch.Tensor:
    return x.mean((-2, -1), keepdim=True).expand_as(x)


def guidance_mean(b, items: list, w: float) -> dict:
    """Per step, the mean over captions of prompted minus unprompted output on the base model's
    4-step DDIM path with guidance at scale w ("mean", steps x 4 x 64 x 64), and how much of the
    summed squared difference each constant accounts for: the mean itself, smoothed, per channel."""
    device = b.device
    total, sq = torch.zeros(STEPS, 4, 64, 64, dtype=torch.float64), np.zeros(STEPS)
    for it in items:
        cond = b.encode(it["caption"])
        sched = SAMPLERS["ddim"](b.sched_cfg)
        sched.set_timesteps(STEPS, device=device)
        z = torch.randn((1, 4, 64, 64), generator=torch.Generator("cpu").manual_seed(it["image_id"])).to(device) * sched.init_noise_sigma
        for k, t in enumerate(sched.timesteps):
            zin = sched.scale_model_input(z, t)
            eps_u = b.unet(zin, t, encoder_hidden_states=b.empty).sample
            d = b.unet(zin, t, encoder_hidden_states=cond).sample - eps_u
            total[k] += d[0].cpu().double()
            sq[k] += float(d.pow(2).sum())
            z = sched.step(eps_u + w * d, t, z, return_dict=False)[0]
    n = len(items)
    mean = (total / n).float()
    share = lambda c: [float((2 * n * (c[k].double() * total[k] / n).sum() - n * c[k].double().pow(2).sum()) / sq[k]) for k in range(STEPS)]  # noqa: E731
    return {"mean": mean, "share": share(mean), "share_smooth": share(smooth(mean)), "share_channel": share(channel(mean))}


def vector_loss(b, data: list) -> list | None:
    """The same loss per step with study 28's g_to_4 vector added at the layers, where it has been trained."""
    path = STUDY / "factorial_g_to_4.pt"
    if not path.exists():
        return None
    vectors = {n: v.float().to(b.device) for n, v in torch.load(path).items()}
    state = {"step": 0}
    handles = S28.bias_hooks(b, sorted(vectors), vectors, state)
    try:
        return step_losses(b, data, state=state)
    finally:
        for h in handles:
            h.remove()


def insertions(b, fitted: dict) -> dict:
    """The fitted numbers as draw() takes them: arm -> its arguments, with the tensors on the device."""
    device = b.device
    rows, gc = fitted["steps"], fitted["gcout"]
    times = lambda ts: [torch.tensor(int(t), device=device) for t in ts]  # noqa: E731
    out = {f"base_gcout{w:g}": {"out": [(w - 1) * x[None].to(device) for x in smooth(gc[f"{w:g}"]["mean"])]} for w in SCALES}
    out["base_gcoutc5"] = {"out": [(5.0 - 1) * x[None].to(device) for x in channel(gc["5"]["mean"])]}
    out["base_tmap"] = {"t_net": times(r["tmap"] for r in rows)}
    out["base_tscale"] = {"t_net": times(r["tscale"][0] for r in rows), "scale": [r["tscale"][1] for r in rows]}
    out["base_outfit"] = {"out": [torch.tensor(r["outfit"], device=device).view(1, 4, 1, 1) for r in rows]}
    out["base_leak"] = {"z0": (fitted["leak"]["gain"], torch.tensor(fitted["leak"]["offset"], device=device).view(1, 4, 1, 1))}
    return out


def fit(b) -> dict:
    cache = STUDY / f"guidancetime_fit{SMOKE}.pt"
    if cache.exists():
        return torch.load(cache)
    t0 = time.time()
    data = teacher_data(b, S28.GUIDANCE, FIT)
    rows = fit_time(b, data)
    out = {"steps": rows, "leak": leak(b, data), "captions": len(data)}
    out["gcout"] = {f"{w:g}": guidance_mean(b, read_items(GC_READ), w) for w in SCALES}
    # The closed forms against the loss computed as the images will use the numbers: a wrong formula stops here, before any image.
    ins = insertions(b, out)
    check = {a: step_losses(b, data, **ins[f"base_{a}"]) for a in ("tmap", "tscale", "outfit")}
    for a, got in check.items():
        for r, x in zip(rows, got):
            assert abs(x - r[f"loss_{a}"]) <= 1e-2 * r["loss_base"] and x <= r["loss_base"] * (1 + 1e-4), f"{a}: the loss {x} is not the fitted one {r[f'loss_{a}']} (the base model's {r['loss_base']})"
    out["loss_vector"] = vector_loss(b, data)
    for k, r in enumerate(rows):
        print(f"step {k} at timestep {r['timestep']} | loss {r['loss_base']:.5f} | tmap -> {r['tmap']} {r['loss_tmap']:.5f} | tscale -> {r['tscale'][0]} x {r['tscale'][1]:.3f} {r['loss_tscale']:.5f} | outfit " + " ".join(f"{x:+.4f}" for x in r["outfit"]) + f" {r['loss_outfit']:.5f}" + (f" | g_to_4 vector {out['loss_vector'][k]:.5f}" if out["loss_vector"] else ""), flush=True)
    for w, g in out["gcout"].items():
        print(f"gcout at scale {w} | the mean is " + " ".join(f"{100 * x:.1f}%" for x in g["share"]) + " of the guidance difference per step | smoothed " + " ".join(f"{100 * x:.1f}%" for x in g["share_smooth"]) + " | per channel " + " ".join(f"{100 * x:.1f}%" for x in g["share_channel"]), flush=True)
    print(f"leak | start latent = {out['leak']['gain']:.4f} x noise + " + " ".join(f"{x:+.4f}" for x in out["leak"]["offset"]) + f" | fitted in {time.time() - t0:4.0f} s", flush=True)
    keep(cache, out)
    results = json.loads(RESULT.read_text()) if RESULT.exists() else {}
    results["fit"] = {"captions": len(data), "first_item": FIRST, "captions_gcout": GC_READ, "steps": rows, "leak": out["leak"], "loss_vector": out["loss_vector"], "gcout": {w: {k: v for k, v in g.items() if k != "mean"} for w, g in out["gcout"].items()}}
    RESULT.write_text(json.dumps(results, indent=1))
    return out


def draw(b, item: dict, sampler: str, t_net=None, scale=None, out=None, z0=None, shift=None, before=None) -> np.ndarray:
    """Study 12's sample() with five places where something prompt-independent can be put: the
    timestep the network is given per step (t_net), a factor on its prediction (scale), an offset
    added to it (out), the start latent as gain times the noise plus an offset (z0), and a shift
    of the text embedding (shift). With none of them it is sample()."""
    device = b.device
    cond = b.encode(item["caption"])
    if shift is not None:
        cond = cond + shift
    sched = SAMPLERS[sampler](b.sched_cfg)
    sched.set_timesteps(STEPS, device=device)
    seed = item["image_id"]
    z = torch.randn((1, 4, 64, 64), generator=torch.Generator("cpu").manual_seed(seed)).to(device) * sched.init_noise_sigma
    if z0 is not None:
        z = z0[0] * z + z0[1]
    noise = torch.Generator("cpu").manual_seed(seed + 1)
    for step, t in enumerate(sched.timesteps):
        if before:
            before(step)
        eps = b.unet(sched.scale_model_input(z, t), t if t_net is None else t_net[step], encoder_hidden_states=cond).sample
        if scale is not None:
            eps = scale[step] * eps
        if out is not None:
            eps = eps + out[step]
        extra = {"generator": noise} if sampler != "ddim" else {}
        z = sched.step(eps, t, z, **extra, return_dict=False)[0]
    x = b.vae.decode(z / b.vae.config.scaling_factor).sample
    return ((x.clamp(-1, 1) + 1) * 127.5).round().permute(0, 2, 3, 1).byte().cpu().numpy()[0]


def parts_along_g(host: str) -> tuple[dict, dict]:
    """A host's bias split cell by cell into the part along G and the rest, from mode read's file."""
    cache = STUDY / f"guidancetime_{host}{SMOKE}.pt"
    assert cache.exists(), f"{cache.name} is not there: run mode read first"
    r = torch.load(cache)
    _, part = along(r["bias"], basis([r["g"]], r["mean"]))
    return part, minus(r["bias"], part)


def check(b, item: dict, arms: dict, same_as_plain: set) -> None:
    """Stops the job unless draw() without an insertion gives study 12's sample() and study 7's
    stored image of the first caption, and unless every base_ arm gives another image."""
    gap = lambda x, y: float(np.abs(np.asarray(x).astype(int) - np.asarray(y).astype(int)).mean())  # noqa: E731
    plain = {}
    for sampler in sorted({key["sampler"] for key, _, _ in arms.values()} | {"ddim"}):
        plain[sampler] = draw(b, item, sampler)
        live = gap(plain[sampler], sample(b, item, sampler))
        stored = QUALITY / f"none_{sampler}" / "00000.png"
        old = gap(plain[sampler], Image.open(stored).convert("RGB")) if stored.exists() else None
        print(f"check, {sampler} without an insertion on caption 0: mean pixel difference to study 12's function {live:.3f}, to study 7's stored image " + ("(not there)" if old is None else f"{old:.3f}"), flush=True)
        assert live < SAME and (old is None or old < SAME), (sampler, live, old)
    for name, (key, _, hooks) in arms.items():
        if hooks is None:
            moved = gap(draw(b, item, **key), plain[key["sampler"]])
            print(f"check, {name}: mean pixel difference to the plain arm {moved:.2f}" + (" (the fit chose the student's own timesteps)" if name in same_as_plain else ""), flush=True)
            assert moved > 0 or name in same_as_plain, f"{name} gives the base model's image"


def images(b, n: int, block: int, hosts: list, patterns: list | None = None) -> None:
    assert n <= 5_000, "captions 5,000 to 9,999 are held out"
    n = min(n, 2) if SMOKE else n
    items = coco_items(n)
    state = {"step": 0}
    track = lambda step: state.update(step=step)  # noqa: E731
    fitted = fit(b)
    arms = {name: ({"sampler": "ddim", **key}, None, None) for name, key in insertions(b, fitted).items()}  # name -> (draw's arguments, no weight change, hooks)
    text = STUDY / f"guidancetime_text{SMOKE}.pt"
    if text.exists():
        arms[TEXT_ARM] = ({"sampler": "ddim", "shift": torch.load(text)["text"].to(b.device)}, None, None)
    for h in hosts:
        for name, vectors in zip(("projg", "residg"), parts_along_g(h)):
            assert all(v.shape[-1] == b.unet.get_submodule(layer).weight.shape[0] for layer, v in vectors.items()), f"{h}: a vector does not have its layer's width"
            arms[f"{h}_{name}"] = ({"sampler": ADAPTERS[h].sampler}, None, lambda v=vectors: vector_hooks(b, v, state))
    if patterns:
        arms = {name: arm for name, arm in arms.items() if any(fnmatch.fnmatch(name, p) for p in patterns)}
    assert arms, f"no arm matches {patterns}"
    same = {"base_tmap"} if all(r["tmap"] == r["timestep"] for r in fitted["steps"]) else set()
    check(b, items[0], arms, same)
    if not SMOKE:  # a quick pass is not scored: no link and no copy of study 7's features for it
        link_references(ROOT, TAG, [f"{h}_full" for h in hosts] + [f"none_{s}" for s in sorted({ADAPTERS[h].sampler for h in hosts} | {"ddim"})] + ["base4_guided"], n)

    def one(item: dict, key: dict) -> np.ndarray:
        return draw(b, item, **key, before=track)

    one.bench = b
    run_arms(ROOT, TAG, items, arms, block, one)


def text_shift(b, data: list, lr: float, passes: int) -> tuple[torch.Tensor, list]:
    """One tensor added to every prompt's text embedding, trained as study 28 trains its free
    vector for the cell g_to_4: one update per student step, Adam, the base model frozen."""
    device = b.device
    timesteps, move = S28.grid(b, STEPS)
    stride = S28.GRID // STEPS
    text = torch.zeros(*b.empty.shape[1:], device=device, requires_grad=True)
    opt = torch.optim.Adam([text], lr=lr)
    order, losses, t0 = np.random.default_rng(0), [], time.time()
    torch.manual_seed(0)
    for epoch in range(passes):
        for count, j in enumerate(order.permutation(len(data))):
            ex = data[j]
            cond, total = ex["cond"].to(device), 0.0
            for k in range(STEPS):
                z, target = (ex["states"][i * stride][None].float().to(device) for i in (k, k + 1))
                opt.zero_grad()
                with torch.enable_grad():  # gradients are off for the whole process (adapters.py)
                    loss = (move(z, b.unet(z, timesteps[k], encoder_hidden_states=cond + text).sample, k) - target).pow(2).mean()
                    loss.backward()
                opt.step()
                total += float(loss)
            losses.append(total / STEPS)
            if (count + 1) % 25 == 0:
                print(f"text shift, rate {lr:g} | pass {epoch} {count + 1:4d}/{len(data)} | loss {np.mean(losses[-25:]):.5f} | {time.time() - t0:5.0f} s", flush=True)
    return text.detach().cpu(), losses


def train(b) -> dict:
    cache = STUDY / f"guidancetime_text{SMOKE}.pt"
    if cache.exists():
        print("text shift: already trained", flush=True)
        return torch.load(cache)
    t0 = time.time()
    n, passes = (4, 1) if SMOKE else S28.CELLS["g_to_4"][3:5]
    data = teacher_data(b, S28.GUIDANCE, n)
    loss_of = lambda text: float(np.mean(step_losses(b, data[:SEARCH], shift=text.to(b.device))))  # noqa: E731
    search = {}
    for lr in LRS:
        search[f"{lr:g}"] = loss_of(text_shift(b, data[:SEARCH], lr, 1)[0])
        print(f"text shift, rate {lr:g}: loss after one pass over {len(data[:SEARCH])} captions {search[f'{lr:g}']:.5f}", flush=True)
    assert all(np.isfinite(v) for v in search.values()), search
    lr = min(LRS, key=lambda x: search[f"{x:g}"])
    text, losses = text_shift(b, data, lr, passes)
    assert bool(torch.isfinite(text).all()), "the trained shift is not finite"
    summary = {
        "train_captions": len(data), "passes": passes, "lr": lr, "search": search, "seconds": time.time() - t0,
        "loss_without": loss_of(torch.zeros_like(text)), "loss_with": loss_of(text), "size": float(text.norm()), "size_of_an_empty_prompt": float(b.empty.norm()),
        "loss_curve": [float(np.mean(losses[i : i + 25])) for i in range(0, len(losses), 25)],
    }
    keep(cache, {"text": text, **summary})
    results = json.loads(RESULT.read_text()) if RESULT.exists() else {}
    results.setdefault("training", {})["text"] = summary
    RESULT.write_text(json.dumps(results, indent=1))
    print(f"text shift done | rate {lr:g} | loss on the search captions {summary['loss_without']:.5f} -> {summary['loss_with']:.5f} | {time.time() - t0:5.0f} s", flush=True)
    return {"text": text, **summary}


def rule_outside(d: dict) -> tuple:
    """Rule (a): does a prompt-independent correction outside the layers give what an adapter gives?"""
    arms = {a: r for a, r in d["outside"]["arms"].items() if a != "base_text"}
    if not arms:
        raise KeyError("a base_ arm with a score")
    share ={a: {h: v["share"] for h, v in r["of"].items()} for a, r in arms.items()}
    near = {a: [h for h, v in r["minus_full"].items() if v["mean"] >= -0.3] for a, r in arms.items()}
    below = {a: sum(v < 0.30 for v in s.values()) for a, s in share.items()}
    above = {a: sum(v >= 0.50 for v in s.values()) for a, s in share.items()}
    missing = [a for a in ("base_gcout3", "base_gcout5", "base_gcout7.5", "base_gcoutc5", "base_tmap", "base_tscale", "base_outfit", "base_leak") if a not in arms] + [h for h in ("lcm", "tcd", "pcm", "hyper4", "flash") if h not in d["outside"]["full"]]
    best = max(share, key=lambda a: sum(share[a].values()) / len(share[a]))
    if any(above[a] >= 3 or len(near[a]) >= 2 for a in arms):
        outcome = "fails"
    elif missing:
        outcome = "incomplete"
    else:
        outcome = "holds" if all(below[a] >= 4 for a in arms) else "between"
    detail = f"best arm {best}: " + ", ".join(f"{h} {100 * v:.0f}%" for h, v in share[best].items()) + f" of the adapter's gain; highest share of any arm {100 * max(max(s.values()) for s in share.values()):.0f}%" + (f"; not scored: {', '.join(missing)}" if missing else "") + f" ({d['outside']['captions']} captions)"
    return outcome, detail, {"best": best, "share": share, "within_0.3_of": near, "methods_below_30": below, "methods_at_50": above, "missing": missing}


def rule_layers(d: dict) -> tuple:
    """Rule (b): is the bias the base model's caption-averaged guidance at the layers?"""
    s = d["read"]["subjects"]
    known = {k: s[k]["cos2_g"] for k in ("g_to_20", "u_to_4", "g_to_4") if k in s}
    apart = known["g_to_20"] - known["u_to_4"]
    hosts = {h: {"cos2_g": s[h]["cos2_g"], "null": s[h]["null"]["cos2_g"]} for h in ("lcm", "tcd", "pcm", "hyper4", "flash") if h in s}
    if len(hosts) < 4:
        raise KeyError("the reading of four of the five methods")
    yes =[h for h, r in hosts.items() if r["cos2_g"] >= 0.5 and r["cos2_g"] >= 3 * r["null"]]
    no = [h for h, r in hosts.items() if r["cos2_g"] <= 0.15 or r["cos2_g"] < 2 * r["null"]]
    parts = {h: {a: r["arms"][a]["gain_kept"]["share"] for a in ("projg", "residg")} for h, r in d.get("hosts", {}).items() if "projg" in r["arms"] and "residg" in r["arms"]}
    idle = [h for h, r in parts.items() if r["residg"] >= 0.90 and r["projg"] <= 0.30]
    outcome = "not usable" if apart < 0.2 else "guidance vector" if len(yes) >= 4 else "not the guidance vector" if len(no) >= 4 else "between"
    kept_by = lambda a: ", ".join(f"{h} {100 * r[a]:.0f}%" for h, r in parts.items())  # noqa: E731
    detail = "share of the bias along G: " + ", ".join(f"{h} {r['cos2_g']:.2f} (exchanged layers {r['null']:.2f})" for h, r in hosts.items()) + "; known cases: " + ", ".join(f"{k} {v:.2f}" for k, v in known.items()) + (f"; images: the bias without that part keeps {kept_by('residg')} of the gain, the part alone {kept_by('projg')} (the part along G is not what works on {len(idle)} of {len(parts)})" if parts else "; no image of the two parts yet")
    return outcome, detail, {"hosts": hosts, "known": known, "guidance_only_minus_fewer_steps_only": apart, "at_0.5_and_3_nulls": yes, "at_0.15_or_under_2_nulls": no, "parts": parts, "part_along_g_idle": idle}


def rule_output(d: dict) -> tuple:
    """Rule (c), reported: at the output, does the bias point along the caption's own guidance, and does it make the caption count for more?"""
    out = {h: r["b64"] for h, r in d["read"]["output"].items()}
    if not out:
        raise KeyError("output")
    numbers = {h: {"own_minus_next": r["own_minus_next"], "cos_own_first_step": r["cos_own"][0], "prompt_effect_first_step": r["prompt_effect"][0]} for h, r in out.items()}
    detail = "the bias's change of the output, cosine with its caption's guidance minus the next caption's: " + ", ".join(f"{h} {r['own_minus_next']['mean']:+.2f} [{r['own_minus_next']['lo']:+.2f}, {r['own_minus_next']['hi']:+.2f}]" for h, r in numbers.items()) + "; prompted minus unprompted under the bias against the base model's at the first step: " + ", ".join(f"{h} {r['prompt_effect_first_step']:.2f}" for h, r in numbers.items())
    return "reported", detail, numbers


def rule_text(d: dict) -> tuple:
    """The text shift against study 28's g_to_4 vector, on the same captions."""
    t = d["text"]
    share = t["of_vector_gain"]
    outcome = "does not" if share["share"] <= 0.30 else "can be moved into the text" if share["share"] >= 0.70 else "between"
    return outcome, f"the trained shift of the text embedding gives {100 * share['share']:.0f}% [{100 * share['lo']:.0f}, {100 * share['hi']:.0f}] of the g_to_4 vector's gain over the base model; shift minus vector {t['minus_vector']['mean']:+.2f} [{t['minus_vector']['lo']:+.2f}, {t['minus_vector']['hi']:+.2f}] ({t['captions']} captions)", {"of_vector_gain": share, "minus_vector": t["minus_vector"], "captions": t["captions"]}


def table() -> None:
    results = json.loads(RESULT.read_text()) if RESULT.exists() else {}
    have = {p.stem.split("__")[1]: p for p in FEATS.glob(f"{TAG}_pick__*.npy")}
    length = lambda a: len(np.load(have[a], mmap_mode="r"))  # noqa: E731
    interval = lambda d, unit="": f"{d['mean']:+.2f}{unit} [{d['lo']:+.2f}, {d['hi']:+.2f}]"  # noqa: E731
    hosts = [h for h in HOSTS if f"{h}_full" in have]
    outside = [a for a in OUTSIDE if a in have]
    base = [*outside, *([TEXT_ARM] if TEXT_ARM in have else [])]
    vector = np.load(FEATS / VECTOR) if (FEATS / VECTOR).exists() else None
    # Study 28 samples with its own loop, whose last step lands on the clean latent; the DDIM sampler of none_ddim and of
    # the arms here stops at alphas_cumprod[0]. Its base model on that loop against none_ddim shows what that alone moves.
    loop = np.load(FEATS / LOOP) if (FEATS / LOOP).exists() else None

    def row(x: np.ndarray, floor: np.ndarray, fulls: dict) -> dict:
        return {"pick": float(x.mean()), "gain": paired_bootstrap(x - floor), "of": {h: kept(x, floor, f) for h, f in fulls.items()}, "minus_full": {h: paired_bootstrap(x - f) for h, f in fulls.items()}}

    def say(name: str, r: dict) -> None:
        print(f"  {name:14s} pick {r['pick']:.2f} | over the base model {interval(r['gain'])} | of the adapter's gain " + ", ".join(f"{h} {100 * v['share']:.0f}%" for h, v in r["of"].items()), flush=True)

    if base and hosts and "none_ddim" in have:
        # base_text is made later (job 24) and may still have fewer captions: it does not cut the other arms, it is read on its own.
        n = min(length(a) for a in [*(outside or base), "none_ddim", *(f"{h}_full" for h in hosts)])
        floor, fulls = np.load(have["none_ddim"])[:n], {h: np.load(have[f"{h}_full"])[:n] for h in hosts}
        results["outside"] = out = {"captions": n, "none_ddim": float(floor.mean()), "full": {h: float(f.mean()) for h, f in fulls.items()}, "arms": {}, "yardstick": {}}
        print(f"outside the layers: {n} captions | base model {floor.mean():.2f} | full adapters " + ", ".join(f"{h} {f.mean():.2f}" for h, f in fulls.items()), flush=True)
        cut = lambda k: (floor[:k], {h: f[:k] for h, f in fulls.items()})  # noqa: E731
        for a in base:
            k = min(n, length(a))
            out["arms"][a] = {"captions": k, **row(np.load(have[a])[:k], *cut(k))}
            say(a, out["arms"][a])
        m = min(n, len(vector)) if vector is not None else 0
        if m:  # study 28 may have scored fewer captions: the yardstick is read on those it shares with this table
            out["yardstick"]["g_to_4"] = {"captions": m, **row(vector[:m], *cut(m))}
            say("g_to_4 vector", out["yardstick"]["g_to_4"])
        if loop is not None and m:
            k = min(m, len(loop))
            out["yardstick"]["study28_loop_minus_none_ddim"] = g = {"captions": k, **paired_bootstrap(loop[:k] - floor[:k])}
            print(f"  study 28's base model on its own loop minus none_ddim ({k} captions): {interval(g)}", flush=True)
        if "base4_guided" in have:
            k = min(n, length("base4_guided"))
            out["yardstick"]["base4_guided"] = {"captions": k, **row(np.load(have["base4_guided"])[:k], *cut(k))}
            say("base4_guided", out["yardstick"]["base4_guided"])
        if TEXT_ARM in have and m:
            k = min(m, length(TEXT_ARM))
            x = np.load(have[TEXT_ARM])[:k]
            results["text"] = t = {"captions": k, "pick": float(x.mean()), "vector": float(vector[:k].mean()), "minus_vector": paired_bootstrap(x - vector[:k]), "of_vector_gain": kept(x, floor[:k], vector[:k])}
            if loop is not None and len(loop) >= k:
                t["study28_loop_minus_none_ddim"] = paired_bootstrap(loop[:k] - floor[:k])
            print(f"  the text shift against the g_to_4 vector ({k} captions): {interval(t['minus_vector'])} | {100 * t['of_vector_gain']['share']:.0f}% [{100 * t['of_vector_gain']['lo']:.0f}, {100 * t['of_vector_gain']['hi']:.0f}] of its gain", flush=True)
    results["hosts"] = rows = {}
    for h in hosts:
        refs = (f"{h}_full", f"none_{ADAPTERS[h].sampler}")
        here = [a for a in ("projg", "residg") if f"{h}_{a}" in have]
        if not here or refs[1] not in have:
            continue
        n = min(length(a) for a in [*refs, *(f"{h}_{a}" for a in here)])
        full, floor = (np.load(have[a])[:n] for a in refs)
        rows[h] = r = {"captions": n, "none": float(floor.mean()), "full": float(full.mean()), "gain": paired_bootstrap(full - floor), "arms": {}}
        print(f"{h}: {n} captions | no adapter {floor.mean():.2f} | full {full.mean():.2f}", flush=True)
        for a in here:
            x = np.load(have[f"{h}_{a}"])[:n]
            r["arms"][a] = g = {"pick": float(x.mean()), "minus_full": paired_bootstrap(x - full), "gain_kept": kept(x, floor, full)}
            print(f"  {a:7s} pick {g['pick']:.2f} | minus full {interval(g['minus_full'])} | gain kept {100 * g['gain_kept']['share']:5.1f}% [{100 * g['gain_kept']['lo']:.0f}, {100 * g['gain_kept']['hi']:.0f}]", flush=True)
    results["rules"] = verdicts = {}
    for name, fn in (("outside", rule_outside), ("layers", rule_layers), ("output", rule_output), ("text", rule_text)):
        try:
            outcome, detail, numbers = fn(results)
        except (KeyError, ValueError, ZeroDivisionError) as e:  # what the rule reads is not there yet
            outcome, detail, numbers = "not run", f"not there yet: {e}", {}
        verdicts[name] = {"outcome": outcome, "detail": detail, "numbers": numbers}
        print(f"rule, {name}: {outcome.upper()} | {detail}", flush=True)
    RESULT.write_text(json.dumps(results, indent=1))


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "table"
    hosts = sys.argv[sys.argv.index("--hosts") + 1].split(",") if "--hosts" in sys.argv else HOSTS
    if mode == "table":
        table()
        return
    with device_lock():
        b = bench()
        if mode == "read":
            read(b, hosts)
        elif mode == "fit":
            fit(b)
        elif mode == "train":
            b.unet.requires_grad_(False)
            # As in study 28: with checkpointing a block is run again on the way back instead of being kept.
            b.unet.enable_gradient_checkpointing()
            train(b)
        else:
            assert mode == "images", mode
            rest = [a for a in sys.argv[2:] if a.isdigit()]
            patterns = sys.argv[sys.argv.index("--arms") + 1].split(",") if "--arms" in sys.argv else None
            images(b, int(rest[0]) if rest else 500, int(rest[1]) if len(rest) > 1 else 50, hosts, patterns)


if __name__ == "__main__":
    main()
