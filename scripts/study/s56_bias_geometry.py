"""Study 56: which part of an adapter's bias does the work: the part it shares with the other methods, its direction, or its first step?

Studies 22 and 40 run the bias alone and the adapter without it. Study 27 finds that the five
methods' biases agree in sign (cosine +0.22 to +0.79). Neither says that the part the methods
agree on is the part that works: the vector that study 10 trains does as well with a cosine of
0.09 to 0.15 to the public biases, and the flipped, random and shuffled controls of study 22 are
on study 7's two-constant form only. Here the bias of all ranks is taken apart and turned, and
every piece is run alone: Stable Diffusion 1.5, each host's own sampler, 4 steps, no guidance,
the first COCO captions of study 7 with its seeds.

The bias b of a host is read per layer and step from COCO captions that no table scores (study
40's means, items 10,000 to 10,063 of the fixed order). Per layer, step and token part it is
split by least squares into its projection on the span of the other four methods' biases at that
layer and step (the shared part) and the rest, which is orthogonal to all of them. Steps are
matched by their number, whatever the sampler, as in study 22's bloo arm. Flash
Diffusion changes 128 of the 278 layers: in the other 150 the span has three vectors, and Flash
Diffusion's own bias is split only where it has one. Arms per host:

  <host>_rot0     the bias as it is, on the base weights (study 40's b64c, made again here so
                  that every arm of the table has the same captions)
  <host>_par      the shared part alone
  <host>_perp     the rest alone
  <host>_parx     the shared part, brought to the size of b per layer, step and token part
  <host>_perpx    the rest, brought to the size of b in the same way
  <host>_ncpar    the full adapter with the shared part subtracted from every layer's output
  <host>_ncperp   the full adapter with the rest subtracted (both parts are those of the bias
                  read with the adapter running, as in study 22's nc64on; nothing is measured
                  again on the path that the subtraction leads to)
  <host>_rot30    b turned by 30 degrees, size kept, towards a centred sample of the layer's own
  <host>_rot60    output on the base model (one row of one caption minus the mean over captions
  <host>_rot90    and positions, 8 captions from item 10,000 on): a direction that has the
                  layer's covariance. At 90 degrees nothing of b is left: a random constant of
                  b's size. A layer on the time embedding gives every caption the same output,
                  so its sample is its output at that step minus the mean over the steps; the
                  start token of a layer that reads the prompt is the same for every caption,
                  so it is turned towards a second row of the other tokens.
  <host>_flip     minus b
  <host>_style    the bias of a style LoRA in place of b's direction: the mean of the style
                  LoRA's coefficient on the base model's own path with the host's sampler (64
                  captions from item 10,000 on), times its output directions, brought to the size
                  of b per layer, step and token part, and where the style LoRA lacks layers
                  one factor on all of it so that the summed energy is b's. The LoRA is the one
                  study 51 trains on LCM-LoRA's 278 layers if runs/study/factors_style_trained.pt
                  is there, else the public pixel-art LoRA (192 layers, almost no convolution).
  <host>_first    b at the first step only
  <host>_later    b at every step but the first

Four more arms go through study 28's sampling loop (DDIM, 4 steps, no guidance), for the free
vector that study 28 trains in its cell g_to_4, split against the five public biases (they are
left out, with a line that says so, if runs/study/factorial_g_to_4.pt is not there):

  vec_full        the trained vector (study 28's arm g_to_4, made again here)
  vec_none        the base model in the same loop (study 28's base4_g1)
  vec_parx        its part in the span of the public biases, brought to the vector's size
  vec_perp        the rest of it, at its own size

    python scripts/study/s56_bias_geometry.py fit [--hosts lcm,tcd,vec]
        Reads the style LoRA's bias and the sample of each layer's output once per sampler, splits
        every bias, and checks the pieces (the rest is orthogonal to the other methods' biases,
        the turned and rescaled vectors have the size of b, 60 degrees give a cosine of 0.5).
        Into runs/study/biasgeometry_<host>.pt, biasgeometry_vec.pt and biasgeometry_read_<sampler>.pt.
        Study 40's means are read from their files, and made by study 40's code where one is missing.
    python scripts/study/s56_bias_geometry.py images [n_captions] [block] [--hosts lcm,tcd,vec]
        The arms above. Before any image is made the first caption is drawn again with the full
        adapter, with b alone and with the trained vector, and compared with the image that
        study 7, study 40 and study 28 stored for it (where it is still there): the job stops
        if one differs by more than 2 grey levels on average.
    python scripts/study/s7_score.py --no-fid --biasgeometry --pruned
    python scripts/study/s56_bias_geometry.py table
        Per host and arm the share of the full adapter's gain that is kept, the paired
        differences the rule reads, the angle at which half of what the bias keeps is lost, and
        the rule's outcome.
    python scripts/study/s56_bias_geometry.py weights
        No model: the cosines between the five biases and the trained vectors of studies 10 and
        28 (study 27's weighting, and each pair as one long vector), each one's share of energy
        in the span of the other methods' biases, and the same share with the other methods'
        biases taken from another layer of the same shape.

The rule (at least 500 captions; LCM-LoRA, TCD, PCM and Hyper-SD; shares of the full adapter's
gain over the base model without an adapter): the shared part works if on three of the four hosts
parx keeps at least 70% of the gain and perpx at most 35%, and ncpar keeps at most 50% and ncperp
at least 80%. It fails if on three hosts perpx is within 15 points of parx (or above it), or if
on three hosts ncperp is not above ncpar (the lower end of the paired bootstrap interval of their
difference at or below zero). Otherwise it is in between. The controls rot90, flip and style are
expected at 10% at most on the same four hosts; one of them over 25% on two of them says that the
direction is not what matters at that size. Reported: the angle at which half of what the bias keeps is lost, and
whether the first step's bias alone keeps 70% or more while the later steps' keep 50% or less.

Needs study 7's images of the full adapters and of the base model (they are linked), study 40's
means, and for the last four arms study 28's trained vector. WSP_SMOKE=1 is a quick pass through
every code path (2 captions), with files of its own. The split, the rotation, the hooks of every
arm, the sampling of the rows and the run of the arms were tried on a small stand-in network,
the table and its rule on made-up scores, and the weights mode on the stored means of the five
methods; no image of it has been made.
"""
from __future__ import annotations

import fcntl
import json
import math
import os
import sys
import time
import zlib
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from adapters import ADAPTERS, bench, load_factors  # noqa: E402
from s7_quality import ROOT as QUALITY  # noqa: E402
from s7_quality import STEPS, coco_items  # noqa: E402
from s12_ablation import sample  # noqa: E402
from s22_necessity import FEATS, bias_vectors, kept, link_references, measure, read_items, reads_prompt, run_arms, vector_hooks  # noqa: E402

from wspd import config  # noqa: E402
from wspd.metrics import paired_bootstrap  # noqa: E402
from wspd.store import device_lock  # noqa: E402

STUDY = config.RUNS / "study"
SMOKE = "_smoke" if os.environ.get("WSP_SMOKE") else ""  # a quick pass through every code path, kept apart from the real run
ROOT = STUDY / f"quality_biasgeometry{SMOKE}"  # the scorer looks for runs/study/quality_<tag>
TAG = "biasgeometrysmoke" if SMOKE else "biasgeometry"
RESULT = (STUDY if SMOKE else config.RESULTS / "study") / f"s56_bias_geometry{SMOKE}.json"
HOSTS = ["lcm", "tcd", "pcm", "hyper4", "flash"]
READ = 2 if SMOKE else 64  # captions the style LoRA's coefficient is read from: the first of study 22's read_items(), items 10,000 on
ROWS = (10_000, 2 if SMOKE else 8)  # captions on which a row of each layer's output is sampled: never below item 10,000
ANGLES = (0, 30, 60, 90)  # degrees by which the bias is turned
ARMS = (*(f"rot{a}" for a in ANGLES), "par", "perp", "parx", "perpx", "ncpar", "ncperp", "flip", "style", "first", "later")
WITH_ADAPTER = ("ncpar", "ncperp")  # the arms that run on the adapter's weights, their vectors subtracted
CONTROLS = ("rot90", "flip", "style")
VEC = "g_to_4"  # the cell of study 28 whose trained vector is split
VEC_ARMS = ("full", "parx", "perp")
VEC_ROOT = STUDY / "quality_factorial"  # study 28's images, for the check before any image is made
MEANS_ROOT = STUDY / "quality_captionmeans"  # study 40's, for the same
TRAINED = "trained_bias_adam_n2000_e4_cos*.pt"  # study 10's free vectors, one per training seed
POD = config.ROOT / "runs" / "pod" / "study"  # where the files of the run at scale lie on the laptop
TOKENS = torch.tensor([1 / 77, 76 / 77], dtype=torch.float64)  # the start token and the other 76, as study 22 weighs them
SAME = 2.0  # mean difference in grey levels (of 255) up to which a stored image counts as made again
RULE_HOSTS = ("lcm", "tcd", "pcm", "hyper4")  # the rule is read on these four, on three of them
RULE_CAPTIONS = 500  # and on at least this many captions
WORKS = {"parx": 0.70, "perpx": 0.35, "ncpar": 0.50, "ncperp": 0.80}  # at least, at most, at most, at least
CLOSE = 0.15  # perpx within this share of parx: the rest does what the shared part does
CONTROL_AT_MOST, CONTROL_OVER = 0.10, 0.25  # what a control may keep; above the second on two hosts the direction is not what matters
FIRST_STEP = {"first": 0.70, "later": 0.50}  # at least and at most: the bias would be mostly a first-step correction


def size2(v: dict) -> float:
    """Summed squared size over layers, steps and token parts, the token parts weighted as in study 22's energy()."""
    return sum(float(by_step(n, x).sum()) for n, x in v.items())


def by_step(n: str, x: torch.Tensor) -> torch.Tensor:
    """Squared size of one layer's vectors per step."""
    sq = x.double().pow(2).sum(-1)
    return (sq * TOKENS).sum(-1) if reads_prompt(n) else sq


def split(v: dict, others: list) -> tuple[dict, dict]:
    """v per layer as (par, perp): its least-squares projection on the span of the other vectors at
    the same layer, step and token part, and the rest. `others` are dicts of the same form; one
    that lacks a layer adds nothing to that layer's span, and a layer none of them has keeps all
    of v in the rest."""
    par, perp = {}, {}
    for n, x in v.items():
        basis = [o[n] for o in others if n in o]
        if not basis:
            par[n], perp[n] = torch.zeros_like(x), x.clone()
            continue
        a = torch.stack(basis, -1).double()  # steps (x 2) x width x vectors
        # The SVD driver, because two methods' biases can be close to parallel in a layer.
        coef = torch.linalg.lstsq(a, x.double()[..., None], driver="gelsd").solution
        p = (a @ coef)[..., 0]
        par[n], perp[n] = p.float(), (x.double() - p).float()
    return par, perp


def resized(v: dict, like: dict) -> dict:
    """v with the size of `like` per layer, step and token part (a zero vector stays zero)."""
    return {n: (x.double() * (like[n].double().norm(dim=-1, keepdim=True) / x.double().norm(dim=-1, keepdim=True).clamp_min(1e-30))).float() for n, x in v.items()}


def rotate(v: dict, rows: dict, degrees: float) -> dict:
    """v turned by an angle towards rows, size kept: cos(angle) v + sin(angle) |v| e per layer, step
    and token part, e being the unit vector of the row's part orthogonal to v."""
    angle, out = math.radians(degrees), {}
    for n, x in v.items():
        x, r = x.double(), rows[n].double()
        size = x.norm(dim=-1, keepdim=True)
        unit = x / size.clamp_min(1e-30)
        e = r - (r * unit).sum(-1, keepdim=True) * unit
        e = e / e.norm(dim=-1, keepdim=True).clamp_min(1e-30)
        out[n] = (math.cos(angle) * x + math.sin(angle) * size * e).float()
    return out


def usable(rows: dict, v: dict) -> tuple[dict, int]:
    """The rows of v's layers, each with a part orthogonal to v to turn towards, and how many had
    none (a zero row, or one along v) and were replaced by a Gaussian draw seeded by the layer's name."""
    out, replaced = {}, 0
    for n, x in v.items():
        r, x = rows[n].double().clone(), x.double()
        unit = x / x.norm(dim=-1, keepdim=True).clamp_min(1e-30)
        e = r - (r * unit).sum(-1, keepdim=True) * unit
        bad = e.norm(dim=-1) <= 1e-3 * r.norm(dim=-1)
        if bool(bad.any()):
            draw = torch.randn(r.shape, generator=torch.Generator().manual_seed(zlib.crc32(n.encode())), dtype=torch.float64)
            r[bad] = draw[bad]
            replaced += int(bad.sum())
        out[n] = r.float()
    return out, replaced


def steps_kept(v: dict, first: bool) -> dict:
    """v at the first step only, or at every step but the first; zero at the other steps."""
    out = {}
    for n, x in v.items():
        keep = torch.zeros(len(x), *[1] * (x.dim() - 1))
        keep[0] = 1.0
        out[n] = x * (keep if first else 1.0 - keep)
    return out


def at_size(style: dict, v: dict) -> tuple[dict, float]:
    """A style LoRA's bias in v's layers at v's size: per layer, step and token part where the
    style LoRA has the layer, then one factor on all of it so that the summed energy is v's (the
    layers the style LoRA does not change are made up for by the others). Returns that factor too."""
    out = resized({n: style[n] for n in v if n in style}, v)
    factor = (size2(v) / max(size2(out), 1e-30)) ** 0.5 if out else 0.0
    return {n: x * factor for n, x in out.items()}, factor


def two_part(v: dict) -> dict:
    """A trained vector per layer and step in the form of a bias: where the layer reads the prompt,
    the same vector for the start token and for the others (studies 10 and 28 add it to every token)."""
    return {n: x[:, None].expand(-1, 2, -1).clone() if reads_prompt(n) and x.dim() == 2 else x for n, x in v.items()}


def sample_rows(b, names: list, items: list, run, steps: int = STEPS) -> tuple[dict, dict]:
    """One centred row of each layer's own output on the base model, per step: the output at one
    position of one caption (both chosen by a checksum of the layer's name) minus the mean over
    captions and positions. Per layer steps x width, or steps x 2 x width where the layer reads
    the prompt (for the start token, then for the others; both are rows of the other tokens,
    since the start token's output is the same for every caption). Where every caption gives the
    same output (a layer on the time embedding) the row is that output minus its mean over the
    steps. Returns also how many layers each of these served, and how many got a Gaussian draw
    because their output does not vary at all. run(item, before) samples one image."""
    mods = {n: b.unet.get_submodule(n) for n in names}
    state = {"step": 0, "item": 0}
    chosen = {n: zlib.crc32(n.encode()) % len(items) for n in names}
    total, count, picked = ({n: {} for n in names} for _ in range(3))

    def record(n):
        def hook(module, args, output):
            k = state["step"]
            if reads_prompt(n):
                rows = output[:, 1:].reshape(-1, output.shape[-1])
            elif isinstance(module, torch.nn.Conv2d):
                rows = output.movedim(1, -1).reshape(-1, output.shape[1])
            else:
                rows = output.reshape(-1, output.shape[-1])
            total[n][k] = total[n].get(k, 0) + rows.sum(0).cpu().double()  # off the device first: Apple's GPU has no double precision
            count[n][k] = count[n].get(k, 0) + len(rows)
            if state["item"] == chosen[n]:
                p = zlib.crc32(f"{n}/{k}".encode()) % len(rows)
                picked[n][k] = rows[[p, (p + 1 + len(rows) // 2) % len(rows)]].cpu().double()  # the second row is for the start token
        return hook

    b.install(None)
    handles = [m.register_forward_hook(record(n)) for n, m in mods.items()]
    try:
        for j, it in enumerate(items):
            state["item"] = j
            run(it, lambda step: state.update(step=step))
    finally:
        for h in handles:
            h.remove()
    out, how = {}, {"own_step": 0, "across_steps": 0, "random": 0}
    for n in names:
        mean = torch.stack([total[n][k] / count[n][k] for k in range(steps)])  # steps x width
        own = torch.stack([picked[n][k] for k in range(steps)])  # steps x 2 x width
        rows, rule = own - mean[:, None], "own_step"
        if float(rows.norm()) <= 1e-4 * float(own.norm()):
            rows, rule = (mean - mean.mean(0))[:, None].expand(-1, 2, -1), "across_steps"
            if float(rows.norm()) <= 1e-4 * float(mean.norm()):
                rows, rule = torch.randn(own.shape, generator=torch.Generator().manual_seed(zlib.crc32(n.encode())), dtype=torch.float64), "random"
        how[rule] += 1
        out[n] = (rows.flip(1) if reads_prompt(n) else rows[:, 0]).float()
    return out, how


def pieces(v: dict, others: list, rows: dict, style: dict) -> dict:
    """What the arms of one host are built from: its bias `b`, the shared part `par`, the rows it is
    turned towards and the style LoRA's bias at its size, with a summary. Checked before it is returned."""
    par, perp = split(v, others)
    turn, replaced = usable(rows, v)
    scaled, factor = at_size(style, v)
    c = {"b": v, "par": par, "rows": turn, "style": scaled}
    summary = {
        "layers": len(v), "layers_by_vectors_in_the_span": dict(sorted(Counter(str(sum(n in o for o in others)) for n in v).items())),
        "shared_energy_share": size2(par) / size2(v), "rest_energy_share": size2(perp) / size2(v),
        "rows_replaced": replaced, "style_layers": len(scaled), "style_factor": factor,
    }
    check(c, others)
    return {**c, "summary": summary}


def check(c: dict, others: list) -> None:
    """Stops if a piece is not what its arm's name says: the rest orthogonal to every other bias,
    the two parts adding up in energy, the rescaled, turned and flipped vectors at b's size, the
    turned ones at their angle, the style vectors at b's energy, the two step arms adding up to b."""
    v, total = c["b"], size2(c["b"])
    perp = arm_vectors(c, "perp")
    for o in others:
        worst = max((float(((perp[n].double() * o[n].double()).sum(-1).abs() / (v[n].double().norm(dim=-1) * o[n].double().norm(dim=-1)).clamp_min(1e-30)).max()) for n in v if n in o), default=0.0)
        assert worst < 1e-4, f"the rest is not orthogonal to another method's bias: {worst:.1e}"
    assert abs(size2(c["par"]) + size2(perp) - total) < 1e-4 * total, "the shared part and the rest do not add up to the bias in energy"
    for arm in ("parx", "perpx", "flip", *(f"rot{a}" for a in ANGLES)):
        x, source = arm_vectors(c, arm), {"parx": c["par"], "perpx": perp}.get(arm, v)
        for n in v:
            there = source[n].norm(dim=-1) > 0  # a part that is exactly zero stays zero when it is rescaled
            gap = (x[n].norm(dim=-1) - v[n].norm(dim=-1)).abs()[there]
            assert bool((gap <= 1e-4 * v[n].norm(dim=-1)[there] + 1e-12).all()), f"{arm} does not have the size of the bias in {n}"
    for a in ANGLES:
        x = arm_vectors(c, f"rot{a}")
        cos = sum(float((x[n].double() * v[n].double()).sum()) for n in v) / sum(float(v[n].double().pow(2).sum()) for n in v)
        assert abs(cos - math.cos(math.radians(a))) < 1e-3, f"rot{a} is at cosine {cos:.4f} to the bias"
    if c["style"]:
        assert abs(size2(c["style"]) - total) < 1e-3 * total, "the style LoRA's bias does not have the energy of the bias"
    first, later = arm_vectors(c, "first"), arm_vectors(c, "later")
    assert all(torch.equal(first[n] + later[n], v[n]) and not bool(first[n][1:].any()) and not bool(later[n][0].any()) for n in v), "the first step and the later steps do not add up to the bias"


def arm_vectors(c: dict, arm: str) -> dict:
    """What an arm's hooks add per layer and step, from the pieces that fit() stores. For the two
    arms on the adapter's weights it is the part with a minus sign."""
    v, par = c["b"], c["par"]
    rest = lambda: {n: v[n] - par[n] for n in v}  # noqa: E731
    if arm in ("par", "ncpar"):
        out = par
    elif arm in ("perp", "ncperp"):
        out = rest()
    elif arm == "parx":
        out = resized(par, v)
    elif arm == "perpx":
        out = resized(rest(), v)
    elif arm.startswith("rot"):
        out = rotate(v, c["rows"], int(arm[3:]))
    elif arm == "flip":
        out = {n: -x for n, x in v.items()}
    elif arm == "style":
        out = c["style"]
    elif arm in ("first", "later"):
        out = steps_kept(v, arm == "first")
    else:
        assert arm == "full", arm
        out = v
    return {n: -x for n, x in out.items()} if arm in WITH_ADAPTER else out


def style_key() -> str:
    """The style LoRA whose bias stands in: the one study 51 trains on LCM-LoRA's layers if it is there, else the public pixel-art LoRA."""
    return "style_trained" if (STUDY / "factors_style_trained.pt").exists() else "style_pixel"


def public(b=None) -> dict:
    """Every method's bias of all ranks as vectors per layer, read on its own sampling path from
    COCO captions that no table scores (study 40's means). With a bench a method's missing means
    are made by study 40's code; without one a method whose means are not there is left out."""
    out = {}
    for k in HOSTS:
        path = STUDY / f"means_{k}_captions.pt"
        if b is not None:
            from s40_caption_means import means  # here: the modes without a model do not need study 40's imports

            mean = means(b, k)["on"]
        elif path.exists():
            mean = torch.load(path)["on"]
        else:
            continue
        out[k] = bias_vectors(load_factors(k), mean)
    return out


def save(out: dict, cache: Path) -> None:
    part = cache.with_name(f"{cache.name}.part{os.getpid()}")  # written under another name first: a killed run leaves no half file
    torch.save(out, part)
    os.replace(part, cache)


def note(key: str, summary: dict) -> None:
    results = json.loads(RESULT.read_text()) if RESULT.exists() else {}
    results.setdefault("fit", {})[key] = summary
    RESULT.write_text(json.dumps(results, indent=1))


def read(b, sampler: str, names: list) -> dict:
    """What is read on the base model's own path with one sampler: a centred row of every layer's
    output, and the style LoRA's bias (the mean of its coefficient there, times its output directions)."""
    cache = STUDY / f"biasgeometry_read_{sampler}{SMOKE}.pt"
    if cache.exists():
        return torch.load(cache)
    key = style_key()
    style = load_factors(key)
    run = lambda it, before: sample(b, it, sampler, before=before)  # noqa: E731
    t0 = time.time()
    rows, how = sample_rows(b, names, coco_items(sum(ROWS))[ROWS[0] :], run)
    mean = measure(b, style, None, read_items()[:READ], run, check=True, install=False)
    out = {"style_key": key, "style": bias_vectors(style, mean), "rows": rows, "how": how}
    print(f"{sampler:5s} | rows of {len(rows)} layers ({', '.join(f'{k} {v}' for k, v in how.items())}) | the bias of {key} in {len(style)} layers from {READ} captions | {time.time() - t0:4.0f} s", flush=True)
    save(out, cache)
    return out


def fit(b, host: str, every: dict | None = None) -> dict:
    """The pieces of one host's arms (see pieces()), cached."""
    cache = STUDY / f"biasgeometry_{host}{SMOKE}.pt"
    if cache.exists():
        return torch.load(cache)
    every = every or public(b)
    t0 = time.time()
    r = read(b, ADAPTERS[host].sampler, sorted({n for v in every.values() for n in v}))
    out = pieces(every[host], [every[k] for k in HOSTS if k != host], r["rows"], r["style"])
    out["summary"].update(style=r["style_key"], rows=r["how"], style_captions=READ, row_captions=ROWS[1])
    if r["style_key"] != style_key():
        print(f"{host:7s} | the readings of this sampler were made with {r['style_key']}; {style_key()} is there now and is not used", flush=True)
    s = out["summary"]
    print(f"{host:7s} | {s['layers']} layers | shared part {100 * s['shared_energy_share']:.1f}% of the bias's energy, the rest {100 * s['rest_energy_share']:.1f}% | {s['rows_replaced']} rows replaced | {s['style']} in {s['style_layers']} layers, factor {s['style_factor']:.3f} | {time.time() - t0:4.0f} s", flush=True)
    save(out, cache)
    note(host, s)
    return out


def fit_vec(b, every: dict | None = None) -> dict | None:
    """Study 28's trained vector and its part in the span of the five public biases, cached; None if the vector is not there."""
    cache, source = STUDY / f"biasgeometry_vec{SMOKE}.pt", STUDY / f"factorial_{VEC}.pt"
    if cache.exists():
        return torch.load(cache)
    if not source.exists():
        print(f"{source.name} is not there (study 28 trains it): the arms of the trained vector are left out", flush=True)
        return None
    every = every or public(b)
    v = two_part(torch.load(source))
    par, perp = split(v, list(every.values()))
    out = {"b": v, "par": par, "summary": {"layers": len(v), "shared_energy_share": size2(par) / size2(v), "rest_energy_share": size2(perp) / size2(v)}}
    assert abs(size2(par) + size2(perp) - size2(v)) < 1e-4 * size2(v), "the two parts of the trained vector do not add up to it in energy"
    print(f"vec     | {len(v)} layers | in the span of the public biases {100 * out['summary']['shared_energy_share']:.1f}% of its energy", flush=True)
    save(out, cache)
    note("vec", out["summary"])
    return out


def ddim(b, item: dict, before=None) -> np.ndarray:
    """One image in study 28's loop: its DDIM grid, 4 steps, no guidance, study 7's seed. Not
    s12_ablation.sample, whose last step ends a little above the clean latent: the trained vector
    is compared with study 28's own arms."""
    from s28_factorial import grid  # here: study 28 loads more than the other modes need

    timesteps, move = grid(b, STEPS)
    cond = b.encode(item["caption"])
    z = torch.randn((1, 4, 64, 64), generator=torch.Generator("cpu").manual_seed(item["image_id"])).to(b.device)
    for k, t in enumerate(timesteps):
        if before:
            before(k)
        z = move(z, b.unet(z, t, encoder_hidden_states=cond).sample, k)
    x = b.vae.decode(z / b.vae.config.scaling_factor).sample
    return ((x.clamp(-1, 1) + 1) * 127.5).round().permute(0, 2, 3, 1).byte().cpu().numpy()[0]


def apart(image: np.ndarray, path: Path) -> float | None:
    """Mean difference to a stored image in grey levels; None if the image is not there."""
    if not path.exists():
        return None
    return float(np.abs(image.astype(np.int16) - np.asarray(Image.open(path).convert("RGB"), dtype=np.int16)).mean())


def check_references(b, item: dict, loaded: dict, caches: dict, vec: dict | None, state: dict, draw) -> None:
    """The first caption drawn again before any arm is: with each host's full adapter (against
    study 7's image), with its bias alone as this study's vectors (against study 40's b64c), and
    with the trained vector (against study 28's g_to_4). Stops the run if one differs."""
    seen = {}

    def hooked(vectors: dict, key: str) -> np.ndarray:
        handles = vector_hooks(b, vectors, state)
        try:
            return draw(item, key)
        finally:
            for h in handles:
                h.remove()

    for h, f in loaded.items():
        b.install(f)
        seen[f"{h}_full, study 7"] = apart(draw(item, h), QUALITY / f"{h}_full" / "00000.png")
        b.install(None)
        seen[f"{h}_rot0, study 40's b64c"] = apart(hooked(caches[h]["b"], h), MEANS_ROOT / f"{h}_b64c" / "00000.png")
    if vec:
        seen[f"vec_full, study 28's {VEC}"] = apart(hooked(vec["b"], "vec"), VEC_ROOT / VEC / "00000.png")
    print("the first caption against the stored images: " + ", ".join(f"{k} {'not there' if d is None else f'{d:.2f}'}" for k, d in seen.items()), flush=True)
    wrong = {k: d for k, d in seen.items() if d is not None and d > SAME}
    if wrong:
        raise SystemExit(f"not the stored image (mean difference in grey levels, at most {SAME:g}): {wrong}; no image was made")


def images(n: int, block: int, hosts: list) -> None:
    items = coco_items(n)
    b = bench()
    state = {"step": 0}
    track = lambda step: state.update(step=step)  # noqa: E731
    own = [h for h in hosts if h != "vec"]
    caches = {h: fit(b, h) for h in own}
    vec = fit_vec(b) if "vec" in hosts else None
    loaded = {h: load_factors(h) for h in own}
    arms = {}
    for h in own:
        for a in ARMS:
            arms[f"{h}_{a}"] = (h, loaded[h] if a in WITH_ADAPTER else None, lambda h=h, a=a: vector_hooks(b, arm_vectors(caches[h], a), state))
    if vec:
        arms["vec_none"] = ("vec", None, None)
        for a in VEC_ARMS:
            arms[f"vec_{a}"] = ("vec", None, lambda a=a: vector_hooks(b, arm_vectors(vec, a), state))
    refs = [f"{h}_full" for h in own] + [f"none_{s}" for s in sorted({ADAPTERS[h].sampler for h in own})]
    # Copies of this command start together, and two of them must not make the same link or copy
    # the same feature file at once: one links, the others wait and find everything there.
    STUDY.mkdir(parents=True, exist_ok=True)
    with open(STUDY / f".biasgeometry_links{SMOKE}.lock", "w") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            link_references(ROOT, TAG, refs, n)
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)

    def draw(item: dict, key: str) -> np.ndarray:
        return ddim(b, item, before=track) if key == "vec" else sample(b, item, ADAPTERS[key].sampler, before=track)

    draw.bench = b
    check_references(b, items[0], loaded, caches, vec, state, draw)
    run_arms(ROOT, TAG, items, arms, block, draw)


def half_angle(shares: dict) -> float | None:
    """The angle at which the share of the gain kept first falls to half of the share at 0 degrees,
    linear between the angles that were run; None if it does not by the last angle."""
    angles = sorted(shares)
    if not angles or angles[0] != 0 or shares[0] <= 0:
        return None
    half = shares[0] / 2
    for lo, hi in zip(angles, angles[1:]):
        if shares[lo] > half >= shares[hi]:
            return float(lo + (hi - lo) * (shares[lo] - half) / (shares[lo] - shares[hi]))
    return None


def read_rule(hosts: dict) -> dict:
    """The rule on the table's rows; `complete` once the four hosts have the four arms on enough captions."""
    share = lambda h, a: hosts[h]["arms"][a]["gain_kept"]["share"]  # noqa: E731
    four = [h for h in RULE_HOSTS if h in hosts and all(a in hosts[h]["arms"] for a in WORKS)]
    works = [h for h in four if share(h, "parx") >= WORKS["parx"] and share(h, "perpx") <= WORKS["perpx"] and share(h, "ncpar") <= WORKS["ncpar"] and share(h, "ncperp") >= WORKS["ncperp"]]
    close = [h for h in four if share(h, "perpx") >= share(h, "parx") - CLOSE]
    not_above = [h for h in four if hosts[h]["pairs"]["ncperp_minus_ncpar"]["lo"] <= 0]
    # On the rule's four hosts, as the rest of the rule: Flash Diffusion's controls stay in its own rows.
    controls = {a: {h: share(h, a) for h in RULE_HOSTS if h in hosts and a in hosts[h]["arms"]} for a in CONTROLS}
    over = {a: [h for h, s in v.items() if s > CONTROL_OVER] for a, v in controls.items()}
    steps = {h: {a: share(h, a) for a in FIRST_STEP} for h in hosts if all(a in hosts[h]["arms"] for a in FIRST_STEP)}
    complete = len(four) == len(RULE_HOSTS) and min(hosts[h]["captions"] for h in four) >= RULE_CAPTIONS
    return {
        "hosts": four, "captions": min((hosts[h]["captions"] for h in four), default=0), "complete": complete,
        "thresholds": {**WORKS, "rest_within": CLOSE, "hosts": 3, "captions": RULE_CAPTIONS, "control_at_most": CONTROL_AT_MOST, "control_over": CONTROL_OVER},
        "shares": {h: {a: share(h, a) for a in WORKS} for h in four},
        "works_on": works, "rest_close_on": close, "without_rest_not_above_on": not_above,
        "outcome": "holds" if len(works) >= 3 else "fails" if len(close) >= 3 or len(not_above) >= 3 else "between",
        "controls": {
            "complete": complete and all(h in v for v in controls.values() for h in four),
            "shares": controls, "within": all(s <= CONTROL_AT_MOST for v in controls.values() for s in v.values()),
            "over": over, "direction_is_not_what_matters": any(len(v) >= 2 for v in over.values()),
        },
        "half_gain_angle": {h: r["half_gain_angle"] for h, r in hosts.items() if "half_gain_angle" in r},
        "first_step": {"shares": steps, "mostly_first_step_on": [h for h, s in steps.items() if s["first"] >= FIRST_STEP["first"] and s["later"] <= FIRST_STEP["later"]]},
    }


def table() -> None:
    results = json.loads(RESULT.read_text()) if RESULT.exists() else {}
    have = {p.stem.split("__")[1]: p for p in FEATS.glob(f"{TAG}_pick__*.npy")}
    results["hosts"] = out = {}
    for h in [*HOSTS, "vec"]:
        full, floor = f"{h}_full", "vec_none" if h == "vec" else f"none_{ADAPTERS[h].sampler}"
        here = [a for a in (VEC_ARMS[1:] if h == "vec" else ARMS) if f"{h}_{a}" in have]
        if not here or full not in have or floor not in have:
            continue
        n = min(len(np.load(have[a], mmap_mode="r")) for a in [full, floor, *(f"{h}_{a}" for a in here)])
        x = {a: np.load(have[f"{h}_{a}"])[:n] for a in here}
        x_full, x_floor = np.load(have[full])[:n], np.load(have[floor])[:n]
        rows = {"captions": n, "none": float(x_floor.mean()), "full": float(x_full.mean()), "gain": paired_bootstrap(x_full - x_floor), "arms": {}, "pairs": {}}
        print(f"\n{h}: {n} captions | no adapter {x_floor.mean():.2f} | full {x_full.mean():.2f}", flush=True)
        for a in here:
            rows["arms"][a] = r = {"pick": float(x[a].mean()), "minus_full": paired_bootstrap(x[a] - x_full), "gain_kept": kept(x[a], x_floor, x_full)}
            print(f"  {a:7s} pick {r['pick']:.2f} | minus full {r['minus_full']['mean']:+.2f} [{r['minus_full']['lo']:+.2f}, {r['minus_full']['hi']:+.2f}] | gain kept {100 * r['gain_kept']['share']:5.1f}% [{100 * r['gain_kept']['lo']:.0f}, {100 * r['gain_kept']['hi']:.0f}]", flush=True)
        for one, other in (("parx", "perpx"), ("ncperp", "ncpar"), ("first", "later"), ("rot0", "rot90"), ("rot0", "flip"), ("rot0", "style")):
            if one in x and other in x:
                rows["pairs"][f"{one}_minus_{other}"] = d = paired_bootstrap(x[one] - x[other])
                print(f"  {one} minus {other} {d['mean']:+.2f} [{d['lo']:+.2f}, {d['hi']:+.2f}]", flush=True)
        turned = {a: rows["arms"][f"rot{a}"]["gain_kept"]["share"] for a in ANGLES if f"rot{a}" in rows["arms"]}
        if len(turned) == len(ANGLES):
            rows["half_gain_angle"] = at = half_angle(turned)
            print("  half of what the bias keeps is lost " + ("at no angle up to 90 degrees" if at is None else f"at {at:.0f} degrees (cosine {math.cos(math.radians(at)):.2f})"), flush=True)
        if h == "vec":
            results["vec"] = rows
        else:
            out[h] = rows
    if out:
        results["n_captions"] = min(r["captions"] for r in out.values())
        results["rule"] = r = read_rule(out)
        c = r["controls"]
        print(f"\nrule ({'complete' if r['complete'] else 'not complete'}: {len(r['hosts'])} of {len(RULE_HOSTS)} hosts, {r['captions']} captions): {r['outcome']} | the shared part works on {', '.join(r['works_on']) or 'none'} | the rest within {100 * CLOSE:.0f} points of it on {', '.join(r['rest_close_on']) or 'none'} | without the rest not above without the shared part on {', '.join(r['without_rest_not_above_on']) or 'none'}", flush=True)
        print(f"controls at {100 * CONTROL_AT_MOST:.0f}% at most: {c['within']} | over {100 * CONTROL_OVER:.0f}%: {', '.join(f'{a} on {len(v)}' for a, v in c['over'].items())} | mostly a first-step correction on {', '.join(r['first_step']['mostly_first_step_on']) or 'none'}", flush=True)
    RESULT.write_text(json.dumps(results, indent=1))


def flat(x: torch.Tensor, n: str) -> torch.Tensor:
    """One layer's vectors as one vector over the steps, the token parts weighted by how many tokens they stand for (study 27)."""
    x = x.double()
    return (x * TOKENS.sqrt()[None, :, None] if reads_prompt(n) else x).flatten()


def exchange(v: dict, others: list | None = None) -> dict:
    """Per layer another layer of the same shape, the next in name order: same output width, same
    token form and, if `others` are given, the same ones of them having it. A layer alone in its shape has none."""
    groups = defaultdict(list)
    for n in sorted(v):
        groups[(v[n].shape[-1], reads_prompt(n), *(n in o for o in others or []))].append(n)
    return {n: g[(i + 1) % len(g)] for g in groups.values() if len(g) > 1 for i, n in enumerate(g)}


def cosine(a: dict, c: dict) -> dict:
    """Signed cosine of two sets of vectors in the layers both have: per layer over steps and token
    parts, weighted over layers by the product of the two sizes (study 27's reading of the
    biases), the same with the second set taken from another layer of the same shape, and the
    cosine of the two sets as one long vector each (a layer with a large bias then counts for more)."""
    x = {n: flat(a[n], n) for n in a if n in c}
    y = {n: flat(c[n], n) for n in x}
    donor = exchange({n: a[n] for n in x})
    dot, w = sum(float(x[n] @ y[n]) for n in x), sum(float(x[n].norm() * y[n].norm()) for n in x)
    mis, mw = sum(float(x[n] @ y[o]) for n, o in donor.items()), sum(float(x[n].norm() * y[o].norm()) for n, o in donor.items())
    whole = (sum(float(x[n] @ x[n]) for n in x) * sum(float(y[n] @ y[n]) for n in x)) ** 0.5
    return {"layers": len(x), "cos_weighted": dot / max(w, 1e-30), "mismatched_cos_weighted": mis / max(mw, 1e-30), "cos_as_one_vector": dot / max(whole, 1e-30)}


def span_share(v: dict, others: list) -> dict:
    """The share of v's energy that lies in the span of the other vectors, per layer, step and token
    part; per step; and the same share with the others taken from another layer of the same shape."""
    par, _ = split(v, others)
    donor = exchange(v, others)
    there = {n: v[n] for n in donor}
    swapped, _ = split(there, [{n: o[donor[n]] for n in there if donor[n] in o} for o in others])
    steps = sum(by_step(n, x) for n, x in par.items()) / sum(by_step(n, x) for n, x in v.items())
    return {
        "layers": len(v), "share": size2(par) / size2(v), "by_step": [float(s) for s in steps],
        "layers_exchanged": len(there), "share_exchanged": size2(swapped) / size2(there) if there else None,
        "share_same_layers": size2({n: par[n] for n in there}) / size2(there) if there else None,
    }


def weights() -> None:
    results = json.loads(RESULT.read_text()) if RESULT.exists() else {}
    every = public()
    biases = list(every)
    for folder in (STUDY, POD):  # study 10's vectors lie beside the caches on the rented machine, under runs/pod on the laptop
        for p in sorted(folder.glob(TRAINED)):
            every.setdefault(p.stem, two_part(torch.load(p)))
    if (STUDY / f"factorial_{VEC}.pt").exists():
        every[f"factorial_{VEC}"] = two_part(torch.load(STUDY / f"factorial_{VEC}.pt"))
    results["weights"] = out = {"biases": biases, "trained": [k for k in every if k not in biases], "cosines": {}, "span": {}}
    print("signed cosine (the second set from another layer of the same shape) | as one vector each", flush=True)
    for a, c in combinations(every, 2):
        out["cosines"][f"{a}|{c}"] = r = cosine(every[a], every[c])
        print(f"  {a + ' | ' + c:60s} {r['cos_weighted']:+.3f} ({r['mismatched_cos_weighted']:+.3f}) | {r['cos_as_one_vector']:+.3f} | {r['layers']} layers", flush=True)
    print("share of energy in the span of the other methods' biases (those taken from another layer of the same shape) | per step", flush=True)
    for k, v in every.items():
        out["span"][k] = r = span_share(v, [every[o] for o in biases if o != k])
        print(f"  {k:36s} {100 * r['share']:5.1f}% ({100 * (r['share_exchanged'] or 0):5.1f}%, where the true span holds {100 * (r['share_same_layers'] or 0):5.1f}%) | {', '.join(f'{100 * s:.0f}%' for s in r['by_step'])}", flush=True)
    RESULT.write_text(json.dumps(results, indent=1))


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "table"
    hosts = sys.argv[sys.argv.index("--hosts") + 1].split(",") if "--hosts" in sys.argv else [*HOSTS, "vec"]
    if mode == "table":
        table()
        return
    if mode == "weights":
        weights()
        return
    with device_lock():
        if mode == "fit":
            b = bench()
            every = public(b)
            for h in hosts:
                fit_vec(b, every) if h == "vec" else fit(b, h, every)
        else:
            assert mode == "images", mode
            rest = [a for a in sys.argv[2:] if a.isdigit()]
            images(int(rest[0]) if rest else 200, int(rest[1]) if len(rest) > 1 else 50, hosts)


if __name__ == "__main__":
    main()
