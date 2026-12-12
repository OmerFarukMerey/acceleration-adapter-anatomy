"""Study 35: a LoRA trained with study 10's recipe, taken apart like the public ones (a pilot).

Study 10 trains a free vector per layer and step so that 4 steps without guidance land where the
base model's 20 guided steps go. It scores about 21.0, below every public adapter (21.3 to 21.9).
Is that gap the bias's or the recipe's, and does a LoRA trained with the same simple loss also
turn out to be mostly a bias? Here a LoRA of LCM-LoRA's shape (rank 64 on the same 278 layers,
one set of weights for all steps) is trained with study 28's loss, teacher, captions and budget
(its captions from item 10,000 on less the first 64, 2 passes), the base model frozen:

  lora      teacher with guidance 7.5, 20 steps -> student 4 steps without guidance
            (study 28's cell g_to_4, whose free vector is the bias trained with the same recipe)
  centred   the same, but in every forward pass the mean of the coefficient (down x) over positions
            is subtracted before the up projection (in the key and value layers of cross-attention
            the start token and the other 76 apart). This LoRA cannot write anything that is
            constant over positions; the 22 layers whose input is the time embedding add nothing
  lora_u    as lora with the teacher without guidance (study 28's cell u_to_4): fewer steps only
  lora_s1   as lora with another random start and another order of the captions: how far two
            trainings of one recipe agree is the most that two methods could
  lora_h0   as lora on the first half of the training captions only, and lora_h1 on the second
            half, both from lora's start: two LoRAs that differ in the captions they saw and in
            nothing else. Each sees about half of lora's updates (items 10,064 to 11,031 and
            11,032 to 11,999 when 2,000 captions are trained on). (One noise sample per caption
            is cached, so a LoRA on a single caption would see four inputs; that one is not made.)
  lora_r1   as lora at rank 1, and lora_r256 at rank 256 (everything else, the search for the
            learning rate too, as lora): does the low rank make the bias, or the task? Rank 1
            has about the number of parameters of a bias

The learning rate is the one, of a short list, with the lowest training loss after one pass over
the first 100 training captions of the variant (as in study 10); the list grows while the best
value is at an end. The means of the split are read from 64 COCO captions that no table scores
(items 10,000 to 10,063 of the fixed order, study 22's read_items), the bias and the settled
remainder alike. Those are the first 64 of study 28's training captions; no variant trains on
them, so that each trained LoRA's bias is read on inputs it never saw, as the public adapters' are.

    python scripts/study/s35_same_recipe.py train [variant ...]
        Trains, and stores each LoRA factorized per layer like the public adapters
        (runs/study/factors_own_<variant>.pt, in half precision). At set numbers of captions
        seen, the first after 25, the top directions of the LoRA as it then is are kept too
        (snapshots_own_<variant>.pt). Without names: lora, centred, lora_u, lora_s1, lora_h0 and
        lora_h1; lora_r1 and lora_r256 only when named.

    python scripts/study/s35_same_recipe.py images [n_captions] [block]
        First COCO captions of study 7, same seeds, 4 DDIM steps without guidance:
          own_full, own_rank1    the trained LoRA and its top direction per layer
          own_b64, own_nc64      its bias alone on the base weights, and the LoRA without its bias
                                 (study 22's split, means from COCO items 10,000 to 10,063)
          ctr_full               the centred LoRA
          ownu_full, ownu_b64, ownu_nc64   the same for the LoRA trained without guidance, and
                                 likewise own1_, ownh0_, ownh1_, ownr1_, ownr256_ for every other
                                 variant that is trained
          vec_full, vecu_full    study 28's free vectors (g_to_4, u_to_4) through the same sampler

    python scripts/study/s7_score.py --no-fid --samerecipe --pruned
    python scripts/study/s35_same_recipe.py table
    python scripts/study/s35_same_recipe.py anatomy
        Weights only: how much of each trained LoRA is its top direction, its agreement with the
        public adapters' top output directions, and its bias against theirs and against the free vector.
        The public adapters' biases are study 40's, read from the same COCO captions, where its
        means are there (study 22's from the development prompts otherwise; the file says which).
        For the kept points of a training: the same share, and the top direction's agreement
        with the finished LoRA's and with the direction the five public methods share. The ranks
        side by side and the two halves side by side, by name.
    python scripts/study/s35_same_recipe.py shift
        What each trained object does to the mean output of the UNet's 38 blocks, per step, on its
        own sampling path over the development prompts: the mean with it minus the base model's.
        The centred LoRA cannot add a constant at any layer; if its shift at the blocks is the
        plain LoRA's, it builds the same shift another way.

S35_TRAIN (200) and S35_EPOCHS (2) set the training captions and the passes over them. WSP_SMOKE=1
is a quick pass through the code: 4 training captions (their teacher paths are a file of their
own), one pass, two captions for the means, and files of their own (factors_own_<variant>_smoke.pt,
means_own_<variant>_captions_smoke.pt, quality_samerecipe_smoke). The means were named
means_own_<variant>.pt while they were read from the development prompts; an older file is never
taken for a new one. The halves and the ranks were tried on a stand-in network only (the training
loop, the stored factors, the table on made-up scores); nothing of them has run on the model.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
import s28_factorial as S28  # noqa: E402
import s37_block_shift as S37  # noqa: E402
from adapters import bench, dense, factorize, load_factors, rank1  # noqa: E402
from s3_mechanism import shaped  # noqa: E402
from s7_quality import coco_items  # noqa: E402
from s2_function import consensus  # noqa: E402
from s10_train_shift import neighbour  # noqa: E402
from s12_ablation import sample  # noqa: E402
from s22_necessity import FEATS, READ, ROUNDS, bias_hooks, bias_vectors, energy, kept, link_references, measure, read_items, reads_prompt, run_arms  # noqa: E402

from wspd import config  # noqa: E402
from wspd.metrics import paired_bootstrap  # noqa: E402
from wspd.splits import dev_items  # noqa: E402
from wspd.store import device_lock  # noqa: E402

STUDY = config.RUNS / "study"
SMOKE = S28.SMOKE  # WSP_SMOKE=1: a quick pass through every code path, kept apart from the real run
ROOT = STUDY / f"quality_samerecipe{SMOKE}"
TAG = "samerecipesmoke" if SMOKE else "samerecipe"
RESULT = (STUDY if SMOKE else config.RESULTS / "study") / f"s35_same_recipe{SMOKE}.json"
RANK, STEPS = 64, 4
N_TRAIN, EPOCHS = int(os.environ.get("S35_TRAIN", 200)), int(os.environ.get("S35_EPOCHS", 2))
SEARCH = min(100, N_TRAIN)
LRS = (3e-5, 1e-4, 3e-4)
# variant -> (teacher guidance, centred, the name of its arms, study 28's cell with the same teacher)
# The first four come first: rule 2.7 reads the pair own_lora|own_lora_s1 in this order.
VARIANTS = {
    "lora": (S28.GUIDANCE, False, "own", "g_to_4"), "centred": (S28.GUIDANCE, True, "ctr", "g_to_4"), "lora_u": (1.0, False, "ownu", "u_to_4"), "lora_s1": (S28.GUIDANCE, False, "own1", "g_to_4"),
    "lora_h0": (S28.GUIDANCE, False, "ownh0", "g_to_4"), "lora_h1": (S28.GUIDANCE, False, "ownh1", "g_to_4"), "lora_r1": (S28.GUIDANCE, False, "ownr1", "g_to_4"), "lora_r256": (S28.GUIDANCE, False, "ownr256", "g_to_4"),
}
DEFAULT = ["lora", "centred", "lora_u", "lora_s1", "lora_h0", "lora_h1"]  # what `train` makes without names; the other ranks wait for a yes of their own
SEEDS = {"lora_s1": 1}  # the random start and the order of the captions; every other variant has seed 0
RANKS = {"lora_r1": 1, "lora_r256": 256}  # every other variant has RANK
HALVES = {"lora_h0": 0, "lora_h1": 1}  # the half of the training captions a variant sees; every other variant sees them all (less the 64 the means are read from)
SMOKE_TRAIN = 4  # training captions of a quick pass
TOLERANCE = 1e-4  # how far the stored factors' product may be from the trained up @ down, relative to its size
# The rank ladder's reading (shares of the gain, cosines, PickScore points); docs/ANALYSIS_PLAN.md states the same.
LADDER = {"bias_at_least": 0.90, "remainder_at_most": 0.25, "cos_at_least": 0.8, "remainder_over": 0.35, "bias_under": 0.75, "rise_over": 0.2, "rank1_margin": 0.1}
SNAPSHOTS = (1, 2) if SMOKE else (25, 50, 100, 200, 400, 800, 1600, 3200)  # captions seen at which the LoRA is kept
KEPT = 4  # directions per layer kept at those points (all singular values are)
PUBLIC = ["lcm", "tcd", "pcm", "hyper4", "flash"]


def stored(variant: str) -> Path:
    return STUDY / f"factors_own_{variant}{SMOKE}.pt"


def snapshots(variant: str) -> Path:
    return STUDY / f"snapshots_own_{variant}{SMOKE}.pt"


def means_file(variant: str) -> Path:
    return STUDY / f"means_own_{variant}_captions{SMOKE}.pt"


def factors_of(up: torch.Tensor, down: torch.Tensor) -> tuple:
    """factorize(up, down, 1.0) cut to as many directions as it has singular values. Where the rank is
    above a layer's smaller side (not so on LCM-LoRA's layers, whose sides are 320 or more), its SVD
    returns more columns than values."""
    u, s, vh = factorize(up, down, 1.0)
    return u[:, : len(s)], s, vh[: len(s)]


def product_error(parts: tuple, up: torch.Tensor, down: torch.Tensor) -> float:
    """How far (u * s) @ vh is from up @ down, relative to the size of up @ down."""
    want = up.detach().cpu().double() @ down.detach().cpu().flatten(1).double()
    return float((dense(*parts).double() - want).norm() / want.norm().clamp_min(1e-30))


def load_own(variant: str) -> dict:
    """A trained LoRA as (u, s, vh) per layer. The file holds half precision (0.13 GB in place of 0.27)."""
    return {n: tuple(t.float() for t in parts) for n, parts in torch.load(stored(variant)).items()}


def record(key: str, sub: str, value: dict) -> None:
    results = json.loads(RESULT.read_text()) if RESULT.exists() else {}
    results.setdefault(key, {})[sub] = value
    RESULT.write_text(json.dumps(results, indent=1))


def lora_hooks(b, down: dict, up: dict, centred: bool, switch: dict | None = None) -> list:
    """Hooks that add up (down x) to each layer's output. Centred: the coefficient down x loses its
    mean over positions first. With `switch`, the hooks add nothing while switch["on"] is false
    (study 50 runs its teacher that way, on the same network)."""
    handles = []
    for n in down:
        module = b.unet.get_submodule(n)
        split = reads_prompt(n)

        def run(m, args, out, n=n, split=split):
            if switch is not None and not switch["on"]:
                return None
            x = args[0]
            if isinstance(m, torch.nn.Conv2d):
                c = F.conv2d(x, down[n], stride=m.stride, padding=m.padding)  # batch x rank x height x width
                if centred:
                    c = c - c.mean((2, 3), keepdim=True)
                return out + F.conv2d(c, up[n][:, :, None, None])
            c = F.linear(x, down[n])  # batch x positions x rank, or batch x rank where the input has no positions
            if centred:
                if c.dim() == 2:
                    c = torch.zeros_like(c)
                elif split:
                    c = torch.cat([torch.zeros_like(c[:, :1]), c[:, 1:] - c[:, 1:].mean(1, keepdim=True)], 1)
                else:
                    c = c - c.mean(1, keepdim=True)
            return out + F.linear(c, up[n])

        handles.append(module.register_forward_hook(run))
    return handles


def train(b, variant: str, layers: list) -> None:
    """Trains one variant on study 28's teacher paths and stores it (restartable: a stored variant
    is not trained again). The factors are checked against the trained up @ down before they are stored."""
    if stored(variant).exists():
        print(f"{variant}: already trained", flush=True)
        return
    t_guidance, centred, _, _ = VARIANTS[variant]
    device, rank = b.device, RANKS.get(variant, RANK)
    data = S28.teacher(b, t_guidance, SMOKE_TRAIN if SMOKE else N_TRAIN)
    # The means of the split are read from the first of study 28's training captions (read_items(),
    # two in a quick pass), from the very noise their teacher paths start at. No variant trains on
    # them: every trained LoRA's bias is then read on inputs it never saw, as the public adapters'
    # are (study 40), and neither half is read on its own training inputs.
    skip = (2 if SMOKE else READ[1]) if READ[0] == S28.FIRST else 0
    if len(data) - skip < 2:
        raise ValueError(f"{variant}: {len(data)} training captions leave too few after the {skip} the means are read from")
    lo, hi = skip, len(data)
    if variant in HALVES:
        mid = (skip + len(data)) // 2
        lo, hi = (skip, mid) if HALVES[variant] == 0 else (mid, len(data))
    data, epochs, search_n = data[lo:hi], 1 if SMOKE else EPOCHS, min(SEARCH, hi - lo)
    timesteps, move = S28.grid(b, STEPS)
    stride = S28.GRID // STEPS
    mods = {n: b.unet.get_submodule(n) for n in layers}
    down = {n: torch.empty(rank, *mods[n].weight.shape[1:], device=device).requires_grad_(True) for n in layers}
    up = {n: torch.zeros(mods[n].weight.shape[0], rank, device=device, requires_grad=True) for n in layers}
    params = [*down.values(), *up.values()]
    handles = lora_hooks(b, down, up, centred)
    t0 = time.time()

    seed, kept_at = SEEDS.get(variant, 0), {}

    def fit(lr: float, examples: list, epochs: int, log: bool) -> list:
        """Trains from the variant's random start and returns the loss per caption. The search for
        the learning rate (log off) always uses seed 0, so every seed of a recipe gets the same rate."""
        gen = torch.Generator().manual_seed(seed if log else 0)
        for n in layers:  # the usual LoRA start: down uniform within 1 / sqrt(fan-in), up zero
            bound = 1 / math.sqrt(down[n][0].numel())
            down[n].copy_(((torch.rand(down[n].shape, generator=gen) * 2 - 1) * bound).to(device))
            up[n].zero_()
        opt, order, losses = torch.optim.Adam(params, lr=lr), np.random.default_rng(seed if log else 0), []
        for epoch in range(epochs):
            for count, j in enumerate(order.permutation(len(examples))):
                ex = examples[j]
                cond, total = ex["cond"].to(device), 0.0
                for k in range(STEPS):
                    z = ex["states"][k * stride][None].float().to(device)
                    target = ex["states"][(k + 1) * stride][None].float().to(device)
                    opt.zero_grad()
                    with torch.enable_grad():
                        loss = (move(z, b.unet(z, timesteps[k], encoder_hidden_states=cond).sample, k) - target).pow(2).mean()
                        loss.backward()
                    opt.step()
                    total += float(loss)
                losses.append(total / STEPS)
                if log and len(losses) in SNAPSHOTS:  # the LoRA as it is now: the top directions and every singular value
                    kept_at[len(losses)] = {n: (lambda u, s, vh: (u[:, :KEPT].half(), s.half(), vh[:KEPT].half()))(*factors_of(up[n].detach().cpu(), down[n].detach().cpu())) for n in layers}
                if log and (count + 1) % 25 == 0:
                    print(f"{variant:8s} epoch {epoch} {count + 1:4d}/{len(examples)} | loss {np.mean(losses[-25:]):.5f} | {time.time() - t0:5.0f} s", flush=True)
        return losses

    try:
        grid, search = sorted(LRS), {}
        todo = list(grid)
        while todo:
            a = todo.pop(0)
            tail = float(np.mean(fit(a, data[:search_n], 1, False)[-50:]))
            search[f"{a:g}"] = tail if np.isfinite(tail) else None
            print(f"{variant:8s} learning rate {a:g} | loss on the last {min(50, search_n)} of {search_n} captions {tail:.5f} | {time.time() - t0:5.0f} s", flush=True)
            if todo:
                continue
            lr = min((a for a in grid if search[f"{a:g}"] is not None), key=lambda a: search[f"{a:g}"])
            if lr in (grid[0], grid[-1]) and len(grid) < 7 and not SMOKE:  # the best value is at an end: look one further
                todo.append(neighbour(lr, up=lr == grid[-1]))
                grid = sorted(grid + todo)
        print(f"{variant:8s} learning rate chosen: {lr:g}", flush=True)
        losses = fit(lr, data, epochs, True)
    finally:
        for h in handles:
            h.remove()
    exact = {n: factors_of(up[n].detach().cpu(), down[n].detach().cpu()) for n in layers}
    # A wrong file would be taken as trained for ever, so a factorization that does not give back the
    # trained change stops here, before anything is stored.
    error = max(product_error(exact[n], up[n], down[n]) for n in layers)
    if not error <= TOLERANCE:
        raise RuntimeError(f"{variant}: the stored factors are {error:.1e} away from the trained LoRA; nothing was stored")
    assert all(len(exact[n][1]) == min(rank, exact[n][0].shape[0], exact[n][2].shape[1]) for n in layers), "a layer's factors do not have the variant's rank"
    factors = {n: tuple(t.half() for t in exact[n]) for n in layers}
    for file, what in ((snapshots(variant), kept_at), (stored(variant), factors)):  # the finished LoRA last: it marks the variant as trained
        part = file.with_name(f"{file.name}.part{os.getpid()}")
        torch.save(what, part)
        os.replace(part, file)
    record("training", variant, {
        "teacher_guidance": t_guidance, "centred": centred, "rank": rank, "layers": len(layers), "train_captions": len(data), "train_items": [S28.FIRST + lo, S28.FIRST + hi], "epochs": epochs, "stored_error": error,
        "lr": lr, "lr_search": search, "seed": seed, "kept_at": sorted(kept_at), "parameters": int(sum(p.numel() for p in params)), "seconds": time.time() - t0,
        "loss_first_25": float(np.mean(losses[:25])), "loss_last_25": float(np.mean(losses[-25:])),
        "loss_curve": [float(np.mean(losses[i : i + 25])) for i in range(0, len(losses), 25)],
    })
    print(f"{variant:8s} done | loss {np.mean(losses[:25]):.5f} -> {np.mean(losses[-25:]):.5f} | {time.time() - t0:5.0f} s", flush=True)
    del down, up, params
    if str(device) == "mps":
        torch.mps.empty_cache()


def means(b, variant: str, f: dict) -> dict:
    """Study 22's fit for a trained LoRA: the mean coefficient per layer and step with the LoRA running
    ("on") and the mean of the remainder on its own path ("off"), measured again at least ROUNDS
    times and then until a round moves it by less than 1% of its size (at most 12 rounds). Both are
    read from study 22's read_items(), COCO items 10,000 to 10,063 (the first two in a quick pass)."""
    cache = means_file(variant)
    if cache.exists():
        return torch.load(cache)
    read = read_items()[:2] if SMOKE else read_items()
    run = lambda it, before: sample(b, it, "ddim", before=before)  # noqa: E731
    t0 = time.time()
    seq, moved = [measure(b, f, None, read, run, check=True)], []
    while len(moved) < (ROUNDS if SMOKE else 12) and (len(moved) < ROUNDS or moved[-1] >= 0.01):
        seq.append(measure(b, f, seq[-1], read, run))
        moved.append((energy(f, seq[-1], seq[-2]) / energy(f, seq[-2])) ** 0.5)
    out = {"on": seq[0], "off": seq[-1], "summary": {"read_from": [READ[0], len(read)], "moved_per_round": moved, "off_against_on": (energy(f, seq[-1], seq[0]) / energy(f, seq[0])) ** 0.5}}
    print(f"{variant:8s} means | moved per round {', '.join(f'{m:.3f}' for m in moved)} | own-path bias against the running LoRA's {out['summary']['off_against_on']:.3f} | {time.time() - t0:4.0f} s", flush=True)
    part = cache.with_name(f"{cache.name}.part{os.getpid()}")
    torch.save(out, part)
    os.replace(part, cache)
    record("means", variant, out["summary"])
    return out


def images(b, n: int, block: int) -> None:
    items = coco_items(n)
    device = b.device
    state = {"step": 0}
    track = lambda step: state.update(step=step)  # noqa: E731
    arms = {}
    for variant, (_, centred, name, cell) in VARIANTS.items():
        if not stored(variant).exists():
            continue
        f = load_own(variant)
        if centred:
            def hooks(f=f):
                down = {k: vh.view(len(s), *b.unet.get_submodule(k).weight.shape[1:]).to(device) for k, (u, s, vh) in f.items()}
                return lora_hooks(b, down, {k: (u * s).to(device) for k, (u, s, vh) in f.items()}, True)

            arms[f"{name}_full"] = ("ddim", None, hooks)
            continue
        m = means(b, variant, f)
        arms[f"{name}_full"] = ("ddim", f, None)
        if name == "own":
            arms[f"{name}_rank1"] = ("ddim", rank1(f), None)
        arms[f"{name}_b64"] = ("ddim", None, lambda f=f, m=m: bias_hooks(b, f, m["on"], state))
        arms[f"{name}_nc64"] = ("ddim", f, lambda f=f, m=m: bias_hooks(b, f, m["off"], state, sign=-1.0))
    for name, cell in (("vec", "g_to_4"), ("vecu", "u_to_4")):  # study 28's free vectors, steps x width per layer
        path = STUDY / f"factorial_{cell}{SMOKE}.pt"
        if path.exists():
            def hooks(vec=torch.load(path)):
                return [b.unet.get_submodule(k).register_forward_hook(lambda m, a, out, v=v.to(device): out + shaped(m, v[state["step"]])) for k, v in vec.items()]

            arms[f"{name}_full"] = ("ddim", None, hooks)
    link_references(ROOT, TAG, ["none_ddim", "base4_guided", "ref_base25", "lcm_full", "pcm_full", "hyper4_full"], n)

    def draw(item: dict, sampler: str) -> np.ndarray:
        return sample(b, item, sampler, before=track)

    draw.bench = b
    run_arms(ROOT, TAG, items, arms, block, draw)


def ladder(results: dict) -> dict | None:
    """The rank ladder read from the table's numbers and, once `anatomy` has run, from the cosine of
    the rank-1 and rank-256 biases. None until the rank-256 LoRA's arms and own_b64 are scored."""
    arms, cmp = results.get("arms", {}), results.get("comparisons", {})
    if not all(a in arms and "gain_kept" in arms[a] for a in ("ownr256_b64", "ownr256_nc64", "own_b64")) or "ownr256_full_minus_own_full" not in cmp:
        return None
    bias, rest, rise = arms["ownr256_b64"]["gain_kept"]["share"], arms["ownr256_nc64"]["gain_kept"]["share"], cmp["ownr256_full_minus_own_full"]["mean"]
    falls = bias < arms["own_b64"]["gain_kept"]["share"]
    cos = results.get("anatomy", {}).get("ladder", {}).get("bias_cos", {}).get("r1|r256", {}).get("cos_weighted")
    ceiling = results.get("anatomy", {}).get("ladder", {}).get("bias_cos", {}).get("r64|r64s1", {}).get("cos_weighted")
    parameterisation = rest > LADDER["remainder_over"] or bias < LADDER["bias_under"] or (rise > LADDER["rise_over"] and falls)
    task = None if cos is None else bias >= LADDER["bias_at_least"] and rest <= LADDER["remainder_at_most"] and cos >= LADDER["cos_at_least"]
    if task is None:
        outcome = "the parameterisation's" if parameterisation else "not read: the biases' cosine needs the anatomy mode"
    else:
        outcome = {(True, False): "the task's bias", (False, True): "the parameterisation's", (True, True): "mixed", (False, False): "between"}[(task, parameterisation)]
    out = {"outcome": outcome, "bias_kept": bias, "remainder_kept": rest, "rise_from_rank64": rise, "bias_share_falls": falls, "cos_r1_r256": cos, "cos_two_seeds": ceiling, "thresholds": LADDER}
    if "ownr1_full_minus_own_full" in cmp:
        d = cmp["ownr1_full_minus_own_full"]
        out["rank1_minus_rank64"], out["rank1_within"] = d, bool(d["lo"] > -LADDER["rank1_margin"])
    return out


def table() -> None:
    results = json.loads(RESULT.read_text()) if RESULT.exists() else {}
    have = {p.stem.split("__")[1]: p for p in FEATS.glob(f"{TAG}_pick__*.npy")}
    plain = [name for _, centred, name, _ in VARIANTS.values() if not centred]
    new = [a for a in have if a.split("_")[0] in [*(v[2] for v in VARIANTS.values()), "vec", "vecu"]]
    n = min(len(np.load(have[a])) for a in new)
    pick = {a: np.load(p)[:n] for a, p in have.items() if len(np.load(p, mmap_mode="r")) >= n}
    for a in ("g_to_4", "u_to_4", "base20_g1", "base20_g7.5"):  # study 28's own images of the same captions
        p = FEATS / f"{S28.TAG}_pick__{a}.npy"
        if p.exists() and len(np.load(p, mmap_mode="r")) >= n:
            pick[f"study28_{a}"] = np.load(p)[:n]
    floor = pick["none_ddim"]
    results["n_captions"] = n
    results["arms"] = out = {}
    print(f"{n} captions; gain over the base model at 4 steps without guidance ({floor.mean():.2f})", flush=True)
    for a in sorted(pick):
        out[a] = r = {"pick": float(pick[a].mean())}
        line = f"  {a:18s} pick {r['pick']:.2f}"
        if a != "none_ddim":
            r["gain"] = d = paired_bootstrap(pick[a] - floor)
            line += f" | gain {d['mean']:+.2f} [{d['lo']:+.2f}, {d['hi']:+.2f}]"
        host = a.split("_")[0]
        if host in plain and not a.endswith("_full") and f"{host}_full" in pick:
            r["minus_full"], r["gain_kept"] = paired_bootstrap(pick[a] - pick[f"{host}_full"]), kept(pick[a], floor, pick[f"{host}_full"])
            line += f" | minus {host}_full {r['minus_full']['mean']:+.2f} [{r['minus_full']['lo']:+.2f}, {r['minus_full']['hi']:+.2f}] | gain kept {100 * r['gain_kept']['share']:5.1f}% [{100 * r['gain_kept']['lo']:.0f}, {100 * r['gain_kept']['hi']:.0f}]"
            p = FEATS / f"{TAG}_lpips_full__{a}.npy"
            if p.exists():
                r["lpips_full"] = float(np.load(p)[:n].mean())
                line += f" | LPIPS to full {r['lpips_full']:.3f}"
        print(line, flush=True)
    results["comparisons"] = cmp = {}
    print(flush=True)
    pairs = [("own1_full", "own_full"), ("own_full", "vec_full"), ("ctr_full", "own_full"), ("ctr_full", "vec_full"), ("ownu_full", "vecu_full"), ("ownu_full", "own_full"), ("own_full", "lcm_full"), ("vec_full", "lcm_full"), ("own_full", "base4_guided")]
    pairs += [("ownh0_full", "ownh1_full"), ("ownh0_full", "own_full"), ("ownh1_full", "own_full")]  # the two halves of the captions
    pairs += [("ownr1_full", "own_full"), ("ownr256_full", "own_full"), ("ownr1_full", "ownr256_full"), ("ownr1_full", "vec_full"), ("ownr256_b64", "own_b64"), ("ownr1_b64", "own_b64")]  # the ranks
    for a, c in pairs:
        if a in pick and c in pick:
            cmp[f"{a}_minus_{c}"] = d = paired_bootstrap(pick[a] - pick[c])
            print(f"  {a} minus {c}: {d['mean']:+.2f} [{d['lo']:+.2f}, {d['hi']:+.2f}]", flush=True)
    results["rank_ladder"] = r = ladder(results)
    if r is not None:
        cos = "not read yet" if r["cos_r1_r256"] is None else f"{r['cos_r1_r256']:+.2f}"
        print(f"\nrank ladder: {r['outcome']} | rank 256: bias keeps {100 * r['bias_kept']:.0f}%, remainder {100 * r['remainder_kept']:.0f}%, {r['rise_from_rank64']:+.2f} points over rank 64 | cosine of the rank-1 and rank-256 biases {cos}", flush=True)
    RESULT.write_text(json.dumps(results, indent=1))


def flat(vec: torch.Tensor, name: str) -> torch.Tensor:
    """A bias (steps x width, or steps x 2 x width where the layer reads the prompt) as one vector; the
    start token and the other tokens are weighted by how many tokens they stand for."""
    vec = vec.double()
    if vec.dim() == 3:
        vec = vec * torch.tensor([1 / 77, 76 / 77], dtype=torch.float64).sqrt()[None, :, None]
    return vec.flatten()


def agreement(a: dict, c: dict) -> dict:
    """Signed cosine between two sets of bias vectors over their shared layers, weighted by the product
    of their sizes, and the same with every layer paired with another layer of the same shape."""
    shared = [n for n in a if n in c]
    cos = lambda x, y: float(x @ y / (x.norm() * y.norm()).clamp_min(1e-30))  # noqa: E731
    w = np.array([float(a[n].norm() * c[n].norm()) for n in shared])
    v = np.array([cos(a[n], c[n]) for n in shared])
    groups: dict = {}
    for n in shared:
        groups.setdefault(len(a[n]), []).append(n)
    mis, mw = [], []
    for g in groups.values():
        if len(g) > 1:
            for i, n in enumerate(g):
                other = g[(i + 1) % len(g)]
                mis.append(cos(a[n], c[other]))
                mw.append(float(a[n].norm() * c[other].norm()))
    return {"layers": len(shared), "cos_weighted": float(v @ w / w.sum()), "cos_median": float(np.median(v)), "same_sign_share": float((v > 0).mean()), "mismatched_cos_weighted": float(np.array(mis) @ np.array(mw) / np.sum(mw))}


def anatomy() -> None:
    public = {h: load_factors(h) for h in PUBLIC}
    own = {v: load_own(v) for v in VARIANTS if stored(v).exists()}
    everything = {**public, **{f"own_{v}": f for v, f in own.items()}}
    results = json.loads(RESULT.read_text()) if RESULT.exists() else {}
    results["anatomy"] = out = {"top_direction": {}, "output_direction_cos": {}, "bias_cos": {}}
    for key, f in everything.items():
        top, total = sum(float(s[0] ** 2) for _, s, _ in f.values()), sum(float(s.pow(2).sum()) for _, s, _ in f.values())
        per = np.array([float(s[0] ** 2 / s.pow(2).sum().clamp_min(1e-30)) for _, s, _ in f.values()])
        out["top_direction"][key] = {"layers": len(f), "energy_share": top / total, "median_share_per_layer": float(np.median(per)), "energy": total}
        print(f"{key:12s} {len(f)} layers | top direction holds {100 * top / total:.0f}% of the change's energy (median layer {100 * np.median(per):.0f}%) | energy {total:.1f}", flush=True)
    print("\n|cosine| of top output directions (layers weighted by the product of the two changes' sizes; in brackets: layers mismatched)", flush=True)
    for a, c in combinations(everything, 2):
        if not (a.startswith("own_") or c.startswith("own_")):
            continue
        fa, fc = everything[a], everything[c]
        shared = [n for n in fa if n in fc]
        w = np.array([float(fa[n][1].norm() * fc[n][1].norm()) for n in shared])
        seen = np.array([abs(float(fa[n][0][:, 0] @ fc[n][0][:, 0])) for n in shared])
        groups: dict = {}
        for n in shared:
            groups.setdefault(fa[n][0].shape[0], []).append(n)
        mis = np.array([abs(float(fa[n][0][:, 0] @ fc[g[(i + 1) % len(g)]][0][:, 0])) if len(g) > 1 else np.nan for g in groups.values() for i, n in enumerate(g)])
        mw = np.array([float(fa[n][1].norm() * fc[g[(i + 1) % len(g)]][1].norm()) for g in groups.values() for i, n in enumerate(g)])
        ok = ~np.isnan(mis)
        out["output_direction_cos"][f"{a}|{c}"] = r = {"layers": len(shared), "cos_weighted": float(seen @ w / w.sum()), "mismatched_cos_weighted": float(mis[ok] @ mw[ok] / mw[ok].sum())}
        print(f"  {a:12s} {c:12s} {r['cos_weighted']:.3f} ({r['mismatched_cos_weighted']:.3f})", flush=True)

    # Biases: each read on its own sampling path with all ranks, and study 28's free vectors. The trained
    # LoRAs' means are read from COCO items 10,000 to 10,063; so are study 40's of the public adapters,
    # which are taken where they are there. Study 22's, from the development prompts, are the fallback.
    biases, out["bias_read_from"] = {}, {}
    for h in PUBLIC:
        coco, dev = STUDY / f"means_{h}_captions.pt", STUDY / f"means_{h}.pt"
        if coco.exists():
            biases[h], out["bias_read_from"][h] = {n: flat(v, n) for n, v in bias_vectors(public[h], torch.load(coco)["on"]).items()}, "COCO items 10,000 to 10,063 (study 40)"
        elif dev.exists():
            biases[h], out["bias_read_from"][h] = {n: flat(v, n) for n, v in bias_vectors(public[h], torch.load(dev)["r64"]["on"]).items()}, "the 16 development prompts (study 22)"
    for v, f in own.items():
        path = means_file(v)
        if path.exists():
            biases[f"own_{v}"] = {n: flat(x, n) for n, x in bias_vectors(f, torch.load(path)["on"]).items()}
    for name, cell in (("vector_g_to_4", "g_to_4"), ("vector_u_to_4", "u_to_4")):
        path = STUDY / f"factorial_{cell}{SMOKE}.pt"
        if path.exists():  # one vector for every token: the start token and the others get the same
            biases[name] = {n: flat(torch.stack([x, x], 1) if reads_prompt(n) else x, n) for n, x in torch.load(path).items()}
    print("\nsigned cosine of the biases (in brackets: layers mismatched) | share of layers with the same sign", flush=True)
    for a, c in combinations(biases, 2):
        if a in PUBLIC and c in PUBLIC:
            continue
        out["bias_cos"][f"{a}|{c}"] = r = agreement(biases[a], biases[c])
        print(f"  {a:14s} {c:14s} {r['cos_weighted']:+.3f} ({r['mismatched_cos_weighted']:+.3f}) | {100 * r['same_sign_share']:.0f}%", flush=True)

    # The ranks side by side and the two halves side by side, by short names, whatever order the pairs were made in.
    names = {"r1": "own_lora_r1", "r64": "own_lora", "r64s1": "own_lora_s1", "r256": "own_lora_r256", "h0": "own_lora_h0", "h1": "own_lora_h1", "vector": "vector_g_to_4"}

    def named(found: dict, pairs: tuple) -> dict:
        got = {}
        for a, c in pairs:
            r = found.get(f"{names[a]}|{names[c]}", found.get(f"{names[c]}|{names[a]}"))
            if r is not None:
                got[f"{a}|{c}"] = r
        return got

    rungs = (("r1", "r256"), ("r1", "r64"), ("r256", "r64"), ("r64", "r64s1"), ("r1", "r64s1"), ("r256", "r64s1"), ("r1", "vector"), ("r64", "vector"), ("r256", "vector"))
    out["ladder"] = {"bias_cos": named(out["bias_cos"], rungs), "output_direction_cos": named(out["output_direction_cos"], rungs[:6]), "top_direction_share": {k: out["top_direction"][names[k]]["energy_share"] for k in ("r1", "r64", "r256") if names[k] in out["top_direction"]}}
    halves = (("h0", "h1"), ("r64", "r64s1"), ("h0", "r64"), ("h1", "r64"), ("h0", "vector"), ("h1", "vector"))
    out["halves"] = {"bias_cos": named(out["bias_cos"], halves), "output_direction_cos": named(out["output_direction_cos"], halves[:4])}
    for key in ("ladder", "halves"):
        if out[key]["bias_cos"]:
            print(f"\n{key}: signed cosine of the biases " + ", ".join(f"{p} {r['cos_weighted']:+.3f}" for p, r in out[key]["bias_cos"].items()), flush=True)

    # During training: when does the top direction take over, and when does it point where it ends up?
    shared = consensus([public[h] for h in PUBLIC], public["lcm"])
    out["during_training"] = during = {}
    for v, final in own.items():
        if not snapshots(v).exists():
            continue
        print(f"\nown_{v} during training: captions seen | top direction's share of the energy | its |cosine| with the finished LoRA's | with the five methods' shared direction", flush=True)
        during[v] = {}
        for count, kept in sorted(torch.load(snapshots(v)).items()):
            f = {n: tuple(t.float() for t in parts) for n, parts in kept.items()}
            top, total = sum(float(s[0] ** 2) for _, s, _ in f.values()), sum(float(s.pow(2).sum()) for _, s, _ in f.values())
            cos = lambda other: float(sum(abs(float(f[n][0][:, 0] @ other[n][0][:, 0])) * float(f[n][1].norm() * other[n][1].norm()) for n in f if n in other) / sum(float(f[n][1].norm() * other[n][1].norm()) for n in f if n in other))  # noqa: E731
            during[v][str(count)] = r = {"energy": total, "top_direction_share": top / max(total, 1e-30), "cos_with_finished": cos(final), "cos_with_shared_direction": cos(shared)}
            print(f"  {count:5d} | {100 * r['top_direction_share']:3.0f}% | {r['cos_with_finished']:.3f} | {r['cos_with_shared_direction']:.3f}", flush=True)
    results["rank_ladder"] = ladder(results)
    RESULT.write_text(json.dumps(results, indent=1))


def block_means(b, hooks=None, state: dict | None = None) -> dict:
    """Mean output of each of the UNet's 38 blocks per step, over positions and the development
    prompts, on the sampling path of whatever is installed or hooked. `state` receives the step,
    for hooks that add something else at each step."""
    mods, state, total = S37.blocks(b.unet), {"step": 0} if state is None else state, {}
    dev = [{"caption": it.prompt, "image_id": it.seed} for it in dev_items(2 if SMOKE else 16)]

    def record(name: str):
        def call(mod, args, out):
            y = (out[0] if isinstance(out, tuple) else out).mean((0, 2, 3)).cpu().double()  # Apple's GPU has no float64
            total.setdefault(name, torch.zeros(STEPS, len(y), dtype=torch.float64))[state["step"]] += y
        return call

    handles = [m.register_forward_hook(record(n)) for n, m in mods.items()] + (hooks() if hooks else [])
    try:
        for it in dev:
            sample(b, it, "ddim", before=lambda step: state.update(step=step))
    finally:
        for h in handles:
            h.remove()
    return {n: v / len(dev) for n, v in total.items()}


def shift(b) -> None:
    device = b.device
    state = {"step": 0}
    base = block_means(b)
    moved = {}
    for variant, (_, centred, name, _) in VARIANTS.items():
        if not stored(variant).exists():
            continue
        f = load_own(variant)
        if centred:
            down = {k: vh.view(len(s), *b.unet.get_submodule(k).weight.shape[1:]).to(device) for k, (u, s, vh) in f.items()}
            moved[name] = block_means(b, lambda f=f, down=down: lora_hooks(b, down, {k: (u * s).to(device) for k, (u, s, vh) in f.items()}, True))
        else:
            b.install(f)
            moved[name] = block_means(b)
            b.install(None)
    for name, cell in (("vec", "g_to_4"), ("vecu", "u_to_4")):  # study 28's free vectors
        file = STUDY / f"factorial_{cell}{SMOKE}.pt"
        if file.exists():
            vec = torch.load(file)

            def hooks(vec=vec):
                return [b.unet.get_submodule(k).register_forward_hook(lambda m, a, out, v=v.to(device): out + shaped(m, v[state["step"]])) for k, v in vec.items()]

            moved[name] = block_means(b, hooks, state)
    b.install(load_factors("hyper4"))  # a public adapter with the same sampler, for scale
    moved["hyper4"] = block_means(b)
    b.install(None)
    d = {k: {n: v[n] - base[n] for n in base} for k, v in moved.items()}
    size = {k: float(sum(x.pow(2).sum() for x in v.values())) ** 0.5 for k, v in d.items()}
    results = json.loads(RESULT.read_text()) if RESULT.exists() else {}
    results["shift"] = out = {"size": size, "pairs": {}}
    print("shift of the block means against the base model's: " + ", ".join(f"{k} {v:.2f}" for k, v in size.items()), flush=True)
    for a, c in combinations(d, 2):
        inner = float(sum((d[a][n] * d[c][n]).sum() for n in base))
        per_step = [float(sum((d[a][n][k] * d[c][n][k]).sum() for n in base) / max((sum(d[a][n][k].pow(2).sum() for n in base) * sum(d[c][n][k].pow(2).sum() for n in base)) ** 0.5, 1e-30)) for k in range(STEPS)]
        out["pairs"][f"{a}|{c}"] = r = {"cos": inner / max(size[a] * size[c], 1e-30), "cos_per_step": per_step, "size_ratio": size[a] / max(size[c], 1e-30)}
        print(f"  {a:6s} {c:6s} cosine {r['cos']:+.3f} (per step {', '.join(f'{x:+.2f}' for x in per_step)}) | size {r['size_ratio']:.2f} of the second", flush=True)
    RESULT.write_text(json.dumps(results, indent=1))


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "table"
    if mode == "table":
        table()
        return
    if mode == "anatomy":
        anatomy()
        return
    if mode == "train" and any(v not in VARIANTS for v in sys.argv[2:]):  # before the model is loaded
        sys.exit(f"unknown variant: {', '.join(v for v in sys.argv[2:] if v not in VARIANTS)}; known: {', '.join(VARIANTS)}")
    with device_lock():
        b = bench()
        b.unet.requires_grad_(False)
        if mode == "shift":
            shift(b)
        elif mode == "train":
            # One update of a rank-64 LoRA on 278 layers needs more than the 11 GB the laptop's GPU is
            # capped at. With checkpointing each block is run again on the way back instead of being
            # kept: the same gradients for more time.
            b.unet.enable_gradient_checkpointing()
            layers = sorted(load_factors("lcm"))
            for variant in sys.argv[2:] or DEFAULT:
                train(b, variant, layers)
        else:
            rest = [a for a in sys.argv[2:] if a.isdigit()]
            images(b, int(rest[0]) if rest else 100, int(rest[1]) if len(rest) > 1 else 50)


if __name__ == "__main__":
    main()
