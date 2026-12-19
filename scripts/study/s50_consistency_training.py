"""Study 50: the reduced form trained with a real method's own loss (plan 2.3).

Studies 28 and 35 train with a plain loss: match the teacher's path. A reader can say that the
reduced form was never trained with the loss of a real method. Here four forms are trained with
latent consistency distillation, as in the diffusers LCM-LoRA training script with the settings
of its example (study 15 describes the loss and holds its pieces): a guided teacher, the base
model, takes one DDIM solver step from timestep t+k to t (50 solver steps, guidance scale drawn
from 5 to 15); the student predicts the clean latent at t+k, and its target is its own answer,
without gradient, at t (LCM's boundary scalings, pseudo-Huber loss, no averaged copy of the
weights, as in the LoRA script).

  lora      rank 64 on the 278 layers LCM-LoRA changes
  centred   the same, with the coefficient's mean over positions removed before it is used: this
            LoRA cannot add a constant at any layer
  bias      one vector per layer, added to the layer's output at every timestep: only a constant
  bias_t    one vector per layer for each of four ranges of the timestep, one around each of the
            four timesteps the sampler visits

All four see the same photos in the same order with the same noise, timesteps and guidance
scales. The teacher is the same network with the trained part switched off.

The two LoRAs train at the script's learning rate (1e-4). For the two kinds of bias the rate is
searched, since a bias that came out below the LoRA at a rate nobody searched could not be read:
three values around study 28's rate, 200 updates each from the same start on the same first
examples, and the one with the lowest mean loss over the last 50 of those updates is trained in
full from the start again. Every variant is kept along the way at set update counts, as study 35
keeps its LoRAs: a LoRA as its top four directions per layer with every singular value, a bias
as it is. The kept biases after 300 and 1,000 updates are also sampled, to see whether a bias is
still gaining when training stops.

    python scripts/study/s50_consistency_training.py train [variant ...]
        COCO photos from item 10,000 on with their captions (S50_FIRST sets another start).
        S50_UPDATES (3,000) updates of S50_BATCH (12) photos each, as in the script's example.
        A LoRA is stored factorized like the public adapters (runs/study/factors_lcd_<variant>.pt),
        the vectors as they are (vectors_lcd_<variant>.pt), what was kept along the way in
        snapshots_lcd_<variant>.pt. The search and the loss curves go into the result file.
    python scripts/study/s50_consistency_training.py images [n_captions] [block]
        First COCO captions of study 7, same seeds, LCM's sampler, 4 steps, no guidance:
          lcdlora_full, lcdlora_rank1     the trained LoRA and its top direction per layer
          lcdctr_full                     the centred LoRA
          lcdbias_full, lcdbiast_full     the trained vectors
          lcdbias_at300, lcdbias_at1000   the vectors as they were after 300 and 1,000 updates
          lcdbiast_at300, lcdbiast_at1000
        The base model with that sampler and the public LCM-LoRA are study 7's.
    python scripts/study/s7_score.py --no-fid --lcd --pruned
    python scripts/study/s50_consistency_training.py table
        PickScore of every arm and its gain over the base model; the vectors against the LoRA
        (the plan's rule: within 0.15 points); the centred LoRA against the plain one; the
        trained LoRA against the public one; the vectors at the end against 1,000 updates and at
        1,000 against 300. From the weights: how much of the trained LoRA is its top direction,
        its agreement with the public adapters and with what they share, and the same along the
        way (the top direction's share, its agreement with the finished LoRA's and with the
        shared one); for the vectors, their size and direction along the way against the end.

WSP_SMOKE=1 is a quick pass through every code path (4 photos, 2 updates, a search of 1 update
per rate, kept after 1 and 2 updates, the arm kept after 1 update), with files of its own. The
training loop, the search, the kept files, the arms of the kept vectors and the table were tried
on a small stand-in network and on made-up scores on the CPU; nothing of this setting could be
tried on the real model where it was written.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from adapters import factorize, load_factors, rank1  # noqa: E402
from s3_mechanism import shaped  # noqa: E402

from wspd import config  # noqa: E402

STUDY = config.RUNS / "study"
FEATS = STUDY / "quality_features"  # study 22's folder of per-image scores, here so that a test can move it
SMOKE = "_smoke" if os.environ.get("WSP_SMOKE") else ""
ROOT = STUDY / f"quality_lcd{SMOKE}"
TAG = "lcdsmoke" if SMOKE else "lcd"
RESULT = (STUDY if SMOKE else config.RESULTS / "study") / f"s50_consistency_training{SMOKE}.json"
FIRST = int(os.environ.get("S50_FIRST", 10_000))  # training photos from here on: items below 10,000 are evaluation and held out
N_TRAIN = 4 if SMOKE else int(os.environ.get("S50_TRAIN", 4000))
UPDATES = 2 if SMOKE else int(os.environ.get("S50_UPDATES", 3000))
BATCH = 2 if SMOKE else int(os.environ.get("S50_BATCH", 12))
LOSS = os.environ.get("S50_LOSS", "huber")  # "l2" is the script's default, "huber" its example's
HUBER_C, CLIP = 0.001, 1.0
N_SOLVER, W_MIN, W_MAX, SCALING, SIGMA_DATA = 50, 5.0, 15.0, 10.0, 0.5  # as in study 15
TOPK = 1000 // N_SOLVER
RANK = 64
EDGES = (879, 629, 379)  # between the sampler's four timesteps 999, 759, 499 and 259
# variant -> (kind, centred or number of timestep ranges, learning rate or None where it is searched, the name of its arms)
VARIANTS = {"lora": ("lora", False, 1e-4, "lcdlora"), "centred": ("lora", True, 1e-4, "lcdctr"), "bias": ("vector", 1, None, "lcdbias"), "bias_t": ("vector", 4, None, "lcdbiast")}
LRS = (1e-4, 3e-4, 1e-3)  # rates tried for the vectors, around study 28's 3e-4, in rising order
SEARCH = 1 if SMOKE else 200  # updates of each rate tried
TAIL = 50  # the last updates of a search whose mean loss chooses the rate
SNAPSHOTS = (1, 2) if SMOKE else (25, 50, 100, 200, 300, 400, 800, 1000, 1600, 2400)  # updates after which the trained part is kept
KEPT = 4  # directions per layer a kept LoRA holds (all singular values are kept)
AT = (1,) if SMOKE else (300, 1000)  # kept vectors that are also sampled; each must be in SNAPSHOTS
RULE = 0.15
assert set(AT) <= set(SNAPSHOTS) and list(LRS) == sorted(LRS)


def stored(variant: str) -> Path:
    return STUDY / f"{'factors' if VARIANTS[variant][0] == 'lora' else 'vectors'}_lcd_{variant}{SMOKE}.pt"


def snapshots(variant: str) -> Path:
    return STUDY / f"snapshots_lcd_{variant}{SMOKE}.pt"


def which(t: int, ranges: int) -> int:
    """The timestep range a vector belongs to: 0 for the first sampling step's, 3 for the last's."""
    return 0 if ranges == 1 else sum(t <= e for e in EDGES)


def boundary(t: int) -> tuple[float, float]:
    """LCM's skip and output scalings, which make the prediction the input itself at t = 0."""
    s = SCALING * t
    return SIGMA_DATA**2 / (s**2 + SIGMA_DATA**2), s / (s**2 + SIGMA_DATA**2) ** 0.5


def clean(eps, z, a):
    return (z - (1 - a).sqrt() * eps) / a.sqrt()


def predict(b, z, t: int, a, cond):
    """The consistency function: the clean latent the network implies, inside the boundary scalings."""
    c_skip, c_out = boundary(t)
    return c_skip * z + c_out * clean(b.unet(z, t, encoder_hidden_states=cond).sample, z, a)


def vector_hooks(b, vectors: dict, state: dict, switch: dict | None = None) -> list:
    """Hooks that add vectors[layer][state["range"]] to each layer's output, while the switch is on."""
    handles = []
    for n, v in vectors.items():
        module = b.unet.get_submodule(n)

        def run(m, args, out, v=v):
            if switch is not None and not switch["on"]:
                return None
            return out + shaped(m, v[state["range"]]).to(out.dtype)

        handles.append(module.register_forward_hook(run))
    return handles


def draws(n_photos: int, seed: int = 0):
    """The photo, solver index, noise seed and guidance scale of every example, the same for all
    variants and for every rate of the search: UPDATES x BATCH rows."""
    rng = np.random.default_rng(seed)
    total = UPDATES * BATCH
    return np.stack([rng.integers(0, n_photos, total), rng.integers(0, N_SOLVER, total), rng.integers(0, 2**31 - 1, total)], 1), W_MIN + (W_MAX - W_MIN) * rng.random(total)


def example_loss(b, data, row, w: float, switch: dict, state: dict, ranges: int):
    """The loss of one example, with gradient through the student's pass only."""
    device = b.device
    photo, index, noise_seed = (int(x) for x in row)
    t_start = (index + 1) * TOPK - 1
    t = max(t_start - TOPK, 0)
    a_start, a = data.alphas[t_start], data.alphas[t]
    latent, cond = data.latents[photo].to(device), data.conds[photo].to(device)
    noise = torch.randn(latent.shape, generator=torch.Generator().manual_seed(noise_seed)).to(device)
    z = a_start.sqrt() * latent + (1 - a_start).sqrt() * noise
    with torch.no_grad():
        switch["on"] = False  # the teacher is the base model: one guided DDIM solver step
        eps_c = b.unet(z, t_start, encoder_hidden_states=cond).sample
        eps_u = b.unet(z, t_start, encoder_hidden_states=b.empty).sample
        x0 = clean(eps_c, z, a_start) + w * (clean(eps_c, z, a_start) - clean(eps_u, z, a_start))
        z_prev = a.sqrt() * x0 + (1 - a).sqrt() * (eps_c + w * (eps_c - eps_u))
        switch["on"] = True  # the target is the network being trained, without gradient
        state["range"] = which(t, ranges)
        target = predict(b, z_prev, t, a, cond)
    state["range"] = which(t_start, ranges)
    with torch.enable_grad():
        d = predict(b, z, t_start, a_start, cond) - target
        return (d.pow(2) + HUBER_C**2).sqrt().mean() - HUBER_C if LOSS == "huber" else d.pow(2).mean()


def fit(b, data, variant: str, layers: list, lr: float, updates: int, keep: tuple = (), search: bool = False) -> dict:
    """Trains one variant from its start for `updates` updates at the rate `lr`, on the first rows of
    draws(). Returns what is stored for it, its loss per update and what was kept after each count
    in `keep`. In a search a loss that is not finite ends the run, and the rate is out; otherwise it
    stops the study."""
    kind, option, _, _ = VARIANTS[variant]
    assert updates <= UPDATES, (updates, UPDATES)
    device = b.device
    mods = {n: b.unet.get_submodule(n) for n in layers}
    switch, state = {"on": True}, {"range": 0}
    gen = torch.Generator().manual_seed(0)
    if kind == "lora":
        from s35_same_recipe import factors_of, lora_hooks  # here: that study loads more than this one needs

        down = {n: torch.empty(RANK, *mods[n].weight.shape[1:]) for n in layers}
        for n in layers:  # the usual LoRA start, as in study 35: down uniform within 1 / sqrt(fan-in), up zero
            down[n].copy_((torch.rand(down[n].shape, generator=gen) * 2 - 1) / math.sqrt(down[n][0].numel()))
        down = {n: v.to(device).requires_grad_(True) for n, v in down.items()}
        up = {n: torch.zeros(mods[n].weight.shape[0], RANK, device=device, requires_grad=True) for n in layers}
        params, ranges = [*down.values(), *up.values()], 1
        handles = lora_hooks(b, down, up, bool(option), switch)
        # Study 35's form: the top directions and every singular value, so that the share of the top one can be read.
        snap = lambda: {n: (lambda u, s, vh: (u[:, :KEPT].half(), s.half(), vh[:KEPT].half()))(*factors_of(up[n].detach().cpu(), down[n].detach().cpu())) for n in layers}  # noqa: E731
    else:
        ranges = int(option)
        vectors = {n: torch.zeros(ranges, mods[n].weight.shape[0], device=device, requires_grad=True) for n in layers}
        params = list(vectors.values())
        handles = vector_hooks(b, vectors, state, switch)
        snap = lambda: {n: v.detach().cpu().clone() for n, v in vectors.items()}  # noqa: E731
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    rows, scales = draws(len(data.latents))
    label = f"{variant} at rate {lr:g}" if search else f"{variant:8s}"
    curve, kept, t0 = [], {}, time.time()
    try:
        for update in range(updates):
            opt.zero_grad()
            total = 0.0
            for k in range(update * BATCH, (update + 1) * BATCH):
                with torch.enable_grad():  # the division too: the studies run with gradients switched off
                    loss = example_loss(b, data, rows[k], float(scales[k]), switch, state, ranges) / BATCH
                    loss.backward()  # gradients add up over the batch
                total += float(loss)
            curve.append(total)
            if not math.isfinite(total):
                if search:
                    print(f"{label}: the loss is not finite at update {update + 1}; this rate is out", flush=True)
                    break
                raise RuntimeError(f"{variant}: the loss is not finite at update {update + 1}")
            torch.nn.utils.clip_grad_norm_(params, CLIP)
            opt.step()
            if update + 1 in keep:
                kept[update + 1] = snap()
            if (update + 1) % 50 == 0 or update + 1 == updates:
                print(f"{label} update {update + 1:5d}/{updates} | loss {np.mean(curve[-50:]):.5f} | {time.time() - t0:6.0f} s", flush=True)
    finally:
        for h in handles:
            h.remove()
    if kind == "lora":
        out = {n: tuple(t.half() for t in factorize(up[n].detach().cpu(), down[n].detach().cpu(), 1.0)) for n in layers}
    else:
        out = {n: v.detach().cpu() for n, v in vectors.items()}
    return {"stored": out, "curve": curve, "kept": kept, "seconds": time.time() - t0, "parameters": int(sum(p.numel() for p in params))}


def train(b, data, variant: str, layers: list) -> dict:
    """Trains one variant and returns what is stored for it, its loss curve, what was kept along the
    way, the rate and the search for it (empty for the LoRAs, whose rate is fixed)."""
    lr, search, curves, t0 = VARIANTS[variant][2], {}, {}, time.time()
    n = min(SEARCH, UPDATES)
    if lr is None:
        for a in LRS:  # every rate from the same start on the same examples: the losses are paired
            got = fit(b, data, variant, layers, a, n, search=True)
            tail = float(np.mean(got["curve"][-TAIL:]))
            search[f"{a:g}"] = tail if len(got["curve"]) == n and math.isfinite(tail) else None
            curves[f"{a:g}"] = got["curve"]
            print(f"{variant:8s} rate {a:g} | mean loss of the last {min(TAIL, n)} of {n} updates {tail:.5f}", flush=True)
        good = [a for a in LRS if search[f"{a:g}"] is not None]
        if not good:
            raise RuntimeError(f"{variant}: no rate of {LRS} kept the loss finite")
        lr = min(good, key=lambda a: search[f"{a:g}"])
        print(f"{variant:8s} rate chosen: {lr:g}" + (" (at an end of the rates tried)" if lr in (LRS[0], LRS[-1]) else ""), flush=True)
    got = fit(b, data, variant, layers, lr, UPDATES, keep=tuple(c for c in SNAPSHOTS if c <= UPDATES))
    got.update(lr=lr, search=search, search_curves=curves, search_updates=n if search else 0, at_end=bool(search) and lr in (LRS[0], LRS[-1]), search_seconds=time.time() - t0 - got["seconds"])
    return got


def photos(b):
    """Photo latents and encoded captions for training, through study 15's class (its cache)."""
    import s15_loss_gradient as S15

    S15.FIRST = FIRST  # study 15's class reads its first photo from here
    d = S15.Data(N_TRAIN)
    d.conds = [b.encode(it["caption"]).cpu() for it in d.items]
    return d


def save(file: Path, what) -> None:
    part = file.with_name(f"{file.name}.part{os.getpid()}")
    torch.save(what, part)
    os.replace(part, file)


def train_all(variants: list) -> None:
    from s14_gradient import model

    b = model()
    b.unet.requires_grad_(False)
    if not torch.cuda.is_available():
        # A backward pass through all 278 layers keeps more than the 11 GB the laptop's GPU is capped
        # at. With checkpointing each block is run again on the way back: the same gradients for more time.
        b.unet.enable_gradient_checkpointing()
    layers, data = sorted(load_factors("lcm")), None
    for variant in variants:
        if stored(variant).exists():
            print(f"{variant}: already trained", flush=True)
            continue
        data = data or photos(b)
        got = train(b, data, variant, layers)
        save(snapshots(variant), got["kept"])
        save(stored(variant), got["stored"])  # last: its existence means the variant is trained
        results = json.loads(RESULT.read_text()) if RESULT.exists() else {}
        every, coarse = max(1, UPDATES // 60), max(1, (got["search_updates"] or 1) // 20)
        results.setdefault("training", {})[variant] = {
            "kind": VARIANTS[variant][0], "learning_rate": got["lr"], "lr_searched": bool(got["search"]), "lr_search": got["search"], "lr_search_updates": got["search_updates"], "lr_at_end": got["at_end"],
            # A rate whose loss blew up has a curve ending in NaN, which json.dumps would write as bare NaN (not JSON): null instead.
            "lr_search_curves": {a: [x if math.isfinite(x) else None for x in (float(np.mean(c[i : i + coarse])) for i in range(0, len(c), coarse))] for a, c in got["search_curves"].items()}, "search_seconds": got["search_seconds"],
            "photos": N_TRAIN, "first_photo": FIRST, "updates": UPDATES, "batch": BATCH, "loss": LOSS, "kept_at": sorted(got["kept"]),
            "parameters": got["parameters"], "seconds": got["seconds"], "loss_first": float(np.mean(got["curve"][:every])), "loss_last": float(np.mean(got["curve"][-every:])),
            "loss_curve": [float(np.mean(got["curve"][i : i + every])) for i in range(0, UPDATES, every)],
        }
        RESULT.write_text(json.dumps(results, indent=1))
        print(f"{variant:8s} done at rate {got['lr']:g} | loss {results['training'][variant]['loss_first']:.5f} -> {results['training'][variant]['loss_last']:.5f} | {got['seconds']:6.0f} s", flush=True)


def load_lora(variant: str) -> dict:
    return {n: tuple(t.float() for t in parts) for n, parts in torch.load(stored(variant)).items()}


def arms_of(b, state: dict) -> dict:
    """The arms of whatever is stored, as run_arms takes them: name -> (what draw() is handed,
    weight change, hooks). A vector arm hands draw() the function that sets its timestep range."""
    from s35_same_recipe import lora_hooks  # here: that study loads more than this one needs

    device, arms = b.device, {}
    for variant, (kind, option, _, name) in VARIANTS.items():
        if not stored(variant).exists():
            continue
        if kind == "vector":
            steps = lambda step, ranges=int(option): state.update(range=min(step, ranges - 1))  # noqa: E731
            kept = torch.load(snapshots(variant)) if snapshots(variant).exists() else {}
            for arm, vectors in ((f"{name}_full", torch.load(stored(variant))), *((f"{name}_at{c}", kept[c]) for c in AT if c in kept)):
                vectors = {k: v.float().to(device) for k, v in vectors.items()}
                arms[arm] = (steps, None, lambda vectors=vectors: vector_hooks(b, vectors, state))
            continue
        f = load_lora(variant)
        if option:  # centred: not a change of the weights, so it runs as hooks
            def hooks(f=f):
                down = {k: vh.view(len(s), *b.unet.get_submodule(k).weight.shape[1:]).to(device) for k, (u, s, vh) in f.items()}
                return lora_hooks(b, down, {k: (u * s).to(device) for k, (u, s, vh) in f.items()}, True)

            arms[f"{name}_full"] = (None, None, hooks)
        else:
            arms[f"{name}_full"] = (None, f, None)
            arms[f"{name}_rank1"] = (None, rank1(f), None)
    return arms


def images(n: int, block: int) -> None:
    from s7_quality import coco_items
    from s12_ablation import sample
    from s14_gradient import model
    from s22_necessity import link_references, run_arms

    b = model()
    arms = arms_of(b, {"range": 0})
    if not SMOKE:
        link_references(ROOT, TAG, ["none_lcm", "lcm_full"], n)

    def draw(item: dict, before) -> np.ndarray:
        return sample(b, item, "lcm", before=before)

    draw.bench = b
    run_arms(ROOT, TAG, coco_items(n), arms, block, draw)


def top_cos(f: dict, other: dict) -> float:
    """|cosine| of two LoRAs' top output directions, over the layers both change, weighted by the
    product of their sizes (study 35's reading)."""
    common = [n for n in f if n in other]
    w = {n: float(f[n][1].norm() * other[n][1].norm()) for n in common}
    return sum(abs(float(f[n][0][:, 0] @ other[n][0][:, 0])) * w[n] for n in common) / max(sum(w.values()), 1e-30)


def during_lora(kept: dict, final: dict, shared: dict) -> dict:
    """A LoRA along the way, per count of updates: its energy, its top direction's share of it, and
    that direction's agreement with the finished LoRA's and with the public adapters' shared one."""
    out = {}
    for count, parts in sorted(kept.items()):
        f = {n: tuple(t.float() for t in p) for n, p in parts.items()}
        top, total = sum(float(s[0] ** 2) for _, s, _ in f.values()), sum(float(s.pow(2).sum()) for _, s, _ in f.values())
        out[str(count)] = {"energy": total, "top_direction_share": top / max(total, 1e-30), "cos_with_finished": top_cos(f, final), "cos_with_shared_direction": top_cos(f, shared)}
    return out


def during_vectors(kept: dict, final: dict) -> dict:
    """The vectors along the way, per count of updates: their size, as a share of the finished
    vectors' size, and their cosine with the finished vectors (all layers and ranges as one vector)."""
    flat = lambda v: torch.cat([v[n].double().flatten() for n in sorted(final)])  # noqa: E731
    end = flat(final)
    out = {}
    for count, v in sorted(kept.items()):
        x = flat(v)
        out[str(count)] = {"size": float(x.norm()), "size_share_of_finished": float(x.norm() / end.norm().clamp_min(1e-30)), "cos_with_finished": float(x @ end / (x.norm() * end.norm()).clamp_min(1e-30))}
    return out


def table() -> None:
    from wspd.metrics import paired_bootstrap

    results = json.loads(RESULT.read_text()) if RESULT.exists() else {}
    have = {p.stem.split("__")[1]: p for p in FEATS.glob(f"{TAG}_pick__*.npy")}
    names = {v: VARIANTS[v][3] for v in VARIANTS}
    arms = [a for a in have if a.split("_")[0] in names.values() or a in ("none_lcm", "lcm_full")]
    if arms:
        n = min(len(np.load(have[a], mmap_mode="r")) for a in arms)
        pick = {a: np.load(have[a])[:n] for a in arms}
        results["captions"], results["arms"], results["comparisons"] = n, {}, {}
        floor = pick.get("none_lcm")
        for a in sorted(pick):
            results["arms"][a] = r = {"pick": float(pick[a].mean())}
            if floor is not None and a != "none_lcm":
                r["gain"] = paired_bootstrap(pick[a] - floor)
            print(f"  {a:16s} pick {r['pick']:.2f}" + (f" | gain {r['gain']['mean']:+.2f} [{r['gain']['lo']:+.2f}, {r['gain']['hi']:+.2f}]" if "gain" in r else ""), flush=True)
        pairs = [("lcdbias_full", "lcdlora_full"), ("lcdbiast_full", "lcdlora_full"), ("lcdctr_full", "lcdlora_full"), ("lcdlora_rank1", "lcdlora_full"), ("lcdlora_full", "lcm_full"), ("lcdbiast_full", "lcdbias_full")]
        for name in ("lcdbias", "lcdbiast"):  # is a bias still gaining when training stops?
            pairs += [(f"{name}_full", f"{name}_at{AT[-1]}")] + [(f"{name}_at{c}", f"{name}_at{p}") for p, c in zip(AT, AT[1:])]
        for a, c in pairs:
            if a in pick and c in pick:
                results["comparisons"][f"{a}_minus_{c}"] = d = paired_bootstrap(pick[a] - pick[c])
                print(f"  {a} minus {c}: {d['mean']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]", flush=True)
        best = [results["comparisons"][k] for k in ("lcdbias_full_minus_lcdlora_full", "lcdbiast_full_minus_lcdlora_full") if k in results["comparisons"]]
        if best:
            results["rule"] = {"within": RULE, "holds": bool(max(d["lo"] for d in best) > -RULE)}
            print(f"  the plan's rule, a trained bias within {RULE} points of the trained LoRA: {'holds' if results['rule']['holds'] else 'does not hold'}", flush=True)
    for v, r in results.get("training", {}).items():
        if r.get("lr_searched"):
            print(f"  {v}: rate {r['learning_rate']:g} chosen from " + ", ".join(f"{a} ({x:.5f})" if x is not None else f"{a} (not finite)" for a, x in r["lr_search"].items()) + (" | at an end of the rates tried" if r["lr_at_end"] else ""), flush=True)
    during = {}
    for variant in ("bias", "bias_t"):  # the vectors along the way, against where they ended
        if stored(variant).exists() and snapshots(variant).exists():
            during[variant] = during_vectors(torch.load(snapshots(variant)), torch.load(stored(variant)))
            print(f"  {variant} along the way (updates: size as a share of the end, cosine with the end): " + ", ".join(f"{c}: {100 * r['size_share_of_finished']:.0f}%, {r['cos_with_finished']:.3f}" for c, r in during[variant].items()), flush=True)
    # From the weights: is a LoRA trained with the method's own loss one direction, and the public one?
    if any(stored(v).exists() for v in ("lora", "centred")):
        from s1_weights import compare, profile
        from s2_function import HOSTS, consensus

        public = {h: load_factors(h) for h in HOSTS}
        shared = consensus([public[h] for h in HOSTS], public["lcm"])
        results["weights"] = {}
        for variant in ("lora", "centred"):
            if not stored(variant).exists():
                continue
            f = load_lora(variant)
            # The centred LoRA cannot change a layer whose input has no positions (the time-embedding
            # projections): its change there is exactly zero and has no top direction. Such layers are
            # left out of what follows, and counted.
            unchanged = {n for n, (_, s, _) in f.items() if float(s.pow(2).sum()) == 0}
            f = {n: parts for n, parts in f.items() if n not in unchanged}
            p = profile(f)
            results["weights"][variant] = r = {"top1_energy_share": p["top1_energy_share"], "top1_share_median_layer": p["top1_share_median_layer"], "with": {}}
            if unchanged:
                per = [float(s[0] ** 2 / s.pow(2).sum()) for _, s, _ in f.values()]  # study 35 counts a layer without a change as a share of zero
                r.update(layers=len(f), layers_without_change=len(unchanged), top1_share_median_all_layers=float(np.median(per + [0.0] * len(unchanged))))
                print(f"  {variant}: {len(unchanged)} of {len(f) + len(unchanged)} layers carry no change and are left out of its weights' reading (with them counted as zero the median layer's share is {100 * r['top1_share_median_all_layers']:.0f}%)", flush=True)
            for other, g in {**public, "shared direction": shared}.items():
                c = compare(f, g)
                r["with"][other] = {k: c[k] for k in ("layers", "out_cos_weighted", "mismatched_out_cos_weighted", "delta_cos_global", "same_sign_share")}
            print(f"  {variant}: top direction holds {100 * r['top1_energy_share']:.0f}% of the energy (median layer {100 * r['top1_share_median_layer']:.0f}%) | top output directions with: " + ", ".join(f"{k} {v['out_cos_weighted']:.3f}" for k, v in r["with"].items()), flush=True)
            if snapshots(variant).exists():
                during[variant] = during_lora(torch.load(snapshots(variant)), f, shared)
                print(f"  {variant} along the way (updates: top direction's share, |cosine| with the finished one's, with the shared one): " + ", ".join(f"{c}: {100 * x['top_direction_share']:.0f}%, {x['cos_with_finished']:.3f}, {x['cos_with_shared_direction']:.3f}" for c, x in during[variant].items()), flush=True)
    if during:
        results["during_training"] = during
    RESULT.write_text(json.dumps(results, indent=1))


def main() -> None:
    from wspd.store import device_lock

    mode = sys.argv[1] if len(sys.argv) > 1 else "table"
    if mode == "table":
        table()
        return
    with device_lock():
        if mode == "train":
            train_all(sys.argv[2:] or list(VARIANTS))
        else:
            assert mode == "images", mode
            rest = [a for a in sys.argv[2:] if a.isdigit()]
            images(int(rest[0]) if rest else 500, int(rest[1]) if len(rest) > 1 else 50)


if __name__ == "__main__":
    main()
