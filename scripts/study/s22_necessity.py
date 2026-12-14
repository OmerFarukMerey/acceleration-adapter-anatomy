"""Study 22: is the constant part of an adapter needed, or only enough?

A change of rank r adds `U (s * (V x))` to a layer's output. Study 7 kept the mean of the
coefficient `V x` (a fixed vector per layer) and dropped the rest, and the images stayed as good.
That shows the mean is enough. Here the two parts are separated exactly and each is run alone:
  the bias       per layer and step, the mean of `V x` over prompts and positions, times `U s`
  the remainder  the adapter with that mean subtracted from the layer's output
In the key and value layers of cross-attention, whose input is the prompt's 77 token embeddings,
the mean is taken separately for the start token and for the other 76 (study 17).

Subtracting the bias changes what the later layers and steps receive, so the mean that is left
in the remainder is measured again on the remainder's own sampling path and subtracted, a few
rounds over, until it stops moving. All means come from the 16 development prompts.

    python scripts/study/s22_necessity.py fit
        Measures the means per host, for its top direction and for all ranks, and how much mean
        is left on 32 COCO captions that are used nowhere else. Into runs/study/means_<host>.pt
        and results/study/s22_necessity.json.

    python scripts/study/s22_necessity.py images [n_captions] [block] [--hosts lcm,tcd]
        Images for the first COCO captions of study 7, same seeds, 4 steps without guidance:
          <host>_b1      the bias of the top direction on the base weights
          <host>_nc1     the top direction with its bias subtracted
          <host>_b64     the bias of the whole adapter
          <host>_nc64    the whole adapter with its bias subtracted
          <host>_nc64on  the whole adapter with the bias of <host>_b64 subtracted: the mean measured
                         once with the adapter running, not again on the remainder's own path
          <host>_bloo    the mean of the other four methods' biases (of all ranks, each read on its own
                         sampling path) on the base weights: nothing of the host but its sampler,
                         and no number chosen for it
        and three controls on study 7's two-constant form, on the base weights:
          <host>_flip2   every constant with its sign flipped
          <host>_rand2   a random unit direction per layer in place of the adapter's, same size
          <host>_shuf2   every layer gets the constant of another layer of the same shape
        The full adapter, its top direction, the constants and the base model are linked from
        study 7. An image whose score is already cached is not made again, so the images can be
        deleted after scoring.

    python scripts/study/s7_score.py --no-fid --necessity --pruned
    python scripts/study/s22_necessity.py table

    python scripts/study/s22_necessity.py more [n_captions] [block] [--hosts lcm,tcd]
        Three arms on more captions, in a folder and feature tag of their own (necessity500):
          <host>_b64 and <host>_bloo   as above; their scores of the first captions are copied
          <host>_nc64s                 the whole adapter with its bias subtracted, the mean measured
                                       again until a round moves it by less than 1% of its size
                                       (<host>_nc64 stops after three rounds)
    python scripts/study/s7_score.py --no-fid --necessity500 --pruned

    python scripts/study/s22_necessity.py seed [n_captions] [block] [--hosts lcm,tcd]
        The same three arms with a second noise seed (study 7's seed 1: the caption's image id plus
        1,000,000), with the base model and the full adapters made here for that seed.
    python scripts/study/s7_score.py --no-fid --necessityseed1 --pruned
"""
from __future__ import annotations

import json
import os
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from adapters import ADAPTERS, bench, load_factors, rank1  # noqa: E402
from s3_mechanism import shaped  # noqa: E402
from s7_quality import ROOT as QUALITY  # noqa: E402
from s7_quality import STEPS, coco_items, token_constants  # noqa: E402
from s12_ablation import sample  # noqa: E402

from wspd import config  # noqa: E402
from wspd.metrics import paired_bootstrap  # noqa: E402
from wspd.splits import dev_items  # noqa: E402
from wspd.store import claim, device_lock  # noqa: E402

HOSTS = ["lcm", "tcd", "pcm", "hyper4", "flash"]
STUDY = config.RUNS / "study"
FEATS = STUDY / "quality_features"
ROOT = STUDY / "quality_necessity"
TAG = "necessity"
RESULT = config.RESULTS / "study" / "s22_necessity.json"
ROUNDS = 3  # times the remainder's own mean is measured and subtracted again
HELD = (10_000, 32)  # COCO captions used only to check how much mean is left: 32 from item 10,000 on
READ = (10_000, 64)  # COCO captions that a mean is read from, as study 40 does: 64 from item 10,000 on
REFERENCES = ("full", "rank1", "const", "const_step")
ROOT500, TAG500 = STUDY / "quality_necessity500", "necessity500"  # the key arms on more captions
KEY = ("b64", "nc64s", "bloo")
SEED_ROOT, SEED_TAG, SEED_OFFSET = STUDY / "quality_necessityseed1", "necessityseed1", 1_000_000  # the noise seed that study 7 calls seed 1
SETTLED, MAX_ROUNDS = 0.01, 12  # for <host>_nc64s: rounds go on until one moves the mean by less than 1% of its size
VARIANTS = ("rank1", "const_step", "const", "const2", "b1", "nc1", "b64", "nc64", "nc64on", "bloo", "flip2", "rand2", "shuf2")


def read_items() -> list:
    """The captions a mean is read from. The 16 development prompts understate what an adapter keeps without its bias."""
    return coco_items(READ[0] + READ[1])[READ[0] :]


def reads_prompt(name: str) -> bool:
    return name.endswith(("attn2.to_k", "attn2.to_v"))


def measure(b, parts: dict, minus: dict | None, items: list, run, steps: int = STEPS, check: bool = False, install: bool = True) -> dict:
    """Mean of the coefficient V x per layer and step with `parts` installed and, if given, the
    bias `minus` subtracted from every layer's output. Per layer a tensor steps x r, or
    steps x 2 x r where the layer reads the prompt (start token, other tokens).
    run(item, before) samples one image and calls before(step) ahead of each step's network calls;
    with guidance a step has two calls and the mean is taken over both. With install=False the
    coefficient is read on the base model's own path: the weights stay as they are."""
    device = b.device
    mods = {n: b.unet.get_submodule(n) for n in parts}
    state = {"step": 0, "first": check}
    total = {n: torch.zeros(steps, *((2,) if reads_prompt(n) else ()), len(parts[n][1]), dtype=torch.float64) for n in parts}
    calls = {n: torch.zeros(steps, dtype=torch.float64) for n in parts}
    worst = [0.0]

    def record(n):
        u, s, vh = (t.to(device) for t in parts[n])
        mod = mods[n]
        v = vh.view(len(s), *mod.weight.shape[1:]) if isinstance(mod, torch.nn.Conv2d) else vh

        def hook(module, args, output):
            x = args[0]
            if isinstance(module, torch.nn.Conv2d):
                c = F.conv2d(x, v, stride=module.stride, padding=module.padding).mean((0, 2, 3))
            else:
                c = F.linear(x, v)
                c = torch.stack([c[:, 0].mean(0), c[:, 1:].mean((0, 1))]) if reads_prompt(n) else c.flatten(0, -2).mean(0)
            total[n][state["step"]] += c.cpu().double()
            calls[n][state["step"]] += 1
            if state["first"] and not reads_prompt(n):
                # The same mean from the dense change, once per layer: guards the shapes and strides.
                # Both sides are computed again here in full float32. TF32 (on by default for cuDNN
                # convolutions) rounds to 10-bit mantissas, and against a small mean (rank 1, a style
                # LoRA) that error alone exceeds the limit. The mean recorded above is not touched.
                tf32 = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
                torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
                try:
                    dense = ((u * s) @ vh).view_as(module.weight)
                    if isinstance(module, torch.nn.Conv2d):
                        exact = F.conv2d(x, v, stride=module.stride, padding=module.padding).mean((0, 2, 3))
                        d = F.conv2d(x, dense, stride=module.stride, padding=module.padding).mean((0, 2, 3))
                    else:
                        exact = F.linear(x, v).flatten(0, -2).mean(0)
                        d = F.linear(x, dense).flatten(0, -2).mean(0)
                finally:
                    torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf32
                worst[0] = max(worst[0], float((d - u @ (s * exact)).norm() / d.norm().clamp_min(1e-12)))
        return hook

    b.install(parts if install else None)
    handles = [m.register_forward_hook(record(n)) for n, m in mods.items()]
    if minus is not None:
        handles += bias_hooks(b, parts, minus, state, sign=-1.0)
    try:
        for it in items:
            run(it, lambda step: state.update(step=step))
            state["first"] = False
    finally:
        for h in handles:
            h.remove()
        b.install(None)
    if check:
        assert worst[0] < 1e-2, f"coefficient path disagrees with the dense change: {worst[0]}"
        print(f"   coefficient path against the dense change, largest relative error {worst[0]:.1e}", flush=True)
    return {n: (t / calls[n].view(-1, *[1] * (t.dim() - 1))).float() for n, t in total.items()}


def bias_hooks(b, parts: dict, mean: dict, state: dict, sign: float = 1.0) -> list:
    """Hooks that add (or with sign -1 subtract) the bias U (s * mean) at every layer and step."""
    device = b.device
    handles = []
    for n, (u, s, _) in parts.items():
        module = b.unet.get_submodule(n)
        vec = (mean[n] * s) @ u.T  # steps x width, or steps x 2 x width
        if reads_prompt(n):
            shifts = [torch.cat([vec[t, :1], vec[t, 1:].expand(76, -1)])[None].to(device) * sign for t in range(len(vec))]
        else:
            shifts = [shaped(module, vec[t].to(device)) * sign for t in range(len(vec))]
        handles.append(module.register_forward_hook(lambda m, a, out, shifts=shifts: out + shifts[state["step"]]))
    return handles


def bias_vectors(parts: dict, mean: dict) -> dict:
    """The bias per layer as vectors: steps x width, or steps x 2 x width where the layer reads the prompt."""
    return {n: (mean[n] * s) @ u.T for n, (u, s, _) in parts.items()}


def vector_hooks(b, vectors: dict, state: dict) -> list:
    """Hooks that add a given vector per layer and step (the form bias_vectors returns)."""
    device = b.device
    handles = []
    for n, vec in vectors.items():
        module = b.unet.get_submodule(n)
        if reads_prompt(n):
            shifts = [torch.cat([vec[t, :1], vec[t, 1:].expand(76, -1)])[None].to(device) for t in range(len(vec))]
        else:
            shifts = [shaped(module, vec[t].to(device)) for t in range(len(vec))]
        handles.append(module.register_forward_hook(lambda m, a, out, shifts=shifts: out + shifts[state["step"]]))
    return handles


def energy(parts: dict, mean: dict, other: dict | None = None) -> float:
    """Summed squared size of the bias over layers and steps (of the difference of two biases if
    `other` is given). U has orthonormal columns, so the size is that of s * mean."""
    out = 0.0
    for n, (_, s, _) in parts.items():
        d = (mean[n] - (other[n] if other else 0)) * s
        sq = d.double().pow(2).sum(-1)  # steps, or steps x 2
        out += float((sq * torch.tensor([1 / 77, 76 / 77], dtype=torch.float64)).sum()) if reads_prompt(n) else float(sq.sum())
    return out


def fit(b, host: str) -> dict:
    cache = STUDY / f"means_{host}.pt"
    if cache.exists():
        return torch.load(cache)
    f = load_factors(host)
    dev = [{"caption": it.prompt, "image_id": it.seed} for it in dev_items(16)]
    held = coco_items(sum(HELD))[HELD[0]:]
    run = lambda it, before: sample(b, it, ADAPTERS[host].sampler, before=before)  # noqa: E731
    out = {}
    for label, parts in (("r1", rank1(f)), ("r64", f)):
        t0 = time.time()
        on = measure(b, parts, None, dev, run, check=True)
        seq, moved = [on], []
        for _ in range(ROUNDS):
            seq.append(measure(b, parts, seq[-1], dev, run))
            moved.append((energy(parts, seq[-1], seq[-2]) / energy(parts, seq[-2])) ** 0.5)
        off = seq[-1]
        left = measure(b, parts, off, held, run)  # what the remainder still averages to on other captions
        on_held = measure(b, parts, None, held, run)
        out[label] = {
            "on": on, "off": off,
            "summary": {
                "moved_per_round": moved,
                "off_against_on": (energy(parts, off, on) / energy(parts, on)) ** 0.5,
                "left_on_other_captions": (energy(parts, left, off) / energy(parts, off)) ** 0.5,
                "on_other_captions_against_on": (energy(parts, on_held, on) / energy(parts, on)) ** 0.5,
            },
        }
        s = out[label]["summary"]
        print(f"{host:7s} {label:3s} | moved per round {', '.join(f'{m:.3f}' for m in moved)} | own-path bias against the running adapter's {s['off_against_on']:.3f} | mean left on {HELD[1]} other captions {s['left_on_other_captions']:.3f} | {time.time() - t0:4.0f} s", flush=True)
    part = cache.with_name(f"{cache.name}.part{os.getpid()}")
    torch.save(out, part)
    os.replace(part, cache)
    return out


def settled(b, host: str) -> dict:
    """The remainder's own mean (all ranks) measured again from fit()'s last round on, until a round
    moves it by less than SETTLED of its size."""
    cache = STUDY / f"means_{host}_settled.pt"
    if cache.exists():
        return torch.load(cache)
    f = load_factors(host)
    dev = [{"caption": it.prompt, "image_id": it.seed} for it in dev_items(16)]
    run = lambda it, before: sample(b, it, ADAPTERS[host].sampler, before=before)  # noqa: E731
    t0 = time.time()
    seq, moved = [fit(b, host)["r64"]["off"]], []
    while len(moved) < MAX_ROUNDS - ROUNDS and (not moved or moved[-1] >= SETTLED):
        seq.append(measure(b, f, seq[-1], dev, run))
        moved.append((energy(f, seq[-1], seq[-2]) / energy(f, seq[-2])) ** 0.5)
    out = {"off": seq[-1], "summary": {"moved_per_round_after_the_third": moved, "against_the_third_round": (energy(f, seq[-1], seq[0]) / energy(f, seq[0])) ** 0.5}}
    print(f"{host:7s} remainder's mean, rounds {ROUNDS + 1} to {ROUNDS + len(moved)}: moved {', '.join(f'{m:.4f}' for m in moved)} | against round {ROUNDS} {out['summary']['against_the_third_round']:.3f} | {time.time() - t0:4.0f} s", flush=True)
    part = cache.with_name(f"{cache.name}.part{os.getpid()}")
    torch.save(out, part)
    os.replace(part, cache)
    results = json.loads(RESULT.read_text()) if RESULT.exists() else {}
    results.setdefault("fit", {}).setdefault(host, {}).setdefault("r64", {})["settled"] = out["summary"]
    RESULT.write_text(json.dumps(results, indent=1))
    return out


def scored(tag: str, arm: str) -> int:
    """How many of an arm's images have a cached PickScore. Those are not made again."""
    path = FEATS / f"{tag}_pick__{arm}.npy"
    return len(np.load(path, mmap_mode="r")) if path.exists() else 0


def link_references(root: Path, tag: str, names: list, n: int, source: Path = QUALITY, source_tag: str = "") -> None:
    """Study 7's images of the reference arms, linked into this study's folder, and the features that
    s7_score.py cached for them copied under this study's tag, so that they are not computed twice."""
    for name in names:
        (root / name).mkdir(parents=True, exist_ok=True)
        for i in range(n):
            link = root / name / f"{i:05d}.png"
            if not link.exists() and not link.is_symlink():
                link.symlink_to(source / name / f"{i:05d}.png")
    for name in [*names, "real"]:
        for kind in ("clip", "pick", "emb", "lpips_full"):
            src, dst = FEATS / f"{source_tag}{kind}__{name}.npy", FEATS / f"{tag}_{kind}__{name}.npy"
            if src.exists() and not dst.exists():
                np.save(dst, np.load(src))


def run_arms(root: Path, tag: str, items: list, arms: dict, block: int, draw) -> None:
    """arms: name -> (key passed to draw, weight change, hook factory or None). Blocks of captions
    across all arms, so a stopped run leaves balanced arms. With WSP_SHARE set, copies of one
    command divide the blocks between them (see wspd.store.claim), as in the studies of the first
    GPU run; the fits a study needs should then be made by one process beforehand."""
    for start in range(0, len(items), block):
        for name, (key, parts, hooks) in arms.items():
            folder = root / name
            folder.mkdir(parents=True, exist_ok=True)
            done = scored(tag, name)
            todo = [(i, it) for i, it in enumerate(items[start : start + block], start) if i >= done and not (folder / f"{i:05d}.png").exists()]
            if not todo or not claim(folder, start):
                continue
            t0 = time.time()
            draw.bench.install(parts)
            handles = hooks() if hooks else []
            try:
                for i, it in todo:
                    part = folder / f"{i:05d}.part"
                    Image.fromarray(draw(it, key)).save(part, format="PNG")
                    os.replace(part, folder / f"{i:05d}.png")
            finally:
                for h in handles:
                    h.remove()
            print(f"block {start:4d} | {name:16s} | {len(todo)} images | {time.time() - t0:5.0f} s", flush=True)
    draw.bench.install(None)


def images(n: int, block: int, hosts: list, root: Path = ROOT, tag: str = TAG, only: tuple | None = None, offset: int = 0) -> None:
    """only: the arms to make, by their ending (all of the first table's arms if None). offset: added
    to every caption's noise seed; study 7 has no laptop image for another seed, so the base model
    and the full adapters are then made here."""
    items = [{**it, "image_id": it["image_id"] + offset} for it in coco_items(n)]
    b = bench()
    device = b.device
    state = {"step": 0}
    track = lambda step: state.update(step=step)  # noqa: E731
    arms, loaded = {}, {}
    # Every method's bias of all ranks as vectors, for the leave-one-out arm.
    every = {k: bias_vectors(load_factors(k), fit(b, k)["r64"]["on"]) for k in HOSTS}
    for h in hosts:
        f = loaded[h] = load_factors(h)
        top = rank1(f)
        m = fit(b, h)
        others = [every[k] for k in HOSTS if k != h]
        loo = {n: torch.stack([v[n] for v in others if n in v]).mean(0) for n in sorted({n for v in others for n in v})}
        arms[f"{h}_bloo"] = (h, None, lambda loo=loo: vector_hooks(b, loo, state))
        arms[f"{h}_b1"] = (h, None, lambda top=top, m=m: bias_hooks(b, top, m["r1"]["on"], state))
        arms[f"{h}_nc1"] = (h, top, lambda top=top, m=m: bias_hooks(b, top, m["r1"]["off"], state, sign=-1.0))
        arms[f"{h}_b64"] = (h, None, lambda f=f, m=m: bias_hooks(b, f, m["r64"]["on"], state))
        arms[f"{h}_nc64"] = (h, f, lambda f=f, m=m: bias_hooks(b, f, m["r64"]["off"], state, sign=-1.0))
        arms[f"{h}_nc64on"] = (h, f, lambda f=f, m=m: bias_hooks(b, f, m["r64"]["on"], state, sign=-1.0))
        if only and "nc64s" in only:
            arms[f"{h}_nc64s"] = (h, f, lambda f=f, off=settled(b, h)["off"]: bias_hooks(b, f, off, state, sign=-1.0))

        # Study 7's two-constant form as (direction, size) per layer; size is a number, or one per token.
        const = {name: float(np.mean(v)) for name, v in torch.load(STUDY / f"constants_{h}.pt").items()}
        by_token = token_constants(b.conds, f, device)
        form = {name: (f[name][0][:, 0], float(f[name][1][0]) * (by_token[name].cpu() if name in by_token else const[name])) for name in f}

        def unit(name: str, width: int) -> torch.Tensor:
            gen = torch.Generator().manual_seed(zlib.crc32(name.encode()))
            return F.normalize(torch.randn(width, generator=gen), dim=0)

        groups: dict = {}
        for name in f:
            groups.setdefault((type(b.unet.get_submodule(name)).__name__, len(form[name][0]), name in by_token), []).append(name)
        donor = {name: g[(i + 1) % len(g)] for g in groups.values() for i, name in enumerate(g)}
        controls = {
            "flip2": {name: (-u, size) for name, (u, size) in form.items()},
            "rand2": {name: (unit(name, len(u)), size) for name, (u, size) in form.items()},
            "shuf2": {name: form[donor[name]] for name in form},
        }

        def constant_hooks(which: dict) -> list:
            handles = []
            for name, (u, size) in which.items():
                module = b.unet.get_submodule(name)
                shift = shaped(module, u.to(device)) * (size.to(device)[None, :, None] if torch.is_tensor(size) else size)
                handles.append(module.register_forward_hook(lambda mod, a, out, shift=shift: out + shift))
            return handles

        for label, which in controls.items():
            arms[f"{h}_{label}"] = (h, None, lambda which=which, make=constant_hooks: make(which))

    if only:
        arms = {name: arm for name, arm in arms.items() if name.rsplit("_", 1)[-1] in only}
    if offset:
        arms.update({f"{h}_full": (h, loaded[h], None) for h in hosts})
        arms.update({f"none_{ADAPTERS[h].sampler}": (h, None, None) for h in hosts})
        link_references(root, tag, [], n)  # only the real photos' cached features
    else:
        refs = [f"{h}_{v}" for h in hosts for v in REFERENCES] + [f"none_{s}" for s in sorted({ADAPTERS[h].sampler for h in hosts})] + ["base4_guided", "ref_base25"]
        link_references(root, tag, refs, n)

    def draw(item: dict, host: str) -> np.ndarray:
        return sample(b, item, ADAPTERS[host].sampler, before=track)

    draw.bench = b
    run_arms(root, tag, items, arms, block, draw)


def images_more(n: int, block: int, hosts: list) -> None:
    """The key arms beyond the first table's captions. They get a folder and a feature tag of their
    own, because the scorer counts a folder's captions by its shortest arm. What the first table
    scored is copied, so only the captions after it are generated for those arms."""
    first = json.loads(RESULT.read_text())["n_captions"]
    for h in hosts:
        for v in KEY:
            for kind in ("clip", "pick", "emb", "lpips_full"):
                src, dst = FEATS / f"{TAG}_{kind}__{h}_{v}.npy", FEATS / f"{TAG500}_{kind}__{h}_{v}.npy"
                if src.exists() and not dst.exists():
                    np.save(dst, np.load(src)[:first])
    images(n, block, hosts, ROOT500, TAG500, KEY)


def kept(x: np.ndarray, floor: np.ndarray, full: np.ndarray, n: int = 5000, seed: int = 0) -> dict:
    """Share of the full adapter's gain over `floor` that an arm keeps, with a bootstrap interval over captions.
    `gain_in_standard_errors` says how far that gain, the share's denominator, is from zero: the analysis plan
    writes no share where it is under 10 (None where the gain has no standard error to measure it by)."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n, len(x)))
    r = (x[idx].mean(1) - floor[idx].mean(1)) / (full[idx].mean(1) - floor[idx].mean(1))
    lo, hi = np.percentile(r, [2.5, 97.5])
    gain = np.asarray(full, dtype=np.float64) - np.asarray(floor, dtype=np.float64)
    se = float(gain.std(ddof=1) / len(gain) ** 0.5) if len(gain) > 1 else 0.0
    room = float(gain.mean() / se) if se > 0 and np.isfinite(se) else None
    return {"share": float((x.mean() - floor.mean()) / (full.mean() - floor.mean())), "lo": float(lo), "hi": float(hi), "gain_in_standard_errors": room}


def safe_kept(x: np.ndarray, floor: np.ndarray, full: np.ndarray, n: int = 5000, seed: int = 0) -> dict | None:
    """Plan-eligible share only. Screen the paired gain before dividing, including in bootstrap draws."""
    x, floor, full = (np.asarray(a, dtype=np.float64) for a in (x, floor, full))
    if x.ndim != 1 or x.shape != floor.shape or x.shape != full.shape:
        raise ValueError("gain shares require matched one-dimensional caption scores")
    if len(x) < 2 or not all(np.isfinite(a).all() for a in (x, floor, full)):
        return None
    gain, retained = full - floor, x - floor
    se = gain.std(ddof=1) / np.sqrt(len(gain))
    if not np.isfinite(se) or se <= 0 or gain.mean() < 10 * se:
        return None
    rng = np.random.default_rng(seed)
    ratios = np.empty(n)
    for start in range(0, n, 256):
        batch = ratios[start : start + 256]
        idx = rng.integers(0, len(x), size=(len(batch), len(x)))
        denom = gain[idx].mean(1)
        if (denom <= 0).any():
            return None
        batch[:] = retained[idx].mean(1) / denom
    lo, hi = np.percentile(ratios, [2.5, 97.5])
    return {"share": float(retained.mean() / gain.mean()), "lo": float(lo), "hi": float(hi), "gain_in_standard_errors": float(gain.mean() / se)}


def share_text(g: dict | None) -> str:
    return "unavailable (weak or invalid gain)" if g is None else f"{100 * g['share']:.1f}% [{100 * g['lo']:.0f}, {100 * g['hi']:.0f}]"


def host_rows(tag: str, h: str, variants: tuple, n: int, start: int = 0) -> dict:
    """The rows of one host on captions `start` to `n - 1` of a feature tag."""
    load = lambda what, arm: np.load(FEATS / f"{tag}_{what}__{arm}.npy")[start:n]  # noqa: E731
    pod = config.ROOT / "runs" / "pod" / "study" / "quality_features"
    floor, full = load("pick", f"none_{ADAPTERS[h].sampler}"), load("pick", f"{h}_full")
    guided = load("pick", "base4_guided") if (FEATS / f"{tag}_pick__base4_guided.npy").exists() else None  # not made for the second seed
    rows = {"none": float(floor.mean()), **({} if guided is None else {"guided_base_4_steps": float(guided.mean())}), "full": float(full.mean()), "arms": {}}
    print(f"\n{h}: no adapter {floor.mean():.2f}" + ("" if guided is None else f" | base with guidance, 4 steps {guided.mean():.2f}") + f" | full {full.mean():.2f}   ({n - start} captions)", flush=True)
    for v in variants:
        arm = f"{h}_{v}"
        path = FEATS / f"{tag}_pick__{arm}.npy"
        if v == "const2":  # scored on the GPU run only; the two machines agree to 0.003 on every shared arm
            path = pod / f"pick__{arm}.npy"
        if not path.exists() or len(np.load(path, mmap_mode="r")) < n:
            continue
        x = np.load(path)[start:n]
        rows["arms"][arm] = r = {"pick": float(x.mean()), "minus_full": paired_bootstrap(x - full), "gain_kept": safe_kept(x, floor, full)}
        if guided is not None:
            r["gain_kept_against_guided_base"] = safe_kept(x, guided, full)
        for what in ("clip", "lpips_full"):
            p = FEATS / f"{tag}_{what}__{arm}.npy"
            if p.exists():
                r[what] = float(np.load(p)[start:n].mean())
        g, d = r["gain_kept"], r["minus_full"]
        print(f"  {arm:18s} pick {r['pick']:.2f} | minus full {d['mean']:+.2f} [{d['lo']:+.2f}, {d['hi']:+.2f}] | gain kept {share_text(g)}" + ("" if guided is None else f" | against the guided base {share_text(r['gain_kept_against_guided_base'])}") + (f" | LPIPS to full {r['lpips_full']:.3f}" if "lpips_full" in r else ""), flush=True)
    return rows


def table() -> None:
    results = json.loads(RESULT.read_text()) if RESULT.exists() else {}
    new = [p for p in sorted(FEATS.glob(f"{TAG}_pick__*.npy")) if p.stem.split("__")[1].rsplit("_", 1)[-1] in VARIANTS[4:]]
    n = min(len(np.load(p)) for p in new)
    results["n_captions"] = n
    results["hosts"] = {h: host_rows(TAG, h, VARIANTS, n) for h in HOSTS if (FEATS / f"{TAG}_pick__{h}_nc64.npy").exists()}
    more = {h: [FEATS / f"{TAG500}_pick__{h}_{v}.npy" for v in KEY] for h in HOSTS}
    more = {h: min(len(np.load(p, mmap_mode="r")) for p in paths) for h, paths in more.items() if all(p.exists() for p in paths)}
    if more:
        m = min(more.values())
        print(f"\nThe key arms on {m} captions", flush=True)
        results["more_captions"] = {"n_captions": m, "hosts": {h: host_rows(TAG500, h, ("rank1", "const_step", "const", "const2", *KEY), m) for h in more}}
        if m > n:  # the captions the first table did not contain, read on their own
            print(f"\nThe same arms on captions {n} to {m - 1} alone", flush=True)
            results["more_captions"]["new_captions"] = {"first": n, "n_captions": m - n, "hosts": {h: host_rows(TAG500, h, ("rank1", "const_step", "const", "const2", *KEY), m, n) for h in more}}
    seed = {h: [FEATS / f"{SEED_TAG}_pick__{h}_{v}.npy" for v in ("full", *KEY)] + [FEATS / f"{SEED_TAG}_pick__none_{ADAPTERS[h].sampler}.npy"] for h in HOSTS}
    seed = {h: min(len(np.load(p, mmap_mode="r")) for p in paths) for h, paths in seed.items() if all(p.exists() for p in paths)}
    if seed:
        m = min(seed.values())
        print(f"\nThe key arms with the second seed, {m} captions", flush=True)
        results["second_seed"] = out = {"n_captions": m, "hosts": {h: host_rows(SEED_TAG, h, KEY, m) for h in seed}, "both_seeds": {}}
        first = lambda h, v: next((np.load(p)[:m] for p in (FEATS / f"{t}_pick__{h}_{v}.npy" for t in (TAG500, TAG)) if p.exists() and len(np.load(p, mmap_mode="r")) >= m), None)  # noqa: E731
        print("\nBoth seeds: PickScore minus the full adapter, the two seeds averaged per caption (in brackets: per seed)", flush=True)
        for h in seed:
            full = [first(h, "full"), np.load(FEATS / f"{SEED_TAG}_pick__{h}_full.npy")[:m]]
            floor = [first("none", ADAPTERS[h].sampler), np.load(FEATS / f"{SEED_TAG}_pick__none_{ADAPTERS[h].sampler}.npy")[:m]]
            for v in KEY:
                x = [first(h, v), np.load(FEATS / f"{SEED_TAG}_pick__{h}_{v}.npy")[:m]]
                if x[0] is None or full[0] is None:
                    continue
                d = [x[k] - full[k] for k in (0, 1)]
                out["both_seeds"][f"{h}_{v}"] = r = {"minus_full": paired_bootstrap((d[0] + d[1]) / 2), "minus_full_per_seed": [float(d[0].mean()), float(d[1].mean())], "pick_per_seed": [float(x[0].mean()), float(x[1].mean())], "full_per_seed": [float(full[0].mean()), float(full[1].mean())]}
                line = f"  {h + '_' + v:14s} {r['minus_full']['mean']:+.3f} [{r['minus_full']['lo']:+.3f}, {r['minus_full']['hi']:+.3f}] ({d[0].mean():+.3f}, {d[1].mean():+.3f})"
                if floor[0] is not None:  # the gain kept with the two seeds averaged per caption
                    r["gain_kept"] = g = safe_kept((x[0] + x[1]) / 2, (floor[0] + floor[1]) / 2, (full[0] + full[1]) / 2)
                    line += f" | gain kept {share_text(g)}"
                print(line, flush=True)
    RESULT.write_text(json.dumps(results, indent=1))


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "fit"
    hosts = sys.argv[sys.argv.index("--hosts") + 1].split(",") if "--hosts" in sys.argv else HOSTS
    if mode == "table":
        table()
        return
    with device_lock():
        if mode == "fit":
            b = bench()
            results = json.loads(RESULT.read_text()) if RESULT.exists() else {}
            results.setdefault("fit", {"rounds": ROUNDS, "dev_prompts": 16, "other_captions": HELD[1]})
            for h in hosts:
                results["fit"][h] = {k: v["summary"] for k, v in fit(b, h).items()}
                RESULT.write_text(json.dumps(results, indent=1))
        else:
            rest = [a for a in sys.argv[2:] if a.isdigit()]
            n, block = int(rest[0]) if rest else 200, int(rest[1]) if len(rest) > 1 else 50
            if mode == "more":
                images_more(n, block, hosts)
            elif mode == "seed":
                images(n, block, hosts, SEED_ROOT, SEED_TAG, KEY, SEED_OFFSET)
            else:
                images(n, block, hosts)


if __name__ == "__main__":
    main()
