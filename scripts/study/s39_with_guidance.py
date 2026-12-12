"""Study 39: is an adapter still a bias when it is used with guidance?

Studies 22 and 36 split an adapter into its bias and the rest at 4 steps without guidance (YOSO
also at 2 steps with guidance 1.5). Two of the five adapters are documented for guidance:
LCM-LoRA's model card says to disable it or to use 1 to 2, and the PCM file used here is the
"smallcfg" release, for guidance 1 to 2. Here both run at 4 steps with guidance 1.5 and 2, which is
8 network evaluations, with the sampler of the other studies, and the split is made again in each
setting.

    python scripts/study/s39_with_guidance.py images [n_captions] [block] [--hosts lcm,pcm]
        First COCO captions of study 7, same seeds. Per method and guidance scale (keys lcmg15,
        lcmg20, pcmg15, pcmg20):
          <key>_none    the base model, same sampler, steps and guidance
          <key>_full    the adapter
          <key>_b64     its bias alone on the base weights, read in this setting: per layer and
                        step, the mean of the coefficient over 64 COCO captions that no table
                        scores (items 10,000 to 10,063 of the fixed order, as in study 40), the
                        positions and the two passes of a step
          <key>_b64g1   the bias read without guidance from the same captions (study 40's), used
                        in this setting: does one bias serve with and without guidance?
          <key>_nc64    the adapter with its bias subtracted, the mean measured again on the
                        remainder's own path until a round moves it by less than 1% of its size
        The adapters without guidance and the base model's arms are linked from study 7.
    python scripts/study/s7_score.py --no-fid --guided --pruned
    python scripts/study/s39_with_guidance.py table

The means were stored as means_<key>.pt while they were read from the 16 development prompts; they
are now means_<key>_captions.pt, so that an older file is never taken for a new one. The bias read
without guidance was study 22's then, from the development prompts as well. Nothing was run with
the means read from COCO captions where this was written.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from adapters import ADAPTERS, SAMPLERS, bench, load_factors  # noqa: E402
from s7_quality import ROOT as QUALITY  # noqa: E402
from s7_quality import STEPS, coco_items  # noqa: E402
import s40_caption_means as S40  # noqa: E402
from s22_necessity import FEATS, READ, bias_hooks, energy, kept, link_references, measure, read_items, run_arms  # noqa: E402

from wspd import config  # noqa: E402
from wspd.metrics import paired_bootstrap  # noqa: E402
from wspd.store import device_lock  # noqa: E402

HOSTS = ["lcm", "pcm"]  # the two whose releases name a guidance range
SCALES = (1.5, 2.0)
STUDY = config.RUNS / "study"
ROOT = STUDY / "quality_guided"
TAG = "guided"
RESULT = config.RESULTS / "study" / "s39_with_guidance.json"
SETTLED, MAX_ROUNDS = 0.01, 8  # the remainder's mean is measured again until a round moves it by less than 1% of its size


def key_of(host: str, guidance: float) -> str:
    return f"{host}g{round(guidance * 10)}"


def draw(b, item: dict, sampler: str, guidance: float, before=None) -> np.ndarray:
    """One image for a COCO caption with study 7's seed. With guidance a step has two network calls,
    the prompted one first. before(step) runs ahead of each step."""
    device = b.device
    cond = b.encode(item["caption"])
    sched = SAMPLERS[sampler](b.sched_cfg)
    sched.set_timesteps(STEPS, device=device)
    seed = item["image_id"]
    z = torch.randn((1, 4, 64, 64), generator=torch.Generator("cpu").manual_seed(seed)).to(device) * sched.init_noise_sigma
    noise = torch.Generator("cpu").manual_seed(seed + 1)
    for step, t in enumerate(sched.timesteps):
        if before:
            before(step)
        zin = sched.scale_model_input(z, t)
        eps = b.unet(zin, t, encoder_hidden_states=cond).sample
        if guidance != 1.0:
            eps_un = b.unet(zin, t, encoder_hidden_states=b.empty).sample
            eps = eps_un + guidance * (eps - eps_un)
        extra = {"generator": noise} if sampler != "ddim" else {}
        z = sched.step(eps, t, z, **extra, return_dict=False)[0]
    x = b.vae.decode(z / b.vae.config.scaling_factor).sample
    return ((x.clamp(-1, 1) + 1) * 127.5).round().permute(0, 2, 3, 1).byte().cpu().numpy()[0]


def means(b, host: str, guidance: float, f: dict) -> dict:
    """Study 22's fit in one guided setting: the mean coefficient with the adapter running ("on") and
    the remainder's own mean ("off"), measured again until a round moves it by less than SETTLED."""
    key = key_of(host, guidance)
    cache = STUDY / f"means_{key}_captions.pt"
    if cache.exists():
        return torch.load(cache)
    read = read_items()
    run = lambda it, before: draw(b, it, ADAPTERS[host].sampler, guidance, before)  # noqa: E731
    t0 = time.time()
    seq, moved = [measure(b, f, None, read, run, check=True)], []
    while len(moved) < MAX_ROUNDS and (not moved or moved[-1] >= SETTLED):
        seq.append(measure(b, f, seq[-1], read, run))
        moved.append((energy(f, seq[-1], seq[-2]) / energy(f, seq[-2])) ** 0.5)
    plain = S40.means(b, host)["on"]  # study 40's bias: read without guidance from the same captions
    a, c, gap = energy(f, seq[0]), energy(f, plain), energy(f, seq[0], plain)
    out = {
        "on": seq[0], "off": seq[-1],
        "summary": {
            "read_from": [READ[0], len(read)], "moved_per_round": moved, "settled_below": SETTLED, "off_against_on": (energy(f, seq[-1], seq[0]) / a) ** 0.5,
            "size_against_unguided_bias": (a / c) ** 0.5, "cosine_with_unguided_bias": (a + c - gap) / (2 * (a * c) ** 0.5),
        },
    }
    s = out["summary"]
    print(f"{key:7s} means | moved per round {', '.join(f'{m:.3f}' for m in moved)} | own-path bias against the running adapter's {s['off_against_on']:.3f} | against the bias read without guidance: size {s['size_against_unguided_bias']:.3f}, cosine {s['cosine_with_unguided_bias']:.3f} | {time.time() - t0:4.0f} s", flush=True)
    part = cache.with_name(f"{cache.name}.part{os.getpid()}")
    torch.save(out, part)
    os.replace(part, cache)
    results = json.loads(RESULT.read_text()) if RESULT.exists() else {}
    results.setdefault("means", {})[key] = s
    results.get("settings", {}).pop(key, None)  # its rows of the table were made with an earlier mean: the table writes them again from the scores
    RESULT.write_text(json.dumps(results, indent=1))
    return out


def images(n: int, block: int, hosts: list) -> None:
    items = coco_items(n)
    b = bench()
    # The sampling function has to give study 7's images: without guidance for each sampler, and
    # with guidance 7.5 for DDIM (study 7's guided arm of the base model).
    checks = [(f"none_{s}", s, 1.0) for s in sorted({ADAPTERS[h].sampler for h in hosts})] + [("base4_guided", "ddim", 7.5)]
    for name, sampler, g in checks:
        old = np.asarray(Image.open(QUALITY / name / "00000.png").convert("RGB")).astype(int)
        gap = float(np.abs(draw(b, items[0], sampler, g).astype(int) - old).mean())
        print(f"check against study 7's {name} image 0: mean pixel difference {gap:.3f}", flush=True)
        assert gap < 1.0, (name, gap)
    state = {"step": 0}
    track = lambda step: state.update(step=step)  # noqa: E731
    arms = {}
    for h in hosts:
        f = load_factors(h)
        plain = S40.means(b, h)["on"]
        for g in SCALES:
            key, how = key_of(h, g), (ADAPTERS[h].sampler, g)
            m = means(b, h, g, f)
            arms[f"{key}_none"] = (how, None, None)
            arms[f"{key}_full"] = (how, f, None)
            arms[f"{key}_b64"] = (how, None, lambda f=f, m=m: bias_hooks(b, f, m["on"], state))
            arms[f"{key}_b64g1"] = (how, None, lambda f=f, plain=plain: bias_hooks(b, f, plain, state))
            arms[f"{key}_nc64"] = (how, f, lambda f=f, m=m: bias_hooks(b, f, m["off"], state, sign=-1.0))
    refs = [f"{h}_full" for h in hosts] + [f"none_{s}" for s in sorted({ADAPTERS[h].sampler for h in hosts})] + ["base4_guided", "ref_base25"]
    link_references(ROOT, TAG, refs, n)

    def draw_arm(item: dict, how: tuple) -> np.ndarray:
        return draw(b, item, *how, before=track)

    draw_arm.bench = b
    run_arms(ROOT, TAG, items, arms, block, draw_arm)


def table() -> None:
    results = json.loads(RESULT.read_text()) if RESULT.exists() else {}
    have = {p.stem.split("__")[1]: p for p in FEATS.glob(f"{TAG}_pick__*.npy")}
    keys = {key_of(h, g): (h, g) for h in HOSTS for g in SCALES}
    new = [a for a in have if a.split("_")[0] in keys]
    n = min(len(np.load(have[a])) for a in new)
    pick = {a: np.load(p)[:n] for a, p in have.items() if len(np.load(p, mmap_mode="r")) >= n}
    feat = lambda what, arm: float(np.load(p)[:n].mean()) if (p := FEATS / f"{TAG}_{what}__{arm}.npy").exists() else None  # noqa: E731
    # The base model's best arm at the same cost, 8 evaluations, from study 23.
    solvers = config.RESULTS / "study" / "s23_solvers.json"
    best = json.loads(solvers.read_text())["best"].get("8") if solvers.exists() else None
    path = FEATS / f"solvers_pick__{best}.npy"
    best_pick = np.load(path)[:n] if best and path.exists() and len(np.load(path, mmap_mode="r")) >= n else None
    results["n_captions"] = n
    results["settings"] = out = {}
    for key, (h, g) in keys.items():
        if f"{key}_full" not in pick or f"{key}_none" not in pick:
            continue
        floor, full = pick[f"{key}_none"], pick[f"{key}_full"]
        gain = paired_bootstrap(full - floor)
        out[key] = rows = {"host": h, "guidance": g, "evaluations": 2 * STEPS, "none": float(floor.mean()), "full": float(full.mean()), "gain": gain, "clip_full": feat("clip", f"{key}_full"), "clip_none": feat("clip", f"{key}_none"), "arms": {}}
        line = f"\n{key}: {STEPS} steps, guidance {g:g} | base model {floor.mean():.2f} | full {full.mean():.2f} | gain {gain['mean']:+.2f} [{gain['lo']:+.2f}, {gain['hi']:+.2f}]"
        if f"{h}_full" in pick:  # the same adapter without guidance, half the cost
            rows["full_minus_full_without_guidance"] = d = paired_bootstrap(full - pick[f"{h}_full"])
            line += f" | against the adapter without guidance ({pick[f'{h}_full'].mean():.2f}) {d['mean']:+.2f} [{d['lo']:+.2f}, {d['hi']:+.2f}]"
        if best_pick is not None:
            rows["full_minus_best_base_arm_at_8_evaluations"] = d = {"arm": best, **paired_bootstrap(full - best_pick)}
            line += f" | against the base model's best arm at 8 evaluations ({best}, {best_pick.mean():.2f}) {d['mean']:+.2f} [{d['lo']:+.2f}, {d['hi']:+.2f}]"
        print(line + f"   ({n} captions)", flush=True)
        for v in ("b64", "b64g1", "nc64"):
            arm = f"{key}_{v}"
            if arm not in pick:
                continue
            x = pick[arm]
            rows["arms"][arm] = r = {"pick": float(x.mean()), "minus_full": paired_bootstrap(x - full), "gain_kept": kept(x, floor, full), "clip": feat("clip", arm), "lpips_full": feat("lpips_full", arm)}
            q, d = r["gain_kept"], r["minus_full"]
            print(f"  {arm:14s} pick {r['pick']:.2f} | minus full {d['mean']:+.2f} [{d['lo']:+.2f}, {d['hi']:+.2f}] | gain kept {100 * q['share']:5.1f}% [{100 * q['lo']:.0f}, {100 * q['hi']:.0f}]" + (f" | LPIPS to full {r['lpips_full']:.3f}" if r["lpips_full"] is not None else ""), flush=True)
    results["others"] = others = {a: float(pick[a].mean()) for a in ("none_lcm", "none_ddim", "base4_guided", "ref_base25", *(f"{h}_full" for h in HOSTS)) if a in pick}
    print("\non the same captions: " + " | ".join(f"{a} {v:.2f}" for a, v in others.items()), flush=True)
    RESULT.write_text(json.dumps(results, indent=1))


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "table"
    hosts = sys.argv[sys.argv.index("--hosts") + 1].split(",") if "--hosts" in sys.argv else HOSTS
    if mode == "table":
        table()
        return
    rest = [a for a in sys.argv[2:] if a.isdigit()]
    with device_lock():
        images(int(rest[0]) if rest else 100, int(rest[1]) if len(rest) > 1 else 50, hosts)


if __name__ == "__main__":
    main()
