"""Study 19: does the direction that independent methods share also serve at 2 and 8 steps?

Study 13 built an adapter for each host from the other four methods' 4-step adapters and ran it
at 4 steps. Study 16 found that Hyper-SD's adapters for 2, 4 and 8 steps are one direction, but
those share a starting point. Here study 13's leave-one-out adapter is run at 2 and at 8 steps.
Hosts:
  lcm, tcd      one adapter serves every step count
  pcm, hyper    the release for that step count is the full adapter
Flash Diffusion is released for 4 steps only. It is one of the other methods, never the host.

Arms per host and step count k, sampled with the host's sampler and k steps, without guidance:
  <host><k>_none    the base model
  <host><k>_full    the host's adapter
  <host><k>_rank1   its top direction per layer
  <host><k>_loo     the leave-one-out adapter: the direction the other four methods' 4-step
                    adapters agree on, at their mean strength times one factor, chosen on the
                    development prompts at k steps
  <host><k>_loo4    the same with the factor that study 13 chose at 4 steps
  <host><k>_rand    a random direction per layer at the leave-one-out adapter's strength

    python scripts/study/s19_steps_transfer.py [n_captions] [block]   # n_captions 0: only choose the factors
    python scripts/study/s7_score.py --no-fid --steptransfer
    python scripts/study/s19_steps_transfer.py table

With WSP_SHARE=1, copies of the command divide the blocks between them. Choose the factors with
one copy first.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from adapters import ADAPTERS, Adapter, bench, load_factors, rank1  # noqa: E402
from s2_function import HOSTS as METHODS  # noqa: E402
from s2_function import random_direction  # noqa: E402
from s7_quality import coco_items  # noqa: E402
from s7_score import pick_scorer  # noqa: E402
from s12_ablation import sample  # noqa: E402
from s13_transfer import GRID, leave_one_out, scaled  # noqa: E402

from wspd import config  # noqa: E402
from wspd.metrics import paired_bootstrap  # noqa: E402
from wspd.store import claim, device_lock  # noqa: E402

COUNTS = (2, 8)
ROOT = config.RUNS / "study" / "quality_steptransfer"
RESULTS = config.RESULTS / "study" / "s19_steps_transfer.json"
# host -> (its method among study 13's hosts, the full adapter per step count)
HOSTS = {
    "lcm": ("lcm", {2: "lcm", 8: "lcm"}),
    "tcd": ("tcd", {2: "tcd", 8: "tcd"}),
    "pcm": ("pcm", {2: "pcm2", 8: "pcm8"}),
    "hyper": ("hyper4", {2: "hyper2", 8: "hyper8"}),
}
# PCM's releases for 2 and 8 steps, used by this study only.
_PCM = ADAPTERS["pcm"]
ADAPTERS.update({f"pcm{k}": Adapter(_PCM.repo, f"sd15/pcm_sd15_smallcfg_{k}step_converted.safetensors", _PCM.rev, _PCM.family, "ddim", k) for k in COUNTS})


def generate(n: int, block: int) -> None:
    b = bench()
    four = {m: load_factors(m) for m in METHODS}
    plan = {}  # (host, step count) -> (sampler, full adapter, leave-one-out adapter before its factor)
    for host, (method, files) in HOSTS.items():
        loo = leave_one_out([four[m] for m in METHODS if m != method])
        for k in COUNTS:
            plan[host, k] = (ADAPTERS[files[k]].sampler, load_factors(files[k]), loo)

    # The one free number per host and step count, chosen on the development prompts.
    results = json.loads(RESULTS.read_text()) if RESULTS.exists() else {"grid": list(GRID), "dev_prompts": len(b.prompts), "dev": {}}
    if any(f"{h}{k}" not in results["dev"] for h, k in plan):
        pick = pick_scorer(b.device)

        def dev_score(parts, sampler: str, k: int) -> float:
            b.install(parts)
            return float(pick([Image.fromarray(x) for x in b.generate(sampler, k)], b.prompts).mean())

        for (h, k), (sampler, full, loo) in plan.items():
            if f"{h}{k}" in results["dev"]:
                continue
            t0 = time.time()
            r = {"none": dev_score(None, sampler, k), "full": dev_score(full, sampler, k), "loo": {str(a): dev_score(scaled(loo, a), sampler, k) for a in GRID}}
            r["loo_factor"] = max(GRID, key=lambda a: r["loo"][str(a)])
            results["dev"][f"{h}{k}"] = r
            RESULTS.write_text(json.dumps(results, indent=1))
            print(f"dev {h:5s} {k} steps | none {r['none']:.2f} full {r['full']:.2f} | loo " + " ".join(f"{a}:{r['loo'][str(a)]:.2f}" for a in GRID) + f" -> {r['loo_factor']} | {time.time() - t0:4.0f} s", flush=True)
        del pick
    if n == 0:
        b.install(None)
        return

    at4 = json.loads((config.RESULTS / "study" / "s13_transfer.json").read_text())["dev"]
    arms = {}  # name -> (sampler, steps, weight change)
    for (h, k), (sampler, full, loo) in plan.items():
        factor = results["dev"][f"{h}{k}"]["loo_factor"]
        arms[f"{h}{k}_none"] = (sampler, k, None)
        arms[f"{h}{k}_full"] = (sampler, k, full)
        arms[f"{h}{k}_rank1"] = (sampler, k, rank1(full))
        arms[f"{h}{k}_loo"] = (sampler, k, scaled(loo, factor))
        arms[f"{h}{k}_loo4"] = (sampler, k, scaled(loo, at4[HOSTS[h][0]]["loo_factor"]))
        arms[f"{h}{k}_rand"] = (sampler, k, scaled(random_direction(loo), factor))

    items = coco_items(n)
    for start in range(0, n, block):
        for name, (sampler, k, change) in arms.items():
            folder = ROOT / name
            folder.mkdir(parents=True, exist_ok=True)
            todo = [(i, it) for i, it in enumerate(items[start : start + block], start) if not (folder / f"{i:05d}.png").exists()]
            if not todo or not claim(folder, start):
                continue
            t0 = time.time()
            b.install(change)
            for i, it in todo:
                part = folder / f"{i:05d}.part"  # renamed when complete, so a killed run leaves no half image
                Image.fromarray(sample(b, it, sampler, k)).save(part, format="PNG")
                os.replace(part, folder / f"{i:05d}.png")
            print(f"block {start:4d} | {name:12s} | {len(todo)} images | {time.time() - t0:4.0f} s", flush=True)
    b.install(None)


def table() -> None:
    """PickScore per host and step count, from the per-image scores that s7_score.py cached."""
    pick = lambda arm: np.load(config.RUNS / "study" / "quality_features" / f"steptransfer_pick__{arm}.npy")  # noqa: E731
    results = json.loads(RESULTS.read_text())
    results["coco"] = {}
    for h in HOSTS:
        for k in COUNTS:
            none, full = pick(f"{h}{k}_none"), pick(f"{h}{k}_full")
            r = results["coco"][f"{h}{k}"] = {"captions": len(full), "factor": results["dev"][f"{h}{k}"]["loo_factor"], "none": float(none.mean()), "full": float(full.mean())}
            for arm in ("rank1", "loo", "loo4", "rand"):
                a = pick(f"{h}{k}_{arm}")
                r[arm] = {"pick": float(a.mean()), "minus_full": paired_bootstrap(a - full), "gain_kept": float((a - none).mean() / (full - none).mean())}
            show = lambda arm: f"{r[arm]['minus_full']['mean']:+.2f} [{r[arm]['minus_full']['lo']:+.2f}, {r[arm]['minus_full']['hi']:+.2f}] ({r[arm]['gain_kept']:.0%})"  # noqa: E731
            print(f"{h:5s} {k} steps | {r['captions']} captions | none {r['none']:.2f} | full {r['full']:.2f} | rank1 {show('rank1')} | loo x{r['factor']} {show('loo')} | loo4 {show('loo4')} | rand {show('rand')}", flush=True)
    RESULTS.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "table":
        table()
    else:
        with device_lock():
            generate(int(sys.argv[1]) if len(sys.argv) > 1 else 100, int(sys.argv[2]) if len(sys.argv) > 2 else 50)
