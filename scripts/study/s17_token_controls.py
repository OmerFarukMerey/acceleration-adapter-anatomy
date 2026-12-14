"""Optional study 17 controls on development captions only. No changes to the original run.

    python scripts/study/s17_token_controls.py images 500 --seeds 0,1
    python scripts/study/s17_token_controls.py score 500 --seeds 0,1
    python scripts/study/s17_token_controls.py table 500 --seeds 0,1

COCO indices [100, 100+n) in the stored study 7 development order, with its image seeds.
Each host uses its own four-step sampler without guidance. Nine arms per host and seed:
full, rank1, uniform, and a two-group split in cross-attention K only, V only, or both
for either token 0 (BOS) or token 1 (the next position). Every other layer in the split
arms stays at its study 7 uniform constant. Both splits add one number per selected layer.
The BOS embedding is invariant in CLIP. Position 1 can vary, so its coefficient is averaged
over the same 16 calibration prompts. No coefficient is estimated from evaluation captions.

The table reports paired PickScore and LPIPS to full, averaging seeds within captions
before bootstrapping. Intervals are exploratory, without a multiple-testing correction.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import evaluation_cache as cache  # noqa: E402
from adapters import ADAPTERS, bench, load_factors, rank1  # noqa: E402
from s3_mechanism import shaped  # noqa: E402
from s7_quality import STEPS, fit_constants, token_constants  # noqa: E402
from s7_score import PICK, PICK_PROCESSOR, pick_scorer  # noqa: E402
from s12_ablation import sample  # noqa: E402

from wspd import config  # noqa: E402
from wspd.metrics import Evaluator, paired_bootstrap  # noqa: E402
from wspd.model import best_device  # noqa: E402
from wspd.store import device_lock  # noqa: E402

FIRST, STOP = 100, 5000
HOSTS = ("flash", "lcm", "hyper4")
SPLITS = ("bos", "pos1")
PROJECTIONS = ("k", "v", "kv")
ARMS = ("full", "rank1", "uniform", *(f"{split}_{proj}" for split in SPLITS for proj in PROJECTIONS))
ROOT = config.RUNS / "study" / "s17_token_controls"
RESULT = config.RESULTS / "study" / "s17_token_controls.json"
CAPTIONS = config.RESULTS / "study" / "s7_scale_captions.json"


def development(n: int, seeds: tuple[int, ...]) -> list[dict]:
    if not 2 <= n <= STOP - FIRST:
        raise ValueError(f"expected 2 to {STOP - FIRST} development captions starting at {FIRST}")
    if not seeds or len(set(seeds)) != len(seeds) or not set(seeds) <= {0, 1, 2}:
        raise ValueError("use distinct study 7 seeds from 0,1,2")
    items = json.loads(CAPTIONS.read_text())[FIRST:FIRST + n]
    if len(items) != n or len({it["image_id"] for it in items}) != n:
        raise ValueError("incomplete or repeated study 7 development items")
    return items


def position_one(conds: list, factors: dict, device) -> dict:
    """Refit both group means. Moving the BOS coefficient to position 1 would be a different test."""
    out = {}
    for name, (_, _, vh) in factors.items():
        if name.endswith(("attn2.to_k", "attn2.to_v")):
            c = torch.stack([cond[0] @ vh[0].to(device) for cond in conds])
            rest = torch.cat((c[:, :1], c[:, 2:]), dim=1).mean()
            values = rest.expand(c.shape[1]).clone()
            values[1] = c[:, 1].mean()
            out[name] = values
    return out


@contextmanager
def intervention(b, factors, uniform, splits, arm):
    """Apply one arm, restoring weights and removing hooks even on a failed image."""
    if arm not in ARMS:
        raise ValueError(f"unknown token control {arm}")
    handles = []
    try:
        if arm in ("full", "rank1"):
            b.install(factors if arm == "full" else rank1(factors))
        else:
            b.install(None)
            split, _, proj = arm.partition("_")
            selected = tuple(f"attn2.to_{p}" for p in proj)
            for name, (u, s, _) in factors.items():
                mod = b.unet.get_submodule(name)
                value = splits[split][name][None, :, None] if name.endswith(selected) else uniform[name]
                shift = shaped(mod, u[:, 0].to(b.device)) * (float(s[0]) * value)
                handles.append(mod.register_forward_hook(lambda m, args, out, shift=shift: out + shift))
        yield
    finally:
        for handle in handles:
            handle.remove()
        b.install(None)


def images(root: Path, items: list[dict], seeds: tuple[int, ...]) -> None:
    b = bench()
    for host in HOSTS:
        factors = load_factors(host)
        uniform = {name: float(np.mean(v)) for name, v in fit_constants(b, host).items()}
        splits = {"bos": token_constants(b.conds, factors, b.device), "pos1": position_one(b.conds, factors, b.device)}
        for seed in seeds:
            seeded = cache.evaluation_items(items, seed)
            for item in seeded:
                item["scheduler_seed"] = item["image_id"] + 1  # preserve S7 development pairing
            cache.register_images(root / host / str(seed), seeded, [host], extra={"first": FIRST, "steps": STEPS})
            for arm in ARMS:
                folder = root / host / str(seed) / arm
                folder.mkdir(parents=True, exist_ok=True)
                pending = [(folder / f"{i:05d}.png", item) for i, item in enumerate(seeded, FIRST)
                           if not (folder / f"{i:05d}.png").exists()]
                if not pending:
                    continue
                with intervention(b, factors, uniform, splits, arm):
                    for path, item in pending:
                        part = path.with_suffix(".part")
                        Image.fromarray(sample(b, item, ADAPTERS[host].sampler)).save(part, format="PNG")
                        os.replace(part, path)
                print(f"{host} seed {seed} {arm}: {len(pending)} images", flush=True)


def read_images(folder: Path, start: int, end: int) -> list[Image.Image]:
    out = []
    for i in range(start, end):
        with Image.open(folder / f"{i:05d}.png") as im:
            out.append(im.convert("RGB"))
    return out


def score(root: Path, items: list[dict], seeds: tuple[int, ...]) -> None:
    device = best_device()
    revisions = {PICK: cache.hf_revision(PICK), PICK_PROCESSOR: cache.hf_revision(PICK_PROCESSOR, "preprocessor_config.json"),
                 "lpips": cache.version("lpips"), "backbone": "alex"}
    cache.record(root / "scorers.json", revisions, "*/*/*/scores.npz")
    pick, evaluator = pick_scorer(device, revisions[PICK], revisions[PICK_PROCESSOR]), Evaluator(device)
    for host in HOSTS:
        for seed in seeds:
            group = root / host / str(seed)
            for arm in ARMS:
                output = group / arm / "scores.npz"
                if output.exists():
                    continue
                picks, distances = [], []
                for i in range(0, len(items), 16):
                    prompts = [it["caption"] for it in items[i:i + 16]]
                    a, b = FIRST + i, FIRST + i + len(prompts)
                    batch = read_images(group / arm, a, b)
                    picks.append(pick(batch, prompts))
                    distances.append(np.zeros(len(batch)) if arm == "full" else
                                     evaluator.lpips(np.stack(batch), np.stack(read_images(group / "full", a, b))))
                part = output.with_suffix(".part")
                with part.open("wb") as file:
                    np.savez(file, pick=np.concatenate(picks), lpips=np.concatenate(distances))
                os.replace(part, output)
                print(f"{host} seed {seed} {arm}: {len(items)} scores", flush=True)


def contrasts(scores: dict[str, np.ndarray]) -> dict:
    """Each array is seeds by captions. Keep contrasts paired before averaging seeds."""
    def delta(values):
        return paired_bootstrap(values.mean(axis=0)) | {"per_seed": values.mean(axis=1).tolist()}

    rows = {arm: {"mean": float(x.mean()), "minus_full": delta(x - scores["full"]),
                  "minus_rank1": delta(x - scores["rank1"]), "minus_uniform": delta(x - scores["uniform"])}
            for arm, x in scores.items()}
    for proj in PROJECTIONS:
        rows[f"bos_{proj}"]["minus_pos1"] = delta(scores[f"bos_{proj}"] - scores[f"pos1_{proj}"])
    for split in SPLITS:
        k, v, both = (scores[f"{split}_{p}"] for p in PROJECTIONS)
        rows[f"{split}_kv"].update(minus_k=delta(both - k), minus_v=delta(both - v),
                                   interaction=delta(both - k - v + scores["uniform"]))
    return rows


def table(root: Path, items: list[dict], seeds: tuple[int, ...]) -> None:
    result = {"first": FIRST, "stop_exclusive": FIRST + len(items), "image_seeds": list(seeds),
              "steps": STEPS, "guidance": 1.0, "development_only": True, "hosts": {}}
    for host in HOSTS:
        metrics = {"pick": {}, "lpips": {}}
        for arm in ARMS:
            for seed in seeds:
                path = root / host / str(seed) / arm / "scores.npz"
                with np.load(path) as data:
                    for metric, rows in metrics.items():
                        x = data[metric]
                        if x.shape != (len(items),) or not np.isfinite(x).all():
                            raise ValueError(f"{path}: incomplete or invalid {metric} scores")
                        rows.setdefault(arm, []).append(x.astype(np.float64))
        result["hosts"][host] = {m: contrasts({arm: np.stack(v) for arm, v in rows.items()}) for m, rows in metrics.items()}
        for proj in PROJECTIONS:
            d = result["hosts"][host]["pick"][f"bos_{proj}"]["minus_pos1"]
            print(f"{host} {proj}: BOS minus position 1 PickScore {d['mean']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]")
    RESULT.write_text(json.dumps(result, indent=1, allow_nan=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("images", "score", "table"))
    parser.add_argument("n", type=int, nargs="?", default=500)
    parser.add_argument("--seeds", default="0,1")
    args = parser.parse_args()
    try:
        seeds = tuple(int(s) for s in args.seeds.split(","))
        items = development(args.n, seeds)
    except ValueError as exc:
        parser.error(str(exc))
    # Keep new development runs separate, including when the study 7 order changes.
    digest = hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()[:16]
    root = ROOT / f"from{FIRST}_n{len(items)}_{digest}"
    if args.mode == "table":
        table(root, items, seeds)
    else:
        with device_lock():
            (images if args.mode == "images" else score)(root, items, seeds)


if __name__ == "__main__":
    main()
