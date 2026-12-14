"""Optional S28 control on development captions. Run each command with the same S28_TRAIN.

    python scripts/study/s28_matched.py train
    python scripts/study/s28_matched.py images 500
    python scripts/study/s28_matched.py score
    python scripts/study/s28_matched.py table

Every local target starts at the same state of the 20-step guided trajectory. Vary the local
teacher's guidance (1 or 7.5) and integration (one coarse hop or five fine hops). The frozen
base already implements the single conditional hop, so this cell has zero training error with
no vector. Each other cell learns four per-step shifts with g_to_4's data and optimizer.

At inference all five arms use four unguided steps. The fifth arm sums the two single-task
vectors. PickScore interactions compare training targets and deploying vectors together.
The estimates are conditional on a guided training history and a single training seed.
They do not apportion the gain of any public adapter. S52 does not read this study.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import evaluation_cache as cache  # noqa: E402
import s28_factorial as s28  # noqa: E402
from adapters import BASE_REV, bench, load_factors  # noqa: E402
from s7_quality import HELD_OUT, coco_items  # noqa: E402
from s7_score import PICK, PICK_PROCESSOR, pick_scorer  # noqa: E402

from wspd import config  # noqa: E402
from wspd.metrics import paired_bootstrap  # noqa: E402
from wspd.model import best_device  # noqa: E402
from wspd.store import device_lock  # noqa: E402

CFG, STEPS, STUDENT_CFG, N, EPOCHS = s28.CELLS["g_to_4"]
if s28.SMOKE:
    N, EPOCHS = 2, 1
CELLS = ("guidance", "steps", "joint")
ARMS = ("base", *CELLS, "sum")
ROOT = s28.STUDY / f"matched28{s28.SMOKE}_n{N}"
RESULT = (ROOT if s28.SMOKE else config.RESULTS / "study") / "s28_matched.json"


@torch.no_grad()
def matched_targets(b, data: list) -> None:
    """Attach target latents before installing any student hooks. Reset both paths at each step."""
    coarse, hop = s28.grid(b, STEPS)
    fine, substep = s28.grid(b, s28.GRID)
    stride = s28.GRID // STEPS
    if s28.GRID % STEPS or not torch.equal(coarse, fine[::stride]):
        raise ValueError("the two DDIM grids must be nested")
    for i, ex in enumerate(data):
        cond = ex["cond"].to(b.device)
        values = {name: [] for name in CELLS}
        for k, t in enumerate(coarse):
            start = k * stride
            z = ex["states"][start][None].float().to(b.device)
            c = b.unet(z, t, encoder_hidden_states=cond).sample
            u = b.unet(z, t, encoder_hidden_states=b.empty).sample
            guided = u + CFG * (c - u)
            values["guidance"].append(hop(z, guided, k).cpu())
            # Reintegrate both fine paths from the same rounded state that the student receives.
            for name, first in (("steps", c), ("joint", guided)):
                y = substep(z, first, start)
                for j in range(start + 1, start + stride):
                    eps = b.unet(y, fine[j], encoder_hidden_states=cond).sample
                    if name == "joint":
                        empty = b.unet(y, fine[j], encoder_hidden_states=b.empty).sample
                        eps = empty + CFG * (eps - empty)
                    y = substep(y, eps, j)
                values[name].append(y.cpu())
        ex.update({name: torch.cat(v) for name, v in values.items()})
        if (i + 1) % 25 == 0:
            print(f"matched targets {i + 1}/{len(data)}", flush=True)


def train() -> None:
    if N <= 0 or s28.FIRST < HELD_OUT[1]:
        raise ValueError("training captions must start after the reserved split")
    recipe = {
        "version": 1, "base_revision": BASE_REV, "train_captions": N, "first_item": s28.FIRST,
        "teacher_steps": s28.GRID, "guidance": CFG, "student_steps": STEPS, "student_guidance": STUDENT_CFG,
        "epochs": EPOCHS, "lr": s28.LR, "seed": 0, "targets": list(CELLS),
    }
    cache.record(ROOT / "recipe.json", recipe, "*.pt")
    todo = [cell for cell in CELLS if not (ROOT / f"{cell}.pt").exists()]
    if not todo:
        return
    b = bench()
    b.unet.requires_grad_(False)
    layers = sorted(load_factors("lcm"))
    data = s28.teacher(b, CFG, N)
    if len(data) != N:
        raise ValueError("incomplete teacher cache")
    matched_targets(b, data)
    b.unet.enable_gradient_checkpointing()
    for cell in todo:
        vectors, stats = s28.fit_vector(b, cell, layers, data, "free", STEPS, STUDENT_CFG, EPOCHS, target_key=cell)
        part = ROOT / f"{cell}.part{os.getpid()}"
        torch.save({"vectors": vectors, "training": stats}, part)
        os.replace(part, ROOT / f"{cell}.pt")


def dev_items(n: int) -> list:
    if not 2 <= n <= HELD_OUT[0]:
        raise ValueError(f"choose 2 to {HELD_OUT[0]} development captions")
    items = coco_items(n)
    if len(items) != n:
        raise ValueError("incomplete development sample")
    return items


def manifest(items: list) -> dict:
    return {
        "recipe": json.loads((ROOT / "recipe.json").read_text()),
        "weights_sha256": {k: hashlib.sha256((ROOT / f"{k}.pt").read_bytes()).hexdigest() for k in CELLS},
        "ids_and_seeds": [it["image_id"] for it in items],
        "prompts_sha256": hashlib.sha256(json.dumps([it["caption"] for it in items]).encode()).hexdigest(),
        "analysis_plan_commit": cache.plan_commit(),
    }


def images(n: int) -> None:
    items = dev_items(n)
    cache.record(ROOT / "manifest.json", manifest(items), "*/*.png")
    cells = {k: torch.load(ROOT / f"{k}.pt")["vectors"] for k in CELLS}
    layers = sorted(cells["guidance"])
    if not layers or any(sorted(v) != layers for v in cells.values()):
        raise ValueError("cells must have the same adapted layers")
    cells["sum"] = {name: cells["guidance"][name] + cells["steps"][name] for name in layers}
    arms = {k: (STEPS, STUDENT_CFG, cells.get(k)) for k in ARMS}
    s28.generate_arms(bench(), layers, items, arms, ROOT, tag=None)


@torch.no_grad()
def score() -> None:
    saved = json.loads((ROOT / "manifest.json").read_text())
    items = dev_items(len(saved["ids_and_seeds"]))
    if saved != manifest(items):
        raise ValueError("image inputs or training files changed since generation")
    revisions = {PICK: cache.hf_revision(PICK), PICK_PROCESSOR: cache.hf_revision(PICK_PROCESSOR, "preprocessor_config.json")}
    cache.record(ROOT / "scorer.json", revisions, "pick_*.npy")
    pick = pick_scorer(best_device(), revisions[PICK], revisions[PICK_PROCESSOR])
    for arm in ARMS:
        batches = []
        for i in range(0, len(items), 16):
            prompts = [it["caption"] for it in items[i:i + 16]]
            batch = [Image.open(ROOT / arm / f"{j:05d}.png").convert("RGB") for j in range(i, i + len(prompts))]
            batches.append(pick(batch, prompts))
        part = ROOT / f"pick_{arm}.part{os.getpid()}.npy"
        np.save(part, np.concatenate(batches))
        os.replace(part, ROOT / f"pick_{arm}.npy")


def contrasts(scores: dict, n: int) -> dict:
    """Difference-in-differences within captions, then a paired bootstrap over captions."""
    if n < 2 or any(k not in scores or scores[k].shape != (n,) or not np.isfinite(scores[k]).all() for k in ARMS):
        raise ValueError("all five arms need finite scores for the same captions")
    base, guidance, steps, joint, summed = (scores[k].astype(np.float64) for k in ARMS)
    return {
        "guidance_only_minus_base": paired_bootstrap(guidance - base),
        "steps_only_minus_base": paired_bootstrap(steps - base),
        "joint_minus_base": paired_bootstrap(joint - base),
        "training_target_interaction": paired_bootstrap(joint - guidance - steps + base),
        "deployment_interaction": paired_bootstrap(summed - guidance - steps + base),
        "joint_minus_sum": paired_bootstrap(joint - summed),
    }


def table() -> None:
    metadata = json.loads((ROOT / "manifest.json").read_text())
    scores = {arm: np.load(ROOT / f"pick_{arm}.npy") for arm in ARMS}
    n = len(metadata["ids_and_seeds"])
    report = {
        "development_only": True, "n_captions": n, "manifest": metadata,
        "scorer": json.loads((ROOT / "scorer.json").read_text()),
        "training": {k: torch.load(ROOT / f"{k}.pt")["training"] for k in CELLS},
        "pick": {k: float(v.mean()) for k, v in scores.items()}, "contrasts": contrasts(scores, n),
    }
    RESULT.write_text(json.dumps(report, indent=1, allow_nan=False))
    for name, r in report["contrasts"].items():
        print(f"{name} {r['mean']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("train", "images", "score", "table"))
    parser.add_argument("captions", nargs="?", type=int, default=2 if s28.SMOKE else 500)
    args = parser.parse_args()
    if args.mode == "table":
        table()
        return
    with device_lock():
        if args.mode == "train":
            train()
        elif args.mode == "images":
            images(args.captions)
        else:
            score()


if __name__ == "__main__":
    main()
