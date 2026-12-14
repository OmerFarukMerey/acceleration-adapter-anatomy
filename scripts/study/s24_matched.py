"""S24 under one sampling protocol. Run after S48's SPO factors and S51's two subjects exist.

    python scripts/study/s24_matched.py images
    python scripts/study/s7_score.py --no-fid --specificmatched
    python scripts/study/s24_matched.py table

All LoRAs use unmodified captions, the same four DDIM steps and no guidance on bare SD 1.5.
This measures consistent CLIP changes under ordinary captions. Some controls require trigger
words for their intended task, so this test alone cannot establish style or subject fidelity.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import evaluation_cache as cache  # noqa: E402

from wspd import config  # noqa: E402

TAG = "specificmatched"
ROOT = cache.STUDY / f"quality_{TAG}"
FEATS = cache.STUDY / "quality_features"
RESULT = config.RESULTS / "study" / "s24_matched.json"
CONTROL = {"style": ("pixel", "moneta", "monetb"), "preference": ("spo",), "subject": ("trained-dog", "trained-backpack")}
PROTOCOL = {"sampler": "ddim", "steps": 4, "guidance": 1.0, "wrap": "{}", "read_from": [10000, 64],
            "metric": "consistent_clip_shift", "captions": 200, "seed": 0}


def images() -> None:
    import torch
    from s24_specificity import LORAS, factors
    from adapters import bench, load_factors
    from s7_quality import HOSTS, coco_items
    from s12_ablation import sample
    from s22_necessity import READ, bias_hooks, measure, read_items, run_arms
    from s40_caption_means import MAX_ROUNDS, SETTLED, apart

    names = [name for group in CONTROL.values() for name in group]
    if any(name not in LORAS for name in names) or list(READ) != PROTOCOL["read_from"]:
        raise ValueError("check S51 subject factors and S40 calibration split before the matched run")
    parts = {name: factors(name) for name in names}
    parts.update({h: load_factors(h) for h in HOSTS})
    paths = {name: cache.STUDY / f"factors_{LORAS[name][0] if name in names else name}.pt" for name in parts}
    metadata = {"protocol": PROTOCOL, "factors_sha256": {name: hashlib.sha256(p.read_bytes()).hexdigest() for name, p in paths.items()}}
    items = cache.evaluation_items(coco_items(PROTOCOL["captions"]))
    cache.register_images(ROOT, items, HOSTS, extra=metadata)
    b, fit_items, state = bench(), read_items(), {"step": 0}

    def draw(item, sampler):
        return sample(b, item, sampler, before=lambda k: state.update(step=k))

    def run(item, before):
        return sample(b, item, "ddim", before=before)

    draw.bench = b
    arms = {"none_ddim": ("ddim", None, None)}
    for name, f in parts.items():
        path = ROOT / f"{name}_fit.pt"
        if not path.exists():
            mean = measure(b, f, None, fit_items, run, check=True)
            moved = []
            for _ in range(MAX_ROUNDS):
                new = measure(b, f, mean, fit_items, run)
                moved.append(apart(f, new, mean))
                mean = new
                if moved[-1] < SETTLED:
                    break
            part = path.with_suffix(f".part{os.getpid()}")
            torch.save({"off": mean, "moved_per_round": moved}, part)
            os.replace(part, path)
        fit = torch.load(path)
        cache.record(ROOT / f"{name}_fit.json", {"moved_per_round": fit["moved_per_round"]}, f"{name}_nc/*.png")
        arms[f"{name}_full"] = ("ddim", f, None)
        arms[f"{name}_nc"] = ("ddim", f, lambda f=f, mean=fit["off"]: bias_hooks(b, f, mean, state, sign=-1.0))
    run_arms(ROOT, TAG, items, arms, 50, draw)


def shift_share(x, base, full):
    """S24's leave-one-caption-out projections. Screen the paired denominator before division."""
    from s22_necessity import safe_kept

    if base.ndim != 2 or x.shape != base.shape or full.shape != base.shape or len(base) < 2:
        raise ValueError("matched CLIP arrays required")
    d = full.astype(float) - base
    other = (d.sum(0) - d) / (len(d) - 1)
    return safe_kept(((x - base) * other).sum(1), np.zeros(len(d)), (d * other).sum(1))


def table() -> None:
    data = cache.read_features(FEATS, TAG, ["emb"])
    if data["extra"]["protocol"] != PROTOCOL or len(data["ids"]) != PROTOCOL["captions"]:
        raise ValueError("wrong specificity protocol or incomplete captions")

    def emb(arm):
        x = np.load(FEATS / f"{TAG}_emb__{arm}.npy")
        if len(x) != PROTOCOL["captions"] or not np.isfinite(x).all():
            raise ValueError(f"incomplete or nonfinite CLIP embeddings for {arm}")
        return x

    base = emb("none_ddim")
    result = {"n_captions": len(base), "manifest": data, "rows": {}}
    for name in data["extra"]["factors_sha256"]:
        moved = json.loads((ROOT / f"{name}_fit.json").read_text())["moved_per_round"]
        share = None
        if moved and all(0 <= v < float("inf") for v in moved) and moved[-1] < .01:
            share = shift_share(emb(f"{name}_nc"), base, emb(f"{name}_full"))
        result["rows"][name] = {"moved_per_round": moved, "consistent_shift_kept": share}
        print(name, share or "unsettled fit or weak consistent shift")
    RESULT.write_text(json.dumps(result, indent=1, allow_nan=False))


if __name__ == "__main__":
    if sys.argv[1:] == ["table"]:
        table()
    elif sys.argv[1:] == ["images"]:
        from wspd.store import device_lock

        with device_lock():
            images()
    else:
        raise SystemExit("choose images or table")
