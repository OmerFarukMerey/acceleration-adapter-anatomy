"""Study 42: do the two machines give the same scores? Read from stored scores and embeddings.

No image is generated. Some arms were sampled twice with the same captions and seeds: on the
laptop (Apple M4 Pro, PyTorch on its GPU) and on the rented machine (RTX 4090). They are the first
500 captions of study 7, which are the first tenth of its run at scale, and the first 100 captions
of study 11 (SDXL), of study 13 (held-out captions) and of two fine-tunes of study 18. For every
arm that both machines have, per caption:

  PickScore, CLIP score   the rented machine's minus the laptop's with a bootstrap interval, the
                          correlation between the two, and the mean absolute difference
  embedding               the cosine between the two machines' CLIP embeddings of the image; for
                          scale, the cosine between two noise seeds on the rented machine

The photos are scored on both machines too. They show what the scorer alone differs by.

    python scripts/study/s42_devices.py
    Writes results/study/s42_devices.json.
"""
from __future__ import annotations

import json

import numpy as np

from wspd import config
from wspd.metrics import paired_bootstrap

GPU = config.ROOT / "runs" / "pod" / "study" / "quality_features"  # the rented machine's runs
LAPTOP = config.RUNS / "study" / "quality_features"
RESULT = config.RESULTS / "study" / "s42_devices.json"
SETS = {"": "study 7, seed 0", "transfer_": "study 13, held-out captions", "sdxl_": "study 11, SDXL", "ft_ds8_": "fine-tune DreamShaper 8", "ft_rv51_": "fine-tune Realistic Vision 5.1"}
OTHER_SEED = "seed1_"  # a second noise seed of study 7 on the rented machine


def unit(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def scores(prefix: str, kind: str, arm: str) -> dict | None:
    a, b = LAPTOP / f"{prefix}{kind}__{arm}.npy", GPU / f"{prefix}{kind}__{arm}.npy"
    if not (a.exists() and b.exists()):
        return None
    x, y = np.load(a).astype(np.float64), np.load(b).astype(np.float64)
    n = min(len(x), len(y))
    x, y = x[:n], y[:n]
    same = bool(np.allclose(x, y))  # a correlation is not defined when the two are equal and constant
    return {
        "captions": n, "laptop": float(x.mean()), "gpu": float(y.mean()), "gpu_minus_laptop": paired_bootstrap(y - x),
        "correlation": 1.0 if same else float(np.corrcoef(x, y)[0, 1]), "mean_abs_difference": float(np.abs(y - x).mean()),
    }


def embeddings(prefix: str, arm: str) -> dict | None:
    a, b = LAPTOP / f"{prefix}emb__{arm}.npy", GPU / f"{prefix}emb__{arm}.npy"
    if not (a.exists() and b.exists()):
        return None
    x, y = unit(np.load(a)), unit(np.load(b))
    n = min(len(x), len(y))
    cos = (x[:n] * y[:n]).sum(1)
    out = {"captions": n, "cosine_mean": float(cos.mean()), "cosine_min": float(cos.min())}
    other = GPU / f"{OTHER_SEED}emb__{arm}.npy"
    if not prefix and other.exists():
        out["cosine_between_two_seeds"] = float((y[:n] * unit(np.load(other))[:n]).sum(1).mean())
    return out


def main() -> None:
    results = {}
    for prefix, label in SETS.items():
        names = sorted(p.name[len(f"{prefix}pick__") : -4] for p in LAPTOP.glob(f"{prefix}pick__*.npy") if (GPU / p.name).exists())
        rows = {arm: {"pick": scores(prefix, "pick", arm), "clip": scores(prefix, "clip", arm), "embedding": embeddings(prefix, arm)} for arm in names}
        photos = rows.pop("real", None)
        if not rows:
            continue
        d = [r["pick"]["gpu_minus_laptop"]["mean"] for r in rows.values()]
        results[label] = {
            "arms": rows, "photos": photos,
            "summary": {
                "arms": len(rows), "captions": min(r["pick"]["captions"] for r in rows.values()),
                "pick_difference": [min(d), max(d)], "pick_difference_mean_over_arms": float(np.mean(d)),
                "pick_intervals_without_zero": sum(r["pick"]["gpu_minus_laptop"]["lo"] > 0 or r["pick"]["gpu_minus_laptop"]["hi"] < 0 for r in rows.values()),
                "pick_correlation_min": min(r["pick"]["correlation"] for r in rows.values()),
                "pick_mean_abs_difference": [min(r["pick"]["mean_abs_difference"] for r in rows.values()), max(r["pick"]["mean_abs_difference"] for r in rows.values())],
            },
        }
        s = results[label]["summary"]
        print(f"\n{label}: {s['arms']} arms on both machines, {s['captions']} captions")
        for arm, r in rows.items():
            p, e = r["pick"], r["embedding"]
            g = p["gpu_minus_laptop"]
            line = f"  {arm:18s} pick laptop {p['laptop']:.3f} | rented machine {p['gpu']:.3f} | difference {g['mean']:+.3f} [{g['lo']:+.3f}, {g['hi']:+.3f}] | correlation {p['correlation']:.3f} | mean |difference| {p['mean_abs_difference']:.3f}"
            if r["clip"]:
                line += f" | clip {r['clip']['gpu_minus_laptop']['mean']:+.4f}"
            if e:
                line += f" | embedding cosine {e['cosine_mean']:.4f}" + (f" (two seeds {e['cosine_between_two_seeds']:.3f})" if "cosine_between_two_seeds" in e else "")
            print(line, flush=True)
        print(f"  PickScore difference over arms {s['pick_difference'][0]:+.3f} to {s['pick_difference'][1]:+.3f}, {s['pick_intervals_without_zero']} of {s['arms']} intervals without zero | photos {photos['pick']['mean_abs_difference']:.4f}" if photos else "")
    RESULT.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
