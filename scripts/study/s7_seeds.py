"""Mean and spread over the seeds of the run at scale.

Reads the per-seed tables of `s7_score.py --seed K` and the per-image features it cached.

Per arm:
  clip, pick, cmmd, fid, kid   mean over the seeds, with the lowest and the highest seed
  ..._minus_full               the same for the difference to the same adapter's full version. For clip
                               and pick the difference is averaged over the seeds per caption and comes
                               with a paired bootstrap interval over captions.
  pick_gain_kept               share of the full adapter's PickScore gain over the base model with the
                               same sampler and no adapter
  fresh                        pick, its differences and fid on the captions that played no part in
                               designing the two-constant arm (all but the first 100). There the
                               two-constant arm is also compared with the one-constant arm.

    python scripts/study/s7_seeds.py [seeds]      # default 0,1,2; writes results/study/s7_scale.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from adapters import ADAPTERS  # noqa: E402
from s7_quality import HOSTS, ROOT  # noqa: E402

from wspd import config  # noqa: E402
from wspd.metrics import paired_bootstrap  # noqa: E402

FEATS = ROOT.parent / "quality_features"
FRESH = 100  # the two-constant arm was designed on the first 100 captions
NAMES = {"lcm": "LCM", "tcd": "TCD", "pcm": "PCM", "hyper4": "Hyper-SD", "flash": "Flash"}
VERSIONS = {"full": "full", "rank1": "rank 1", "const_step": "constant per layer and step", "const": "constant per layer", "const2": "two constants where the layer reads the prompt"}


def feature(name: str, arm: str, seed: int, n: int) -> np.ndarray | None:
    """Cached per-image features of one arm and seed, or None when the file is missing or short."""
    path = FEATS / f"{f'seed{seed}_' if seed else ''}{name}__{arm}.npy"
    if not path.exists():
        return None
    x = np.load(path, mmap_mode="r")
    return np.asarray(x[:n]) if len(x) >= n else None


def moments(x: np.ndarray) -> tuple:
    """Mean, covariance and the covariance's square root, for the Frechet distance."""
    x = x.astype(np.float64)
    cov = np.cov(x, rowvar=False)
    w, v = np.linalg.eigh(cov)
    return x.mean(0), cov, (v * np.sqrt(w.clip(0))) @ v.T


def frechet(x: np.ndarray, real: tuple) -> float:
    """FID between a set of Inception features and the moments of the real set."""
    mean, cov, half = real
    x = x.astype(np.float64)
    c = np.cov(x, rowvar=False)
    cross = np.sqrt(np.linalg.eigvalsh(half @ c @ half).clip(0)).sum()
    return float(((x.mean(0) - mean) ** 2).sum() + np.trace(c) + np.trace(cov) - 2 * cross)


def spread(values: list[float]) -> dict:
    return {"mean": float(np.mean(values)), "min": float(min(values)), "max": float(max(values)), "per_seed": [float(v) for v in values]}


def pooled(deltas: list[np.ndarray]) -> dict:
    """A per-caption difference averaged over the seeds, with a paired bootstrap over captions."""
    return paired_bootstrap(np.mean(deltas, axis=0)) | {"per_seed": [float(d.mean()) for d in deltas]}


def main() -> None:
    seeds = [int(s) for s in sys.argv[1].split(",")] if len(sys.argv) > 1 else [0, 1, 2]
    tables = {s: json.loads((config.RESULTS / "study" / f"s7_scale_seed{s}.json").read_text()) for s in seeds}
    n = tables[seeds[0]]["n_captions"]
    assert all(t["n_captions"] == n for t in tables.values()), "the seeds were scored on different numbers of captions"
    arms = sorted(set().union(*(t["arms"] for t in tables.values())) - {"real"})
    scores = {s: {a: {k: feature(k, a, s, n) for k in ("clip", "pick")} for a in tables[s]["arms"]} for s in seeds}
    real = {}
    for s in seeds:  # the real photos are the same for every seed
        x = feature("inception", "real", s, n)
        if x is not None and "all" not in real:
            real = {"all": moments(x), "fresh": moments(x[FRESH:])}
    inception = lambda arm, s: feature("inception", arm, s, n) if real else None  # noqa: E731

    out = {}
    for arm in arms:
        have = [s for s in seeds if arm in tables[s]["arms"]]
        rows = [tables[s]["arms"][arm] for s in have]
        r = out[arm] = {"seeds": have} | {k: spread([row[k] for row in rows]) for k in ("clip", "pick", "cmmd", "fid", "kid") if k in rows[0]}
        feats = [inception(arm, s) for s in have]
        fresh = r["fresh"] = {"pick": spread([float(scores[s][arm]["pick"][FRESH:].mean()) for s in have])}
        if all(x is not None for x in feats):
            fresh["fid"] = spread([frechet(x[FRESH:], real["fresh"]) for x in feats])
            # The same formula on all captions has to give the stored FID of clean-fid.
            check = frechet(feats[0], real["all"])
            assert abs(check - rows[0]["fid"]) < 0.02 * max(1.0, rows[0]["fid"] / 100), (arm, check, rows[0]["fid"])
        host, _, version = arm.partition("_")
        if host not in HOSTS:
            continue
        full, none = f"{host}_full", f"none_{ADAPTERS[host].sampler}"
        gain = lambda a, cut=0: np.mean([scores[s][a]["pick"][cut:].mean() - scores[s][none]["pick"][cut:].mean() for s in have])  # noqa: E731
        if version != "full":
            for k in ("cmmd", "fid", "kid"):
                if k in rows[0]:
                    r[f"{k}_minus_full"] = spread([tables[s]["arms"][arm][k] - tables[s]["arms"][full][k] for s in have])
            for k in ("clip", "pick"):
                r[f"{k}_minus_full"] = pooled([scores[s][arm][k] - scores[s][full][k] for s in have])
            r["pick_win_rate_vs_full"] = float(np.mean([scores[s][arm]["pick"] > scores[s][full]["pick"] for s in have]))
            r["pick_gain_kept"] = float(gain(arm) / gain(full))
            fresh["pick_minus_full"] = pooled([(scores[s][arm]["pick"] - scores[s][full]["pick"])[FRESH:] for s in have])
            fresh["pick_gain_kept"] = float(gain(arm, FRESH) / gain(full, FRESH))
        if version == "const2":
            fresh["pick_minus_const"] = pooled([(scores[s][arm]["pick"] - scores[s][f"{host}_const"]["pick"])[FRESH:] for s in have])

    path = config.RESULTS / "study" / "s7_scale.json"
    path.write_text(json.dumps({"n_captions": n, "seeds": seeds, "fresh_from": FRESH, "arms": out}, indent=1))

    # The tables of the results document, as Markdown.
    cell = lambda r, k, d: f"{r[k]['mean']:.{d}f} ({r[k]['min']:.{d}f} to {r[k]['max']:.{d}f})" if k in r else ""  # noqa: E731
    ci = lambda v: f"{v['mean']:+.2f} [{v['lo']:+.2f}, {v['hi']:+.2f}]"  # noqa: E731
    print(f"{n} captions, seeds {seeds}; mean over seeds (lowest to highest seed)\n")
    print("| Arm | CLIP | PickScore | CMMD | FID | KID x 1000 |\n|---|---:|---:|---:|---:|---:|")
    for arm in arms:
        if arm.split("_")[0] not in HOSTS:
            r = out[arm] | ({"kid": {k: 1000 * v for k, v in out[arm]["kid"].items() if k != "per_seed"}} if "kid" in out[arm] else {})
            print(f"| {arm} | {r['clip']['mean']:.3f} | {cell(r, 'pick', 2)} | {cell(r, 'cmmd', 2)} | {cell(r, 'fid', 1)} | {cell(r, 'kid', 1)} |")
    print("\n| Method | Version | Seeds | PickScore | FID | PickScore minus full | FID minus full | Gain kept | Wins against full |\n|---|---|---:|---:|---:|---|---|---:|---:|")
    for host in HOSTS:
        for version in VERSIONS:
            r = out.get(f"{host}_{version}")
            if r is None:
                continue
            delta = f"{ci(r['pick_minus_full'])} | {r['fid_minus_full']['mean']:+.1f} ({r['fid_minus_full']['min']:+.1f} to {r['fid_minus_full']['max']:+.1f}) | {100 * r['pick_gain_kept']:.0f}% | {r['pick_win_rate_vs_full']:.2f}" if "pick_minus_full" in r and "fid_minus_full" in r else " | | |"
            print(f"| {NAMES[host] if version == 'full' else ''} | {VERSIONS[version]} | {len(r['seeds'])} | {cell(r, 'pick', 2)} | {cell(r, 'fid', 1)} | {delta} |")
    print(f"\nCaptions {FRESH} to {n - 1} only, PickScore:\n")
    print("| Method | One constant minus full | Two constants minus full | Two minus one | Gain kept: one, two |\n|---|---|---|---|---|")
    for host in HOSTS:
        one, two = out.get(f"{host}_const", {}).get("fresh"), out.get(f"{host}_const2", {}).get("fresh")
        if one and two:
            print(f"| {NAMES[host]} | {ci(one['pick_minus_full'])} | {ci(two['pick_minus_full'])} | {ci(two['pick_minus_const'])} | {100 * one['pick_gain_kept']:.0f}%, {100 * two['pick_gain_kept']:.0f}% |")


if __name__ == "__main__":
    main()
