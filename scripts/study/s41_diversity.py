"""Study 41: do the reduced forms sample as the full adapter does? Diversity, read from stored embeddings.

No image is generated. The run at scale (study 7: 5,000 COCO captions, three noise seeds) stored
one CLIP embedding per image, from the encoder CMMD uses. Two readings of them:

  between seeds    For a caption, the mean squared distance between the images of its three
                   seeds. A sampler that returns nearly the same picture for every seed scores
                   low. Averaged over captions, with a bootstrap interval; differences between
                   arms are paired by caption.
  recall, density  Sets of 5,000 generated images against the 5,000 real photos, with k = 5
                   nearest neighbours. Precision and recall as in Kynkaanniemi et al. (2019):
                   the share of generated images inside the real set's neighbourhoods, and the
                   share of photos inside the generated set's. Density and coverage as in Naeem
                   et al. (2020). One value per seed; the mean and the range over seeds are kept.

When study 22's second seed has been run on the laptop (200 captions, seeds 0 and 1), the distance
between the two seeds is also read for the bias alone and the adapter without its bias.

    python scripts/study/s41_diversity.py
    Writes results/study/s41_diversity.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from adapters import ADAPTERS  # noqa: E402

from wspd import config  # noqa: E402

POD = config.ROOT / "runs" / "pod" / "study" / "quality_features"  # the run at scale
FEATS = config.RUNS / "study" / "quality_features"  # the laptop runs
RESULT = config.RESULTS / "study" / "s41_diversity.json"
HOSTS = ["lcm", "tcd", "pcm", "hyper4", "flash"]
SEEDS = ("", "seed1_", "seed2_")
FORMS = ("full", "rank1", "const", "const2")
REFERENCES = ("ref_base25", "base4_guided", "none_ddim", "none_lcm", "none_tcd")
K = 5


def seeds_of(arm: str) -> list:
    """The stored embeddings of an arm, one array per seed that has it."""
    paths = [POD / f"{pre}emb__{arm}.npy" for pre in SEEDS]
    return [np.load(p).astype(np.float64) for p in paths if p.exists()]


def between_seeds(e: list) -> np.ndarray:
    """Per caption, the mean squared distance over the pairs of seeds."""
    pairs = [(i, j) for i in range(len(e)) for j in range(i + 1, len(e))]
    return sum(((e[i] - e[j]) ** 2).sum(1) for i, j in pairs) / len(pairs)


def between_captions(e: list, seed: int = 0) -> float:
    """Mean squared distance between images of different captions with the same seed."""
    perm = np.random.default_rng(seed).permutation(len(e[0]))
    perm = np.where(perm == np.arange(len(perm)), np.roll(perm, 1), perm)  # no caption paired with itself
    return float(np.mean([((x - x[perm]) ** 2).sum(1).mean() for x in e]))


def interval(x: np.ndarray, n: int = 2000, seed: int = 0) -> dict:
    idx = np.random.default_rng(seed).integers(0, len(x), size=(n, len(x)))
    lo, hi = np.percentile(x[idx].mean(1), [2.5, 97.5])
    return {"mean": float(x.mean()), "lo": float(lo), "hi": float(hi)}


def ratio(x: np.ndarray, y: np.ndarray, n: int = 2000, seed: int = 0) -> dict:
    """Mean of x against mean of y over the same captions, with a bootstrap interval."""
    idx = np.random.default_rng(seed).integers(0, len(x), size=(n, len(x)))
    lo, hi = np.percentile(x[idx].mean(1) / y[idx].mean(1), [2.5, 97.5])
    return {"ratio": float(x.mean() / y.mean()), "lo": float(lo), "hi": float(hi)}


def squared_distances(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """All pairs, in single precision and in one array: the sets have 5,000 images each."""
    a, b = a.astype(np.float32), b.astype(np.float32)
    d = a @ b.T
    d *= -2
    d += (a * a).sum(1)[:, None]
    d += (b * b).sum(1)[None, :]
    return np.maximum(d, 0.0, out=d)


def radii(x: np.ndarray, k: int = K) -> np.ndarray:
    """Squared distance of every point to its k-th nearest neighbour in its own set."""
    d = squared_distances(x, x)
    np.fill_diagonal(d, np.inf)
    d.partition(k - 1, axis=1)
    return d[:, k - 1].copy()


def set_measures(real: np.ndarray, real_radii: np.ndarray, fake: np.ndarray, k: int = K) -> dict:
    own = radii(fake, k)
    d = squared_distances(real, fake)  # photos x generated
    in_real = d <= real_radii[:, None]  # generated image j inside photo i's neighbourhood
    in_fake = d <= own[None, :]  # photo i inside generated image j's neighbourhood
    del d
    return {
        "precision": float(in_real.any(0).mean()),
        "recall": float(in_fake.any(1).mean()),
        "density": float(in_real.sum() / (k * fake.shape[0])),
        "coverage": float(in_real.any(1).mean()),
    }


def at_scale() -> dict:
    out = {"captions": None, "seeds": len(SEEDS), "k": K, "references": {}, "hosts": {}}
    real = seeds_of("real")
    real_radii = [radii(r) for r in real]
    ref = between_seeds(seeds_of("ref_base25"))
    out["captions"] = len(ref)

    def row(arm: str, full: np.ndarray | None = None) -> dict | None:
        e = seeds_of(arm)
        if not e:
            return None
        r = {"seeds": len(e)}
        if len(e) > 1:
            w = between_seeds(e)
            r["between_seeds"] = interval(w)
            r["between_captions"] = between_captions(e)
            r["against_the_25_step_base"] = ratio(w, ref)
            if full is not None:
                r["against_the_full_adapter"] = ratio(w, full)
        per_seed = [set_measures(real[i], real_radii[i], x) for i, x in enumerate(e)]
        for what in per_seed[0]:
            values = [p[what] for p in per_seed]
            r[what] = {"mean": float(np.mean(values)), "lo": float(min(values)), "hi": float(max(values))}
        return r

    def say(arm: str, r: dict) -> None:
        b = r.get("between_seeds")
        dist = f"between seeds {b['mean']:.3f} [{b['lo']:.3f}, {b['hi']:.3f}] | x 25-step base {r['against_the_25_step_base']['ratio']:.2f}" if b else "one seed"
        dist += f" | x full {r['against_the_full_adapter']['ratio']:.2f} [{r['against_the_full_adapter']['lo']:.2f}, {r['against_the_full_adapter']['hi']:.2f}]" if "against_the_full_adapter" in r else ""
        print(f"  {arm:18s} {dist} | recall {r['recall']['mean']:.3f} ({r['recall']['lo']:.3f} to {r['recall']['hi']:.3f}) | precision {r['precision']['mean']:.3f} | density {r['density']['mean']:.3f} | coverage {r['coverage']['mean']:.3f}", flush=True)

    print(f"References ({out['captions']} captions, {len(SEEDS)} seeds, k = {K})", flush=True)
    for arm in REFERENCES:
        r = row(arm)
        if r:
            out["references"][arm] = r
            say(arm, r)
    for h in HOSTS:
        print(h, flush=True)
        full = between_seeds(seeds_of(f"{h}_full"))
        out["hosts"][h] = rows = {}
        for v in (*FORMS, "const_step"):
            r = row(f"{h}_{v}", None if v == "full" else full)
            if r:
                rows[v] = r
                say(f"{h}_{v}", r)
    return out


def two_seeds() -> dict | None:
    """The laptop's second seed of study 22: the distance between seeds 0 and 1 on its captions."""
    out = {}
    for h in HOSTS:
        first = {v: FEATS / f"necessity500_emb__{h}_{v}.npy" for v in ("full", "b64", "bloo", "nc64s")}
        second = {v: FEATS / f"necessityseed1_emb__{h}_{v}.npy" for v in first}
        none = [FEATS / f"{tag}_emb__none_{ADAPTERS[h].sampler}.npy" for tag in ("necessity500", "necessityseed1")]
        if not all(p.exists() for p in [*first.values(), *second.values(), *none]):
            continue
        n = min(len(np.load(p, mmap_mode="r")) for p in [*first.values(), *second.values(), *none])
        dist = {v: ((np.load(first[v])[:n].astype(np.float64) - np.load(second[v])[:n]) ** 2).sum(1) for v in first}
        dist["none"] = ((np.load(none[0])[:n].astype(np.float64) - np.load(none[1])[:n]) ** 2).sum(1)
        out[h] = rows = {"captions": n, "arms": {}}
        for v, w in dist.items():
            rows["arms"][v] = r = {"between_seeds": interval(w)}
            if v != "full":
                r["against_the_full_adapter"] = ratio(w, dist["full"])
        print(f"{h:7s} ({n} captions, seeds 0 and 1): " + " | ".join(f"{v} {r['between_seeds']['mean']:.3f}" + (f" (x full {r['against_the_full_adapter']['ratio']:.2f} [{r['against_the_full_adapter']['lo']:.2f}, {r['against_the_full_adapter']['hi']:.2f}])" if v != "full" else "") for v, r in rows["arms"].items()), flush=True)
    return out or None


def main() -> None:
    results = {"at_scale": at_scale()}
    print("\nThe bias alone and the adapter without it, two seeds on the laptop", flush=True)
    second = two_seeds()
    if second:
        results["two_seeds"] = second
    else:
        print("  not run yet", flush=True)
    RESULT.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
