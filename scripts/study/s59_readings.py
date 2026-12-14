"""Study 59: does the bias alone give the adapter's images, and not only its score?

Every table so far says how much of a score an arm keeps. Two arms can have the same score with
different pictures, a few-step LoRA can change how light and how sharp an image is, and none of
that shows in a mean PickScore. No image is generated here: the scorer has cached one CLIP
embedding per image (`emb`) and study 46 one DINOv2 embedding (`dino`) and four numbers of the
image itself (`stats`). This table reads them for every arm of the studies named in TAGS.

  to_full       per caption, the cosine distance between the arm's image and the full adapter's
                image of the same caption and noise; its median over captions
  to_ref25      the same to the base model's 25-step image with guidance
  seed_floor    the distance between the full adapter's own images of noise seeds 0 and 1: what
                "another image of the same caption" means in this embedding. For CLIP the two
                seeds of the run at scale, for DINOv2 study 22's second seed. Fresh S45
                samples require both seeds of the same captions and the same scorer.
                Without a second seed the absolute paired distances are still reported.
  ratio         the median of to_full over the median of seed_floor on the same captions, with a
                bootstrap interval over captions. 0: the same image; 1: as far from the
                adapter's image as another seed is
  brightness, high_frequency
                mean luminance and the high-frequency share of the luminance spectrum (columns
                three and four of study 46's `stats`), with their differences to the full adapter
                (`_minus_full`, paired by caption) and the share as a multiple of the adapter's

The arms to read them by: `<host>_b64` (study 22's bias alone, on the tag with more captions of
necessity500 and necessity), next to the random constants `<host>_rand2` (study 22) and
`<host>_rot90` (study 56), which are a bias of the same size in a direction that means nothing,
and `none_<sampler>`, the base model at 4 steps from the same noise. Study 41's distance between
two seeds of an arm is read here in both embeddings as well (study 41 has it in CLIP's only).

    python scripts/study/s59_readings.py [table]
        Reads runs/study/quality_features (and the run at scale under runs/pod), writes
        results/study/s59_readings.json. Arms, embeddings and studies that are not there are left
        out, so it can run after any job and again at the end.

The DINOv2 readings need `dino` of both seeds: s46_more_scores.py with --scores dino inside the
chunk loops of study 22 (MORE in the queue), before the images are pruned. The rule of the
analysis plan is read by s52_rules.py from the block "bias" of the result. Written without any of
the real embeddings at hand: the table was tried on made-up ones whose distances are known.
"""
from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import evaluation_cache as provenance  # noqa: E402
from adapters import ADAPTERS  # noqa: E402
from s46_more_scores import STATS  # noqa: E402

from wspd import config  # noqa: E402
from wspd.metrics import paired_bootstrap  # noqa: E402

FEATS = config.RUNS / "study" / "quality_features"
POD = config.ROOT / "runs" / "pod" / "study" / "quality_features"  # the run at scale as the laptop holds it; on the rented machine a link to FEATS
RESULT = config.RESULTS / "study" / "s59_readings.json"
HOSTS = ["lcm", "tcd", "pcm", "hyper4", "flash"]
KINDS = {"emb": "CLIP", "dino": "DINOv2"}  # the scorer's CLIP ViT-L/14-336 embedding and study 46's DINOv2 ViT-L/14 one
DRAWS = 2000  # bootstrap draws of every interval here
# Tag -> whose captions its images are of, and which noise seed of study 7 they share. With study 7's
# captions ("coco": items 0 on of the fixed order) an arm the tag has no copy of is looked up under
# study 7's own name.
TAGS = {
    "necessity": ("coco", 0), "necessity500": ("coco", 0), "necessityseed1": ("coco", 1), "captionmeans": ("coco", 0), "dose": ("coco", 0),
    "biasgeometry": ("coco", 0), "resample": ("coco", 0), "tonenull": ("coco", 0), "heldout": ("heldout", 0), "nonphoto": ("nonphoto", 0),
}
# Where an arm has images of noise seeds 0 and 1 for the same captions: the two prefixes of its
# feature files. "" and "seed1_" are the run at scale.
PAIRS = {"coco": [("", "seed1_"), ("necessity500_", "necessityseed1_"), ("necessity_", "necessityseed1_")], "heldout": [("heldout_", "heldouts1_")]}
BIAS = ("b64", ("necessity500", "necessity"))  # the arm the rule reads, and the tags it may be read on
NULLS = {"rand2": "necessity", "rot90": "biasgeometry"}  # random constants of the bias's size, and the tag each is in
BETWEEN = ("full", "b64", "bloo", "nc64s")  # study 22's arms that have a second seed
RULE = {"within": 0.5, "apart": 1.0, "brightness": 0.02, "high_frequency": 0.10, "methods": 4}  # see rule() below


def unit(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per row, one minus the cosine of the two embeddings. DINOv2's are stored as the model gives
    them and CLIP's at length one; both are brought to length one here."""
    return 1.0 - (unit(a) * unit(b)).sum(1)


@lru_cache(maxsize=4)
def draws(n: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, size=(DRAWS, n))


def middle(x: np.ndarray) -> dict:
    """Median over captions with a 95% bootstrap interval, and the mean beside it."""
    lo, hi = np.percentile(np.median(x[draws(len(x))], axis=1), [2.5, 97.5])
    return {"median": float(np.median(x)), "lo": float(lo), "hi": float(hi), "mean": float(x.mean())}


def against(x: np.ndarray, y: np.ndarray, paired: bool, centre=np.median) -> dict | None:
    """The centre of x over the centre of y with a bootstrap interval: the same captions drawn for
    both where the two are paired, each drawn on its own otherwise."""
    if not np.isfinite(x).all() or not np.isfinite(y).all() or centre(y) <= 0:
        return None
    ix = draws(len(x))
    iy = ix if paired else draws(len(y), 1)
    denom = centre(y[iy], axis=1)
    if (denom <= 0).any():
        return None
    lo, hi = np.percentile(centre(x[ix], axis=1) / denom, [2.5, 97.5])
    return {"ratio": float(centre(x) / centre(y)), "lo": float(lo), "hi": float(hi)}


def stored(kind: str, tag: str, arm: str) -> Path | None:
    """The feature file of an arm: the tag's own, else study 7's of the same captions and noise
    (the longer of the laptop's and the run at scale's)."""
    family, seed = TAGS[tag]
    own = FEATS / f"{tag}_{kind}__{arm}.npy"
    if own.exists() or family != "coco":
        return own if own.exists() else None
    name = f"{f'seed{seed}_' if seed else ''}{kind}__{arm}.npy"
    there = [folder / name for folder in (FEATS, POD) if (folder / name).exists()]
    return max(there, key=lambda p: len(np.load(p, mmap_mode="r")), default=None)


@lru_cache(maxsize=32)
def read(path: Path) -> np.ndarray:
    return np.load(path)


def load(kind: str, tag: str, arm: str) -> np.ndarray | None:
    path = stored(kind, tag, arm)
    return None if path is None else read(path)


@lru_cache(maxsize=None)
def seed_pair(kind: str, family: str, h: str) -> tuple | None:
    """Per caption, the distance between the full adapter's images of seeds 0 and 1, from the
    longest pair of files of these captions that one folder holds, and the two file names."""
    best = None
    for first, second in PAIRS.get(family, []):
        for folder in ((FEATS,) if family == "heldout" else (FEATS, POD)):
            a, b = folder / f"{first}{kind}__{h}_full.npy", folder / f"{second}{kind}__{h}_full.npy"
            if a.exists() and b.exists():
                n = min(len(np.load(a, mmap_mode="r")), len(np.load(b, mmap_mode="r")))
                if family == "heldout":
                    one, two = (provenance.read_features(folder, tag, [kind]) for tag in ("heldout", "heldouts1"))
                    provenance.check_pair(one, two, kind)
                    if any(len(np.load(path, mmap_mode="r")) != len(one["ids"]) for path in (a, b)):
                        continue
                if best is None or n > best[0]:
                    best = (n, a, b)
    if best is None:
        return None
    n, a, b = best
    return distance(np.load(a)[:n], np.load(b)[:n]), [a.name, b.name]


def seed_floor(kind: str, tag: str, h: str) -> tuple | None:
    """Only a second seed of this same set of captions can serve as its reference."""
    own = seed_pair(kind, TAGS[tag][0], h)
    return (own[0], True, own[1]) if own is not None else None


def reading(kind: str, tag: str, h: str, arm: str) -> dict | None:
    """One arm in one embedding: its distances to the full adapter's image and to the 25-step
    image, and the first against the seed-to-seed distance."""
    x, full = load(kind, tag, arm), load(kind, tag, f"{h}_full")
    if x is None or full is None:
        return None
    n = min(len(x), len(full))
    r = {"captions": n}
    d = None
    if arm != f"{h}_full":
        d = distance(x[:n], full[:n])
        if not np.isfinite(d).all():
            print(f"  {tag} {arm}: {KINDS[kind]} distances are not all finite, left out", flush=True)
            return None
        r["to_full"] = middle(d)
    ref = load(kind, tag, "ref_base25")
    if ref is not None:
        k = min(len(x), len(ref))
        r["to_ref25"] = {**middle(distance(x[:k], ref[:k])), "captions": k}
    floor = seed_floor(kind, tag, h)
    if floor is not None and d is not None:
        f, paired, source = floor
        m = min(n, len(f)) if paired else n
        f = f[:m] if paired else f
        ratio = against(d[:m], f, paired)
        if ratio is None:
            return r
        r["seed_floor"] = {"median": float(np.median(f)), "captions": len(f), "paired": paired, "from": source}
        r["ratio"] = {**ratio, "captions": m, "paired": paired}
        if paired:
            r["closer_than_the_other_seed"] = float((d[:m] < f).mean())
    return r


def look(tag: str, h: str, arm: str) -> dict:
    """Brightness and the high-frequency share of an arm, and their differences to the full adapter."""
    s, f = load("stats", tag, arm), load("stats", tag, f"{h}_full")
    light, fine = STATS.index("brightness"), STATS.index("high_frequency")
    if s is None or s.shape[1] <= fine:  # a file from before the two columns were added
        return {}
    r = {"brightness": float(s[:, light].mean()), "high_frequency": float(s[:, fine].mean())}
    if arm != f"{h}_full" and f is not None and f.shape[1] > fine:
        n = min(len(s), len(f))
        s, f = s[:n].astype(np.float64), f[:n].astype(np.float64)
        r.update(look_captions=n, brightness_minus_full=paired_bootstrap(s[:, light] - f[:, light], n=DRAWS), high_frequency_minus_full=paired_bootstrap(s[:, fine] - f[:, fine], n=DRAWS))
        if f[:, fine].mean() > 0:  # the share of the full adapter's share: 1.1 is a tenth more fine detail
            r["high_frequency_ratio"] = float(s[:, fine].mean() / f[:, fine].mean())
    return r


def arms_of(tag: str) -> list:
    """Every arm that has a feature this table reads under the tag."""
    return sorted({p.stem.split("__")[1] for kind in (*KINDS, "stats") for p in FEATS.glob(f"{tag}_{kind}__*.npy")})


def say(arm: str, row: dict) -> None:
    line = f"  {arm:20s}"
    for kind, name in KINDS.items():
        r = row.get(kind, {})
        if "to_full" in r:
            line += f" | {name} to full {r['to_full']['median']:.3f} [{r['to_full']['lo']:.3f}, {r['to_full']['hi']:.3f}]"
        if "ratio" in r:
            line += f", x seed {r['ratio']['ratio']:.2f} [{r['ratio']['lo']:.2f}, {r['ratio']['hi']:.2f}]" + ("" if r["ratio"]["paired"] else " (other captions)")
        if "closer_than_the_other_seed" in r:
            line += f", closer than the other seed {100 * r['closer_than_the_other_seed']:.0f}%"
        if "to_ref25" in r:
            line += f" | {name} to the 25-step image {r['to_ref25']['median']:.3f}"
    if "brightness" in row:
        line += f" | brightness {row['brightness']:.3f}, high-frequency share {row['high_frequency']:.3f}"
    a = row.get("brightness_minus_full")
    if a:
        line += f" | minus full {a['mean']:+.3f} [{a['lo']:+.3f}, {a['hi']:+.3f}]" + (f", share x {row['high_frequency_ratio']:.2f}" if "high_frequency_ratio" in row else "")
    print(line, flush=True)


def tag_rows(tag: str, h: str, arms: list) -> dict:
    """The rows of one host under one tag: its own arms, its full adapter, and the base model at 4
    steps from the same noise."""
    full, none = f"{h}_full", f"none_{ADAPTERS[h].sampler}"
    own = [a for a in arms if a.split("_")[0] == h and a != full]
    if not own:  # nothing of this host was made for the tag: its references alone are study 7's, not this study's
        return {}
    rows = {}
    for arm in [*own, full, none]:
        row = {kind: r for kind in KINDS if (r := reading(kind, tag, h, arm)) is not None}
        row.update(look(tag, h, arm))
        if row:
            rows[arm] = row
    return rows


def between_seeds() -> dict:
    """Study 41's reading for the laptop's second seed, in both embeddings: the distance between
    the images of seeds 0 and 1 of an arm, and that distance against the full adapter's. With
    embeddings of length one the squared distance study 41 takes is twice the distance here, so
    the ratios of the means are the same numbers."""
    out = {}
    for h in HOSTS:
        names = {**{v: f"{h}_{v}" for v in BETWEEN}, "none": f"none_{ADAPTERS[h].sampler}"}
        for kind in KINDS:
            pairs = {}
            for v, arm in names.items():
                first = max((p for p in (FEATS / f"{t}_{kind}__{arm}.npy" for t in ("necessity500", "necessity")) if p.exists()), key=lambda p: len(np.load(p, mmap_mode="r")), default=None)
                second = FEATS / f"necessityseed1_{kind}__{arm}.npy"
                if first is not None and second.exists():
                    pairs[v] = (read(first), read(second))
            if "full" not in pairs:
                continue
            n = min(len(x) for pair in pairs.values() for x in pair)
            dist = {v: distance(a[:n], b[:n]) for v, (a, b) in pairs.items()}
            out.setdefault(h, {})[kind] = rows = {"captions": n, "arms": {}}
            for v, d in dist.items():
                rows["arms"][v] = r = {"distance": middle(d)}
                if v != "full" and (ratio := against(d, dist["full"], True, centre=np.mean)) is not None:
                    r["against_the_full_adapter"] = ratio
            print(f"  {h:7s} {KINDS[kind]:7s} ({n} captions): " + " | ".join(f"{v} {r['distance']['mean']:.3f}" + (f" (x full {r['against_the_full_adapter']['ratio']:.2f} [{r['against_the_full_adapter']['lo']:.2f}, {r['against_the_full_adapter']['hi']:.2f}])" if "against_the_full_adapter" in r else "") for v, r in rows["arms"].items()), flush=True)
    return out


def bias_rows(hosts: dict) -> dict:
    """What the rule reads, per host: the bias alone on the tag where it has the most captions,
    per embedding and for the look, and the random constants beside it."""
    variant, tags = BIAS
    out = {}
    for h, by_tag in hosts.items():
        row = {}
        for kind in KINDS:
            have = [(by_tag[t][f"{h}_{variant}"][kind], t) for t in tags if by_tag.get(t, {}).get(f"{h}_{variant}", {}).get(kind, {}).get("ratio", {}).get("paired")]
            if have:
                r, t = max(have, key=lambda x: x[0]["ratio"]["captions"])
                row[kind] = {"tag": t, **r}
        have = [(by_tag[t][f"{h}_{variant}"], t) for t in tags if "look_captions" in by_tag.get(t, {}).get(f"{h}_{variant}", {})]
        if have:
            r, t = max(have, key=lambda x: x[0]["look_captions"])
            row["look"] = {"tag": t, **{k: v for k, v in r.items() if k not in KINDS}}
        nulls = {name: {kind: by_tag[t][f"{h}_{name}"][kind]["ratio"] for kind in KINDS if "ratio" in by_tag[t][f"{h}_{name}"].get(kind, {})} for name, t in NULLS.items() if f"{h}_{name}" in by_tag.get(t, {})}
        nulls = {name: r for name, r in nulls.items() if r}
        if nulls:
            row["null"] = nulls
        if row:
            out[h] = row
    return out


def rule(bias: dict) -> dict:
    """The analysis plan's two readings, as s52_rules.py reads them from the block "bias".
    Images: the bias gives the adapter's images if its median DINOv2 distance to the full
    adapter's image is at most RULE["within"] of the seed-to-seed distance on RULE["methods"]
    methods; it gives other images of the same score if it is RULE["apart"] of it or more on
    that many; anything else is reported. Look: mean luminance within RULE["brightness"] of the
    full adapter's and the high-frequency share within RULE["high_frequency"] of it, as a share
    of it, on that many methods; while too few methods are read to say either way, reported."""
    out = {}
    ratios = {h: r["dino"]["ratio"]["ratio"] for h, r in bias.items() if "dino" in r}
    if ratios:
        inside, outside = [h for h, v in ratios.items() if v <= RULE["within"]], [h for h, v in ratios.items() if v >= RULE["apart"]]
        out["images"] = {"ratios": ratios, "inside": inside, "outside": outside, "outcome": "holds" if len(inside) >= RULE["methods"] else "fails" if len(outside) >= RULE["methods"] else "reported"}
    looks = {h: (r["look"]["brightness_minus_full"]["mean"], r["look"]["high_frequency_ratio"]) for h, r in bias.items() if "high_frequency_ratio" in r.get("look", {})}
    if looks:
        inside = [h for h, (light, fine) in looks.items() if abs(light) <= RULE["brightness"] and abs(fine - 1) <= RULE["high_frequency"]]
        # It fails once so many methods are outside that the number asked for cannot be reached with all five read.
        out["look"] = {"brightness_minus_full": {h: v[0] for h, v in looks.items()}, "high_frequency_ratio": {h: v[1] for h, v in looks.items()}, "inside": inside, "outcome": "holds" if len(inside) >= RULE["methods"] else "fails" if len(looks) - len(inside) > len(HOSTS) - RULE["methods"] else "reported"}
    return out


def table() -> None:
    for cache in (draws, read, seed_pair):  # a second call in one process must not read the first call's files
        cache.cache_clear()
    results = {"draws": DRAWS, "thresholds": RULE, "hosts": {}}
    for tag in TAGS:
        arms = arms_of(tag)
        if not arms:
            continue
        print(f"\n{tag} ({len(arms)} arms with features)", flush=True)
        for h in HOSTS:
            rows = tag_rows(tag, h, arms)
            if rows:
                results["hosts"].setdefault(h, {})[tag] = rows
                for arm, row in rows.items():
                    say(arm, row)
    print("\nBetween the two seeds of study 22's arms (mean distance; x full is that distance against the full adapter's)", flush=True)
    between = between_seeds()
    if between:
        results["between_seeds"] = between
    else:
        print("  no arm has both seeds", flush=True)
    results["bias"] = bias = bias_rows(results["hosts"])
    results["rule"] = verdicts = rule(bias)
    variant = BIAS[0]
    print(f"\nThe bias alone ({variant}) against the full adapter", flush=True)
    for h, r in bias.items():
        line = f"  {h:7s}"
        for kind, name in KINDS.items():
            if kind in r:
                line += f" | {name} x seed {r[kind]['ratio']['ratio']:.2f} [{r[kind]['ratio']['lo']:.2f}, {r[kind]['ratio']['hi']:.2f}] ({r[kind]['ratio']['captions']} captions of {r[kind]['tag']})"
        for name, by_kind in r.get("null", {}).items():
            line += f" | {name} " + ", ".join(f"{KINDS[kind]} {v['ratio']:.2f}" for kind, v in by_kind.items())
        if "look" in r:
            line += f" | brightness minus full {r['look']['brightness_minus_full']['mean']:+.3f}" + (f", high-frequency share x {r['look']['high_frequency_ratio']:.2f}" if "high_frequency_ratio" in r["look"] else "")
        print(line, flush=True)
    if "images" in verdicts:
        v = verdicts["images"]
        print(f"Images: at most {RULE['within']} of the seed-to-seed distance in DINOv2 on {len(v['inside'])} of {len(v['ratios'])} methods, {RULE['apart']} or more on {len(v['outside'])}: {v['outcome']}", flush=True)
    else:
        print("Images: no DINOv2 embedding of the bias alone with both seeds of the full adapter; the rule is not read", flush=True)
    if "look" in verdicts:
        v = verdicts["look"]
        print(f"Look: within {RULE['brightness']} in brightness and {100 * RULE['high_frequency']:.0f}% in high-frequency share on {len(v['inside'])} of {len(v['brightness_minus_full'])} methods: {v['outcome']}", flush=True)
    RESULT.write_text(json.dumps(results, indent=1))


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "table"
    assert mode == "table", f"this script has one mode, table: {mode!r}"
    table()


if __name__ == "__main__":
    main()
