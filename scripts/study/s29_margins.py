"""Study 29: the main test read again as a non-inferiority test, with two references.

No image is generated. The per-image PickScores of the run at scale (study 7: 5,000 COCO
captions, seeds 0 to 2) and of studies 10 and 13 are read from runs/pod/study/quality_features.

Primary reading: the paired difference in PickScore between a reduced form and the same
adapter's full version, seeds averaged within a caption, with a bootstrap interval over captions.
Each comparison uses the same image seeds for the form, full adapter and all references.
Study 7's const_step and the transfer and training evaluations use only image seed 0.
Study 10's three training seeds change the fitted weights, not the evaluation noise.
A form is "not worse by more than m" when the interval's lower end is above -m. Two margins are
reported, 0.1 and 0.2 points. The analysis plan (docs/ANALYSIS_PLAN.md, agreed on 10 December
2026) makes 0.1 the margin that decides; the reading at 0.2 stays as a sensitivity reading and
decides nothing. The plan was written with this study's numbers already seen, so this table is the
development result: the test that counts is study 45's, on captions 5,000 to 9,999. Yardsticks for
a margin: the difference between two public adapters, and the difference between two seeds of one
adapter.

Secondary reading: the share of the full adapter's gain that a form keeps, against
  the base model at 4 steps without guidance, with DDIM for every method (one common reference;
  study 7 used each method's own sampler, which gives LCM-LoRA and Flash a lower floor), and
  the base model at 4 DDIM steps with guidance 7.5 (8 network evaluations).
A share is not printed when its denominator is within 10 standard errors of zero.

    python scripts/study/s29_margins.py        # writes results/study/s29_margins.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from adapters import ADAPTERS  # noqa: E402

from wspd import config  # noqa: E402

FEATS = config.ROOT / "runs" / "pod" / "study" / "quality_features"
RESULT = config.RESULTS / "study" / "s29_margins.json"
HOSTS = ["lcm", "tcd", "pcm", "hyper4", "flash"]
FORMS = ["rank1", "const_step", "const", "const2"]
MARGINS = (0.1, 0.2)
FRESH = 100  # the two-constant form was designed on the first 100 captions
DRAWS = 2000
SEEDS = (0, 1, 2)
CAPTIONS, TRANSFER_CAPTIONS, TRAINED_CAPTIONS = 5000, 1000, 500


def pick(arm: str, tag: str, n: int) -> np.ndarray:
    """Require a complete score vector for the fixed caption order of this run."""
    path = FEATS / f"{tag}pick__{arm}.npy"
    x = np.load(path)
    if x.shape != (n,) or not np.isfinite(x).all():
        raise ValueError(f"{path}: expected {n} finite PickScores, got shape {x.shape}")
    return x


def scores(arm: str, seeds: tuple[int, ...] = SEEDS) -> np.ndarray:
    """Average study 7 scores over the specified image seeds, never an arm-specific subset."""
    return np.mean([pick(arm, f"seed{s}_" if s else "", CAPTIONS) for s in seeds], axis=0)


def interval(delta: np.ndarray, rng) -> dict:
    idx = rng.integers(0, len(delta), size=(DRAWS, len(delta)), dtype=np.int32)
    lo, hi = np.percentile(delta[idx].mean(1), [2.5, 97.5])
    return {"mean": float(delta.mean()), "lo": float(lo), "hi": float(hi), "captions": len(delta)}


def share(x: np.ndarray, floor: np.ndarray, full: np.ndarray, rng) -> dict | None:
    """Share of the gain kept, or None when the gain is within 10 standard errors of zero."""
    gain = full - floor
    if len(gain) < 2 or not np.isfinite(gain).all() or not np.isfinite(x).all():
        return None
    se = gain.std(ddof=1) / len(gain) ** 0.5
    if se <= 0 or gain.mean() < 10 * se:
        return None
    idx = rng.integers(0, len(x), size=(DRAWS, len(x)), dtype=np.int32)
    denom = full[idx].mean(1) - floor[idx].mean(1)
    if (denom <= 0).any():
        return None
    r = (x[idx].mean(1) - floor[idx].mean(1)) / denom
    lo, hi = np.percentile(r, [2.5, 97.5])
    return {"share": float((x.mean() - floor.mean()) / gain.mean()), "lo": float(lo), "hi": float(hi)}


def pct(s: dict | None) -> str:
    return "   n/a" if s is None else f"{100 * s['share']:5.1f}%"


def main() -> None:
    rng = np.random.default_rng(0)
    floor = scores("none_ddim")
    guided = scores("base4_guided")
    long = scores("ref_base25")
    results = {"margins": list(MARGINS), "captions": len(floor), "base": {"4_steps_no_guidance_ddim": float(floor.mean()), "4_steps_guidance_7.5": float(guided.mean()), "25_steps_guidance_7.5": float(long.mean())}, "hosts": {}, "yardsticks": {}}
    results["image_seeds"] = {"base_and_full": list(SEEDS), "const_step": [0], "other_forms": list(SEEDS), "transfer": [0], "trained": [0]}
    print(f"base model: 4 steps without guidance {floor.mean():.2f} | 4 steps with guidance 7.5 {guided.mean():.2f} | 25 steps with guidance 7.5 {long.mean():.2f}   ({len(floor)} captions)")

    full = {h: scores(f"{h}_full") for h in HOSTS}
    # Yardsticks: two public adapters against each other, and one adapter against itself on another seed.
    for a, b in (("lcm", "tcd"), ("tcd", "pcm"), ("pcm", "hyper4"), ("lcm", "flash")):
        results["yardsticks"][f"{a}_full minus {b}_full"] = interval(full[a] - full[b], rng)
    for h in HOSTS:
        a, b = scores(f"{h}_full", (0,)), scores(f"{h}_full", (1,))
        results["yardsticks"][f"{h}_full, seed 0 minus seed 1"] = {**interval(a - b, rng), "sd_per_caption": float((a - b).std(ddof=1))}
    print("\nyardsticks for a margin")
    for k, v in results["yardsticks"].items():
        print(f"  {k:32s} {v['mean']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}]")

    for h in HOSTS:
        own = scores(f"none_{ADAPTERS[h].sampler}")
        results["hosts"][h] = rows = {"full": float(full[h].mean()), "none_own_sampler": float(own.mean()), "full_minus_guided_base": interval(full[h] - guided, rng), "forms": {}}
        print(f"\n{h}: full {full[h].mean():.2f} | minus the guided base {rows['full_minus_guided_base']['mean']:+.2f} | no adapter with its own sampler {own.mean():.2f}, with DDIM {floor.mean():.2f}")
        for form in FORMS:
            seeds = (0,) if form == "const_step" else SEEDS
            x, ref, ddim, sampler, cfg = (scores(arm, seeds) for arm in (
                f"{h}_{form}", f"{h}_full", "none_ddim", f"none_{ADAPTERS[h].sampler}", "base4_guided",
            ))
            d = interval(x - ref, rng)
            fresh = interval((x - ref)[FRESH:], rng)
            one = scores(f"{h}_{form}", (0,)) - scores(f"{h}_full", (0,))
            rows["forms"][form] = r = {
                "seeds": len(seeds), "minus_full": d, "minus_full_fresh_captions": fresh,
                "not_worse_by": {str(m): bool(d["lo"] > -m) for m in MARGINS},
                "kept_against_no_guidance": share(x, ddim, ref, rng), "kept_against_own_sampler": share(x, sampler, ref, rng), "kept_against_guided_base": share(x, cfg, ref, rng),
                # What a paired difference would look like in a smaller run: 1,000 captions, one seed.
                "half_width_at_1000_captions_one_seed": float(1.96 * one.std(ddof=1) / 1000**0.5),
            }
            print(f"  {form:11s} minus full {d['mean']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}] | not worse by 0.1: {'yes' if r['not_worse_by']['0.1'] else 'no ':3s} by 0.2: {'yes' if r['not_worse_by']['0.2'] else 'no ':3s} | kept against no guidance {pct(r['kept_against_no_guidance'])}, own sampler {pct(r['kept_against_own_sampler'])}, guided base {pct(r['kept_against_guided_base'])} | half-width at 1,000 x 1: {r['half_width_at_1000_captions_one_seed']:.3f}")

    # Study 13 (a direction from the other four methods, 1,000 captions) and study 10 (trained strengths, 500 captions).
    results["transfer"] = out = {}
    print("\nleave-one-out adapter (study 13), 1,000 captions, one seed")
    guided0 = scores("base4_guided", (0,))
    for h in HOSTS:
        t = lambda arm: pick(arm, "transfer_", TRANSFER_CAPTIONS)  # noqa: E731
        f, x, own = t(f"{h}_full"), t(f"{h}_loo"), t(f"none_{ADAPTERS[h].sampler}")
        n = len(x)
        d = interval(x - f, rng)
        out[h] = r = {"minus_full": d, "not_worse_by": {str(m): bool(d["lo"] > -m) for m in MARGINS}, "kept_against_own_sampler": share(x, own, f, rng), "kept_against_guided_base": share(x, guided0[:n], f, rng)}
        print(f"  {h:7s} minus full {d['mean']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}] | not worse by 0.1: {'yes' if r['not_worse_by']['0.1'] else 'no'}, by 0.2: {'yes' if r['not_worse_by']['0.2'] else 'no'} | kept against the guided base {pct(r['kept_against_guided_base'])}")
    results["trained"] = out = {}
    print("\ntrained strengths and free vector (study 10), 500 captions, three training seeds, against the public adapters")
    full0 = {h: scores(f"{h}_full", (0,)) for h in HOSTS}
    for variant in ("strength_lr", "bias_adam", "gradient_lr", "random_lr"):
        runs = [pick(f"trained_{variant}_n2000_e4_cos{s}", "long_", TRAINED_CAPTIONS) for s in ("", "_s1", "_s2")]
        x = np.mean(runs, axis=0)
        n = len(x)
        out[variant] = r = {"pick": float(x.mean()), "minus_guided_base": interval(x - guided0[:n], rng), "minus": {h: interval(x - full0[h][:n], rng) for h in HOSTS}}
        print(f"  {variant:12s} {x.mean():.2f} | minus the guided base {r['minus_guided_base']['mean']:+.2f} | " + " ".join(f"minus {h} {r['minus'][h]['mean']:+.2f}" for h in HOSTS))
    RESULT.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
