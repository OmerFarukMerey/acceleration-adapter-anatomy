"""Study 38: is there a kind of caption on which a reduced form falls behind?

The tables of studies 7 and 22 are means over captions. A form could keep the mean and still lose
on some captions every time. No image is generated here: the per-image PickScores are read from
the cached features of those studies.

For a form, d is its PickScore minus the full adapter's on the same caption and seed.
  repeatable   The correlation of d between two noise seeds, over captions. Zero if d is noise of
               the seed; otherwise the share of d's variance that belongs to the caption. Two
               yardsticks get the same number: the full adapter's own score, and the difference
               between two public adapters.
  worst 5%     The captions with the lowest d on two seeds, and their d on the third seed, which
               had no part in choosing them.
  with gain    The correlation of d on one seed with the adapter's gain over the base model on
               another seed: does the form fall behind where the adapter helps most?
  shared       The correlation of d (seeds averaged) between two methods: are the same captions
               behind for both?
  by kind      d on captions that mention people, a count, a colour, a position or writing, and on
               long captions, minus d on the other captions. The word lists below were written
               before any of these numbers was read; they are crude.

Forms: the top direction, one constant and two constants at 5,000 captions and three seeds (study 7
at scale, scored on the rented machine); study 22's bias alone and the bias of the other four
methods at 500 captions and one seed, and with two seeds on the captions of its second seed.

    python scripts/study/s38_by_caption.py      # writes results/study/s38_by_caption.json
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from adapters import ADAPTERS  # noqa: E402
from s7_quality import coco_items  # noqa: E402

from wspd import config  # noqa: E402

HOSTS = ["lcm", "tcd", "pcm", "hyper4", "flash"]
POD = config.ROOT / "runs" / "pod" / "study" / "quality_features"
FEATS = config.RUNS / "study" / "quality_features"
RESULT = config.RESULTS / "study" / "s38_by_caption.json"
SEEDS = ("", "seed1_", "seed2_")  # prefixes of the three seeds' score files
FORMS = ("rank1", "const", "const2")
LAPTOP = ("b64", "bloo", "nc64s")  # study 22's arms on more captions (tag necessity500) and with a second seed
KINDS = {
    "people": r"\b(man|men|woman|women|person|people|boy|boys|girl|girls|child|children|kid|kids|baby|guy|lady)\b",
    "count": r"\b(two|three|four|five|six|seven|eight|nine|ten|several|many|couple|group|pair|bunch)\b",
    "colour": r"\b(red|blue|green|yellow|white|black|brown|orange|pink|purple|gray|grey)\b",
    "position": r"\b(next to|on top of|in front of|behind|under|underneath|above|below|beside|between)\b",
    "writing": r"\b(sign|signs|text|word|words|letter|letters|writing|written|reads|says|number|numbers|logo)\b",
}
BOOT = 1000


def mean_r(d: np.ndarray) -> float:
    """Mean correlation between the rows of d (seeds x captions)."""
    return float(np.corrcoef(d)[np.triu_indices(len(d), 1)].mean())


def repeatable(d: np.ndarray, seed: int = 0) -> dict:
    """Mean correlation between seeds of a per-caption quantity, with a bootstrap interval over
    captions; its spread over captions within a seed; and the spread of the part that repeats."""
    rng = np.random.default_rng(seed)
    m = d.shape[1]
    boot = [mean_r(d[:, rng.integers(0, m, m)]) for _ in range(BOOT)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    r, sd = mean_r(d), float(d.std(1, ddof=1).mean())
    return {"r": r, "lo": float(lo), "hi": float(hi), "sd_over_captions": sd, "repeatable_sd": sd * max(r, 0.0) ** 0.5}


def worst(d: np.ndarray, share: float = 0.05) -> dict:
    """Captions with the lowest d on all seeds but one, read on the seed left out; averaged over
    which seed is left out."""
    inside, outside = [], []
    for k in range(len(d)):
        rest = np.delete(d, k, 0).mean(0)
        low = rest <= np.quantile(rest, share)
        inside.append(d[k][low].mean())
        outside.append(d[k][~low].mean())
    return {"share": share, "on_the_seed_left_out": float(np.mean(inside)), "other_captions": float(np.mean(outside)), "on_the_seeds_they_were_chosen_on": float(np.mean([np.sort(np.delete(d, k, 0).mean(0))[: int(share * d.shape[1])].mean() for k in range(len(d))]))}


def across(a: np.ndarray, b: np.ndarray) -> float:
    """Mean correlation of a on one seed with b on another seed (rows: seeds)."""
    return float(np.mean([np.corrcoef(a[i], b[j])[0, 1] for i in range(len(a)) for j in range(len(b)) if i != j]))


def by_kind(d: np.ndarray, masks: dict, seed: int = 0) -> dict:
    """d inside a kind of caption minus d outside it, with a bootstrap interval over captions."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(BOOT, len(d)))
    dd = d.astype(np.float32)[idx]
    out = {}
    for k, m in masks.items():
        mm = m[idx]
        boot = (dd * mm).sum(1) / mm.sum(1) - (dd * ~mm).sum(1) / (~mm).sum(1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        out[k] = {"captions": int(m.sum()), "inside": float(d[m].mean()), "outside": float(d[~m].mean()), "difference": float(d[m].mean() - d[~m].mean()), "lo": float(lo), "hi": float(hi)}
    return out


def kinds(captions: list) -> dict:
    text = [c.lower() for c in captions]
    masks = {k: np.array([bool(re.search(p, t)) for t in text]) for k, p in KINDS.items()}
    words = np.array([len(t.split()) for t in text])
    masks["long"] = words > np.median(words)
    return masks


def shared(mean_d: dict) -> dict:
    """Correlation between methods of the seed-averaged d."""
    r = [float(np.corrcoef(mean_d[a], mean_d[b])[0, 1]) for i, a in enumerate(mean_d) for b in list(mean_d)[i + 1 :]]
    return {"mean": float(np.mean(r)), "lowest": float(min(r)), "highest": float(max(r)), "pairs": len(r)}


def say(name: str, r: dict) -> str:
    return f"{name}: r {r['r']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}], spread {r['sd_over_captions']:.2f}, repeating part {r['repeatable_sd']:.2f}"


def at_scale(results: dict) -> None:
    load = lambda arm, what="pick": np.stack([np.load(POD / f"{s}{what}__{arm}.npy") for s in SEEDS])  # noqa: E731  seeds x captions
    full = {h: load(f"{h}_full") for h in HOSTS}
    n = full["lcm"].shape[1]
    floor = {h: load(f"none_{ADAPTERS[h].sampler}") for h in HOSTS}
    captions = [it["caption"] for it in coco_items(n)]
    masks = kinds(captions)
    results["at_scale"] = out = {"captions": n, "seeds": len(SEEDS), "kinds": {k: int(m.sum()) for k, m in masks.items()}, "yardsticks": {}, "forms": {}}
    print(f"{n} captions, {len(SEEDS)} seeds | captions per kind: " + ", ".join(f"{k} {int(m.sum())}" for k, m in masks.items()), flush=True)

    # Yardsticks: how repeatable is the full adapter's score, its gain, and the difference between two public adapters?
    y = out["yardsticks"]
    y["full_score"] = {h: repeatable(full[h]) for h in HOSTS}
    y["gain_over_base"] = {h: repeatable(full[h] - floor[h]) for h in HOSTS}
    y["two_public_adapters"] = {f"{a}_minus_{b}": repeatable(full[a] - full[b]) for i, a in enumerate(HOSTS) for b in HOSTS[i + 1 :]}
    for name, rows in y.items():
        print(f"\nyardstick, {name}", flush=True)
        for k, r in rows.items():
            print("  " + say(f"{k:20s}", r), flush=True)
    # The adapter's own gain over the base model by kind of caption, for scale.
    out["gain_by_kind"] = {h: by_kind((full[h] - floor[h]).mean(0), masks) for h in HOSTS}
    print("\nthe full adapter's gain over the base model, inside a kind minus outside it", flush=True)
    for h, rows in out["gain_by_kind"].items():
        print(f"  {h:7s} " + " | ".join(f"{k} {v['difference']:+.2f} [{v['lo']:+.2f}, {v['hi']:+.2f}]" for k, v in rows.items()), flush=True)

    for form in FORMS:
        out["forms"][form] = rows = {"hosts": {}}
        mean_d = {}
        print(f"\n{form} minus full", flush=True)
        for h in HOSTS:
            d = load(f"{h}_{form}") - full[h]
            mean_d[h] = d.mean(0)
            rows["hosts"][h] = r = {"mean": float(d.mean()), "repeatable": repeatable(d), "worst": worst(d), "with_gain_on_another_seed": across(d, full[h] - floor[h]), "by_kind": by_kind(d.mean(0), masks)}
            w = r["worst"]
            print("  " + say(f"{h:7s} mean {r['mean']:+.3f}", r["repeatable"]) + f" | lowest 5% on two seeds: {w['on_the_seeds_they_were_chosen_on']:+.2f} there, {w['on_the_seed_left_out']:+.2f} on the third (others {w['other_captions']:+.2f}) | with the gain {r['with_gain_on_another_seed']:+.3f}", flush=True)
        rows["shared_between_methods"] = shared(mean_d)
        pooled = np.mean([mean_d[h] for h in HOSTS if h != "flash"], 0)  # the four methods the constant holds for
        rows["by_kind_four_methods"] = by_kind(pooled, masks)
        # The same split on CLIP score (times 100), which is not a learned preference score.
        clip = np.mean([(load(f"{h}_{form}", "clip") - load(f"{h}_full", "clip")).mean(0) for h in HOSTS if h != "flash"], 0) * 100
        rows["by_kind_four_methods_clip_x100"] = by_kind(clip, masks)
        s = rows["shared_between_methods"]
        print(f"  between methods: r {s['mean']:+.3f} ({s['lowest']:+.3f} to {s['highest']:+.3f}, {s['pairs']} pairs)", flush=True)
        print("  captions with people minus the others, per method: " + " | ".join(f"{h} {r['by_kind']['people']['difference']:+.3f} [{r['by_kind']['people']['lo']:+.3f}, {r['by_kind']['people']['hi']:+.3f}]" for h, r in rows["hosts"].items()), flush=True)
        print("  by kind, four methods pooled (inside minus outside): " + " | ".join(f"{k} {v['difference']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}]" for k, v in rows["by_kind_four_methods"].items()), flush=True)
        print("  the same on CLIP score x 100: " + " | ".join(f"{k} {v['difference']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}]" for k, v in rows["by_kind_four_methods_clip_x100"].items()), flush=True)
        low = np.argsort(pooled)[:8]
        rows["lowest_captions_four_methods"] = [{"caption": captions[i], "d": float(pooled[i])} for i in low]
        for i in low:
            print(f"    {pooled[i]:+.2f}  {captions[i]}", flush=True)


def laptop(results: dict) -> None:
    """Study 22's bias alone, on the captions it has: one seed, and two where the second seed exists."""
    have = lambda tag, arm: (FEATS / f"{tag}_pick__{arm}.npy").exists()  # noqa: E731
    hosts = [h for h in HOSTS if all(have("necessity500", f"{h}_{v}") for v in ("full", *LAPTOP))]
    if not hosts:
        return
    get = lambda tag, arm: np.load(FEATS / f"{tag}_pick__{arm}.npy")  # noqa: E731
    n = min(len(get("necessity500", f"{h}_{v}")) for h in hosts for v in ("full", *LAPTOP))
    captions = [it["caption"] for it in coco_items(n)]
    masks = kinds(captions)
    results["bias"] = out = {"captions": n, "kinds": {k: int(m.sum()) for k, m in masks.items()}, "forms": {}}
    print(f"\nstudy 22's arms, {n} captions, one seed | captions per kind: " + ", ".join(f"{k} {int(m.sum())}" for k, m in masks.items()), flush=True)
    seeded = [h for h in hosts if all(have("necessityseed1", f"{h}_{v}") for v in ("full", *LAPTOP))]
    m = min((len(get("necessityseed1", f"{h}_{v}")) for h in seeded for v in ("full", *LAPTOP)), default=0)
    for form in LAPTOP:
        ref = lambda h, tag="necessity500", form=form: get(tag, f"none_{ADAPTERS[h].sampler}" if form == "nc64s" else f"{h}_full")  # noqa: E731
        d = {h: (get("necessity500", f"{h}_{form}")[:n] - ref(h)[:n]) for h in hosts}
        out["forms"][form] = rows = {"against": "the base model without an adapter" if form == "nc64s" else "the full adapter", "mean": {h: float(x.mean()) for h, x in d.items()}, "spread_over_captions": {h: float(x.std(ddof=1)) for h, x in d.items()}, "shared_between_methods": shared(d)}
        pool = [h for h in hosts if not (form == "bloo" and h in ("pcm", "hyper4"))]  # the other-four bias does not carry over to these two
        rows["by_kind_pooled"] = by_kind(np.mean([d[h] for h in pool], 0), masks)
        rows["pooled_over"] = pool
        s = rows["shared_between_methods"]
        print(f"\n{form} minus {'none' if form == 'nc64s' else 'full'}: " + ", ".join(f"{h} {x.mean():+.3f} (spread {x.std(ddof=1):.2f})" for h, x in d.items()) + f" | between methods r {s['mean']:+.3f} ({s['lowest']:+.3f} to {s['highest']:+.3f})", flush=True)
        print("  by kind, pooled (inside minus outside): " + " | ".join(f"{k} {v['difference']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}]" for k, v in rows["by_kind_pooled"].items()), flush=True)
        if form == "b64":
            # The constants of sections 7 and 15 on the same captions and seed (scored on the GPU run), and
            # the bias against each of them caption by caption: does the bias close the gap on a kind?
            pod = lambda arm: np.load(POD / f"pick__{arm}.npy")[:n]  # noqa: E731
            four = [h for h in hosts if h != "flash"]  # the four methods the constant holds for
            rows["by_kind_four_methods"] = by_kind(np.mean([d[h] for h in four], 0), masks)
            clip = lambda arm: np.load(FEATS / f"necessity500_clip__{arm}.npy")[:n]  # noqa: E731
            rows["by_kind_four_methods_clip_x100"] = by_kind(100 * np.mean([clip(f"{h}_b64") - clip(f"{h}_full") for h in four], 0), masks)
            rows["constants_on_the_same_captions"] = same = {}
            for c in FORMS:
                dc = {h: pod(f"{h}_{c}") - pod(f"{h}_full") for h in four}
                same[c] = {"by_kind_four_methods": by_kind(np.mean(list(dc.values()), 0), masks), "bias_minus_this_form_by_kind": by_kind(np.mean([d[h] - dc[h] for h in four], 0), masks)}
                pclip = lambda arm: np.load(POD / f"clip__{arm}.npy")[:n]  # noqa: E731
                same[c]["by_kind_four_methods_clip_x100"] = by_kind(100 * np.mean([pclip(f"{h}_{c}") - pclip(f"{h}_full") for h in four], 0), masks)
            say_kind = lambda r: " | ".join(f"{k} {v['difference']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}]" for k, v in r.items())  # noqa: E731
            print("  by kind, four methods (inside minus outside): " + say_kind(rows["by_kind_four_methods"]), flush=True)
            print("  the same on CLIP score x 100: " + say_kind(rows["by_kind_four_methods_clip_x100"]), flush=True)
            for c, r in same.items():
                print(f"  {c} minus full on the same captions and seed: " + say_kind(r["by_kind_four_methods"]), flush=True)
                print(f"  bias minus {c}, inside a kind minus outside it: " + say_kind(r["bias_minus_this_form_by_kind"]), flush=True)
                print(f"  {c} minus full, CLIP score x 100: " + say_kind(r["by_kind_four_methods_clip_x100"]), flush=True)
        if m >= 50:
            rows["two_seeds"] = two = {"captions": m, "hosts": {}}
            for h in seeded:
                both = np.stack([d[h][:m], get("necessityseed1", f"{h}_{form}")[:m] - ref(h, "necessityseed1")[:m]])
                two["hosts"][h] = repeatable(both)
                print("  two seeds, " + say(f"{h:7s}", two["hosts"][h]), flush=True)


def main() -> None:
    results: dict = {"word_lists": KINDS, "long": "more words than the median caption"}
    at_scale(results)
    laptop(results)
    RESULT.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
