"""Study 40: the bias read from COCO captions instead of the 16 development prompts.

Study 22 reads an adapter's bias, and the mean of the adapter without it, from 16 development
prompts. Those are not COCO captions, and on other captions the remainder's coefficient still
averages to 15% to 22% of the mean that was subtracted. The remainders of PCM and Hyper-SD keep 7%
and 12% of the gain. Is that the part of the mean that 16 prompts miss?

Here the same two means are read from 64 COCO captions that no table scores (items 10,000 to
10,063 of the fixed order), and both parts are run again on the first captions of study 7:

    <host>_b64c    the bias alone: the mean of the coefficient with the adapter running, on those captions
    <host>_nc64c   the adapter without its bias: the remainder's own mean on those captions, measured
                   again until a round moves it by less than 1% of its size
    <host>_nc64o   read beside them: the adapter with the very vector of b64c taken out, not measured again

64 further captions (items 10,064 to 10,127) only check how much mean is left, for these means and
for study 22's.

A mean over captions is one vector for all of them. Two more arms take the mean over positions
again for every image as it is made (study 32's hooks), so nothing is read beforehand and nothing
is left over:

    <host>_b64i    that per-image mean alone, on the base weights: constant over positions, but it
                   follows the caption and the noise
    <host>_nc64i   the adapter with it subtracted: its coefficient has zero mean over positions in
                   every image, layer and step

    python scripts/study/s40_caption_means.py fit [--hosts pcm,hyper4]
    python scripts/study/s40_caption_means.py images 500 50
    python scripts/study/s7_score.py --no-fid --captionmeans --pruned
    python scripts/study/s40_caption_means.py perimage 200 50
    python scripts/study/s7_score.py --no-fid --perimage --pruned
    python scripts/study/s40_caption_means.py table
    python scripts/study/s40_caption_means.py compare    (no network: the two sets of means against each other)
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from adapters import ADAPTERS, bench, load_factors  # noqa: E402
from s7_quality import coco_items  # noqa: E402
from s12_ablation import sample  # noqa: E402
from s22_necessity import FEATS, HOSTS, READ, STUDY, TAG500, bias_hooks, energy, fit, host_rows, kept, link_references, measure, read_items, reads_prompt, run_arms, settled  # noqa: E402
from s32_dose import image_mean_hooks  # noqa: E402

from wspd import config  # noqa: E402
from wspd.metrics import paired_bootstrap  # noqa: E402
from wspd.store import device_lock  # noqa: E402

ROOT = STUDY / "quality_captionmeans"
TAG = "captionmeans"
RESULT = config.RESULTS / "study" / "s40_caption_means.json"
CHECK = (READ[0] + READ[1], 64)  # the captions after the ones the means are read from (study 22's READ), only to check how much mean is left
SETTLED, MAX_ROUNDS = 0.01, 8
ARMS = {"b64c": "b64", "nc64c": "nc64s"}  # this study's arm -> study 22's arm with the development prompts' means
# Read beside them, where it is scored: the adapter with the very vector of b64c taken out, not measured again. b64c
# puts in the mean on the adapter's own path and nc64c takes out the mean on the changed path; the two differ by 43% to
# 66% of the bias's size, so this arm asks whether taking out what was put in does the same.
EXTRA = {"nc64o": "nc64on"}
FIRST = 200  # captions of the first run; the ones after it are also read on their own
ROOT_IMG, TAG_IMG = STUDY / "quality_perimage", "perimage"  # a folder of their own: the scorer counts a folder by its shortest arm
IMG_ARMS = {"b64i": "b64c", "nc64i": "nc64c"}  # per-image arm -> the arm with the mean over captions


def apart(parts: dict, a: dict, b: dict) -> float:
    """Size of the difference of two means against the size of the second, over layers and steps."""
    return (energy(parts, a, b) / energy(parts, b)) ** 0.5


def means(b, host: str) -> dict:
    cache = STUDY / f"means_{host}_captions.pt"
    if cache.exists():
        return torch.load(cache)
    f = load_factors(host)
    read, check = read_items(), coco_items(CHECK[0] + CHECK[1])[CHECK[0] :]
    run = lambda it, before: sample(b, it, ADAPTERS[host].sampler, before=before)  # noqa: E731
    dev_on, dev_off = fit(b, host)["r64"]["on"], settled(b, host)["off"]
    t0 = time.time()
    on = measure(b, f, None, read, run, check=True)
    seq, moved = [dev_off], []  # the development prompts' settled mean is the starting point
    while len(moved) < MAX_ROUNDS and (not moved or moved[-1] >= SETTLED):
        seq.append(measure(b, f, seq[-1], read, run))
        moved.append(apart(f, seq[-1], seq[-2]))
    off = seq[-1]
    summary = {
        "captions": READ[1],
        "moved_per_round": moved,
        "bias_against_the_development_prompts": apart(f, on, dev_on),
        "remainder_mean_against_the_development_prompts": apart(f, off, dev_off),
        "off_against_on": apart(f, off, on),
        # What the remainder still averages to on other captions, with these means and with study 22's.
        "left_on_other_captions": apart(f, measure(b, f, off, check, run), off),
        "left_on_other_captions_with_the_development_means": apart(f, measure(b, f, dev_off, check, run), dev_off),
        "on_other_captions_against_on": apart(f, measure(b, f, None, check, run), on),
    }
    out = {"on": on, "off": off, "summary": summary}
    print(f"{host:7s} | moved per round {', '.join(f'{m:.4f}' for m in moved)} | bias against the development prompts' {summary['bias_against_the_development_prompts']:.3f}, remainder's mean {summary['remainder_mean_against_the_development_prompts']:.3f} | mean left on {CHECK[1]} other captions {summary['left_on_other_captions']:.3f} (development means {summary['left_on_other_captions_with_the_development_means']:.3f}) | {time.time() - t0:4.0f} s", flush=True)
    part = cache.with_name(f"{cache.name}.part{os.getpid()}")
    torch.save(out, part)
    os.replace(part, cache)
    results = json.loads(RESULT.read_text()) if RESULT.exists() else {}
    results.setdefault("fit", {"read_from": list(READ), "checked_on": list(CHECK), "settled_below": SETTLED})[host] = summary
    RESULT.write_text(json.dumps(results, indent=1))
    return out


def images(n: int, block: int, hosts: list, per_image: bool = False) -> None:
    items = coco_items(n)
    b = bench()
    state = {"step": 0}
    track = lambda step: state.update(step=step)  # noqa: E731
    arms = {}
    for h in hosts:
        f = load_factors(h)
        if per_image:
            arms[f"{h}_b64i"] = (h, None, lambda f=f: image_mean_hooks(b, f))
            arms[f"{h}_nc64i"] = (h, f, lambda f=f: image_mean_hooks(b, f, sign=-1.0))
        else:
            m = means(b, h)
            arms[f"{h}_b64c"] = (h, None, lambda f=f, m=m: bias_hooks(b, f, m["on"], state))
            arms[f"{h}_nc64c"] = (h, f, lambda f=f, m=m: bias_hooks(b, f, m["off"], state, sign=-1.0))
            arms[f"{h}_nc64o"] = (h, f, lambda f=f, m=m: bias_hooks(b, f, m["on"], state, sign=-1.0))
    root, tag = (ROOT_IMG, TAG_IMG) if per_image else (ROOT, TAG)
    refs = [f"{h}_full" for h in hosts] + [f"none_{s}" for s in sorted({ADAPTERS[h].sampler for h in hosts})] + ["base4_guided"]
    link_references(root, tag, refs, n)

    def draw(item: dict, host: str) -> np.ndarray:
        return sample(b, item, ADAPTERS[host].sampler, before=track)

    draw.bench = b
    run_arms(root, tag, items, arms, block, draw)


def lengths(tag: str, arms: dict) -> dict:
    """Per host, how many captions every one of `arms` has a cached PickScore for under a tag."""
    paths = {h: [FEATS / f"{tag}_pick__{h}_{v}.npy" for v in arms] for h in HOSTS}
    return {h: min(len(np.load(p, mmap_mode="r")) for p in ps) for h, ps in paths.items() if all(p.exists() for p in ps)}


def against(rows: dict, tag: str, pairs: dict, other_tag: str, n: int, key: str, label: str) -> None:
    """Adds to each arm's row its paired difference to another arm on the same captions and seed."""
    for h, host in rows.items():
        load = lambda t, arm: np.load(FEATS / f"{t}_pick__{arm}.npy")[:n]  # noqa: E731
        floor, full = load(tag, f"none_{ADAPTERS[h].sampler}"), load(tag, f"{h}_full")
        for new, old in pairs.items():
            path = FEATS / f"{other_tag}_pick__{h}_{old}.npy"
            if f"{h}_{new}" not in host["arms"] or not path.exists() or len(np.load(path, mmap_mode="r")) < n:
                continue
            x, y = load(tag, f"{h}_{new}"), np.load(path)[:n]
            r = host["arms"][f"{h}_{new}"]
            r[f"minus_{key}"] = d = paired_bootstrap(x - y)
            r[f"{key}_gain_kept"] = g = kept(y, floor, full)
            print(f"  {h + '_' + new:14s} gain kept {100 * r['gain_kept']['share']:5.1f}% | {label} {100 * g['share']:5.1f}% [{100 * g['lo']:.0f}, {100 * g['hi']:.0f}] | difference {d['mean']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]", flush=True)


def spread(rows: dict, tag: str, arms: tuple, n: int) -> None:
    """Adds to each arm's row how its gain over the base model without an adapter is spread over captions."""
    for h, host in rows.items():
        load = lambda arm: np.load(FEATS / f"{tag}_pick__{arm}.npy")[:n]  # noqa: E731
        floor, full = load(f"none_{ADAPTERS[h].sampler}"), load(f"{h}_full")
        for v in arms:
            if f"{h}_{v}" not in host["arms"]:
                continue
            g = load(f"{h}_{v}") - floor
            top = np.sort(g)[::-1][: max(1, n // 10)]
            host["arms"][f"{h}_{v}"]["over_captions"] = r = {
                "captions_above_no_adapter": float((g > 0).mean()), "median_gain": float(np.median(g)), "mean_gain": float(g.mean()),
                "share_of_the_summed_gain_in_the_top_tenth": float(top.sum() / g.sum()), "correlation_with_the_full_adapters_gain": float(np.corrcoef(g, full - floor)[0, 1]),
            }
            print(f"  {h + '_' + v:14s} above no adapter on {100 * r['captions_above_no_adapter']:3.0f}% of captions | gain: median {r['median_gain']:+.2f}, mean {r['mean_gain']:+.2f} | top tenth of captions holds {100 * r['share_of_the_summed_gain_in_the_top_tenth']:4.0f}% of the sum | correlation with the full adapter's gain {r['correlation_with_the_full_adapters_gain']:+.2f}", flush=True)


def other_measures(tag: str, quality: str, arms: tuple, n: int) -> dict:
    """The share of the full adapter's gain an arm keeps in CLIP score (interval over captions) and
    in CMMD (one number per set of images, read from the scorer's file when it covers n captions)."""
    path = config.RESULTS / "study" / quality
    scored = json.loads(path.read_text()) if path.exists() else {}
    cmmd = {a: v["cmmd"] for a, v in scored.get("arms", {}).items() if "cmmd" in v} if scored.get("n_captions") == n else {}
    out = {}
    for h in HOSTS:
        floor, full = f"none_{ADAPTERS[h].sampler}", f"{h}_full"
        load = lambda arm: np.load(FEATS / f"{tag}_clip__{arm}.npy")[:n]  # noqa: E731
        for v in arms:
            arm = f"{h}_{v}"
            file = FEATS / f"{tag}_clip__{arm}.npy"
            if not file.exists() or len(np.load(file, mmap_mode="r")) < n:
                continue
            out[arm] = r = {"clip": kept(load(arm), load(floor), load(full))}
            if all(a in cmmd for a in (arm, floor, full)):
                r["cmmd"] = (cmmd[floor] - cmmd[arm]) / (cmmd[floor] - cmmd[full])
            g = r["clip"]
            print(f"  {arm:14s} CLIP score {100 * g['share']:5.1f}% [{100 * g['lo']:.0f}, {100 * g['hi']:.0f}]" + (f" | CMMD {100 * r['cmmd']:5.1f}%" if "cmmd" in r else ""), flush=True)
    return out


def table() -> None:
    results = json.loads(RESULT.read_text()) if RESULT.exists() else {}
    have, img = lengths(TAG, ARMS), lengths(TAG_IMG, IMG_ARMS)
    if not have and not img:
        print("no scored arms yet", flush=True)
        return
    if have:
        n = min(have.values())
        results["n_captions"] = n
        results["hosts"] = {h: host_rows(TAG, h, (*ARMS, *EXTRA), n) for h in have}
        print("\nAgainst the same part with the development prompts' means (study 22), same captions and seed", flush=True)
        against(results["hosts"], TAG, {**ARMS, **EXTRA}, TAG500, n, "the_development_prompts_arm", "with the development prompts' means")
        if n > FIRST:
            print(f"\nThe same arms on captions {FIRST} to {n - 1} alone", flush=True)
            results["new_captions"] = {"first": FIRST, "n_captions": n - FIRST, "hosts": {h: host_rows(TAG, h, (*ARMS, *EXTRA), n, FIRST) for h in have}}
        print(f"\nHow the gain over no adapter is spread over the {n} captions", flush=True)
        spread(results["hosts"], TAG, (*ARMS, *EXTRA), n)
        print(f"\nGain kept by other measures ({n} captions)", flush=True)
        results["other_measures"] = {"n_captions": n, "arms": other_measures(TAG, "s40_caption_means_quality.json", (*ARMS, *EXTRA), n)}
        dev = lengths(TAG500, dict.fromkeys(ARMS.values()))
        if dev:
            m = min(dev.values())
            print(f"\nThe same with the development prompts' means (study 22, {m} captions)", flush=True)
            results["other_measures_development_prompts"] = {"n_captions": m, "arms": other_measures(TAG500, "s22_necessity500_quality.json", tuple(ARMS.values()), m)}
    if img:
        k = min(img.values())
        print(f"\nThe mean over positions taken again for every image ({k} captions)", flush=True)
        rows = {h: host_rows(TAG_IMG, h, tuple(IMG_ARMS), k) for h in img}
        results["per_image"] = {"n_captions": k, "hosts": rows}
        print("\nAgainst the same part with one mean for all captions (read from COCO captions), same captions and seed", flush=True)
        against(rows, TAG_IMG, IMG_ARMS, TAG, k, "the_arm_with_one_mean", "with one mean for all captions")
        print(f"\nHow the gain over no adapter is spread over the {k} captions", flush=True)
        spread(rows, TAG_IMG, tuple(IMG_ARMS), k)
        print(f"\nGain kept by other measures ({k} captions)", flush=True)
        results["per_image"]["other_measures"] = other_measures(TAG_IMG, "s40_per_image_quality.json", tuple(IMG_ARMS), k)
    RESULT.write_text(json.dumps(results, indent=1))


def dot(parts: dict, a: dict, b: dict) -> float:
    """Inner product of two biases in the layers' output, over layers and steps, weighted as energy() is."""
    out = 0.0
    for n, (_, s, _) in parts.items():
        p = ((a[n] * s).double() * (b[n] * s).double()).sum(-1)
        out += float((p * torch.tensor([1 / 77, 76 / 77], dtype=torch.float64)).sum()) if reads_prompt(n) else float(p.sum())
    return out


def compare() -> None:
    """From the stored means alone: the constant that study 22's remainder still carries on COCO
    captions (these means minus the development prompts'), against the bias."""
    results = json.loads(RESULT.read_text()) if RESULT.exists() else {}
    for h in HOSTS:
        paths = [STUDY / f"means_{h}_captions.pt", STUDY / f"means_{h}.pt", STUDY / f"means_{h}_settled.pt"]
        if not all(p.exists() for p in paths):
            continue
        f = load_factors(h)
        new, dev_on, dev_off = torch.load(paths[0]), torch.load(paths[1])["r64"]["on"], torch.load(paths[2])["off"]
        on, off = new["on"], new["off"]
        left = {n: off[n] - dev_off[n] for n in f}
        shift = {n: on[n] - dev_on[n] for n in f}
        size = lambda a: dot(f, a, a) ** 0.5  # noqa: E731
        cos = lambda a, b: dot(f, a, b) / (size(a) * size(b))  # noqa: E731
        results.setdefault("leftover", {})[h] = r = {
            "size_against_the_bias": size(left) / size(on),
            "cosine_with_the_bias": cos(left, on),
            "projection_on_the_bias": dot(f, left, on) / dot(f, on, on),
            "cosine_with_the_difference_of_the_two_biases": cos(left, shift),
            "remainder_mean_size_against_the_bias": size(off) / size(on),
            "remainder_mean_cosine_with_the_bias": cos(off, on),
        }
        print(f"{h:7s} | what the development prompts' means leave: {100 * r['size_against_the_bias']:.0f}% of the bias's size, cosine with the bias {r['cosine_with_the_bias']:+.2f} (projection {100 * r['projection_on_the_bias']:+.1f}%), with the difference of the two biases {r['cosine_with_the_difference_of_the_two_biases']:+.2f}"
              f" | remainder's mean against the bias: size {r['remainder_mean_size_against_the_bias']:.2f}, cosine {r['remainder_mean_cosine_with_the_bias']:+.2f}", flush=True)
    RESULT.write_text(json.dumps(results, indent=1))


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "fit"
    hosts = sys.argv[sys.argv.index("--hosts") + 1].split(",") if "--hosts" in sys.argv else HOSTS
    if mode in ("table", "compare"):
        {"table": table, "compare": compare}[mode]()
        return
    with device_lock():
        if mode == "fit":
            b = bench()
            for h in hosts:
                means(b, h)
        else:
            rest = [a for a in sys.argv[2:] if a.isdigit()]
            images(int(rest[0]) if rest else 200, int(rest[1]) if len(rest) > 1 else 50, hosts, per_image=mode == "perimage")


if __name__ == "__main__":
    main()
