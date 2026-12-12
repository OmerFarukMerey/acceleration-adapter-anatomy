"""Study 25: does the bias also serve at step counts other than 4?

Studies 7 and 22 read the bias at 4 steps and ran it at 4 steps. Here it is read and run at the
other step counts an adapter is released for: LCM-LoRA and TCD at 2 and 8 steps (one file serves
every count) and Hyper-SD at 1, 2 and 8 steps (its release for that count). PCM's releases for 2
and 8 steps (pcm2, pcm8) are run only when named: their files were not part of the first studies.

Every mean is read from 64 COCO captions that no table scores (items 10,000 to 10,063 of the fixed
order, as in study 40). The 16 development prompts, which the first runs of this study read,
understate what an adapter keeps without its bias.

    python scripts/study/s25_step_counts.py fit [--settings pcm2,pcm8]
    python scripts/study/s25_step_counts.py images [n_captions] [block] [--settings pcm2,pcm8]
        First COCO captions of study 7, same seeds, k steps without guidance. Arms per setting:
          <host><k>_b1       the bias of the top direction: one vector per layer and step, with
                             the start token apart where the layer reads the prompt
          <host><k>_const2   the same averaged over the k steps: one vector per layer, study 7's
                             two-constant form
          <host><k>_nc1      the top direction with its bias subtracted (study 22), the mean
                             measured again until a round moves it by less than 1% of its size
          <host><k>_b64      the bias of all ranks: the mean coefficient of the whole adapter while
                             it runs, times U s (the bias of studies 22 and 40). Its remainder is
                             not made here.
        The base model, the full adapter and its top direction at these step counts were made by
        study 19 (2 and 8 steps) and study 16 (Hyper-SD at 1 step); their scores are read from there.
        For PCM no study made them, so they are made here (<host><k>_none, _full, _rank1).
        --settings names the settings to run (default: the seven above; "all" adds PCM's).
        name=adapter:steps adds a setting for an adapter that is already cached, with those three
        arms made here: a way to try the code.
    python scripts/study/s7_score.py --no-fid --stepcounts --pruned
    python scripts/study/s25_step_counts.py table
        The arm b64 is read where its scores cover the captions of the other arms.

WSP_SMOKE=1 is a quick pass through the code: two captions for the means, one round, and files of
its own (means_<setting>_captions_smoke.pt, quality_stepcounts_smoke); name the captions and the
settings, as in `images 2 2 --settings hyper1,lcm8`. No number of it is reported.

The means were stored as means_<setting>.pt while they were read from the development prompts;
they are now means_<setting>_captions.pt (top direction) and means_<setting>_all_captions.pt (all
ranks), so that an older file is never taken for a new one. Neither the arm b64 nor a mean read
from COCO captions could be run where this was written: both were tried on a stand-in network.
"""
from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from adapters import ADAPTERS, bench, load_factors, rank1  # noqa: E402
from s7_quality import coco_items  # noqa: E402
from s12_ablation import sample  # noqa: E402
from s22_necessity import FEATS, READ, ROUNDS, bias_hooks, energy, kept, link_references, measure, read_items, run_arms  # noqa: E402

from wspd import config  # noqa: E402
from wspd.metrics import paired_bootstrap  # noqa: E402
from wspd.store import device_lock  # noqa: E402

STUDY = config.RUNS / "study"
SMOKE = "_smoke" if os.environ.get("WSP_SMOKE") else ""  # a quick pass through every code path, kept apart from the real run
ROOT = STUDY / f"quality_stepcounts{SMOKE}"
TAG = "stepcountssmoke" if SMOKE else "stepcounts"
RESULT = (STUDY if SMOKE else config.RESULTS / "study") / f"s25_step_counts{SMOKE}.json"
# setting -> (adapter file, steps, where the none, full and rank1 scores are: features folder, tag)
POD = config.ROOT / "runs" / "pod" / "study" / "quality_features"
SETTINGS = {
    "lcm2": ("lcm", 2, POD, "steptransfer_"), "lcm8": ("lcm", 8, POD, "steptransfer_"),
    "tcd2": ("tcd", 2, POD, "steptransfer_"), "tcd8": ("tcd", 8, POD, "steptransfer_"),
    "hyper1": ("hyper1", 1, FEATS, "steps_"), "hyper2": ("hyper2", 2, POD, "steptransfer_"), "hyper8": ("hyper8", 8, POD, "steptransfer_"),
}
# Adapter files that are not in adapters.ADAPTERS, the list the first studies loop over.
EXTRA = {
    "pcm_small2": replace(ADAPTERS["pcm"], file="sd15/pcm_sd15_smallcfg_2step_converted.safetensors", steps=2),
    "pcm_small8": replace(ADAPTERS["pcm"], file="sd15/pcm_sd15_smallcfg_8step_converted.safetensors", steps=8),
}
# Settings whose base-model, full and top-direction arms are made by this study, under its own tag.
OWN = {"pcm2": ("pcm_small2", 2, FEATS, f"{TAG}_"), "pcm8": ("pcm_small8", 8, FEATS, f"{TAG}_")}
SETTLED, MAX_ROUNDS = 0.01, 1 if SMOKE else 12  # rounds of measuring the remainder's mean go on until one moves it by less than 1% of its size


def adapter(key: str):
    return EXTRA.get(key) or ADAPTERS[key]


def factors(key: str) -> dict:
    return load_factors(key, adapter=EXTRA.get(key))


def choose(default: dict) -> dict:
    """The settings that --settings names, or `default` without it."""
    if "--settings" not in sys.argv:
        return dict(default)
    out = {}
    for x in sys.argv[sys.argv.index("--settings") + 1].split(","):
        if x == "all":
            out.update({**SETTINGS, **OWN})
        elif "=" in x:  # a cached adapter under a name of its own
            name, rest = x.split("=")
            OWN[name] = out[name] = (rest.split(":")[0], int(rest.split(":")[1]), FEATS, f"{TAG}_")
        else:
            out[x] = {**SETTINGS, **OWN}[x]
    return out


def captions() -> list:
    """The captions every mean of this study is read from: study 22's read_items(), two of them in a quick pass."""
    return read_items()[: 2 if SMOKE else None]


def fit(b, name: str) -> dict:
    """The mean coefficient with the top direction running ("on") and the remainder's own mean
    ("off"), measured again until a round moves it by less than SETTLED of its size. A cached fit
    that had not settled is taken up where it stopped."""
    cache = STUDY / f"means_{name}_captions{SMOKE}.pt"
    out = torch.load(cache) if cache.exists() else None
    if out and (out["summary"]["moved_per_round"][-1] < SETTLED or len(out["summary"]["moved_per_round"]) >= MAX_ROUNDS):
        return out
    key, k = {**SETTINGS, **OWN}[name][:2]
    top = rank1(factors(key))
    read = captions()
    run = lambda it, before: sample(b, it, adapter(key).sampler, steps=k, before=before)  # noqa: E731
    t0 = time.time()
    if out:
        on, seq, moved = out["on"], [out["off"]], list(out["summary"]["moved_per_round"])
    else:
        on = measure(b, top, None, read, run, steps=k, check=True)
        seq, moved = [on], []
    while len(moved) < MAX_ROUNDS and (len(moved) < ROUNDS or moved[-1] >= SETTLED):
        seq.append(measure(b, top, seq[-1], read, run, steps=k))
        moved.append((energy(top, seq[-1], seq[-2]) / energy(top, seq[-2])) ** 0.5)
    out = {"on": on, "off": seq[-1], "summary": {"read_from": [READ[0], len(read)], "moved_per_round": moved, "off_against_on": (energy(top, seq[-1], on) / energy(top, on)) ** 0.5}}
    print(f"{name:7s} | moved per round {', '.join(f'{m:.3f}' for m in moved)} | own-path bias against the running adapter's {out['summary']['off_against_on']:.3f} | {time.time() - t0:4.0f} s", flush=True)
    part = cache.with_name(f"{cache.name}.part{os.getpid()}")
    torch.save(out, part)
    os.replace(part, cache)
    return out


def fit_all(b, name: str) -> dict:
    """The mean coefficient of all ranks with the whole adapter running ("on"), read from the same
    captions: the bias that studies 22 and 40 call b64. The remainder of all ranks is not fitted."""
    cache = STUDY / f"means_{name}_all_captions{SMOKE}.pt"
    if cache.exists():
        return torch.load(cache)
    key, k = {**SETTINGS, **OWN}[name][:2]
    whole = factors(key)
    read = captions()
    run = lambda it, before: sample(b, it, adapter(key).sampler, steps=k, before=before)  # noqa: E731
    t0 = time.time()
    on = measure(b, whole, None, read, run, steps=k, check=True)
    first = {layer: v[..., :1] for layer, v in on.items()}  # the top direction's coefficient, read with every rank running
    out = {"on": on, "summary": {"read_from": [READ[0], len(read)], "top_direction_share": energy(rank1(whole), first) / energy(whole, on)}}
    print(f"{name:7s} | bias of all ranks | the top direction holds {100 * out['summary']['top_direction_share']:.0f}% of its squared size | {time.time() - t0:4.0f} s", flush=True)
    part = cache.with_name(f"{cache.name}.part{os.getpid()}")
    torch.save(out, part)
    os.replace(part, cache)
    return out


def images(n: int, block: int) -> None:
    items = coco_items(n)
    b = bench()
    state = {"step": 0}
    track = lambda step: state.update(step=step)  # noqa: E731
    arms = {}
    chosen = choose(SETTINGS)
    for name, (key, k, _, _) in chosen.items():
        whole = factors(key)
        top = rank1(whole)
        m, w = fit(b, name), fit_all(b, name)
        # A stored mean of another step count would be added at the wrong steps without a word.
        assert all(len(v) == k for v in (*m["on"].values(), *m["off"].values(), *w["on"].values())), f"{name}: a stored mean does not have {k} steps"
        if name in OWN:  # the arms that the other settings read from studies 16 and 19
            arms[f"{name}_none"], arms[f"{name}_full"], arms[f"{name}_rank1"] = (name, None, None), (name, whole, None), (name, top, None)
        flat = {layer: v.mean(0, keepdim=True).expand_as(v) for layer, v in m["on"].items()}  # one value for all steps
        arms[f"{name}_b1"] = (name, None, lambda top=top, m=m: bias_hooks(b, top, m["on"], state))
        arms[f"{name}_const2"] = (name, None, lambda top=top, flat=flat: bias_hooks(b, top, flat, state))
        arms[f"{name}_nc1"] = (name, top, lambda top=top, m=m: bias_hooks(b, top, m["off"], state, sign=-1.0))
        arms[f"{name}_b64"] = (name, None, lambda whole=whole, w=w: bias_hooks(b, whole, w["on"], state))
    if not SMOKE:
        link_references(ROOT, TAG, [], n)  # only the real photos' cached features

    def draw(item: dict, name: str) -> np.ndarray:
        key, k = chosen[name][:2]
        return sample(b, item, adapter(key).sampler, steps=k, before=track)

    draw.bench = b
    run_arms(ROOT, TAG, items, arms, block, draw)


def table() -> None:
    results = {"settings": {}}
    for name, (key, k, feats, tag) in choose({**SETTINGS, **OWN}).items():
        new = {a: FEATS / f"{TAG}_pick__{name}_{a}.npy" for a in ("b1", "const2", "nc1")}
        refs = {a: feats / f"{tag}pick__{name}_{a}.npy" for a in ("none", "full", "rank1")}
        if not all(p.exists() for p in [*new.values(), *refs.values()]):
            continue
        n = min(len(np.load(p)) for p in [*new.values(), *refs.values()])
        if (more := FEATS / f"{TAG}_pick__{name}_b64.npy").exists() and len(np.load(more, mmap_mode="r")) >= n:  # a later arm: read where it covers the same captions
            new["b64"] = more
        floor, full, top = (np.load(refs[a])[:n] for a in ("none", "full", "rank1"))
        results["settings"][name] = rows = {"adapter": key, "steps": k, "captions": n, "none": float(floor.mean()), "full": float(full.mean()), "arms": {"rank1": {"pick": float(top.mean()), "minus_full": paired_bootstrap(top - full), "gain_kept": kept(top, floor, full)}}}
        if (cache := STUDY / f"means_{name}_captions{SMOKE}.pt").exists():
            summary = torch.load(cache)["summary"]
            rows["read_from"], rows["remainder_mean_moved_per_round"] = summary.get("read_from"), [float(m) for m in summary["moved_per_round"]]
        if (cache := STUDY / f"means_{name}_all_captions{SMOKE}.pt").exists():
            rows["top_direction_share_of_the_bias"] = float(torch.load(cache)["summary"]["top_direction_share"])
        for a, p in new.items():
            x = np.load(p)[:n]
            rows["arms"][a] = {"pick": float(x.mean()), "minus_full": paired_bootstrap(x - full), "gain_kept": kept(x, floor, full)}
        print(f"{name:7s} {k} steps, {n} captions | no adapter {floor.mean():.2f} | full {full.mean():.2f} | " + " | ".join(f"{a} {r['pick']:.2f} ({100 * r['gain_kept']['share']:.0f}%, {r['minus_full']['mean']:+.2f})" for a, r in rows["arms"].items()), flush=True)
    RESULT.write_text(json.dumps(results, indent=1))


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "table"
    if mode == "table":
        table()
        return
    with device_lock():
        if mode == "fit":
            b = bench()
            for name in choose(SETTINGS):
                fit(b, name)
                fit_all(b, name)
        else:
            rest = [a for a in sys.argv[2:] if a.isdigit()]
            images(int(rest[0]) if rest else 200, int(rest[1]) if len(rest) > 1 else 50)


if __name__ == "__main__":
    main()
