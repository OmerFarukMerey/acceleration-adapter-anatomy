"""Study 44: is an adapter that leaves guidance outside still a bias? (plan 1.3, Stable Diffusion 1.5)

The five adapters of the panel run without guidance: whatever guidance does for an image is in
their weights. Two releases also come in a version meant to run with an ordinary guidance scale,
so that the adapter only has to take fewer steps: PCM's "normalcfg" 4-step LoRA and Hyper-SD's
8-step "CFG" LoRA (study 43 compares their weights with their twins'). Here each runs the way it
is meant to, and is taken apart like the others. The gain is measured from the base model with
the same sampler, steps and guidance scale.

    python scripts/study/s44_guidance_outside.py fit [--settings key=adapter,steps,guidance ...]
    python scripts/study/s44_guidance_outside.py images [n_captions] [block] [--settings ...]
        First COCO captions of study 7, same seeds. Per setting (keys pcmn4g3: PCM normalcfg, 4
        steps, guidance 3; hyper8cg5: Hyper-SD CFG, 8 steps, guidance 5):
          <key>_none    the base model, same sampler, steps and guidance
          <key>_full    the adapter
          <key>_rank1   its top direction per layer
          <key>_b64     its bias alone on the base weights: per layer and step, the mean of the
                        coefficient over 64 COCO captions that no table scores (items 10,000 to
                        10,063 of the fixed order, as in study 40), the positions and the two
                        passes of a step (one bias shared by both passes)
          <key>_nc64    the adapter with its bias subtracted, the mean measured again on the
                        remainder's own path until a round moves it by less than 1% of its size
          <key>_b1      the bias of the top direction
          <key>_const2  that bias averaged over the steps: one vector per layer, with the start
                        token apart where the layer reads the prompt (study 7's two constants)
          <key>_const   the same with one vector for all tokens (study 7's one constant)
          <key>_b64pp   the bias with a value of its own for each of a step's two passes, the
                        prompted and the unprompted one (the plan's second reading; one bias
                        for both passes, above, is the first)
          <key>_nc64pp  the adapter with that bias subtracted, each pass's mean measured again
                        on the remainder's own path
    python scripts/study/s7_score.py --no-fid --guidedout --pruned
    python scripts/study/s44_guidance_outside.py table
        A setting counts only if the adapter gains at least 0.5 PickScore points over the base
        model there, on the first 200 captions (the rule written in the plan).

--settings runs other adapters that are already cached, to try the code. WSP_SMOKE=1 is a quick
pass with two captions for the means, one round and files of its own.

The means are stored as means_<key>_captions.pt and means_pass_<key>_captions.pt. Before they were
read from COCO captions the names had no `_captions`: an older file is never taken for a new one.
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
from adapters import ADAPTERS, SAMPLERS, bench, load_factors, rank1  # noqa: E402
from s7_quality import coco_items  # noqa: E402
from s22_necessity import FEATS, READ, bias_hooks, energy, link_references, measure, read_items, reads_prompt, run_arms, safe_kept, share_text  # noqa: E402
from s43_guidance_weights import EXTRA  # noqa: E402

from wspd import config  # noqa: E402
from wspd.metrics import paired_bootstrap  # noqa: E402
from wspd.store import device_lock  # noqa: E402

STUDY = config.RUNS / "study"
SMOKE = "_smoke" if os.environ.get("WSP_SMOKE") else ""  # a quick pass through every code path, kept apart from the real run
ROOT = STUDY / f"quality_guidedout{SMOKE}"
TAG = "guidedoutsmoke" if SMOKE else "guidedout"
RESULT = (STUDY if SMOKE else config.RESULTS / "study") / f"s44_guidance_outside{SMOKE}.json"
# key -> (adapter, steps, guidance scale)
SETTINGS = {"pcmn4g3": ("pcm_normal4", 4, 3.0), "hyper8cg5": ("hyper8_cfg", 8, 5.0)}
DEV = 2 if SMOKE else READ[1]  # captions the means are read from: all of study 22's read_items(), two in a quick pass
SETTLED, MAX_ROUNDS = 0.01, 1 if SMOKE else 8
ROOM, ROOM_CAPTIONS = 0.5, 200  # the adapter's gain a setting needs, and the captions it is read on
ARMS = ("rank1", "b64", "nc64", "b1", "const2", "const", "b64pp", "nc64pp")


def settings() -> dict:
    if "--settings" not in sys.argv:
        return dict(SETTINGS)
    given = [a for a in sys.argv[sys.argv.index("--settings") + 1 :] if "=" in a and not a.startswith("--")]
    chosen = {k: (a, int(s), float(g)) for k, (a, s, g) in ((k, v.split(",")) for k, v in (x.split("=", 1) for x in given))}
    for key, spec in chosen.items():
        if key in SETTINGS and spec != SETTINGS[key]:
            raise ValueError(f"{key} belongs to {SETTINGS[key]}. Use a new key for {spec} so the cached runs stay separate.")
    return chosen


def adapter(key: str):
    return EXTRA.get(key) or ADAPTERS[key]


def draw(b, item: dict, sampler: str, steps: int, guidance: float, before=None, per_pass: bool = False) -> np.ndarray:
    """One image for a COCO caption with study 7's seed. With guidance a step has two network calls,
    the prompted one first. before(step) runs ahead of each step; with per_pass ahead of each
    network call, numbered 2 * step for the prompted pass and 2 * step + 1 for the unprompted one."""
    device = b.device
    cond = b.encode(item["caption"])
    sched = SAMPLERS[sampler](b.sched_cfg)
    sched.set_timesteps(steps, device=device)
    seed = item["image_id"]
    z = torch.randn((1, 4, 64, 64), generator=torch.Generator("cpu").manual_seed(seed)).to(device) * sched.init_noise_sigma
    noise = torch.Generator("cpu").manual_seed(seed + 1)
    for step, t in enumerate(sched.timesteps):
        if before:
            before(2 * step if per_pass else step)
        zin = sched.scale_model_input(z, t)
        eps = b.unet(zin, t, encoder_hidden_states=cond).sample
        if guidance != 1.0:
            if before and per_pass:
                before(2 * step + 1)
            eps_un = b.unet(zin, t, encoder_hidden_states=b.empty).sample
            eps = eps_un + guidance * (eps - eps_un)
        extra = {"generator": noise} if sampler != "ddim" else {}
        z = sched.step(eps, t, z, **extra, return_dict=False)[0]
    x = b.vae.decode(z / b.vae.config.scaling_factor).sample
    return ((x.clamp(-1, 1) + 1) * 127.5).round().permute(0, 2, 3, 1).byte().cpu().numpy()[0]


def fit(b, key: str, how: tuple) -> dict:
    """Study 22's fit in one setting, for all ranks ("r64") and for the top direction ("r1"): the mean
    coefficient with the part running ("on") and the remainder's own mean ("off")."""
    cache = STUDY / f"means_{key}_captions{SMOKE}.pt"
    if cache.exists():
        return torch.load(cache)
    name, steps, guidance = how
    f = load_factors(name, adapter=EXTRA.get(name))
    read = read_items()[:DEV]
    run = lambda it, before: draw(b, it, adapter(name).sampler, steps, guidance, before)  # noqa: E731
    out, t0 = {}, time.time()
    for label, parts in (("r64", f), ("r1", rank1(f))):
        seq, moved = [measure(b, parts, None, read, run, steps=steps, check=label == "r64")], []
        while len(moved) < MAX_ROUNDS and (not moved or moved[-1] >= SETTLED):
            seq.append(measure(b, parts, seq[-1], read, run, steps=steps))
            moved.append((energy(parts, seq[-1], seq[-2]) / energy(parts, seq[-2])) ** 0.5)
        out[label] = {"on": seq[0], "off": seq[-1], "summary": {"read_from": [READ[0], len(read)], "moved_per_round": moved, "settled_below": SETTLED, "off_against_on": (energy(parts, seq[-1], seq[0]) / energy(parts, seq[0])) ** 0.5}}
        print(f"{key:10s} {label:3s} | moved per round {', '.join(f'{m:.3f}' for m in moved)} | own-path bias against the running part's {out[label]['summary']['off_against_on']:.3f} | {time.time() - t0:4.0f} s", flush=True)
    part = cache.with_name(f"{cache.name}.part{os.getpid()}")
    torch.save(out, part)
    os.replace(part, cache)
    results = json.loads(RESULT.read_text()) if RESULT.exists() else {}
    results.setdefault("means", {})[key] = {label: out[label]["summary"] for label in out}
    results.get("settings", {}).pop(key, None)  # its rows of the table were made with an earlier mean: the table writes them again from the scores
    RESULT.write_text(json.dumps(results, indent=1))
    return out


def fit_pass(b, key: str, how: tuple) -> dict:
    """The same fit for all ranks with a mean of its own for each pass. A pass is counted like a
    step: entry 2 * step is the prompted pass of a step and 2 * step + 1 the unprompted one."""
    cache = STUDY / f"means_pass_{key}_captions{SMOKE}.pt"
    if cache.exists():
        return torch.load(cache)
    name, steps, guidance = how
    f = load_factors(name, adapter=EXTRA.get(name))
    read = read_items()[:DEV]
    run = lambda it, before: draw(b, it, adapter(name).sampler, steps, guidance, before, per_pass=True)  # noqa: E731
    t0 = time.time()
    seq, moved = [measure(b, f, None, read, run, steps=2 * steps)], []
    while len(moved) < MAX_ROUNDS and (not moved or moved[-1] >= SETTLED):
        seq.append(measure(b, f, seq[-1], read, run, steps=2 * steps))
        moved.append((energy(f, seq[-1], seq[-2]) / energy(f, seq[-2])) ** 0.5)
    prompted, unprompted = {n: v[0::2] for n, v in seq[0].items()}, {n: v[1::2] for n, v in seq[0].items()}
    out = {"on": seq[0], "off": seq[-1], "summary": {
        "read_from": [READ[0], len(read)], "moved_per_round": moved, "settled_below": SETTLED, "off_against_on": (energy(f, seq[-1], seq[0]) / energy(f, seq[0])) ** 0.5,
        # How far the two passes' biases lie apart, as a share of the prompted one's size.
        "unprompted_against_prompted": (energy(f, unprompted, prompted) / energy(f, prompted)) ** 0.5,
    }}
    print(f"{key:10s} per pass | moved per round {', '.join(f'{m:.3f}' for m in moved)} | the unprompted pass's bias against the prompted one's {out['summary']['unprompted_against_prompted']:.3f} | {time.time() - t0:4.0f} s", flush=True)
    part = cache.with_name(f"{cache.name}.part{os.getpid()}")
    torch.save(out, part)
    os.replace(part, cache)
    results = json.loads(RESULT.read_text()) if RESULT.exists() else {}
    results.setdefault("means", {}).setdefault(key, {})["per_pass"] = out["summary"]
    results.get("settings", {}).pop(key, None)  # its rows of the table were made with an earlier mean: the table writes them again from the scores
    RESULT.write_text(json.dumps(results, indent=1))
    return out


def one_for_all_tokens(mean: dict) -> dict:
    """A mean with the start token apart, turned into one value for all 77 tokens."""
    return {n: ((v[:, :1] * (1 / 77) + v[:, 1:] * (76 / 77)).expand_as(v) if reads_prompt(n) else v) for n, v in mean.items()}


def images(n: int, block: int, chosen: dict) -> None:
    items = coco_items(n)
    b = bench()
    state = {"step": 0}
    track = lambda step: state.update(step=step)  # noqa: E731
    arms = {}
    for key, how in chosen.items():
        f = load_factors(how[0], adapter=EXTRA.get(how[0]))
        top = rank1(f)
        m = fit(b, key, how)
        flat = {layer: v.mean(0, keepdim=True).expand_as(v) for layer, v in m["r1"]["on"].items()}  # one value for all steps
        one = one_for_all_tokens(flat)
        arms[f"{key}_none"] = (key, None, None)
        arms[f"{key}_full"] = (key, f, None)
        arms[f"{key}_rank1"] = (key, top, None)
        arms[f"{key}_b64"] = (key, None, lambda f=f, m=m: bias_hooks(b, f, m["r64"]["on"], state))
        arms[f"{key}_nc64"] = (key, f, lambda f=f, m=m: bias_hooks(b, f, m["r64"]["off"], state, sign=-1.0))
        arms[f"{key}_b1"] = (key, None, lambda top=top, m=m: bias_hooks(b, top, m["r1"]["on"], state))
        arms[f"{key}_const2"] = (key, None, lambda top=top, flat=flat: bias_hooks(b, top, flat, state))
        arms[f"{key}_const"] = (key, None, lambda top=top, one=one: bias_hooks(b, top, one, state))
        if how[2] != 1.0:  # without guidance a step has one pass
            p = fit_pass(b, key, how)
            arms[f"{key}_b64pp"] = ((key, "per pass"), None, lambda f=f, p=p: bias_hooks(b, f, p["on"], state))
            arms[f"{key}_nc64pp"] = ((key, "per pass"), f, lambda f=f, p=p: bias_hooks(b, f, p["off"], state, sign=-1.0))
    if not SMOKE:
        link_references(ROOT, TAG, ["none_ddim", "base4_guided", "ref_base25"], n)

    def draw_arm(item: dict, key) -> np.ndarray:
        key, per_pass = (key[0], True) if isinstance(key, tuple) else (key, False)
        name, steps, guidance = chosen[key]
        return draw(b, item, adapter(name).sampler, steps, guidance, before=track, per_pass=per_pass)

    draw_arm.bench = b
    run_arms(ROOT, TAG, items, arms, block, draw_arm)


def table() -> None:
    results = json.loads(RESULT.read_text()) if RESULT.exists() else {}
    specs = {**SETTINGS, **settings()}
    have = {p.stem.split("__")[1]: p for p in FEATS.glob(f"{TAG}_pick__*.npy")}
    keys = sorted({a.rsplit("_", 1)[0] for a in have if a.endswith("_full") and f"{a.rsplit('_', 1)[0]}_none" in have and a.rsplit("_", 1)[0] not in ("lcm", "tcd", "pcm", "hyper4", "flash")})
    results["settings"] = out = {}
    feat = lambda what, arm, n: float(np.load(p)[:n].mean()) if (p := FEATS / f"{TAG}_{what}__{arm}.npy").exists() else None  # noqa: E731
    for key in keys:
        here = [a for a in ("none", "full", *ARMS) if f"{key}_{a}" in have]
        n = min(len(np.load(have[f"{key}_{a}"], mmap_mode="r")) for a in here)
        if not n:
            continue
        pick = {a: np.load(have[f"{key}_{a}"])[:n] for a in here}
        floor, full = pick["none"], pick["full"]
        room = paired_bootstrap((full - floor)[:ROOM_CAPTIONS])
        counts = bool(room["mean"] >= ROOM) if n >= ROOM_CAPTIONS and np.isfinite(room["mean"]) else None
        name, steps, guidance = specs.get(key, (None, None, None))
        out[key] = rows = {
            "adapter": name, "steps": steps, "guidance": guidance, "captions": n,
            "none": float(floor.mean()), "full": float(full.mean()), "gain": paired_bootstrap(full - floor),
            "room": {"captions": min(n, ROOM_CAPTIONS), "gain": room, "counts": counts}, "arms": {},
        }
        label = f"needs {ROOM_CAPTIONS} valid scores" if counts is None else "counts" if counts else f"does not count (under {ROOM})"
        print(f"{key}: {n} captions | base model {floor.mean():.2f} | full {full.mean():.2f} | gain {rows['gain']['mean']:+.2f} [{rows['gain']['lo']:+.2f}, {rows['gain']['hi']:+.2f}] | first {rows['room']['captions']} gain {room['mean']:+.2f} ({label})", flush=True)
        for a in here[2:]:
            x = pick[a]
            rows["arms"][a] = r = {"pick": float(x.mean()), "minus_full": paired_bootstrap(x - full), "gain_kept": safe_kept(x, floor, full), "clip": feat("clip", f"{key}_{a}", n), "lpips_full": feat("lpips_full", f"{key}_{a}", n)}
            lp = f" | LPIPS to full {r['lpips_full']:.3f}" if r["lpips_full"] is not None else ""
            print(f"  {a:7s} pick {r['pick']:.2f} | minus full {r['minus_full']['mean']:+.2f} [{r['minus_full']['lo']:+.2f}, {r['minus_full']['hi']:+.2f}] | gain kept {share_text(r['gain_kept'])}{lp}", flush=True)
    # A pilot can stop midway. Record the common count without pretending a missing setting was scored.
    results["n_captions"] = min((r["captions"] for r in out.values()), default=0)
    RESULT.write_text(json.dumps(results, indent=1))


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "table"
    if mode == "table":
        table()
        return
    chosen = settings()
    with device_lock():
        if mode == "fit":
            b = bench()
            for key, how in chosen.items():
                fit(b, key, how)
                if how[2] != 1.0:
                    fit_pass(b, key, how)
        else:
            rest = [a for a in sys.argv[2:] if a.isdigit()]
            images(int(rest[0]) if rest else 200, int(rest[1]) if len(rest) > 1 else 50, chosen)


if __name__ == "__main__":
    main()
