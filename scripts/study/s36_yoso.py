"""Study 36: a sixth method, YOSO.

YOSO (Luo et al., ICLR 2025, arXiv 2403.12931) is a sixth release from another group; by its
title it trains the few-step model as a self-cooperative diffusion GAN. Its LoRA for Stable
Diffusion 1.5 has LCM-LoRA's shape: rank 64 on the same 278 layers. The release is a pickled
archive under a .safetensors name, so it is read with torch's restricted unpickler
(weights_only), which runs no code from the file.

Two settings, both with the LCM sampler the model card names:
  yoso2g   2 steps with guidance 1.5: the model card's setting, 4 network evaluations
  yoso4    4 steps without guidance: the setting of the other studies (the card says more steps
           improve quality; it shows no example at 4)

    python scripts/study/s36_yoso.py images [n_captions] [block]
        First COCO captions of study 7, same seeds. Per setting:
          <setting>_none    the base model, same sampler, steps and guidance (for yoso4 this is
                            study 7's none_lcm, which is linked)
          <setting>_full    the LoRA
          <setting>_rank1   its top direction per layer
          <setting>_b64     its bias alone on the base weights (study 22: per layer and step, the
                            mean of the coefficient over captions and positions; with guidance,
                            over both passes of a step). The captions are 64 COCO captions that no
                            table scores, items 10,000 to 10,063 of the fixed order, as in study 40
          <setting>_nc64    the LoRA with its bias subtracted, the mean measured again on the
                            remainder's own path until it moves by less than 1% in a round
    python scripts/study/s7_score.py --no-fid --yoso --pruned
    python scripts/study/s36_yoso.py table
    python scripts/study/s36_yoso.py weights
        No image: how much of the LoRA is its top direction, the agreement of its top output
        directions with the five methods', and its bias against theirs (after `images`). The
        five methods' biases are study 40's, read from the same 64 captions (after its `fit`).

The means were stored as means_<setting>.pt while they were read from the 16 development prompts;
they are now means_<setting>_captions.pt, so that an older file is never taken for a new one.
Nothing was run with the means read from COCO captions where this was written.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from adapters import SAMPLERS, bench, factorize, load_factors, rank1  # noqa: E402
from s7_quality import ROOT as QUALITY  # noqa: E402
from s7_quality import coco_items  # noqa: E402
from s22_necessity import FEATS, READ, bias_hooks, bias_vectors, energy, kept, link_references, measure, read_items, run_arms  # noqa: E402
from s35_same_recipe import agreement, flat  # noqa: E402

from wspd import config  # noqa: E402
from wspd.metrics import paired_bootstrap  # noqa: E402
from wspd.store import device_lock  # noqa: E402

STUDY = config.RUNS / "study"
ROOT = STUDY / "quality_yoso"
TAG = "yoso"
RESULT = config.RESULTS / "study" / "s36_yoso.json"
REPO, FILE, REV = "Luo-Yihong/yoso_sd1.5_lora", "yoso_lora.safetensors", "11d5c8078da2cd97933d929610ef7c2402ffde1f"
SETTINGS = {"yoso2g": (2, 1.5), "yoso4": (4, 1.0)}  # name -> (steps, guidance scale)
PUBLIC = ["lcm", "tcd", "pcm", "hyper4", "flash"]
SETTLED, MAX_ROUNDS = 0.01, 8  # the remainder's mean is measured again until a round moves it by less than 1% of its size


def yoso_factors() -> dict:
    """The LoRA factorized per layer like the other adapters, cached as runs/study/factors_yoso.pt."""
    cache = STUDY / "factors_yoso.pt"
    if cache.exists():
        return torch.load(cache)
    with open(hf_hub_download(REPO, FILE, revision=REV), "rb") as handle:  # by handle: by name torch goes by the file's ending
        raw = torch.load(handle, map_location="cpu", weights_only=True)
    names = {n.replace(".", "_"): n for n in load_factors("lcm")}  # the file names its layers as LCM-LoRA's does, flattened
    out = {}
    for k in sorted(raw):
        m = re.fullmatch(r"lora_unet_(.+)\.lora_down\.weight", k)
        if not m:
            continue
        stem = k[: -len("lora_down.weight")]
        down, up, alpha = raw[k].float(), raw[stem + "lora_up.weight"].float(), raw.get(stem + "alpha")
        out[names[m.group(1)]] = factorize(up, down, float(alpha) / down.shape[0] if alpha is not None else 1.0)
    assert len(out) == 278, len(out)
    part = cache.with_name(f"{cache.name}.part{os.getpid()}")
    torch.save(out, part)
    os.replace(part, cache)
    return out


def draw(b, item: dict, steps: int, guidance: float, before=None) -> np.ndarray:
    """One image with the LCM sampler for a COCO caption, study 7's seed. With guidance a step has two
    network calls. before(step) runs ahead of each step."""
    device = b.device
    cond = b.encode(item["caption"])
    sched = SAMPLERS["lcm"](b.sched_cfg)
    sched.set_timesteps(steps, device=device)
    seed = item["image_id"]
    z = torch.randn((1, 4, 64, 64), generator=torch.Generator("cpu").manual_seed(seed)).to(device) * sched.init_noise_sigma
    noise = torch.Generator("cpu").manual_seed(seed + 1)
    for step, t in enumerate(sched.timesteps):
        if before:
            before(step)
        zin = sched.scale_model_input(z, t)
        eps = b.unet(zin, t, encoder_hidden_states=cond).sample
        if guidance != 1.0:
            eps_un = b.unet(zin, t, encoder_hidden_states=b.empty).sample
            eps = eps_un + guidance * (eps - eps_un)
        z = sched.step(eps, t, z, generator=noise, return_dict=False)[0]
    x = b.vae.decode(z / b.vae.config.scaling_factor).sample
    return ((x.clamp(-1, 1) + 1) * 127.5).round().permute(0, 2, 3, 1).byte().cpu().numpy()[0]


def means(b, key: str, f: dict) -> dict:
    """Study 22's fit in one setting: the mean coefficient with the LoRA running ("on") and the
    remainder's own mean ("off"), measured again until a round moves it by less than SETTLED of its
    size (study 22 stopped after three rounds; here three rounds still moved it by 8% to 16%)."""
    cache = STUDY / f"means_{key}_captions.pt"
    if cache.exists() and (out := torch.load(cache))["summary"].get("settled_below") == SETTLED:
        return out
    steps, guidance = SETTINGS[key]
    read = read_items()
    run = lambda it, before: draw(b, it, steps, guidance, before)  # noqa: E731
    t0 = time.time()
    seq, moved = [measure(b, f, None, read, run, steps=steps, check=True)], []
    while len(moved) < MAX_ROUNDS and (not moved or moved[-1] >= SETTLED):
        seq.append(measure(b, f, seq[-1], read, run, steps=steps))
        moved.append((energy(f, seq[-1], seq[-2]) / energy(f, seq[-2])) ** 0.5)
    out = {"on": seq[0], "off": seq[-1], "summary": {"read_from": [READ[0], len(read)], "moved_per_round": moved, "settled_below": SETTLED, "off_against_on": (energy(f, seq[-1], seq[0]) / energy(f, seq[0])) ** 0.5}}
    print(f"{key:7s} means | moved per round {', '.join(f'{m:.3f}' for m in moved)} | own-path bias against the running LoRA's {out['summary']['off_against_on']:.3f} | {time.time() - t0:4.0f} s", flush=True)
    part = cache.with_name(f"{cache.name}.part{os.getpid()}")
    torch.save(out, part)
    os.replace(part, cache)
    results = json.loads(RESULT.read_text()) if RESULT.exists() else {}
    results.setdefault("means", {})[key] = out["summary"]
    results.get("settings", {}).pop(key, None)  # its rows of the table were made with an earlier mean: the table writes them again from the scores
    if key == "yoso4":  # the comparison of the biases was made with an earlier mean of this setting: `weights` writes it again
        results.get("weights", {}).pop("bias_cos", None)
    RESULT.write_text(json.dumps(results, indent=1))
    return out


def images(n: int, block: int) -> None:
    items = coco_items(n)
    b = bench()
    # The sampling function has to give study 7's image of the base model at 4 steps without guidance.
    old = np.asarray(Image.open(QUALITY / "none_lcm" / "00000.png").convert("RGB")).astype(int)
    gap = float(np.abs(draw(b, items[0], 4, 1.0).astype(int) - old).mean())
    print(f"check against study 7's none_lcm image 0: mean pixel difference {gap:.3f}", flush=True)
    assert gap < 1.0, gap
    f = yoso_factors()
    state = {"step": 0}
    track = lambda step: state.update(step=step)  # noqa: E731
    arms = {}
    for key, how in SETTINGS.items():
        m = means(b, key, f)
        if key != "yoso4":
            arms[f"{key}_none"] = (how, None, None)
        arms[f"{key}_full"] = (how, f, None)
        arms[f"{key}_rank1"] = (how, rank1(f), None)
        arms[f"{key}_b64"] = (how, None, lambda m=m: bias_hooks(b, f, m["on"], state))
        arms[f"{key}_nc64"] = (how, f, lambda m=m: bias_hooks(b, f, m["off"], state, sign=-1.0))
    link_references(ROOT, TAG, ["none_lcm", "base4_guided", "ref_base25", *(f"{h}_full" for h in PUBLIC)], n)

    def draw_arm(item: dict, how: tuple) -> np.ndarray:
        return draw(b, item, *how, before=track)

    draw_arm.bench = b
    run_arms(ROOT, TAG, items, arms, block, draw_arm)


def table() -> None:
    results = json.loads(RESULT.read_text()) if RESULT.exists() else {}
    have = {p.stem.split("__")[1]: p for p in FEATS.glob(f"{TAG}_pick__*.npy")}
    new = [a for a in have if a.split("_")[0] in SETTINGS]
    n = min(len(np.load(have[a])) for a in new)
    pick = {a: np.load(p)[:n] for a, p in have.items() if len(np.load(p, mmap_mode="r")) >= n}
    results["n_captions"] = n
    results["settings"] = out = {}
    for key, (steps, guidance) in SETTINGS.items():
        floor_name = "none_lcm" if key == "yoso4" else f"{key}_none"
        if f"{key}_full" not in pick or floor_name not in pick:
            continue
        floor, full = pick[floor_name], pick[f"{key}_full"]
        gain = paired_bootstrap(full - floor)
        out[key] = rows = {"steps": steps, "guidance": guidance, "evaluations": steps * (1 if guidance == 1.0 else 2), "none": float(floor.mean()), "full": float(full.mean()), "gain": gain, "arms": {}}
        print(f"\n{key}: {steps} steps, guidance {guidance:g} | base model {floor.mean():.2f} | full {full.mean():.2f} | gain {gain['mean']:+.2f} [{gain['lo']:+.2f}, {gain['hi']:+.2f}]   ({n} captions)", flush=True)
        for v in ("rank1", "b64", "nc64"):
            arm = f"{key}_{v}"
            if arm not in pick:
                continue
            x = pick[arm]
            rows["arms"][arm] = r = {"pick": float(x.mean()), "minus_full": paired_bootstrap(x - full), "gain_kept": kept(x, floor, full)}
            p = FEATS / f"{TAG}_lpips_full__{arm}.npy"
            if p.exists():
                r["lpips_full"] = float(np.load(p)[:n].mean())
            g, d = r["gain_kept"], r["minus_full"]
            print(f"  {arm:14s} pick {r['pick']:.2f} | minus full {d['mean']:+.2f} [{d['lo']:+.2f}, {d['hi']:+.2f}] | gain kept {100 * g['share']:5.1f}% [{100 * g['lo']:.0f}, {100 * g['hi']:.0f}]" + (f" | LPIPS to full {r['lpips_full']:.3f}" if "lpips_full" in r else ""), flush=True)
    results["others"] = others = {a: float(pick[a].mean()) for a in ("none_lcm", "base4_guided", "ref_base25", *(f"{h}_full" for h in PUBLIC)) if a in pick}
    print("\non the same captions: " + " | ".join(f"{a} {v:.2f}" for a, v in others.items()), flush=True)
    RESULT.write_text(json.dumps(results, indent=1))


def weights() -> None:
    every = {**{h: load_factors(h) for h in PUBLIC}, "yoso": yoso_factors()}
    results = json.loads(RESULT.read_text()) if RESULT.exists() else {}
    results["weights"] = out = {"top_direction": {}, "output_direction_cos": {}, "bias_cos": {}}
    for key, f in every.items():
        top, total = sum(float(s[0] ** 2) for _, s, _ in f.values()), sum(float(s.pow(2).sum()) for _, s, _ in f.values())
        per = np.array([float(s[0] ** 2 / s.pow(2).sum()) for _, s, _ in f.values()])
        out["top_direction"][key] = {"layers": len(f), "energy_share": top / total, "median_share_per_layer": float(np.median(per)), "energy": total}
        print(f"{key:7s} {len(f)} layers | top direction holds {100 * top / total:.0f}% of the change's energy (median layer {100 * np.median(per):.0f}%) | energy {total:.1f}", flush=True)
    print("\n|cosine| of top output directions (layers weighted by the product of the two changes' sizes; in brackets: layers mismatched)", flush=True)
    for a, c in combinations(every, 2):
        fa, fc = every[a], every[c]
        shared = [n for n in fa if n in fc]
        w = np.array([float(fa[n][1].norm() * fc[n][1].norm()) for n in shared])
        seen = np.array([abs(float(fa[n][0][:, 0] @ fc[n][0][:, 0])) for n in shared])
        groups: dict = {}
        for n in shared:
            groups.setdefault(fa[n][0].shape[0], []).append(n)
        pairs = [(n, g[(i + 1) % len(g)]) for g in groups.values() if len(g) > 1 for i, n in enumerate(g)]
        mis = np.array([abs(float(fa[n][0][:, 0] @ fc[o][0][:, 0])) for n, o in pairs])
        mw = np.array([float(fa[n][1].norm() * fc[o][1].norm()) for n, o in pairs])
        out["output_direction_cos"][f"{a}|{c}"] = r = {"layers": len(shared), "cos_weighted": float(seen @ w / w.sum()), "mismatched_cos_weighted": float(mis @ mw / mw.sum())}
        print(f"  {a:7s} {c:7s} {r['cos_weighted']:.3f} ({r['mismatched_cos_weighted']:.3f})", flush=True)

    # Biases at 4 steps without guidance, each read on its own sampling path with all ranks, and all
    # from the same captions: the five methods' are study 40's means, this LoRA's are means() above.
    biases = {}
    for h, name in (*((h, h) for h in PUBLIC), ("yoso", "yoso4")):
        path = STUDY / f"means_{name}_captions.pt"
        if path.exists():
            biases[h] = {n: flat(v, n) for n, v in bias_vectors(every[h], torch.load(path)["on"]).items()}
    out["biases_read_from"] = list(READ)
    print("\nsigned cosine of the biases at 4 steps (in brackets: layers mismatched) | share of layers with the same sign", flush=True)
    for a, c in combinations(biases, 2):
        out["bias_cos"][f"{a}|{c}"] = r = agreement(biases[a], biases[c])
        print(f"  {a:7s} {c:7s} {r['cos_weighted']:+.3f} ({r['mismatched_cos_weighted']:+.3f}) | {100 * r['same_sign_share']:.0f}%", flush=True)
    RESULT.write_text(json.dumps(results, indent=1))


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "table"
    if mode == "table":
        table()
    elif mode == "weights":
        weights()
    else:
        rest = [a for a in sys.argv[2:] if a.isdigit()]
        with device_lock():
            images(int(rest[0]) if rest else 100, int(rest[1]) if len(rest) > 1 else 50)


if __name__ == "__main__":
    main()
