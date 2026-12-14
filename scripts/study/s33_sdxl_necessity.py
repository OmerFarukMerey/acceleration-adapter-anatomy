"""Study 33: bias and remainder on SDXL (study 22's split on a second base model, a pilot).

The four SDXL adapters of study 11 (LCM-LoRA, TCD, Hyper-SD, DMD2), 1024 px, 4 steps, no
guidance, saved at 512 px. Per adapter, with all of its ranks:
  <host>_b64    the bias alone on the base weights: per layer and step, the mean of the coefficient
                V x over 64 COCO captions that no table scores (items 10,000 to 10,063 of the fixed
                order, as in study 40) and positions (start token and the other 76 tokens apart
                where the layer reads the prompt), times U s
  <host>_nc64   the adapter with its bias subtracted; the mean is measured again on the remainder's
                own sampling path and subtracted, three to six times over, until a round moves it
                by less than 1% of its size
  <host>_bloo   the mean of the other three methods' biases on the base weights
The base model, the full adapters and study 11's rank-1 and constant arms are study 11's images
on this machine, linked and scored again from the files.

Two more adapters can be named with --hosts, each with its release's sampler: lightning4
(SDXL-Lightning's 4-step LoRA, Euler with trailing timesteps) and flash (Flash Diffusion for SDXL,
the LCM sampler). Study 11 has no image of them, so their full adapter and, for a new sampler, the
base model are made here. Their <host>_bloo is the mean of study 11's four methods' biases.
The panel of plan 2.5 is --hosts lcm,tcd,hyper4,dmd2,lightning4.

The means were stored as means_sdxl_<host>.pt while they were read from the 16 development prompts;
they are now means_sdxl_<host>_captions.pt, so that an older file is never taken for a new one.
Nothing was run with the means read from COCO captions, or with lightning4, where this was written.

One more arm needs no fitted mean and has a folder of its own (quality_sdxlimg):
  <host>_nc64i  the adapter with the mean over positions of its coefficient subtracted again for
                every image, layer and step as the network runs (study 32's hooks, as in study
                40). Study 40 found that what a remainder keeps depends on where its mean was
                read; this arm has no mean left in any image.

    python scripts/study/s33_sdxl_necessity.py images [n_captions] [block] [--hosts lcm,dmd2] [--no-loo]
    python scripts/study/s7_score.py --no-fid --sdxlnec --pruned
    python scripts/study/s33_sdxl_necessity.py perimage [n_captions] [block] [--hosts lcm,dmd2]
    python scripts/study/s7_score.py --no-fid --sdxlimg --pruned
    python scripts/study/s33_sdxl_necessity.py table
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import AutoencoderKL, EulerDiscreteScheduler, StableDiffusionXLPipeline
from huggingface_hub import hf_hub_download
from PIL import Image
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).parent))
import s11_sdxl as S  # noqa: E402
from s3_mechanism import shaped  # noqa: E402
from s7_quality import coco_items  # noqa: E402
from s22_necessity import FEATS, READ, energy, kept, link_references, read_items, reads_prompt, run_arms  # noqa: E402

from wspd import config  # noqa: E402
from wspd.metrics import paired_bootstrap  # noqa: E402
from wspd.model import best_device  # noqa: E402
from wspd.store import device_lock  # noqa: E402

STUDY = config.RUNS / "study"
ROOT = STUDY / "quality_sdxlnec"
TAG = "sdxlnec"
ROOT_IMG, TAG_IMG = STUDY / "quality_sdxlimg", "sdxlimg"  # the arm that takes its mean per image
RESULT = config.RESULTS / "study" / "s33_sdxl_necessity.json"
ROUNDS = 3
SETTLED, MAX_ROUNDS = 0.01, 6  # after three rounds the remainder's mean is measured again until a round moves it by less than 1%
STEPS = S.STEPS
# host -> (sampler, extra arguments of the pipeline call): study 11's four, and two it did not run
HOSTS = {**S.HOSTS, "lightning4": ("euler", {}), "flash": ("lcm", {})}
SAMPLERS = {**S.SAMPLERS, "euler": lambda cfg: EulerDiscreteScheduler.from_config(cfg, timestep_spacing="trailing")}
HALF = torch.float16


def bench() -> SimpleNamespace:
    """Base SDXL as study 11 runs it: half precision, the fixed VAE, the pipeline's own sampling loop."""
    device = best_device()
    vae = AutoencoderKL.from_pretrained(S.VAE, torch_dtype=HALF)
    pipe = StableDiffusionXLPipeline.from_pretrained(S.BASE, vae=vae, torch_dtype=HALF, variant="fp16").to(device)
    pipe.set_progress_bar_config(disable=True)
    sched_cfg = pipe.scheduler.config
    unet = pipe.unet
    weights = unet.state_dict()
    # The base weights of the layers an adapter changed are read again from the file the UNet was
    # loaded from, so that no second copy of them (5 GB) is held in memory.
    source = hf_hub_download(S.BASE, "unet/diffusion_pytorch_model.fp16.safetensors")
    changed: set[str] = set()
    state = {"step": 0}
    unet.register_forward_hook(lambda m, a, out: state.update(step=min(state["step"] + 1, STEPS - 1)))
    with safe_open(source, framework="pt") as file:
        name = "mid_block.attentions.0.proj_in.weight"
        assert torch.equal(file.get_tensor(name), weights[name].cpu()), "the UNet's file and its loaded weights differ"

    def install(parts) -> None:
        if changed:
            with safe_open(source, framework="pt") as file:
                for name in sorted(changed):
                    weights[f"{name}.weight"].copy_(file.get_tensor(f"{name}.weight"))
            changed.clear()
        for name, (u, s, vh) in (parts or {}).items():
            target = weights[f"{name}.weight"]
            changed.add(name)
            target.add_(((u.to(device) * s.to(device)) @ vh.to(device)).view_as(target).to(target.dtype))
        if str(device) == "mps":
            torch.mps.empty_cache()

    def sample(prompt: str, seed: int, sampler: str, extra: dict) -> Image.Image:
        pipe.scheduler = SAMPLERS[sampler](sched_cfg)
        state["step"] = 0
        return pipe(prompt=prompt, num_inference_steps=STEPS, guidance_scale=0.0, height=1024, width=1024, generator=torch.Generator("cpu").manual_seed(seed), **extra).images[0]

    return SimpleNamespace(pipe=pipe, unet=unet, device=device, install=install, sample=sample, state=state)


def vector_hooks(b, vectors: dict, sign: float = 1.0) -> list:
    """Hooks that add (or subtract) a vector per layer and step: steps x width, or steps x 2 x width
    where the layer reads the prompt (start token, other tokens)."""
    handles = []
    for n, vec in vectors.items():
        module = b.unet.get_submodule(n)
        if reads_prompt(n):
            shifts = [(torch.cat([vec[t, :1], vec[t, 1:].expand(76, -1)])[None] * sign).to(b.device, HALF) for t in range(len(vec))]
        else:
            shifts = [shaped(module, (vec[t] * sign).to(b.device, HALF)) for t in range(len(vec))]
        handles.append(module.register_forward_hook(lambda m, a, out, shifts=shifts: out + shifts[b.state["step"]]))
    return handles


def bias_vectors(parts: dict, mean: dict) -> dict:
    return {n: (mean[n] * s) @ u.T for n, (u, s, _) in parts.items()}


def image_mean_hooks(b, parts: dict, sign: float = 1.0) -> list:
    """Study 32's hooks for the half-precision network: per layer, the adapter's change applied to
    the mean of this very input over positions, U (s * mean over positions of V x), added to the
    layer's output (sign -1: subtracted). The coefficient is computed in single precision."""
    device = b.device
    handles = []
    for n, (u, s, vh) in parts.items():
        module = b.unet.get_submodule(n)
        us = (u * s).to(device)
        if isinstance(module, torch.nn.Conv2d):
            v = vh.view(len(s), *module.weight.shape[1:]).to(device)

            def hook(mod, args, out, v=v, us=us):
                c = F.conv2d(args[0].float(), v, stride=mod.stride, padding=mod.padding).mean((2, 3))  # batch x r
                return out + (sign * (c @ us.T))[:, :, None, None].to(out.dtype)
        else:
            v = vh.to(device)
            split = reads_prompt(n)

            def hook(mod, args, out, v=v, us=us, split=split):
                c = F.linear(args[0].float(), v)  # batch x positions x r, or batch x r where the input has no positions
                if c.dim() == 3:
                    c = torch.cat([c[:, :1], c[:, 1:].mean(1, keepdim=True).expand(-1, c.shape[1] - 1, -1)], 1) if split else c.mean(1, keepdim=True)
                return out + (sign * (c @ us.T)).to(out.dtype)
        handles.append(module.register_forward_hook(hook))
    return handles


def measure(b, parts: dict, minus: dict | None, items: list, run, check: bool = False) -> dict:
    """Mean of the coefficient V x per layer and step with `parts` installed and, if given, the bias
    `minus` subtracted from every layer's output. The coefficient is computed in single precision."""
    device = b.device
    total = {n: torch.zeros(STEPS, *((2,) if reads_prompt(n) else ()), len(parts[n][1]), dtype=torch.float64) for n in parts}
    calls = {n: torch.zeros(STEPS, dtype=torch.float64) for n in parts}
    first, worst = {"on": check}, [0.0]

    def record(n):
        mod = b.unet.get_submodule(n)
        u, s, vh = parts[n]
        v = (vh.view(len(s), *mod.weight.shape[1:]) if isinstance(mod, torch.nn.Conv2d) else vh).to(device)

        def hook(module, args, output):
            x, k = args[0].float(), b.state["step"]
            if isinstance(module, torch.nn.Conv2d):
                c = F.conv2d(x, v, stride=module.stride, padding=module.padding).mean((0, 2, 3))
            else:
                c = F.linear(x, v)
                c = torch.stack([c[:, 0].mean(0), c[:, 1:].mean((0, 1))]) if reads_prompt(n) else c.flatten(0, -2).mean(0)
            total[n][k] += c.cpu().double()
            calls[n][k] += 1
            if first["on"] and not reads_prompt(n):  # the same mean from the dense change: guards shapes and strides
                # Both sides again in full float32, as in study 22: TF32 convolutions round to 10-bit
                # mantissas, which against a small mean exceeds the limit. The recorded mean is not touched.
                tf32 = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
                torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
                try:
                    dense = ((u * s) @ vh).view_as(module.weight).to(device)
                    if isinstance(module, torch.nn.Conv2d):
                        exact = F.conv2d(x, v, stride=module.stride, padding=module.padding).mean((0, 2, 3))
                        d = F.conv2d(x, dense, stride=module.stride, padding=module.padding).mean((0, 2, 3))
                    else:
                        exact = F.linear(x, v).flatten(0, -2).mean(0)
                        d = F.linear(x, dense).flatten(0, -2).mean(0)
                finally:
                    torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf32
                worst[0] = max(worst[0], float((d.cpu() - u @ (s * exact.cpu())).norm() / d.norm().clamp_min(1e-12)))
        return hook

    b.install(parts)
    handles = [b.unet.get_submodule(n).register_forward_hook(record(n)) for n in parts]
    if minus is not None:
        handles += vector_hooks(b, bias_vectors(parts, minus), sign=-1.0)
    try:
        for it in items:
            run(it)
            first["on"] = False
    finally:
        for h in handles:
            h.remove()
        b.install(None)
    if check:
        assert worst[0] < 1e-2, f"coefficient path disagrees with the dense change: {worst[0]}"
        print(f"   coefficient path against the dense change, largest relative error {worst[0]:.1e}", flush=True)
    assert all(float(c.min()) > 0 for c in calls.values()), "a layer was not called at every step"
    return {n: (t / calls[n].view(-1, *[1] * (t.dim() - 1))).float() for n, t in total.items()}


def factors(b, host: str) -> dict:
    """Study 11's factors of one adapter. Its cache file (0.8 GB) is deleted again when S33_DROP_FACTORS
    is set, for a machine with little disk; it is rebuilt from the adapter's file in under a minute."""
    f = S.load_factors(b.pipe, host)
    if os.environ.get("S33_DROP_FACTORS"):
        (STUDY / f"factors_sdxlfn_{host}.pt").unlink(missing_ok=True)
    return f


def fit(b, host: str, f: dict) -> dict:
    """The mean coefficient with the adapter running ("on") and the remainder's own mean ("off"):
    at least ROUNDS rounds, then on until a round moves it by less than SETTLED of its size, at most
    MAX_ROUNDS. A cached fit that had not settled is taken up where it stopped."""
    cache = STUDY / f"means_sdxl_{host}_captions.pt"
    out = torch.load(cache) if cache.exists() else None
    if out and (out["summary"]["moved_per_round"][-1] < SETTLED or len(out["summary"]["moved_per_round"]) >= MAX_ROUNDS):
        return out
    sampler, extra = HOSTS[host]
    run = lambda it: b.sample(it["caption"], it["image_id"], sampler, extra)  # noqa: E731
    read, t0 = read_items(), time.time()
    if out:
        on, seq, moved = out["on"], [out["off"]], list(out["summary"]["moved_per_round"])
    else:
        on = measure(b, f, None, read, run, check=True)
        seq, moved = [on], []
    while len(moved) < MAX_ROUNDS and (len(moved) < ROUNDS or moved[-1] >= SETTLED):
        seq.append(measure(b, f, seq[-1], read, run))
        moved.append((energy(f, seq[-1], seq[-2]) / energy(f, seq[-2])) ** 0.5)
    out = {"on": on, "off": seq[-1], "summary": {"layers": len(f), "read_from": [READ[0], len(read)], "moved_per_round": moved, "off_against_on": (energy(f, seq[-1], on) / energy(f, on)) ** 0.5, "seconds": time.time() - t0}}
    print(f"{host:7s} {len(f)} layers | moved per round {', '.join(f'{m:.3f}' for m in moved)} | own-path bias against the running adapter's {out['summary']['off_against_on']:.3f} | {time.time() - t0:4.0f} s", flush=True)
    part = cache.with_name(f"{cache.name}.part{os.getpid()}")
    torch.save(out, part)
    os.replace(part, cache)
    results = json.loads(RESULT.read_text()) if RESULT.exists() else {}
    rows = results.setdefault("fit", {"rounds": ROUNDS})
    rows.pop("dev_prompts", None)  # the header of a file from the time the means were read from the development prompts
    rows[host] = out["summary"]
    results.get("hosts", {}).pop(host, None)  # its rows of the table were made with an earlier mean: the table writes them again from the scores
    RESULT.write_text(json.dumps(results, indent=1))
    return out


def images(n: int, block: int, hosts: list, loo: bool, per_image: bool = False) -> None:
    items = coco_items(n)
    b = bench()
    # Does this machine still make study 11's images? If not, the reference arms are made again here.
    t0 = time.time()
    again = np.asarray(b.sample(items[0]["caption"], items[0]["image_id"], "lcm", {}).resize((512, 512), Image.LANCZOS)).astype(float)
    stored = S.ROOT / "none_lcm" / "00000.png"
    diff = float(np.abs(again - np.asarray(Image.open(stored).convert("RGB")).astype(float)).mean()) if stored.exists() else float("inf")
    linked = diff < 2.0
    print(f"check against study 11's none_lcm image 0: mean pixel difference {diff:.3f} | {time.time() - t0:.1f} s for the image" + ("" if linked else " | study 11's arms are made again"), flush=True)

    def draw(item: dict, how: tuple) -> np.ndarray:  # how: (sampler, extra arguments of the pipeline call)
        return np.asarray(b.sample(item["caption"], item["image_id"], *how).resize((512, 512), Image.LANCZOS))

    draw.bench = b
    # The photos' features that study 7 cached, under this folder's tag (the same captions): without
    # them the scorer opens the COCO photos, which need not be on the machine.
    link_references(ROOT_IMG if per_image else ROOT, TAG_IMG if per_image else TAG, [], n)
    if per_image:  # no reference arm in this folder: the table reads those from the first folder's scores
        for h in hosts:
            f = factors(b, h)
            run_arms(ROOT_IMG, TAG_IMG, items, {f"{h}_nc64i": (HOSTS[h], f, lambda f=f: image_mean_hooks(b, f, sign=-1.0))}, block, draw)
            del f
        return
    samplers = sorted({HOSTS[h][0] for h in hosts})
    wanted = [f"{h}_{v}" for h in hosts for v in ("full", "rank1", "const")] + [f"none_{s}" for s in samplers]
    refs = [name for name in wanted if linked and (S.ROOT / name / f"{n - 1:05d}.png").exists()]  # what study 11 has for these captions
    link_references(ROOT, TAG, refs, n, source=S.ROOT, source_tag="scored_again_")  # no cached features under that tag: scored from the files
    run_arms(ROOT, TAG, items, {f"none_{s}": ((s, {}), None, None) for s in samplers if f"none_{s}" not in refs}, block, draw)

    # Every method's bias as vectors (for the leave-one-out arm), with one method's factors in memory at a time.
    every = {}
    for h in dict.fromkeys([*(S.HOSTS if loo else []), *hosts]):
        f = factors(b, h)
        every[h] = bias_vectors(f, fit(b, h, f)["on"])
        del f
    for h in hosts:
        f = factors(b, h)
        m = fit(b, h, f)
        how = HOSTS[h]
        arms = {} if f"{h}_full" in refs else {f"{h}_full": (how, f, None)}
        arms[f"{h}_b64"] = (how, None, lambda h=h: vector_hooks(b, every[h]))
        arms[f"{h}_nc64"] = (how, f, lambda f=f, m=m: vector_hooks(b, bias_vectors(f, m["off"]), sign=-1.0))
        if loo:
            others = [every[k] for k in S.HOSTS if k != h]
            mean = {k: torch.stack([v[k] for v in others if k in v]).mean(0) for k in sorted({k for v in others for k in v})}
            arms[f"{h}_bloo"] = (how, None, lambda mean=mean: vector_hooks(b, mean))
        run_arms(ROOT, TAG, items, arms, block, draw)
        del f, arms


def table() -> None:
    results = json.loads(RESULT.read_text()) if RESULT.exists() else {}
    have = {p.stem.split("__")[1]: p for p in FEATS.glob(f"{TAG}_pick__*.npy")}
    new = [a for a in have if a.rsplit("_", 1)[-1] in ("b64", "nc64", "bloo")]
    if not new:
        print("no scored arms yet", flush=True)
        return
    n = min(len(np.load(have[a])) for a in new)
    results["n_captions"] = n
    results["hosts"] = out = {}
    for h, (sampler, _) in HOSTS.items():
        if not all(a in have for a in (f"{h}_nc64", f"none_{sampler}", f"{h}_full")):
            continue
        floor, full = np.load(have[f"none_{sampler}"])[:n], np.load(have[f"{h}_full"])[:n]
        out[h] = rows = {"none": float(floor.mean()), "full": float(full.mean()), "arms": {}}
        print(f"\n{h}: no adapter {floor.mean():.2f} | full {full.mean():.2f}   ({n} captions)", flush=True)
        for v in ("rank1", "const", "b64", "nc64", "bloo"):
            arm = f"{h}_{v}"
            if arm not in have:
                continue
            x = np.load(have[arm])[:n]
            rows["arms"][arm] = r = {"pick": float(x.mean()), "minus_full": paired_bootstrap(x - full), "gain_kept": kept(x, floor, full)}
            for what in ("clip", "lpips_full"):
                p = FEATS / f"{TAG}_{what}__{arm}.npy"
                if p.exists():
                    r[what] = float(np.load(p)[:n].mean())
            g, d = r["gain_kept"], r["minus_full"]
            print(f"  {arm:14s} pick {r['pick']:.2f} | minus full {d['mean']:+.2f} [{d['lo']:+.2f}, {d['hi']:+.2f}] | gain kept {100 * g['share']:5.1f}% [{100 * g['lo']:.0f}, {100 * g['hi']:.0f}]" + (f" | LPIPS to full {r['lpips_full']:.3f}" if "lpips_full" in r else ""), flush=True)
        # The arm with the mean taken per image, from its own folder's scores, on the captions it has.
        mine = FEATS / f"{TAG_IMG}_pick__{h}_nc64i.npy"
        if mine.exists():
            x = np.load(mine)
            k = min(n, len(x))
            x, lo, hi = x[:k], floor[:k], full[:k]
            rows["arms"][f"{h}_nc64i"] = r = {"captions": k, "pick": float(x.mean()), "minus_full": paired_bootstrap(x - hi), "gain_kept": kept(x, lo, hi)}
            if f"{h}_nc64" in have:  # against the remainder with one mean for all captions, same captions
                other = np.load(have[f"{h}_nc64"])[:k]
                r["minus_the_arm_with_one_mean"] = paired_bootstrap(x - other)
                r["the_arm_with_one_mean_gain_kept"] = kept(other, lo, hi)
            clips = {a: FEATS / f"{t}_clip__{a}.npy" for a, t in ((f"{h}_nc64i", TAG_IMG), (f"none_{sampler}", TAG), (f"{h}_full", TAG))}
            if all(p.exists() for p in clips.values()):
                c = [np.load(p)[:k] for p in clips.values()]
                r["clip"], r["clip_gain_kept"] = float(c[0].mean()), kept(*c)
            g, d = r["gain_kept"], r["minus_full"]
            more = f" | minus the remainder with one mean {r['minus_the_arm_with_one_mean']['mean']:+.2f} [{r['minus_the_arm_with_one_mean']['lo']:+.2f}, {r['minus_the_arm_with_one_mean']['hi']:+.2f}]" if "minus_the_arm_with_one_mean" in r else ""
            more += f" | CLIP score gain kept {100 * r['clip_gain_kept']['share']:.1f}% [{100 * r['clip_gain_kept']['lo']:.0f}, {100 * r['clip_gain_kept']['hi']:.0f}]" if "clip_gain_kept" in r else ""
            print(f"  {h + '_nc64i':14s} pick {r['pick']:.2f} | minus full {d['mean']:+.2f} [{d['lo']:+.2f}, {d['hi']:+.2f}] | gain kept {100 * g['share']:5.1f}% [{100 * g['lo']:.0f}, {100 * g['hi']:.0f}] ({k} captions){more}", flush=True)
    RESULT.write_text(json.dumps(results, indent=1))


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "table"
    hosts = sys.argv[sys.argv.index("--hosts") + 1].split(",") if "--hosts" in sys.argv else list(S.HOSTS)
    if mode == "table":
        table()
        return
    unknown = [h for h in hosts if h not in HOSTS]
    assert not unknown, f"unknown hosts {unknown}: this study knows {list(HOSTS)}"  # before the model is loaded
    rest = [a for a in sys.argv[2:] if a.isdigit()]
    with device_lock():
        images(int(rest[0]) if rest else 100, int(rest[1]) if len(rest) > 1 else 50, hosts, "--no-loo" not in sys.argv, per_image=mode == "perimage")


if __name__ == "__main__":
    main()
