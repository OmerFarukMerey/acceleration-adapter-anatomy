"""Study 7: image quality at scale, on MS-COCO 2014 validation captions.

Generates one 512x512 image per caption for every arm and saves it under runs/study/quality/.
Arms, all on Stable Diffusion 1.5:
  ref_base25                     base model, 25 steps, guidance 7.5 (the many-step reference)
  base4_guided                   base model, 4 steps, guidance 7.5 (what you get without an adapter)
  none_<sampler>                 base model, 4 steps, no guidance, with each adapter's sampler
  <host>_full                    the adapter as released
  <host>_rank1                   only its top direction per layer
  <host>_const_step              one fixed vector per layer and step added to the layer's output
  <host>_const                   one fixed vector per layer, the same at every step
  <host>_const2                  the same, with two constants in the layers that read the prompt
                                 (study 17): one for the start token, one for the other 76 tokens
The fixed vectors are estimated on the 16 development prompts, never on COCO captions.
Work is done in blocks of captions across all arms, so a stopped run leaves balanced arms.

    python scripts/study/s7_quality.py [n_captions] [block] [--seed K] [--arms PATTERNS] [--skip PATTERNS] [--share] [--first K --root NAME]

--seed K draws the noise of every image from seed number K. Seed 0 is the seed of every other
study and writes to runs/study/quality/; seed K > 0 writes to runs/study/quality_seed<K>/.
--arms takes comma-separated patterns such as 'ref_*,none_*,lcm_*', so that several processes,
one per GPU, can share the arms between them; --skip leaves out the arms that match.
With --share, several copies of the same command divide the work between them: each takes the
blocks that no other copy has taken, and marks a block with a file named .claim_<start> in the
arm's folder. After a killed run, delete those files before starting again.
--first K takes the captions from item K of the fixed order on and --root NAME writes to
runs/study/NAME/, with the images numbered from 0 (study 45 runs the held-out captions this way:
--first 5000 --root quality_heldout). Captions 5,000 to 9,999 are held out for the last evaluation:
the script requires WSP_HELDOUT=1 and the recorded commit of the analysis plan.
--prompts FILE reads the prompts from a file with one JSON object per line, each with a "prompt",
in place of COCO captions (study 47 runs GenEval's prompts this way); the noise seed of a prompt
is its line number, and --seed K gives another image of every prompt. It needs --root as well.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from fnmatch import fnmatch
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from adapters import ADAPTERS, SAMPLERS, bench, load_factors, rank1  # noqa: E402
from evaluation_cache import evaluation_items, plan_commit, register_images  # noqa: E402
from s3_mechanism import coefficient, shaped  # noqa: E402

from wspd import config  # noqa: E402

HOSTS = ["lcm", "tcd", "pcm", "hyper4", "flash"]
STEPS = 4
ROOT = config.RUNS / "study" / "quality"
HELD_OUT = (5_000, 10_000)  # captions of the fixed order kept for the last evaluation; fits and training use items from 10,000 on
CAPTIONS = config.RUNS / "study" / "coco" / "annotations" / "captions_val2014.json"


def seed_root(seed: int | None) -> Path:
    """The image folder of a seed. Seed 0 keeps the folder that the other studies link to."""
    return ROOT.parent / f"quality_seed{seed}" if seed else ROOT


def prompt_items(path: Path | str, n: int | None = None) -> list[dict]:
    """The first n prompts of a file with one JSON object per line, each with a "prompt", in the
    shape of coco_items: the number of a prompt's line stands where the photo's id does."""
    lines = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    return [{"image_id": i, "caption": x["prompt"], "file_name": None} for i, x in enumerate(lines)][:n]


def coco_items(n: int) -> list[dict]:
    """The first n images of a fixed random order of COCO val2014, each with its first caption."""
    data = json.loads(CAPTIONS.read_text())
    first: dict[int, tuple[int, str]] = {}
    for a in data["annotations"]:
        if a["image_id"] not in first or a["id"] < first[a["image_id"]][0]:
            first[a["image_id"]] = (a["id"], a["caption"].strip())
    files = {im["id"]: im["file_name"] for im in data["images"]}
    ids = sorted(first)
    order = np.random.default_rng(0).permutation(len(ids))[:n]
    return [{"image_id": ids[i], "caption": first[ids[i]][1], "file_name": files[ids[i]]} for i in order]


def fit_constants(b, host: str) -> dict:
    """Mean of v.x per layer and step, on the development prompts, with the rank-1 adapter running."""
    cache = config.RUNS / "study" / f"constants_{host}.pt"
    if cache.exists():
        return torch.load(cache)
    f = load_factors(host)
    mods = {n: b.unet.get_submodule(n) for n in f}
    state = {"step": 0}
    total, count = defaultdict(float), defaultdict(int)

    def record(n, v):
        def hook(module, args, output):
            c = coefficient(module, args[0], v)
            total[n, state["step"]] += float(c.sum())
            count[n, state["step"]] += c.numel()
        return hook

    b.install(rank1(f))
    handles = [m.register_forward_hook(record(n, f[n][2][0].to(b.device))) for n, m in mods.items()]
    for _ in b.trajectory(ADAPTERS[host].sampler, STEPS, before=lambda i, step: state.update(step=step)):
        pass
    for h in handles:
        h.remove()
    b.install(None)
    out = {n: [total[n, s] / count[n, s] for s in range(STEPS)] for n in f}
    torch.save(out, cache)
    return out


def token_constants(conds: list, f: dict, device) -> dict:
    """Two constants for each layer that reads the prompt (the keys and values of cross-attention),
    as a vector over the 77 tokens: the start token's coefficient, which is the same for every
    prompt, and the mean over the other 76 tokens of the development prompts."""
    out = {}
    for n in f:
        if n.endswith(("attn2.to_k", "attn2.to_v")):
            c = torch.stack([cond[0] @ f[n][2][0].to(device) for cond in conds])  # prompts x 77
            out[n] = torch.cat([c[:, :1].mean().view(1), c[:, 1:].mean().expand(c.shape[1] - 1)])
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("n", nargs="?", type=int, default=500)
    parser.add_argument("block", nargs="?", type=int, default=50)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--arms", default="*")
    parser.add_argument("--skip", default="")
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--root", default=None)
    parser.add_argument("--prompts", default=None)
    args = parser.parse_args()
    n, block = args.n, args.block
    # Only the exact value 1 opens them: "0" or "false" are non-empty strings and would pass a plain truth test.
    if not args.prompts and args.first + n > HELD_OUT[0] and args.first < HELD_OUT[1] and os.environ.get("WSP_HELDOUT") != "1":
        raise SystemExit(f"captions {HELD_OUT[0]:,} to {HELD_OUT[1] - 1:,} are held out until the analysis plan is committed; set WSP_HELDOUT=1 to run on them")
    if args.first < 0 or n <= 0 or block <= 0 or bool(args.first or args.prompts) != bool(args.root) or (args.first and args.prompts):
        parser.error("positive sample and block sizes required. Use --root with exactly one of --first K or --prompts FILE")
    if not args.prompts and args.first + n > HELD_OUT[0] and args.first < HELD_OUT[1]:
        if args.first != HELD_OUT[0] or args.first + n > HELD_OUT[1] or not plan_commit():
            parser.error("held-out sampling requires the plan commit record and a separate split starting at 5000")
        expected = {0: "quality_heldout", 1: "quality_heldouts1"}.get(args.seed or 0)
        if args.root != expected:
            parser.error("use quality_heldout for seed 0 and quality_heldouts1 for seed 1")
    root, offset = ROOT.parent / args.root if args.root else seed_root(args.seed), 1_000_000 * (args.seed or 0)  # COCO image ids are below 600,000
    if args.prompts:
        items = prompt_items(args.prompts, n)
        n = len(items)
    else:
        items = coco_items(args.first + n)[args.first :]
    if args.prompts or HELD_OUT[0] <= args.first < HELD_OUT[1]:
        items = evaluation_items(items, args.seed or 0)
        offset = 0  # the replicate is already in image_id for all generation paths
        register_images(root, items, HOSTS)
    if not args.root:
        captions = "s7_captions.json" if args.seed is None else "s7_scale_captions.json"
        (config.RESULTS / "study" / captions).write_text(json.dumps(items, indent=1))
    b = bench()
    device = b.device
    factors = {h: load_factors(h) for h in HOSTS}
    consts = {h: fit_constants(b, h) for h in HOSTS}
    by_token = {h: token_constants(b.conds, factors[h], device) for h in HOSTS}
    state = {"step": 0}

    def shift_hooks(host: str, per_step: bool, split: bool = False):
        f, c = factors[host], consts[host]
        handles = []
        for name in f:
            module = b.unet.get_submodule(name)
            u, s = shaped(module, f[name][0][:, 0].to(device)), float(f[name][1][0])
            if split and name in by_token[host]:
                shift = u * (s * by_token[host][name][None, :, None])
                handles.append(module.register_forward_hook(lambda m, a, out, shift=shift: out + shift))
                continue
            values = c[name] if per_step else [float(np.mean(c[name]))] * STEPS
            handles.append(module.register_forward_hook(lambda m, a, out, u=u, s=s, values=values: out + u * (s * values[state["step"]])))
        return handles

    # name -> (sampler, steps, guidance, weight change, hook factory)
    arms = {"ref_base25": ("ddim", 25, 7.5, None, None), "base4_guided": ("ddim", STEPS, 7.5, None, None)}
    for sampler in sorted({ADAPTERS[h].sampler for h in HOSTS}):
        arms[f"none_{sampler}"] = (sampler, STEPS, 1.0, None, None)
    for h in HOSTS:
        sampler = ADAPTERS[h].sampler
        arms[f"{h}_full"] = (sampler, STEPS, 1.0, factors[h], None)
        arms[f"{h}_rank1"] = (sampler, STEPS, 1.0, rank1(factors[h]), None)
        arms[f"{h}_const_step"] = (sampler, STEPS, 1.0, None, lambda h=h: shift_hooks(h, True))
        arms[f"{h}_const"] = (sampler, STEPS, 1.0, None, lambda h=h: shift_hooks(h, False))
        arms[f"{h}_const2"] = (sampler, STEPS, 1.0, None, lambda h=h: shift_hooks(h, False, split=True))
    arms = {k: v for k, v in arms.items() if any(fnmatch(k, p) for p in args.arms.split(",")) and not any(fnmatch(k, p) for p in args.skip.split(","))}

    def sample(item: dict, sampler: str, steps: int, guidance: float) -> np.ndarray:
        cond = b.encode(item["caption"])
        sched = SAMPLERS[sampler](b.sched_cfg)
        sched.set_timesteps(steps, device=device)
        seed = item["image_id"] + offset
        z = torch.randn((1, 4, 64, 64), generator=torch.Generator("cpu").manual_seed(seed)).to(device) * sched.init_noise_sigma
        noise = torch.Generator("cpu").manual_seed(item.get("scheduler_seed", seed + 1))
        for step, t in enumerate(sched.timesteps):
            state["step"] = min(step, STEPS - 1)
            zin = sched.scale_model_input(z, t)
            eps = b.unet(zin, t, encoder_hidden_states=cond).sample
            if guidance != 1.0:
                eps_un = b.unet(zin, t, encoder_hidden_states=b.empty).sample
                eps = eps_un + guidance * (eps - eps_un)
            extra = {"generator": noise} if sampler != "ddim" else {}
            z = sched.step(eps, t, z, **extra, return_dict=False)[0]
        x = b.vae.decode(z / b.vae.config.scaling_factor).sample
        return ((x.clamp(-1, 1) + 1) * 127.5).round().permute(0, 2, 3, 1).byte().cpu().numpy()[0]

    for start in range(0, n, block):
        for name, (sampler, steps, guidance, parts, hooks) in arms.items():
            folder = root / name
            folder.mkdir(parents=True, exist_ok=True)
            todo = [(i, it) for i, it in enumerate(items[start : start + block], start) if not (folder / f"{i:05d}.png").exists()]
            if not todo:
                continue
            if args.share:
                try:  # creating the file fails if another copy of the command already has
                    os.close(os.open(folder / f".claim_{start:05d}", os.O_CREAT | os.O_EXCL | os.O_WRONLY))
                except FileExistsError:
                    continue
            t0 = time.time()
            b.install(parts)
            handles = hooks() if hooks else []
            try:
                for i, it in todo:
                    # Written under another name first, so a killed run leaves no half-written image.
                    part = folder / f"{i:05d}.part"
                    Image.fromarray(sample(it, sampler, steps, guidance)).save(part, format="PNG")
                    os.replace(part, folder / f"{i:05d}.png")
            finally:
                for h in handles:
                    h.remove()
            print(f"block {start:5d} | {name:18s} | {len(todo)} images | {time.time() - t0:6.0f} s", flush=True)
    b.install(None)


if __name__ == "__main__":
    main()
