"""Study 11: do rank 1 and the constant per layer also hold in function on SDXL?

Study 8 compared SDXL adapters in weight space only. Here four of them are run: one image per
COCO caption at 1024 px, 4 steps, no guidance, saved at 512 px under runs/study/quality_sdxl/.
Arms:
  none_<sampler>   base SDXL with each adapter's sampler
  <host>_full      the adapter as released
  <host>_rank1     only its top direction per layer
  <host>_const     one fixed vector per layer added to the layer's output, the same at every step
  <host>_const2    the same with two constants in the layers that read the prompt (study 17): one for
                   the start token and one for the other 76 tokens
The fixed vectors are estimated on the 16 development prompts, with the rank-1 adapter running.

    python scripts/study/s11_sdxl.py [n_captions] [block] [model]

Without a model the arms run on base SDXL. With a key of FINETUNES they run on that fine-tune of
SDXL, into runs/study/quality_sdxlft_<model>/, with the constants that were fitted on base SDXL
(run the base first). With WSP_SHARE=1, copies of the command divide the blocks between them.

For the panel of the paper plan (2.5), on base SDXL:
    --hosts lcm,tcd,hyper4,dmd2,lightning4   also SDXL-Lightning's 4-step LoRA (Euler steps on
                                             trailing time points, as its release says); the
                                             first GPU run had the first four
    --references     base4_guided and ref_base30: the base model with its own sampler and
                     guidance 5 (the pipeline's default scale), at 4 and at 30 steps
    --solvers        the base model with guidance at the cost of 8 and 16 network evaluations, a
                     small part of study 23's grid: <solver>_s<steps>_g<guidance> with solver
                     euler (Euler steps) or dpm (DPM-Solver++ 2M), both on trailing time points,
                     at 4 steps with guidance 5 and 7 and at 8 steps with guidance 5. base4_guided
                     keeps the time points of the pipeline's own settings; the script prints
                     which those are, and stops before any image if the two solvers of this
                     option do not visit the trailing ones
    --arms PATTERNS  only the arms that match (comma-separated, shell wildcards)
    --prompts FILE --root NAME [--seed K]
                     prompts from a file with one JSON object per line, each with a "prompt",
                     into runs/study/NAME/ (study 47 runs GenEval's prompts this way); the noise
                     seed of a prompt is its line number, plus 1,000,000 K
WSP_SMOKE=1 is a quick pass through the code at 512 px with 2 development prompts, with folders
and constants of its own.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import time
from collections import defaultdict
from fnmatch import fnmatch
from pathlib import Path

import numpy as np
import torch
from diffusers import AutoencoderKL, DDIMScheduler, DPMSolverMultistepScheduler, EulerDiscreteScheduler, LCMScheduler, StableDiffusionXLPipeline, TCDScheduler
from huggingface_hub import hf_hub_download
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from adapters import factorize, rank1  # noqa: E402
from s3_mechanism import coefficient, shaped  # noqa: E402
from s7_quality import coco_items, prompt_items, token_constants  # noqa: E402
from s8_other_models import MODELS  # noqa: E402

from wspd import config  # noqa: E402
from wspd.model import best_device  # noqa: E402
from wspd.splits import dev_items  # noqa: E402
from wspd.store import claim  # noqa: E402

torch.set_grad_enabled(False)
BASE, VAE = "stabilityai/stable-diffusion-xl-base-1.0", "madebyollin/sdxl-vae-fp16-fix"
STEPS = 4
SMOKE = "_smoke" if os.environ.get("WSP_SMOKE") else ""  # a quick pass through the code, kept apart from the real run
SIZE, DEV = (512, 2) if SMOKE else (1024, 16)
ROOT = config.RUNS / "study" / f"quality_sdxl{SMOKE}"
# name -> (repository, revision, weight-file variant)
FINETUNES = {
    "jug9": ("RunDiffusion/Juggernaut-XL-v9", "cf419233522daa0b9ea36c3aff98fa2cab1fb0fb", "fp16"),
    "anim31": ("cagliostrolab/animagine-xl-3.1", "483f0c322568ed13697ed01dd0be07204746d12b", None),
}
# host -> (sampler, extra arguments of the pipeline call), following each release's instructions
HOSTS = {
    "lcm": ("lcm", {}),
    "tcd": ("tcd", {"eta": 0.3}),
    "hyper4": ("ddim", {}),
    "dmd2": ("lcm", {"timesteps": [999, 749, 499, 249]}),
}
SAMPLERS = {
    "lcm": lambda cfg: LCMScheduler.from_config(cfg),
    "tcd": lambda cfg: TCDScheduler.from_config(cfg),
    "ddim": lambda cfg: DDIMScheduler.from_config(cfg, timestep_spacing="trailing"),
    "euler": lambda cfg: EulerDiscreteScheduler.from_config(cfg, timestep_spacing="trailing"),
    "base": lambda cfg: EulerDiscreteScheduler.from_config(cfg),  # the base model's own sampler
    "dpm": lambda cfg: DPMSolverMultistepScheduler.from_config(cfg, algorithm_type="dpmsolver++", solver_order=2, timestep_spacing="trailing", final_sigmas_type="zero", lower_order_final=True, use_karras_sigmas=False),  # as in study 23
}
# Hosts that run only when --hosts names them; HOSTS stays the panel of the first GPU run.
EXTRA_HOSTS = {"lightning4": ("euler", {})}
# The base model with guidance: arm -> (steps, guidance scale)
REFERENCES = {"base4_guided": (4, 5.0), "ref_base30": (30, 5.0)}
# The base model with guidance and a solver on trailing time points (--solvers): arm -> (sampler, steps, guidance scale)
SOLVER_ARMS = {f"{solver}_s{steps}_g{scale:g}": (solver, steps, scale) for solver in ("euler", "dpm") for steps, scale in ((4, 5.0), (4, 7.0), (8, 5.0))}


def visited(cfg, names: tuple, steps: int = STEPS) -> dict:
    """sampler -> the timesteps it visits in `steps` steps on this noise schedule."""
    out = {}
    for name in names:
        sched = SAMPLERS[name](cfg)
        sched.set_timesteps(steps)
        out[name] = [round(float(t)) for t in sched.timesteps]
    return out


def load_factors(pipe, host: str):
    """The UNet part of an SDXL adapter, per dotted module name, through diffusers' own key conversion."""
    cache = config.RUNS / "study" / f"factors_sdxlfn_{host}.pt"
    if cache.exists():
        return torch.load(cache)
    a = MODELS["sdxl"][host]
    state, alphas = pipe.lora_state_dict(hf_hub_download(a.repo, a.file, revision=a.rev), unet_config=pipe.unet.config)
    alphas = alphas or {}
    out = {}
    for k in sorted(state):
        # Two key layouts come out of the conversion: "<module>.lora.down.weight" and, for attention
        # layers, "<attention>.processor.to_k_lora.down.weight" (to_out stands for to_out.0).
        m = re.fullmatch(r"unet\.(.+)\.lora\.down\.weight", k)
        p = re.fullmatch(r"unet\.(.+)\.processor\.(to_[a-z]+)_lora\.down\.weight", k)
        if m:
            name, alpha = m.group(1), alphas.get(f"unet.{m.group(1)}.alpha")
        elif p:
            name, alpha = f"{p.group(1)}.{p.group(2)}" + (".0" if p.group(2) == "to_out" else ""), alphas.get(f"{k}.alpha")
        else:
            assert ".up.weight" in k, f"unrecognised key {k}"
            continue
        down, up = state[k].float(), state[k.replace(".down.weight", ".up.weight")].float()
        scale = float(alpha) / down.shape[0] if alpha is not None else 1.0
        assert tuple(pipe.unet.get_submodule(name).weight.shape[:2]) == (up.shape[0], down.shape[1]), name
        out[name] = factorize(up, down, scale)
    assert out, f"no UNet LoRA layers found for {host}"
    torch.save(out, cache)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("n", nargs="?", type=int, default=100)
    parser.add_argument("block", nargs="?", type=int, default=25)
    parser.add_argument("model", nargs="?", default=None)
    parser.add_argument("--hosts", default=None)
    parser.add_argument("--references", action="store_true")
    parser.add_argument("--solvers", action="store_true")
    parser.add_argument("--arms", default="*")
    parser.add_argument("--prompts", default=None)
    parser.add_argument("--root", default=None)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    n, block, tag = args.n, args.block, args.model
    assert bool(args.prompts or args.seed) == bool(args.root), "prompts from a file or another seed need --root, a folder of their own"
    hosts = {h: {**HOSTS, **EXTRA_HOSTS}[h] for h in (args.hosts.split(",") if args.hosts else HOSTS)}
    root = config.RUNS / "study" / args.root if args.root else config.RUNS / "study" / f"quality_sdxlft_{tag}{SMOKE}" if tag else ROOT
    repo, rev, variant = FINETUNES[tag] if tag else (BASE, None, "fp16")
    device = best_device()
    vae = AutoencoderKL.from_pretrained(VAE, torch_dtype=torch.float16)
    pipe = StableDiffusionXLPipeline.from_pretrained(repo, revision=rev, vae=vae, torch_dtype=torch.float16, **({"variant": variant} if variant else {})).to(device)
    pipe.set_progress_bar_config(disable=True)
    # A fine-tune is sampled with base SDXL's noise schedule, whatever its own repository sets.
    sched_cfg = EulerDiscreteScheduler.from_pretrained(BASE, subfolder="scheduler").config if tag else pipe.scheduler.config
    if args.references or args.solvers:
        # base4_guided is only as good as the time points the pipeline's own settings give it; the arms of --solvers must not depend on them.
        points = visited(sched_cfg, ("base", *sorted({v[0] for v in SOLVER_ARMS.values()})) if args.solvers else ("base",))
        print(f"the base model's own sampler has timestep spacing '{sched_cfg.get('timestep_spacing')}'; timesteps visited in {STEPS} steps: " + ", ".join(f"{k} {v}" for k, v in points.items()), flush=True)
        trailing = [round(1000 * (STEPS - i) / STEPS) - 1 for i in range(STEPS)]
        assert all(v == trailing for k, v in points.items() if k != "base"), f"a solver of --solvers does not visit the trailing time points {trailing}: {points}"
    unet = pipe.unet
    weights = unet.state_dict()
    pristine: dict[str, torch.Tensor] = {}
    state = {"step": 0}
    unet.register_forward_hook(lambda m, a, out: state.update(step=min(state["step"] + 1, STEPS - 1)))

    def install(parts) -> None:
        for name, w in pristine.items():
            weights[f"{name}.weight"].copy_(w)
        for name, (u, s, vh) in (parts or {}).items():
            target = weights[f"{name}.weight"]
            if name not in pristine:
                pristine[name] = target.detach().cpu().clone()
            target.add_(((u.to(device) * s.to(device)) @ vh.to(device)).view_as(target).to(target.dtype))
        torch.mps.empty_cache() if str(device) == "mps" else None

    def sample(prompt: str, seed: int, sampler: str, extra: dict):
        pipe.scheduler = SAMPLERS[sampler](sched_cfg)
        state["step"] = 0
        how = {"num_inference_steps": STEPS, "guidance_scale": 0.0, **extra}  # a reference arm sets its own steps and scale
        return pipe(prompt=prompt, height=SIZE, width=SIZE, generator=torch.Generator("cpu").manual_seed(seed), **how).images[0]

    factors = {h: load_factors(pipe, h) for h in hosts}
    for h, f in factors.items():
        top = sum(float(s[0] ** 2) for _, s, _ in f.values()) / sum(float((s**2).sum()) for _, s, _ in f.values())
        print(f"{h:8s} {len(f)} layers | top-1 energy {top:.3f}", flush=True)

    def fit_constants(host: str) -> dict:
        """Mean of v.x per layer over positions, steps and the development prompts, with the rank-1 adapter running."""
        cache = config.RUNS / "study" / f"constants_sdxl_{host}{SMOKE}.pt"
        if cache.exists():
            return torch.load(cache)
        assert tag is None, "the constants are fitted on base SDXL; run the base model first"
        f = factors[host]
        total, count = defaultdict(float), defaultdict(int)

        def record(name, v):
            def hook(module, args, output):
                c = coefficient(module, args[0].float(), v)
                total[name] += float(c.sum())
                count[name] += c.numel()
            return hook

        install(rank1(f))
        handles = [unet.get_submodule(name).register_forward_hook(record(name, f[name][2][0].to(device))) for name in f]
        for it in dev_items(DEV):
            sample(it.prompt, it.seed, hosts[host][0], hosts[host][1])
        for h in handles:
            h.remove()
        install(None)
        out = {name: total[name] / count[name] for name in f}
        torch.save(out, cache)
        print(f"constants {host}", flush=True)
        return out

    consts = {h: fit_constants(h) for h in hosts}

    def fit_token_constants() -> dict:
        """Two constants per layer that reads the prompt, per host, from base SDXL's text encoders
        on the development prompts."""
        cache = config.RUNS / "study" / f"constants2_sdxl{SMOKE}.pt"
        have = torch.load(cache) if cache.exists() else {}
        missing = [h for h in hosts if h not in have]  # a host that joined later is added to the file
        if missing:
            assert tag is None, "the constants are fitted on base SDXL; run the base model first"
            conds = [pipe.encode_prompt(prompt=it.prompt, device=device, do_classifier_free_guidance=False)[0].float() for it in dev_items(DEV)]
            have.update({h: {n: c.cpu() for n, c in token_constants(conds, factors[h], device).items()} for h in missing})
            part = cache.with_name(f"{cache.name}.part{os.getpid()}")
            torch.save(have, part)
            os.replace(part, cache)
        return have

    by_token = fit_token_constants()

    def shift_hooks(host: str, split: bool = False):
        handles = []
        for name, (u, s, _) in factors[host].items():
            module = unet.get_submodule(name)
            vec = shaped(module, u[:, 0].to(device)) * (float(s[0]) * consts[host][name])
            if split and name in by_token[host]:  # one value per token: the start token's and the other 76
                vec = shaped(module, u[:, 0].to(device)) * (float(s[0]) * by_token[host][name].to(device)[None, :, None])
            handles.append(module.register_forward_hook(lambda m, a, out, vec=vec.to(torch.float16): out + vec))
        return handles

    arms = {f"none_{s}": (s, {}, None, None) for s in sorted({v[0] for v in hosts.values()})}
    if args.references:
        arms.update({name: ("base", {"num_inference_steps": steps, "guidance_scale": scale}, None, None) for name, (steps, scale) in REFERENCES.items()})
    if args.solvers:
        arms.update({name: (sampler, {"num_inference_steps": steps, "guidance_scale": scale}, None, None) for name, (sampler, steps, scale) in SOLVER_ARMS.items()})
    for h, (sampler, extra) in hosts.items():
        arms[f"{h}_full"] = (sampler, extra, factors[h], None)
        arms[f"{h}_rank1"] = (sampler, extra, rank1(factors[h]), None)
        arms[f"{h}_const"] = (sampler, extra, None, lambda h=h: shift_hooks(h))
        arms[f"{h}_const2"] = (sampler, extra, None, lambda h=h: shift_hooks(h, split=True))

    arms = {name: arm for name, arm in arms.items() if any(fnmatch(name, p) for p in args.arms.split(","))}
    items = prompt_items(args.prompts, n) if args.prompts else coco_items(n)
    items = [{**it, "image_id": it["image_id"] + 1_000_000 * args.seed} for it in items]  # COCO image ids are below 600,000
    n = len(items)
    for start in range(0, n, block):
        for name, (sampler, extra, parts, hooks) in arms.items():
            folder = root / name
            folder.mkdir(parents=True, exist_ok=True)
            todo = [(i, it) for i, it in enumerate(items[start : start + block], start) if not (folder / f"{i:05d}.png").exists()]
            if not todo or not claim(folder, start):
                continue
            t0 = time.time()
            install(parts)
            handles = hooks() if hooks else []
            try:
                for i, it in todo:
                    part = folder / f"{i:05d}.part"  # renamed when complete, so a killed run leaves no half image
                    sample(it["caption"], it["image_id"], sampler, extra).resize((512, 512), Image.LANCZOS).save(part, format="PNG")
                    os.replace(part, folder / f"{i:05d}.png")
            finally:
                for h in handles:
                    h.remove()
                install(None)
            print(f"block {start:5d} | {name:14s} | {len(todo)} images | {time.time() - t0:5.0f} s", flush=True)


if __name__ == "__main__":
    main()
