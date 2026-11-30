"""Study 20: do rank 1 and the constant per layer hold in function on transformer models?

Study 8 compared the few-step adapters of Stable Diffusion 3 Medium and FLUX.1-dev in weight
space only. Here they are run: one image per COCO caption at 1024 px, saved at 512 px under
runs/study/quality_<model>/. Each adapter runs with the steps, guidance, LoRA scale and sampler of
its release (HOSTS below). Arms:
  ref_base            the base model with its own settings, 28 steps
  <host>_none         the base model with the host's settings and no adapter
  <host>_full         the adapter as released
  <host>_rank1        only its top direction per layer
  <host>_const_step   one fixed vector per layer and step added to the layer's output
  <host>_const        one fixed vector per layer, the same at every step
The fixed vectors are the mean coefficient of the top direction over positions and the 16
development prompts, with the rank-1 adapter running.

SD3 Medium runs in float32 without its T5 text encoder, as Flash Diffusion's release does.
FLUX.1-dev runs in bfloat16; its transformer is spread over the visible GPUs and the prompts are
encoded before it is loaded. Both base models are gated on Hugging Face.

    python scripts/study/s20_transformers.py <sd3|flux> [n_captions] [block]   # n_captions 0: only fit the constants
    python scripts/study/s7_score.py --no-fid --sd3                            # or --flux

With WSP_SHARE=1, copies of the command divide the blocks between them. Fit the constants with
one copy first.
"""
from __future__ import annotations

import gc
import os
import re
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).parent))
from adapters import factorize, rank1  # noqa: E402
from s3_mechanism import coefficient, shaped  # noqa: E402
from s7_quality import coco_items  # noqa: E402
from s8_other_models import MODELS  # noqa: E402

from wspd import config  # noqa: E402
from wspd.splits import dev_items  # noqa: E402
from wspd.store import claim  # noqa: E402

torch.set_grad_enabled(False)
STUDY = config.RUNS / "study"
REPOS = {"sd3": "stabilityai/stable-diffusion-3-medium-diffusers", "flux": "black-forest-labs/FLUX.1-dev"}
REFERENCE = {"sd3": (28, 7.0), "flux": (28, 3.5)}  # steps and guidance of the base model


@dataclass(frozen=True)
class Host:
    file: str  # key in study 8's list of files
    scale: float  # LoRA scale of the release
    steps: int
    guidance: float
    sampler: str = "euler"  # "lcm": the release re-noises after every step
    sigmas: tuple | None = None  # time points before the scheduler's shift, when the release sets its own
    tokens: int = 512  # FLUX only: length of the T5 prompt


# Settings from each release's instructions.
HOSTS = {
    "sd3": {
        "hyper4": Host("hyper4", 0.125, 4, 3.0),
        # PCM's deterministic sampler: Euler steps on 4 of 50 evenly spaced time points, shift 3.
        "pcm4": Host("pcm4", 1.0, 4, 1.2, sigmas=(1.0, 0.76, 0.5, 0.26)),
        # Flash Diffusion's file is a PEFT adapter with alpha 8 and rank 64.
        "flash": Host("flash", 0.125, 4, 0.0, sampler="lcm"),
    },
    "flux": {
        "hyper8": Host("hyper8", 0.125, 8, 3.5),
        "turbo": Host("turbo", 1.0, 8, 3.5),
        "tdd": Host("tdd_adv", 0.125, 8, 2.0, tokens=256),
    },
}


def load_factors(model: str, key: str, host: Host, net) -> dict:
    """An adapter at its release scale, factorized per dotted module name of the transformer."""
    cache = STUDY / f"factors_{model}fn_{key}.pt"
    if cache.exists():
        return torch.load(cache)
    a = MODELS[model][host.file]
    raw = load_file(hf_hub_download(a.repo, a.file, revision=a.rev))
    out = {}
    for k in sorted(raw):
        m = re.fullmatch(r"(?:transformer|base_model\.model)\.(.+)\.lora_A\.weight", k)
        if not m:
            assert k.endswith(".lora_B.weight"), f"unrecognised key {k}"
            continue
        down, up = raw[k].float(), raw[k.replace(".lora_A.", ".lora_B.")].float()
        weight = net.get_submodule(m.group(1)).weight
        assert (weight.shape[0], weight[0].numel()) == (up.shape[0], down[0].numel()), m.group(1)
        u, s, vh = factorize(up, down, host.scale)
        if float(s[0]) > 0:  # some files hold untrained, all-zero layers
            out[m.group(1)] = (u, s, vh)
    part = cache.with_name(f"{cache.name}.part{os.getpid()}")
    torch.save(out, part)
    os.replace(part, cache)
    return out


def load_sd3(prompts: list[str]):
    from diffusers import FlowMatchLCMScheduler, StableDiffusion3Pipeline

    device = "cuda" if torch.cuda.is_available() else "mps"
    pipe = StableDiffusion3Pipeline.from_pretrained(REPOS["sd3"], text_encoder_3=None, tokenizer_3=None, torch_dtype=torch.float32).to(device)
    pipe.set_progress_bar_config(disable=True)
    samplers = {"euler": pipe.scheduler, "lcm": FlowMatchLCMScheduler.from_config(pipe.scheduler.config)}

    def draw(prompt: str, seed: int, steps: int, guidance: float, host: Host | None = None) -> Image.Image:
        pipe.scheduler = samplers[host.sampler if host else "euler"]
        torch.manual_seed(seed + 1)  # the re-noising sampler draws from the global generator
        extra = {"sigmas": list(host.sigmas)} if host and host.sigmas else {}
        return pipe(prompt=prompt, num_inference_steps=steps, guidance_scale=guidance, height=1024, width=1024, generator=torch.Generator("cpu").manual_seed(seed), **extra).images[0]

    return pipe.transformer, draw


def load_flux(prompts: list[str]):
    from diffusers import FluxPipeline, FluxTransformer2DModel

    # The prompts are encoded first, so that the T5 encoder and the transformer never share the GPUs.
    lengths = sorted({h.tokens for h in HOSTS["flux"].values()} | {512})
    text = FluxPipeline.from_pretrained(REPOS["flux"], transformer=None, vae=None, torch_dtype=torch.bfloat16).to("cuda:0")
    encoded = {}
    for length in lengths:
        for p in prompts:
            embeds, pooled, _ = text.encode_prompt(prompt=p, prompt_2=None, max_sequence_length=length)
            encoded[p, length] = (embeds.cpu(), pooled.cpu())
    del text
    gc.collect()
    torch.cuda.empty_cache()

    # The transformer needs 22 GiB in bfloat16. Each GPU keeps 7 GiB free for activations and the VAE.
    memory = {i: f"{int(torch.cuda.mem_get_info(i)[0] / 2**30) - 7}GiB" for i in range(torch.cuda.device_count())}
    net = FluxTransformer2DModel.from_pretrained(REPOS["flux"], subfolder="transformer", torch_dtype=torch.bfloat16, device_map="auto", max_memory=memory)
    pipe = FluxPipeline.from_pretrained(REPOS["flux"], transformer=net, text_encoder=None, text_encoder_2=None, tokenizer=None, tokenizer_2=None, torch_dtype=torch.bfloat16)
    pipe.vae.to("cuda:0")
    pipe.set_progress_bar_config(disable=True)

    def draw(prompt: str, seed: int, steps: int, guidance: float, host: Host | None = None) -> Image.Image:
        embeds, pooled = encoded[prompt, host.tokens if host else 512]
        return pipe(prompt_embeds=embeds.to("cuda:0"), pooled_prompt_embeds=pooled.to("cuda:0"), num_inference_steps=steps, guidance_scale=guidance, height=1024, width=1024, generator=torch.Generator("cpu").manual_seed(seed)).images[0]

    return net, draw


def main() -> None:
    model = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    block = int(sys.argv[3]) if len(sys.argv) > 3 else 50
    hosts, root = HOSTS[model], STUDY / f"quality_{model}"
    items, dev = coco_items(n), dev_items(16)
    net, draw = {"sd3": load_sd3, "flux": load_flux}[model]([it.prompt for it in dev] + [it["caption"] for it in items])
    state = {"step": 0}
    net.register_forward_hook(lambda m, a, out: state.update(step=state["step"] + 1))
    pristine: dict[str, torch.Tensor] = {}
    changed: set[str] = set()

    def install(parts) -> None:
        """Set the transformer to base + change; None restores the base."""
        for name in changed:
            net.get_submodule(name).weight.copy_(pristine[name])
        changed.clear()
        for name, (u, s, vh) in (parts or {}).items():
            target = net.get_submodule(name).weight
            if name not in pristine:
                pristine[name] = target.detach().cpu().clone()
            d = target.device
            target.add_(((u.to(d) * s.to(d)) @ vh.to(d)).view_as(target).to(target.dtype))
            changed.add(name)

    def sample(prompt: str, seed: int, steps: int, guidance: float, host: Host | None = None) -> Image.Image:
        state["step"] = 0
        return draw(prompt, seed, steps, guidance, host)

    factors = {k: load_factors(model, k, h, net) for k, h in hosts.items()}
    for k, f in factors.items():
        top = sum(float(s[0] ** 2) for _, s, _ in f.values()) / sum(float((s**2).sum()) for _, s, _ in f.values())
        print(f"{k:8s} {len(f)} layers | top-1 energy {top:.3f}", flush=True)

    def fit_constants(key: str) -> dict:
        """Mean of v.x per layer and step over positions and the development prompts, with the rank-1 adapter running."""
        cache = STUDY / f"constants_{model}_{key}.pt"
        if cache.exists():
            return torch.load(cache)
        f, h, t0 = factors[key], hosts[key], time.time()
        total, count = defaultdict(float), defaultdict(int)

        def record(name, v):
            def hook(module, args, output):
                c = coefficient(module, args[0].float(), v)
                total[name, state["step"]] += float(c.sum())
                count[name, state["step"]] += c.numel()
            return hook

        install(rank1(f))
        handles = [net.get_submodule(name).register_forward_hook(record(name, f[name][2][0].to(net.get_submodule(name).weight.device))) for name in f]
        for it in dev:
            sample(it.prompt, it.seed, h.steps, h.guidance, h)
        for handle in handles:
            handle.remove()
        install(None)
        out = {name: [total[name, k] / count[name, k] for k in range(h.steps)] for name in f}
        part = cache.with_name(f"{cache.name}.part{os.getpid()}")
        torch.save(out, part)
        os.replace(part, cache)
        print(f"constants {key} | {time.time() - t0:4.0f} s", flush=True)
        return out

    consts = {k: fit_constants(k) for k in hosts}
    if n == 0:
        return

    def shift_hooks(key: str, per_step: bool) -> list:
        handles = []
        for name, (u, s, _) in factors[key].items():
            module = net.get_submodule(name)
            weight = module.weight
            values = consts[key][name] if per_step else [sum(consts[key][name]) / len(consts[key][name])]
            vecs = [(shaped(module, u[:, 0].to(weight.device)) * (float(s[0]) * v)).to(weight.dtype) for v in values]
            handles.append(module.register_forward_hook(lambda m, a, out, vecs=vecs: out + vecs[min(state["step"], len(vecs) - 1)]))
        return handles

    # name -> (host, steps, guidance, weight change, hook factory)
    arms = {"ref_base": (None, *REFERENCE[model], None, None)}
    for k, h in hosts.items():
        arms[f"{k}_none"] = (h, h.steps, h.guidance, None, None)
        arms[f"{k}_full"] = (h, h.steps, h.guidance, factors[k], None)
        arms[f"{k}_rank1"] = (h, h.steps, h.guidance, rank1(factors[k]), None)
        arms[f"{k}_const_step"] = (h, h.steps, h.guidance, None, lambda k=k: shift_hooks(k, True))
        arms[f"{k}_const"] = (h, h.steps, h.guidance, None, lambda k=k: shift_hooks(k, False))

    for start in range(0, n, block):
        for name, (h, steps, guidance, parts, hooks) in arms.items():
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
                    sample(it["caption"], it["image_id"], steps, guidance, h).resize((512, 512), Image.LANCZOS).save(part, format="PNG")
                    os.replace(part, folder / f"{i:05d}.png")
            finally:
                for handle in handles:
                    handle.remove()
                install(None)
            print(f"block {start:5d} | {name:18s} | {len(todo)} images | {time.time() - t0:5.0f} s", flush=True)


if __name__ == "__main__":
    main()
