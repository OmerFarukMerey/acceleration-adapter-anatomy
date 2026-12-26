"""S67 SD3.5 interventions. Real construction uses an authorized local cache only."""

from __future__ import annotations

from contextlib import contextmanager, ExitStack
import gc
import math
import os
from pathlib import Path
import re
from types import SimpleNamespace

from s63_plan import ROOT, digest, read, sha

HOSTS = ("stepx4", "turbo4")
ARMS = ("base", "full", "rank1", "mean", "rank1_mean")
STEPS = 4


def _revision(spec):
    if "rev" in spec and "revision" in spec and spec["rev"] != spec["revision"]:
        raise ValueError("conflicting model revisions")
    return spec.get("rev", spec.get("revision"))


def effective_config(hosts, setting="native", path=None):
    """Follow S8's precedence, including the run directory override. Fail on unsupported modes."""
    if not hosts or len(hosts) != len(set(hosts)) or not set(hosts) <= set(HOSTS):
        raise ValueError("select distinct stepx4 and/or turbo4 hosts")
    if setting not in ("native", "matched-stepx"):
        raise ValueError("unknown sampling setting")
    if path is None:
        override = Path(os.getenv("WSP_RUNS_DIR", ROOT / "runs")) / "study/sd35.json"
        path = override if override.exists() else Path(__file__).with_name("sd35_default.json")
    spec = read(Path(path))
    if not spec.get("repo"):
        raise ValueError("SD3.5 base repository required")
    result = {}
    for host in dict.fromkeys([*hosts, *(["stepx4"] if setting == "matched-stepx" else [])]):
        h = spec.get("hosts", {}).get(host, {})
        if h.get("run") is not True or not h.get("repo") or not h.get("file", "").endswith(".safetensors"):
            raise ValueError(f"{host}: need an enabled, explicit SD3.5 safetensors release")
        if h.get("steps") != 4 or h.get("guidance") != 1 or h.get("sampler", "euler") != "euler":
            raise ValueError(f"{host}: only conditional four-step flow Euler is supported")
        size, sigmas = h.get("size", 1024), h.get("sigmas")
        if type(size) is not int or size not in (512, 1024):
            raise ValueError(f"{host}: unsupported resolution")
        if sigmas is not None and (
            len(sigmas) != STEPS
            or not all(0 < s <= 1 and (not i or s < sigmas[i - 1]) for i, s in enumerate(sigmas))
        ):
            raise ValueError(f"{host}: expected four strictly decreasing sigmas in (0,1]")
        scale = h.get("scale")
        if scale is None and Path(h["file"]).name != "adapter_model.safetensors":
            raise ValueError(f"{host}: missing release scale")
        if scale is not None and (not math.isfinite(scale) or scale <= 0):
            raise ValueError("invalid release scale")
        result[host] = {**h, "size": size, "sigmas": sigmas, "scale": scale, "rev": _revision(h)}
    selected = {h: dict(result[h]) for h in hosts}
    if setting == "matched-stepx":
        for v in selected.values():
            v.update(size=result["stepx4"]["size"], sigmas=result["stepx4"]["sigmas"])
    return dict(
        base=spec["repo"],
        rev=_revision(spec),
        hosts=selected,
        setting=setting,
        source=str(Path(path).resolve()),
        config_sha256=sha(Path(path)),
    )


def local_files(spec, host):
    """Resolve cached refs to immutable commits, recording the actual release file and scale."""
    from huggingface_hub import hf_hub_download, snapshot_download

    h = spec["hosts"][host]
    try:
        base = Path(snapshot_download(spec["base"], revision=spec["rev"], local_files_only=True))
        weight = Path(hf_hub_download(h["repo"], h["file"], revision=h.get("rev"), local_files_only=True))
        rev = weight.parts[weight.parts.index("snapshots") + 1]
        scale = h["scale"]
        if scale is None:
            config = read(
                Path(
                    hf_hub_download(
                        h["repo"],
                        str(Path(h["file"]).with_name("adapter_config.json")),
                        revision=rev,
                        local_files_only=True,
                    )
                )
            )
            if config.get("rank_pattern") or config.get("alpha_pattern") or config.get("use_rslora"):
                raise ValueError("S20 uniform PEFT scaling required")
            scale = config["lora_alpha"] / config["r"]
    except OSError as exc:
        raise RuntimeError(f"need approved cached access to {spec['base']} and {h['repo']}: {exc}") from exc
    if not all(re.fullmatch("[a-f0-9]{40}", v) for v in (base.name, rev)):
        raise ValueError("missing immutable local checkpoint revision")
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("invalid PEFT scale")
    identity = dict(base_revision=base.name, adapter_revision=rev, adapter_sha256=sha(weight), scale=scale)
    return base, weight, identity


def _factorize(net, file, scale):
    """S20 transformer mapping and factorization, bypassing its unversioned factor cache."""
    from adapters import factorize
    from safetensors.torch import load_file
    from s8_other_models import to_diffusers_names

    raw = to_diffusers_names(load_file(str(file)))
    parts, originals, consumed = {}, {}, set()
    for key in sorted(raw):
        m = re.fullmatch(r"(?:transformer|base_model\.model)\.(.+)\.lora_A\.weight", key)
        if not m:
            continue
        name = m[1]
        up_key = key.replace(".lora_A.", ".lora_B.")
        if up_key not in raw or name in parts:
            raise ValueError(f"unpaired or repeated factor {name}")
        consumed.update((key, up_key))
        up, down = raw[up_key].float(), raw[key].float()
        u, s, v = factorize(up, down, scale)
        if not s.isfinite().all():
            raise ValueError(f"non-finite factors at {name}")
        if s[0] > 0:
            net.get_submodule(name)
            parts[name] = u, s, v
            originals[name] = up.flatten(1) * scale, down.flatten(1)
    if not parts or consumed != raw.keys():
        raise ValueError(f"empty or incomplete SD3.5 adapter mapping: {sorted(raw.keys() - consumed)[:3]}")
    return parts, originals


class Native:
    """S20's three fp16 text encoders followed by fp32 denoiser and VAE."""

    def __init__(self, spec, host, texts, expected):
        import torch
        from diffusers import FlowMatchEulerDiscreteScheduler, StableDiffusion3Pipeline

        base, file, actual = local_files(spec, host)
        if actual != expected:
            raise ValueError("local SD3.5 checkpoint changed")
        self.h = spec["hosts"][host]
        text = StableDiffusion3Pipeline.from_pretrained(
            str(base),
            local_files_only=True,
            transformer=None,
            vae=None,
            variant="fp16",
            torch_dtype=torch.float16,
        ).to("cuda")
        self.encoded = {}
        self.lengths = []
        for tokenizer, limit in ((text.tokenizer, 77), (text.tokenizer_2, 77), (text.tokenizer_3, 256)):
            ids = [tuple(tokenizer(p, padding=False, truncation=False).input_ids) for p in texts]
            longest = max(map(len, ids))
            if longest > limit or len(set(ids)) != len(texts):
                raise ValueError("SD3.5 prompt truncation or tokenizer collision")
            self.lengths.append(longest)
        for prompt in texts:
            tokens, _, pooled, _ = text.encode_prompt(
                prompt=prompt, prompt_2=None, prompt_3=None, do_classifier_free_guidance=False
            )
            self.encoded[prompt] = tokens.float().cpu(), pooled.float().cpu()
        del text
        gc.collect()
        torch.cuda.empty_cache()
        self.pipe = StableDiffusion3Pipeline.from_pretrained(
            str(base),
            local_files_only=True,
            text_encoder=None,
            text_encoder_2=None,
            text_encoder_3=None,
            tokenizer=None,
            tokenizer_2=None,
            tokenizer_3=None,
            torch_dtype=torch.float32,
        ).to("cuda")
        self.pipe.set_progress_bar_config(disable=True)
        scheduler = self.pipe.scheduler
        if not isinstance(scheduler, FlowMatchEulerDiscreteScheduler) or scheduler.config.get(
            "stochastic_sampling"
        ):
            raise ValueError("S67 requires deterministic flow Euler, scheduler randomness cannot be shared")
        self.net = self.pipe.transformer.eval()
        self.parts, self.originals = _factorize(self.net, file, actual["scale"])
        self.times = None

    def draw(self, slots, record, decode):
        import torch

        embeds = [self.encoded[text] for text, _ in slots]
        # Euler makes no scheduler draws. Starting latents have one CPU generator per slot.
        generators = [torch.Generator("cpu").manual_seed(s["latent"]) for _, s in slots]
        kw = {"sigmas": list(self.h["sigmas"])} if self.h["sigmas"] is not None else {}

        def observe(pipe, i, t, values):
            record(values["latents"])
            return {}

        latent = self.pipe(
            prompt_embeds=torch.cat([v[0] for v in embeds]).cuda(),
            pooled_prompt_embeds=torch.cat([v[1] for v in embeds]).cuda(),
            height=self.h["size"],
            width=self.h["size"],
            guidance_scale=1.0,
            num_inference_steps=STEPS,
            generator=generators,
            output_type="latent",
            callback_on_step_end=observe,
            **kw,
        ).images
        times = self.pipe.scheduler.timesteps.tolist()
        if len(times) != STEPS or not all(map(math.isfinite, times)) or self.times not in (None, times):
            raise ValueError("unexpected or changing denoiser timesteps")
        self.times = times
        vae = self.pipe.vae
        images = []
        for z in latent[decode:]:
            out = vae.decode(
                z[None] / vae.config.scaling_factor + vae.config.shift_factor, return_dict=False
            )[0]
            if not out.isfinite().all():
                raise RuntimeError("non-finite decoded image")
            images.append(self.pipe.image_processor.postprocess(out, output_type="pil")[0])
        return images


class Synthetic:
    """Small deterministic affine branches exercise the same hooks and parity checks on CPU."""

    def __init__(self):
        import torch

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(67)
            self.net = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Tanh(), torch.nn.Linear(4, 3))
            self.originals = {
                key: (0.08 * torch.randn_like(layer.weight), torch.eye(layer.in_features))
                for key, layer in self.net.named_children()
                if hasattr(layer, "weight")
            }
            self.parts = {
                key: torch.linalg.svd(a @ b, full_matrices=False) for key, (a, b) in self.originals.items()
            }
        self.lengths, self.times = [], [4.0, 3.0, 2.0, 1.0]

    def draw(self, slots, record, decode):
        import torch
        from PIL import Image

        latent = torch.stack(
            [torch.randn(25, 3, generator=torch.Generator().manual_seed(s["latent"])) for _, s in slots]
        )
        cond = torch.tensor([list(bytes.fromhex(digest(p)[:6])) for p, _ in slots])[:, None] / 255
        for _ in self.times:
            latent = (latent + 0.3 * self.net(latent + cond)).tanh()
            record(latent)
        return [Image.fromarray(((x.reshape(5, 5, 3) + 1) * 127.5).byte().numpy()) for x in latent[decode:]]


def projected_mean(full, rank1, direction):
    """Check P E[delta] against E[delta_1] computed from the live site's inputs."""
    import torch

    u = direction.double()
    u = u / u.norm()
    projected = (full.double() @ u)[..., None] * u
    error = (projected - rank1.double()).norm(dim=-1)
    scale = full.double().norm(dim=-1)
    if not torch.isfinite(error).all() or (error > 1e-6 + 1e-4 * scale).any():
        raise RuntimeError("rank-one mean disagrees with projected full mean")
    return float(error.max())


@contextmanager
def _precision(net):
    """A full convolution and its one-component projection need comparable precision."""
    import torch

    if not next(net.parameters()).is_cuda:
        yield
        return
    matmul = torch.backends.cuda.matmul
    cudnn = torch.backends.cudnn
    before = (matmul.allow_tf32, cudnn.allow_tf32)
    try:
        matmul.allow_tf32 = cudnn.allow_tf32 = False
        yield
    finally:
        matmul.allow_tf32, cudnn.allow_tf32 = before


class Engine:
    """A full-rank live path supplies both fixed variants, with identical step and token pooling."""

    def __init__(self, backend):
        from s63_engine import _prepare

        self.backend = backend
        self.net = backend.net
        self.sites = _prepare(
            SimpleNamespace(unet=self.net, device=next(self.net.parameters()).device), backend.parts
        )
        self._weights = self.versions()
        self.fixed = {}
        self.sums = {}
        self.positions = {}

    def versions(self):
        return {name: (id(mod.weight), mod.weight._version) for name, (mod, _, _) in self.sites.items()}

    @contextmanager
    def hooks(self, arm, trace):
        import torch
        from s63_engine import _branch

        if arm not in (*ARMS, "both", "merged", "calibrate"):
            raise ValueError(f"unknown S67 arm {arm}")
        if self.versions() != self._weights or any(m._forward_hooks for m, _, _ in self.sites.values()):
            raise RuntimeError("unexpected adapter or weight change")
        batch = 2 if arm == "both" else 1
        step = 0
        seen = set()

        def make(name, down, up):
            def update(m, args, out):
                x = args[0]
                if x.shape[0] != batch or out.shape[0] != batch or name in seen or step >= STEPS:
                    raise ValueError(f"invalid S67 batch or repeated site {name}")
                seen.add(name)
                key = name, step
                if arm in ("mean", "rank1_mean"):
                    vector = self.fixed[key][int(arm == "rank1_mean")]
                    return out + (vector[None, :, None, None] if down.ndim == 4 else vector)
                if arm == "rank1":
                    return out + _branch(m, x, down[:1], up[:, :1])
                delta = _branch(m, x, down, up)
                if delta.shape != out.shape:
                    raise ValueError(f"branch shape mismatch at {name}")
                if arm == "calibrate":
                    # Two separate calculations on exactly the same x. Only
                    # the complete correction changes the calibration state.
                    one = _branch(m, x, down[:1], up[:, :1])
                    count = delta.numel() // up.shape[0]
                    if self.positions.setdefault(key, count) != count:
                        raise RuntimeError("variable token grouping")

                    def pool(d):
                        d = d.movedim(1, -1) if down.ndim == 4 else d
                        return d.reshape(-1, up.shape[0]).mean(0).double()

                    self.sums[key] = self.sums.get(key, 0) + torch.stack((pool(delta), pool(one)))
                # Only the donor's correction is routed. Its own path is unchanged.
                return out + (delta[:1].expand_as(out) if arm == "both" else delta)

            return update

        def advance(module, args, output):
            nonlocal step
            if arm not in ("base", "merged") and seen != self.sites.keys():
                raise RuntimeError("incomplete SD3.5 site coverage")
            if trace:
                pred = output[0] if isinstance(output, tuple) else output
                trace.predictions.append(pred.detach().cpu().clone())
            step += 1
            seen.clear()

        saved = {}
        try:
            with ExitStack() as stack:
                for name, (module, down, up) in self.sites.items():
                    if arm == "merged":
                        saved[name] = module.weight.detach().to("cpu", copy=True)
                        # Independent reference. Use the original release factors before SVD.
                        a, b = self.backend.originals[name]
                        change = a.to(module.weight) @ b.to(module.weight)
                        module.weight.add_(change.view_as(module.weight))
                    elif arm != "base":
                        stack.callback(module.register_forward_hook(make(name, down, up)).remove)
                stack.callback(self.net.register_forward_hook(advance).remove)
                yield
                if step != STEPS:
                    raise RuntimeError(f"expected exactly four transformer calls, got {step}")
        finally:
            for name, weight in saved.items():
                self.sites[name][0].weight.copy_(weight)
            if saved:
                self._weights = self.versions()

    def run(self, arm, slots, trace=False):
        import numpy as np
        import torch
        from s63_engine import Trace

        if len(slots) != (2 if arm == "both" else 1):
            raise ValueError("wrong number of prompts or external guidance")
        state = Trace([], [], []) if trace else None

        def record(z):
            if state:
                state.latents.append(z.detach().cpu().clone())

        with torch.no_grad(), _precision(self.net), self.hooks(arm, state):
            # Calibration needs no VAE. For real paired outputs decode the recipient only.
            images = self.backend.draw(
                slots, record, len(slots) if arm == "calibrate" else 0 if trace else -1
            )
        if trace:
            state.images = [np.asarray(image) for image in images]
            return state
        return images[-1] if images else None

    def restore(self, tensors):
        """Check every site and step before using an immutable calibration on a new worker."""
        import torch

        keys = {f"{name}/{s}": (name, s) for name in self.sites for s in range(STEPS)}
        if self.fixed or self.sums or tensors.keys() != keys.keys():
            raise ValueError("calibration key mismatch")
        for key, (name, step) in keys.items():
            w = self.sites[name][0].weight
            v = tensors[key]
            if v.shape != (2, w.shape[0]) or v.dtype != torch.float32:
                raise ValueError("calibration tensor mismatch")
            self.fixed[name, step] = v.to(w.device)
        return self._check_projection()

    def _check_projection(self):
        return max(
            projected_mean(full, rank1, self.sites[name][2][:, 0])
            for (name, _), (full, rank1) in self.fixed.items()
        )

    def calibrate(self, examples):
        if not examples or self.fixed or self.sums:
            raise ValueError("calibrate once on a nonempty disjoint split")
        for example in examples:
            self.run("calibrate", [example])
        self.fixed = {k: (v / len(examples)).float() for k, v in self.sums.items()}
        self.sums.clear()
        return {
            "examples": len(examples),
            "site_steps": len(self.fixed),
            "max_projection_error_l2": self._check_projection(),
            "grouping": "all positions per site and step",
        }

    def sanity(self, case):
        from s63_engine import _errors, inputs

        _, (donor, recipient) = inputs(case, "both")
        checks = {}

        def check(key, trace, slot, ref, strict=False):
            err = _errors(trace, slot, ref)
            rel, rgb = (1e-5, 0.05) if strict else (0.03, 2.0)
            if (
                not all(v <= rel for v in err["prediction_relative_l2"] + err["latent_relative_l2"])
                or not err["image_mae_255"] <= rgb
            ):
                raise RuntimeError(f"S67 preflight failed: {key}: {err}")
            checks[key] = err

        merged = self.run("merged", [recipient], True)
        full = self.run("full", [recipient], True)
        check("full_vs_merged", full, 0, merged)
        solo = self.run("full", [donor], True)
        # Both fixed variants must complete all sites and steps before a real batch.
        self.run("mean", [recipient])
        self.run("rank1_mean", [recipient])
        identity = self.run("both", [recipient, recipient], True)
        pair = self.run("both", [donor, recipient], True)
        changed = self.run("both", [donor, donor], True)
        check("identity", identity, 1, full)
        check("donor_vs_alone", pair, 0, solo)
        check("donor_invariance", changed, 0, pair, True)
        effect = _errors(pair, 1, identity, 1)["prediction_relative_l2"]
        if not any(v > 1e-5 for v in effect) or not all(map(math.isfinite, effect)):
            raise RuntimeError("no detectable recipient effect on sanity inputs")
        return dict(
            checks=checks,
            recipient_effect=effect,
            timesteps=self.backend.times,
            max_tokens=self.backend.lengths,
            sites=len(self.sites),
            passed=True,
        )

    def generate(self, case, arm):
        from PIL import Image
        from s63_engine import inputs

        if arm not in (*ARMS, "both"):
            raise ValueError("invalid S67 arm")
        _, slots = inputs(case, "both" if arm == "both" else "full")
        image = self.run(arm, slots)
        if isinstance(self.backend, Native):
            return image.resize((512, 512), Image.Resampling.LANCZOS)
        return image

    def close(self):
        self.backend = self.net = None
        self.sites.clear()
        self.fixed.clear()
