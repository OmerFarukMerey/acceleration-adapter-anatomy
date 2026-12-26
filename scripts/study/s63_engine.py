"""Four-step, unguided SD 1.5 interventions for Study 63.

Import and the small plumbing smoke test require no model or torch installation.
Only Engine construction accesses model weights. The engine owns a private,
unmerged bench. Never attach these hooks to a pipeline with a fused adapter.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import Image

STEPS = 4
HOSTS = ("lcm", "tcd", "pcm", "hyper4", "flash")
ARMS = ("base", "full", "mean", "reciprocal", "prompt_only", "noise_only", "both")
GROUPS = ("self_attn", "text_kv", "rest")
CALIBRATION_SHA = "510453471447f6afe77e4e31ed726adac431267c432795798e03e67d36ef2969"


def _digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _group(name):
    if name.endswith(("attn2.to_k", "attn2.to_v")):
        return "text_kv"
    return "self_attn" if ".attn1." in "." + name else "rest"


def _validate(case):
    if case.get("guidance", 1) != 1 or case.get("cfg", False):
        raise ValueError("only unguided, conditional batches are supported")
    for key in ("target", "partner"):
        if not isinstance(case[key], str) or not case[key].strip():
            raise ValueError(f"invalid {key}")
    for key in ("stream", "alternate"):
        for kind in ("latent", "scheduler"):
            seed = case[key][kind]
            if type(seed) is not int or not 0 <= seed < 2**63:
                raise ValueError(f"invalid {key}.{kind} seed")


def inputs(case, arm):
    """Return routing rule and ordered (caption, RNG seeds) slots, recipient last."""
    _validate(case)
    if arm not in ARMS:
        raise ValueError(f"unsupported intervention {arm}")
    target = case["target"], case["stream"]
    if arm in ("base", "full", "mean"):
        return arm, [target]
    donor = (
        case["target"] if arm == "noise_only" else case["partner"],
        case["stream"] if arm == "prompt_only" else case["alternate"],
    )
    return ("reciprocal" if arm == "reciprocal" else "direct"), [donor, target]


def _route(branch, mode):
    """Route only the additive update. Slot zero of a one-way pair is untouched."""
    if mode == "full":
        if len(branch) != 1:
            raise ValueError("expected one conditional sample")
        return branch
    if mode not in ("direct", "reciprocal") or len(branch) != 2:
        raise ValueError("expected exactly [donor, recipient], without CFG")
    if isinstance(branch, np.ndarray):
        return branch[[0, 0] if mode == "direct" else [1, 0]]
    # Avoid constructing a CPU index tensor and copying it to the GPU at every site.
    return branch[:1].expand_as(branch) if mode == "direct" else branch.flip(0)


def toy_generate(case: dict, arm: str, *, mask=None) -> Image.Image:
    """Pipeline smoke only. Three nonlinear sites and four stochastic steps, no weights."""
    if mask is not None and (type(mask) is not int or not 0 <= mask < 4096):
        raise ValueError("expected a 12-bit toy mask")
    mode, slots = inputs(case, arm if mask is None else "full")
    shape = (32, 32, 3)
    z = np.stack([np.random.default_rng(s["latent"]).normal(size=shape) for _, s in slots])
    noise = [np.random.default_rng(s["scheduler"]) for _, s in slots]
    cond = (
        np.array([list(hashlib.sha256(p.encode()).digest()[:3]) for p, _ in slots])[:, None, None] / 255 - 0.5
    )
    for t in range(STEPS):
        for site, axis in enumerate((1, 2, 3)):
            x = z + cond
            base = 0.8 * x - 0.15 * np.roll(x, 1, axis)
            if mode == "base":
                update = 0
            elif mode == "mean" or (mask is not None and not mask & (1 << (4 * site + t))):
                update = 0.04 * (t + 1)
            else:
                update = _route(0.35 * np.roll(x, 1, 3) + 0.08, mode)
            z = np.tanh(base + update)
        z += 0.12 * np.stack([g.normal(size=shape) for g in noise])
    return Image.fromarray(((np.clip(z[-1], -1, 1) + 1) * 127.5).round().astype(np.uint8))


def _calibration_items(path):
    """Reproduce S7 order and verify the exact S40 64-item calibration slice."""
    first = {}
    for a in json.loads(Path(path).read_text())["annotations"]:
        i = a["image_id"]
        if i not in first or a["id"] < first[i][0]:
            first[i] = a["id"], a["caption"].strip()
    ids = np.random.default_rng(0).permutation(sorted(first))[10000:10064]
    items = [{"image_id": int(i), "caption": first[i][1]} for i in ids]
    if _digest(items) != CALIBRATION_SHA:
        raise ValueError("expected S40 COCO val2014 captions at [10000, 10064)")
    return items


def _factors(adapters, spec, unet):
    """S7 adapter key formats and scaling, without writing adapters.load_factors' legacy cache."""
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    path = hf_hub_download(spec.repo, spec.file, revision=spec.rev)
    raw = load_file(path)
    names = {n.replace(".", "_"): n for n, _ in unet.named_modules()}
    parts = {}
    for key in sorted(raw):
        match = re.fullmatch(r"lora_unet_(.+)\.lora_down\.weight|unet\.(.+)\.lora\.down\.weight", key)
        if not match:
            continue
        name = names[(match[1] or match[2]).replace(".", "_")]
        if name in parts:
            raise ValueError(f"duplicate factors for {name}")
        prefix = "lora_" if match[1] else "lora."
        stem = key.removesuffix(prefix + "down.weight")
        up, down = raw[stem + prefix + "up.weight"], raw[key]
        scale = float(raw[stem + "alpha"]) / down.shape[0] if stem + "alpha" in raw else 1.0
        parts[name] = adapters.factorize(up, down, scale)
    return parts, _sha(path)


def _coefficient(module, x, down):
    import torch.nn.functional as F

    if down.ndim == 4:
        return F.conv2d(x, down, stride=module.stride, padding=module.padding, dilation=module.dilation)
    return F.linear(x, down)


def _branch(module, x, down, up):
    import torch.nn.functional as F

    c = _coefficient(module, x, down)
    if down.ndim == 4:
        return F.conv2d(c, up[:, :, None, None])
    return F.linear(c, up)


def _prepare(b, parts):
    import torch

    sites = {}
    for name, (u, s, v) in parts.items():
        m = b.unet.get_submodule(name)
        if not isinstance(m, (torch.nn.Conv2d, torch.nn.Linear)):
            raise TypeError(f"unsupported layer {name}")
        if isinstance(m, torch.nn.Conv2d) and (m.groups != 1 or m.padding_mode != "zeros"):
            raise ValueError(f"unsupported convolution {name}")
        w = m.weight
        if u.shape != (w.shape[0], len(s)) or v.shape != (len(s), w[0].numel()):
            raise ValueError(f"wrong factors for {name}")
        sites[name] = m, v.reshape(len(s), *w.shape[1:]).to(b.device), (u * s).to(b.device)
    if not sites or len({id(m) for m, _, _ in sites.values()}) != len(sites):
        raise ValueError("empty or aliased adapter sites")
    return sites


def _means(sites, vectors):
    """Broadcast b64c over spatial positions and the two S40 text-token groups."""
    import torch

    if vectors.keys() != sites.keys():
        raise ValueError("b64c site mismatch")
    out = {}
    for name, (m, _, _) in sites.items():
        v = vectors[name]
        text = _group(name) == "text_kv"
        expected = (STEPS, *((2,) if text else ()), m.weight.shape[0])
        if v.shape != expected or not torch.isfinite(v).all():
            raise ValueError(f"invalid b64c for {name}")
        if text:
            v = torch.cat((v[:, :1], v[:, 1:].expand(-1, 76, -1)), dim=1)[:, None]
        elif isinstance(m, torch.nn.Conv2d):
            v = v[:, None, :, None, None]
        out[name] = v.to(m.weight)
    return out


def _energy(vectors, second, positions, n):
    """Per-position E||branch−b||² summed over layers in each group, never on test states."""
    import torch

    layers = {}
    groups = {k: [0.0] * STEPS for k in GROUPS}
    for name, vector in vectors.items():
        group = _group(name)
        mu2 = vector.double().square().sum(-1)
        if group == "text_kv":
            mu2 = (mu2[:, 0] + 76 * mu2[:, 1]) / 77
        moment = second[name].cpu().double() / n
        residual = moment - mu2
        if not torch.isfinite(residual).all() or (residual < -1e-4 * moment.abs().clamp_min(1e-10)).any():
            raise ValueError(f"inconsistent calibration moments at {name}")
        values = residual.clamp_min(0).tolist()
        layers[name] = {"group": group, "positions": positions[name], "residual": values}
        groups[group] = [a + v for a, v in zip(groups[group], values)]
    return {"layers": layers, "groups": groups}


def _fit(b, parts, sites, sampler, items):
    """S40's on-path mean (no recentering) plus streaming second moments from the same calls."""
    import torch
    from s12_ablation import sample
    from s22_necessity import bias_vectors, measure

    step = 0
    positions = {}
    second = {k: torch.zeros(STEPS, dtype=torch.float64, device=b.device) for k in sites}
    calls = {k: [0] * STEPS for k in sites}

    def run(item, before):
        def before_step(t):
            nonlocal step
            step = t
            before(t)

        sample(b, item, sampler, before=before_step)

    def record(name, down):
        # U has orthonormal columns. Computing ||S V x||² avoids another projection
        # and avoids cancellation against the fp32 mean on spatially constant sites.
        s = parts[name][1].to(b.device)
        scale = s[None, :, None, None] if down.ndim == 4 else s

        def hook(m, inputs, _):
            x = _coefficient(m, inputs[0], down) * scale
            count = x.numel() // len(s)
            if x.shape[0] != 1 or positions.setdefault(name, count) != count:
                raise ValueError(f"inconsistent calibration layout at {name}")
            second[name][step] += x.square().sum() / count
            calls[name][step] += 1

        return hook

    with ExitStack() as stack:
        for name, (m, down, _) in sites.items():
            stack.callback(m.register_forward_hook(record(name, down)).remove)
        on = measure(b, parts, None, items, run, check=True)
    if any(v != [len(items)] * STEPS for v in calls.values()):
        raise RuntimeError("incomplete calibration coverage")
    vectors = bias_vectors(parts, on)
    return vectors, _energy(vectors, second, positions, len(items))


def _atomic(path, data):
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(data)
    os.replace(tmp.name, path)


def _calibration(root, identity, items, fit):
    """Content-checked, run-private S40 cache. A legacy means file is never accepted."""
    import fcntl
    from safetensors.torch import load_file, save

    host = identity["host"]
    folder = Path(root) / host
    folder.mkdir(exist_ok=True, parents=True)
    meta, energy, vectors = (folder / name for name in ("b64c.json", "energy.json", "b64c.safetensors"))
    expected = dict(
        identity,
        calibration_protocol="S40.on.v1",
        read_from=[10000, 64],
        calibration_sha256=_digest(items),
        ids=[x["image_id"] for x in items],
        energy_file=f"{host}/energy.json",
        means_file=f"{host}/b64c.safetensors",
    )
    with (folder / "b64c.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not meta.exists():
            means, stats = fit()
            _atomic(vectors, save({k: v.contiguous() for k, v in sorted(means.items())}))
            _atomic(energy, json.dumps(stats, sort_keys=True, allow_nan=False).encode())
            record = dict(expected, means_sha256=_sha(vectors), energy_sha256=_sha(energy))
            _atomic(meta, json.dumps(record, sort_keys=True, allow_nan=False).encode())
        record = json.loads(meta.read_text())
        if record != dict(expected, means_sha256=_sha(vectors), energy_sha256=_sha(energy)):
            raise ValueError(f"unverified S40 calibration in {folder}, use a fresh cache")
        return load_file(vectors), json.loads(energy.read_text()), record


def _tokens(tokenizer, cases):
    """The model truncates at 77. Reject collisions before encoding an entire manifest."""
    seen = {}
    longest = 0
    prompts = sorted({row[k] for row in cases for k in ("target", "partner")})
    for prompt in prompts:
        ids = tuple(tokenizer(prompt, truncation=False, padding=False).input_ids)
        longest = max(longest, len(ids))
        if len(ids) > 77:
            raise ValueError(f"prompt would truncate to 77 tokens: {prompt!r}")
        if ids in seen:
            raise ValueError(f"identical CLIP tokens for {prompt!r} and {seen[ids]!r}")
        seen[ids] = prompt
    return {"prompts": len(prompts), "max_tokens": longest, "limit": 77}


@dataclass
class Trace:
    predictions: list
    latents: list
    images: list


class Runner:
    """One unmerged model, with a separate scheduler and noise stream per batch slot."""

    def __init__(self, b, parts, means, scheduler, stochastic, shape=(4, 64, 64)):
        self.parts = parts
        self._setup(b, _prepare(b, parts), scheduler, stochastic, shape)
        self.means = _means(self.sites, means)

    def _setup(self, b, sites, scheduler, stochastic, shape):
        # Compact restores use the same scheduler and sampler without a full factor set.
        self.b, self.sites = b, sites
        self.scheduler, self.stochastic, self.shape = scheduler, stochastic, shape
        self.busy = False
        self._base_versions = self._versions()

    def _versions(self):
        return {k: (id(m.weight), m.weight._version) for k, (m, _, _) in self.sites.items()}

    @contextmanager
    def _hooks(self, mode, record=None, replay=None):
        if self.busy or self._versions() != self._base_versions:
            raise RuntimeError("model busy or weights changed, cannot add hooks to merged weights")
        if any(m._forward_hooks for m, _, _ in self.sites.values()):
            raise RuntimeError("unexpected existing adapter hook")
        if not callable(mode) and mode not in (
            "base",
            "merged",
            "full",
            "direct",
            "reciprocal",
            "mean",
            "replay",
        ):
            raise ValueError(f"unsupported routing mode {mode}")
        if (replay is not None) != (mode == "replay") or (record is not None and mode != "full"):
            raise ValueError("invalid recording or playback mode")
        batch = 2 if mode in ("direct", "reciprocal") else 1
        touched = set()
        step = -1

        def hook(name, down, up):
            def add(m, args, out):
                x = args[0]
                if step < 0 or name in touched or len(x) != batch or len(out) != batch:
                    raise ValueError(f"unexpected branch layout/duplicate call at {name} step {step}")
                touched.add(name)
                if callable(mode):
                    delta = mode(name, step, m, down, up, x, out)
                elif mode == "mean":
                    delta = self.means[name][step].expand_as(out)
                elif mode == "replay":
                    delta = replay[step, name].to(out)
                else:
                    branch = _branch(m, x, down, up)
                    if record is not None:
                        record[step, name] = branch.cpu().clone()
                    delta = _route(branch, mode)
                if out.shape != delta.shape:
                    raise ValueError(f"branch and base shape mismatch at {name}")
                return out + delta

            return add

        def before(t):
            nonlocal step
            step = t
            touched.clear()

        def after():
            if mode not in ("base", "merged") and touched != self.sites.keys():
                raise RuntimeError(f"missing sites at step {step}: {self.sites.keys() - touched}")

        self.busy = True
        try:
            with ExitStack() as stack:
                if mode == "merged":
                    stack.callback(self.b.install, None)
                    self.b.install(self.parts)
                elif mode != "base":
                    for name, (m, down, up) in self.sites.items():
                        stack.callback(m.register_forward_hook(hook(name, down, up)).remove)
                yield before, after
        finally:
            if mode == "merged":
                self._base_versions = self._versions()
            self.busy = False

    def _decode(self, latent):
        import torch

        v = self.b.vae
        decoded = v.decode(latent / v.config.scaling_factor).sample
        if not torch.isfinite(decoded).all():
            raise RuntimeError("non-finite decoded image")
        return ((decoded.clamp(-1, 1) + 1) * 127.5).round().permute(0, 2, 3, 1).byte().cpu().numpy()[0]

    def run(self, mode, slots, *, record=None, replay=None, trace=False):
        import torch

        batch = 2 if mode in ("direct", "reciprocal") else 1
        if len(slots) != batch:
            raise ValueError(f"{mode} requires {batch} conditional slots")
        with torch.no_grad(), self._hooks(mode, record, replay) as (before, after):
            cond = torch.cat([self.b.encode(prompt) for prompt, _ in slots])
            schedulers = [self.scheduler(self.b.sched_cfg) for _ in slots]
            if len(set(map(id, schedulers))) != batch or len(cond) != batch:
                raise ValueError("shared scheduler or invalid conditional batch")
            for scheduler in schedulers:
                scheduler.set_timesteps(STEPS, device=self.b.device)
            times = schedulers[0].timesteps
            if len(times) != STEPS or any(not torch.equal(s.timesteps, times) for s in schedulers[1:]):
                raise ValueError("four synchronous timesteps required")
            z, noise = [], []
            for (_, s), scheduler in zip(slots, schedulers):
                gen = torch.Generator("cpu").manual_seed(s["latent"])
                init = torch.randn((1, *self.shape), generator=gen).to(self.b.device)
                z.append(init * scheduler.init_noise_sigma)
                noise.append(torch.Generator("cpu").manual_seed(s["scheduler"]))
            latents, predictions = [], []
            for step, t in enumerate(times):
                before(step)
                state = torch.cat([s.scale_model_input(x, t) for s, x in zip(schedulers, z)])
                y = self.b.unet(state, t, encoder_hidden_states=cond).sample
                after()
                if y.shape != state.shape:
                    raise ValueError("UNet returned an unexpected batch layout")
                for i, scheduler in enumerate(schedulers):
                    kw = {"generator": noise[i]} if self.stochastic else {}
                    z[i] = scheduler.step(y[i : i + 1], t, z[i], **kw, return_dict=False)[0]
                if trace:
                    predictions.append(y.detach().cpu().clone())
                    latents.append(torch.cat(z).detach().cpu())
            images = [self._decode(x) for x in (z if trace else z[-1:])]
            return Trace(predictions, latents, images)


def _errors(got, slot, ref, ref_slot=0):
    """Relative L2 errors at every step. A near-zero reference uses an absolute floor."""

    def measure(values, expected):
        if len(values) != STEPS or len(expected) != STEPS:
            raise RuntimeError("incomplete sanity trace")
        return [
            float((a[slot].double() - b[ref_slot]).norm() / b[ref_slot].double().norm().clamp_min(1e-8))
            for a, b in zip(values, expected)
        ]

    diff = got.images[slot].astype(float) - ref.images[ref_slot]
    return {
        "prediction_relative_l2": measure(got.predictions, ref.predictions),
        "latent_relative_l2": measure(got.latents, ref.latents),
        "image_mae_255": float(np.abs(diff).mean()),
    }


def _sanity(runner, case):
    """No validation images are scored. Exercise the actual runner, scheduler and decoder.

    Merged and batched arithmetic can differ in fp32. Use S57's 2/255 RGB MAE
    bound plus 3% relative L2 per prediction and updated latent. Holding layout
    fixed while varying the other slot should incur only roundoff (1e-5).
    """
    _, (donor, target) = inputs(case, "both")
    if donor[0] == target[0] or any(donor[1][k] == target[1][k] for k in ("latent", "scheduler")):
        raise ValueError("sanity needs distinct prompts and independent streams")
    checks = {}

    def check(name, got, slot, ref, *, invariant=False):
        data = _errors(got, slot, ref)
        rtol, mae = (1e-5, 0.05) if invariant else (0.03, 2.0)
        rel = data["prediction_relative_l2"] + data["latent_relative_l2"]
        if not all(e <= rtol for e in rel) or not data["image_mae_255"] <= mae:
            raise RuntimeError(f"sanity failed: {name}: {data}")
        checks[name] = dict(data, rtol=rtol, image_bound_255=mae)

    ref = runner.run("merged", [target], trace=True)
    full = runner.run("full", [target], trace=True)
    check("hook_vs_merged", full, 0, ref)
    identity = runner.run("direct", [target, target], trace=True)
    check("identity", identity, 1, full)
    # Capture donor updates from a genuinely independent, single-image trajectory.
    cache = {}
    solo = runner.run("full", [donor], record=cache, trace=True)
    replay = runner.run("replay", [target], replay=cache, trace=True)
    del cache
    pair = runner.run("direct", [donor, target], trace=True)
    check("donor_vs_standalone", pair, 0, solo)
    check("recipient_vs_replay", pair, 1, replay)
    changed = runner.run("direct", [donor, donor], trace=True)
    check("donor_invariance", changed, 0, pair, invariant=True)
    effect = _errors(pair, 1, identity, 1)
    if not any(e > 1e-5 for e in effect["prediction_relative_l2"]):
        raise RuntimeError("changing the donor had no detectable recipient effect")
    return {
        "passed": True,
        "checks": checks,
        "recipient_effect": effect,
        "steps": STEPS,
        "sites": len(runner.sites),
        "single_runs": 4,
        "pair_runs": 3,
    }


class Engine:
    """Real S63 engine. Pass a run-specific engine_cache directory, never a legacy model cache."""

    def __init__(self, host: str, root: Path, device="cuda", *, captions=None):
        if host not in HOSTS:
            raise ValueError(f"unsupported SD 1.5 host {host}")
        import torch
        from importlib.metadata import version

        if torch.device(device).type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("real S63 generation requires a CUDA device")
        # adapters imports a legacy module disabling gradients. Scope that change here.
        with torch.no_grad():
            if str(Path(__file__).parent) not in sys.path:
                sys.path.insert(0, str(Path(__file__).parent))
            import adapters
            from s7_quality import CAPTIONS

            items = _calibration_items(captions or CAPTIONS)
            spec = adapters.ADAPTERS[host]
            if spec.steps != STEPS or torch.device(adapters.best_device()) != torch.device(device):
                raise ValueError("unexpected adapter or device, set WSP_DEVICE to the requested CUDA device")
            b = adapters.bench(n_prompts=0)
            self.tokenizer = adapters.CLIPTokenizer.from_pretrained(
                adapters.BASE, subfolder="tokenizer", revision=adapters.BASE_REV
            )
            parts, checksum = _factors(adapters, spec, b.unet)
            layers, rank = (128, 128) if host == "flash" else (278, 64)
            if len(parts) != layers or any(len(s) != rank for _, s, _ in parts.values()):
                raise ValueError(f"incomplete or unexpected {host} adapter")
            scheduler = adapters.SAMPLERS[spec.sampler]
            sched = scheduler(b.sched_cfg)
            sched.set_timesteps(STEPS, device=device)
            self.host = host
            self.provenance = {
                "host": host,
                "base": adapters.BASE,
                "base_revision": adapters.BASE_REV,
                "repo": spec.repo,
                "file": spec.file,
                "revision": spec.rev,
                "sha256": checksum,
                "scale": 1.0,
                "scaling": "checkpoint alpha/rank when present",
                "rank": rank,
                "sites": layers,
                "sampler": spec.sampler,
                "scheduler": type(sched).__name__,
                "steps": STEPS,
                "timesteps": sched.timesteps.tolist(),
                "guidance": 1.0,
                "dtype": "float32",
                "versions": {k: version(k) for k in ("torch", "diffusers", "transformers", "safetensors")},
                "tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
                "tf32_cudnn": bool(torch.backends.cudnn.allow_tf32),
            }

            def fit():
                return _fit(b, parts, _prepare(b, parts), spec.sampler, items)

            vectors, self.energy, calibration = _calibration(root, self.provenance, items, fit)
            self.provenance["calibration"] = calibration
            self.runner = Runner(b, parts, vectors, scheduler, spec.sampler != "ddim")

    def validate_prompts(self, cases):
        from s64_manifest import _check_tokens

        rows = list(cases)
        _check_tokens({r[k] for r in rows for k in ("target", "partner")}, self.tokenizer)
        return _tokens(self.tokenizer, rows)

    def _check(self, case):
        if self.runner is None:
            raise RuntimeError("engine is closed")
        if case.get("host", self.host) != self.host:
            raise ValueError("case belongs to another adapter")

    def sanity(self, case):
        self._check(case)
        self.validate_prompts([case])
        return _sanity(self.runner, case)

    def generate(self, case, arm):
        self._check(case)
        mode, slots = inputs(case, arm)
        return Image.fromarray(self.runner.run(mode, slots).images[-1])

    def close(self):
        self.runner = None
        self.tokenizer = None
