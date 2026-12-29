"""S68 four-step branch interventions on the pinned S67 backends.

All operations that require torch/diffusers are lazy. The fixed table at a
site is an axis plus four coefficients, with one shared dtype and layout.
This module never fetches checkpoints and does not decide whether to lock.
"""

from __future__ import annotations

from contextlib import contextmanager, ExitStack
import math
from pathlib import Path
from types import SimpleNamespace

from s63_plan import sha
import s67_engine as s67

ARMS = ("B", "F", "M", "WL", "WF", "AL", "AF", "WN", "AN", "R")
COMPACT = ("WF", "WN", "AF", "AN")
TOL = {
    "gram_relative_gap": 1e-12,
    "weight_relative_gap": 1e-6,
    "near_zero_cos": 1e-12,
    "length_rtol": 2e-6,
    "layer_relative_l2": 1e-4,
    "layer_absolute_l2": 1e-6,
    "projection_roundoff_relative_full": 1e-6,
    "path_relative_l2": 0.03,
    "rgb_mae_255": 2.0,
}


def _slot(example):
    if isinstance(example, dict):
        if "target" in example:
            example = example["target"], example["stream"]
        else:
            example = example["prompt"], {"latent": example["seed"]}
    text, stream = example
    if not text or type(stream["latent"]) is not int or stream["latent"] < 0:
        raise ValueError("missing prompt or invalid latent seed")
    return text, stream


def _unit(x):
    """Resolve sign by the first largest-magnitude output coordinate."""
    if x.ndim != 1 or not x.isfinite().all() or not x.norm() > 0:
        raise ValueError("expected nonzero finite output direction")
    unit = x.double() / x.double().norm()
    return -unit if unit[unit.abs().argmax()] < 0 else unit


def common_axis(means):
    """Rows are the four mu_t. Only the 4 x 4 uncentered Gram is diagonalized."""
    import torch

    if means.ndim != 2 or means.shape[0] != 4 or not means.isfinite().all():
        raise ValueError("need four finite means")
    c = means.double().cpu()
    values, vectors = torch.linalg.eigh(c @ c.T)
    gap = float(values[-1] - values[-2])
    top = float(values[-1])
    if top == 0:
        return torch.zeros_like(c[0]), {"largest": 0.0, "gap": 0.0, "relative_gap": None}
    if gap <= TOL["gram_relative_gap"] * top:
        raise ValueError("tied leading calibration eigenvalues")
    return _unit(vectors[:, -1] @ c), dict(largest=top, gap=gap, relative_gap=gap / top)


def projected_table(means, axis):
    """No division by projected length. Unresolvable projections stay zero.

    The near-zero flag is diagnostic. For *every* nonzero dot, use its
    FP64 sign, including cases at or below the flagging threshold.
    """
    import torch

    means = means.double().cpu()
    axis = axis.double().cpu()
    if (
        means.ndim != 2
        or means.shape[0] != 4
        or axis.shape != means.shape[1:]
        or not means.isfinite().all()
        or not axis.isfinite().all()
    ):
        raise ValueError("bad means or projection axis")
    if axis.norm() > 0:
        axis = axis / axis.norm()
    norms = means.norm(dim=1)
    coeff = means @ axis
    repaired = norms * coeff.sign()
    axis = axis.float().contiguous()
    # Validate actual stored FP32 values and the FP32 product, not just the formula.
    vectors = repaired.float()[:, None] * axis
    reconstructed = vectors.double().norm(dim=1)
    valid = (norms > 0) & (coeff != 0)
    if not torch.isfinite(vectors).all() or not torch.allclose(
        reconstructed[valid], norms[valid], atol=0, rtol=TOL["length_rtol"]
    ):
        raise ValueError("length validation failed on a nondegenerate step")
    rows = []
    for length, dot, actual in zip(norms.tolist(), coeff.tolist(), reconstructed.tolist()):
        shrink = abs(dot) / length if length else None
        rows.append(
            dict(
                energy=length**2,
                shrinkage=shrink,
                would_rescale=length / abs(dot) if dot else None,
                zero_mean=length == 0,
                undefined=length > 0 and dot == 0,
                near_zero=0 < abs(dot) <= TOL["near_zero_cos"] * length,
                repaired_length=actual,
            )
        )
    return axis, coeff.float(), repaired.float(), rows


def _summarize(rows):
    import numpy as np

    def distribution(name):
        vals = [r[name] for r in rows if r[name] is not None]
        quantiles = (0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1)
        return dict(zip(map(str, quantiles), np.quantile(vals, quantiles).tolist())) if vals else {}

    total = math.fsum(row["energy"] for row in rows)
    flags = {}
    for flag in ("zero_mean", "undefined", "near_zero"):
        affected = [row["energy"] for row in rows if row[flag]]
        energy = math.fsum(affected)
        flags[flag] = dict(
            count=len(affected), energy=energy, energy_share=energy / total if total else None
        )
    return dict(
        site_steps=len(rows),
        total_energy=total,
        shrinkage=distribution("shrinkage"),
        would_rescale=distribution("would_rescale"),
        **flags,
    )


def _project_down(axis, up, down):
    """Compute a^T D through the thin factors, never forming a dense update."""
    d = (axis.double() @ up.double()) @ down.flatten(1).double()
    return d.to(down).reshape(1, *down.shape[1:])


def _broadcast(vector, down):
    return vector[None, :, None, None] if down.ndim == 4 else vector


def _checked_layer(actual, expected, site, *, unprojected_l2=0.0):
    import torch

    if actual.shape != expected.shape:
        raise RuntimeError(f"{site}: incompatible layer shapes")
    err, scale = torch.stack(((actual - expected).norm(), expected.norm())).tolist()
    bound = (
        TOL["layer_absolute_l2"]
        + TOL["layer_relative_l2"] * scale
        + TOL["projection_roundoff_relative_full"] * unprojected_l2
    )
    if not (math.isfinite(bound) and err <= bound):
        raise RuntimeError(f"{site}: layer parity failed, L2={err}, reference L2={scale}")
    return [err, scale]


def _operator_parity(backend, name, up, down, scale):
    """Check effective scaling even when the QA states miss a site's active subspace.

    S67 stores the converted release scale in the up factor. PEFT's scale
    belongs to its own product. Compare the root in both paths, including
    when this reference checks a separately validated component panel.
    """
    import torch

    b, a = backend.originals[name]
    b, a = b.detach().cpu(), a.detach().cpu()
    official_b = up.detach().cpu().flatten(1)
    official_a = down.detach().cpu().flatten(1)
    if scale == 1.0 and torch.equal(official_b, b) and torch.equal(official_a, a):
        # Common case. The release SVD already supplies its Frobenius norm.
        return [0.0, float(backend.parts[name][1].double().norm())]

    # Different bases, ranks and allocations of scale can encode the same
    # operator. Express both in shared orthonormal coordinates. The small
    # products preserve the Frobenius error without dense layer matrices.
    r = official_a.shape[0]
    left = torch.cat((official_b.double() * scale, b.double()), dim=1)
    right = torch.cat((official_a.double().T, a.double().T), dim=1)
    rb = torch.linalg.qr(left, mode="r").R
    ra = torch.linalg.qr(right, mode="r").R
    return _checked_layer(rb[:, r:] @ ra[:, r:].T, rb[:, :r] @ ra[:, :r].T, name + "/operator")


class Site:
    """Fit both direction choices once. Both read exactly the same four means."""

    def __init__(self, name, factors, parts, means):
        self.module, self.down, self.up = factors
        self.means = means.to(self.down)
        u, s, _ = parts
        if not (s.isfinite().all() and s[0] > 0):
            raise ValueError(f"invalid weight spectrum at {name}")
        gap = float(s[0].double() - s[1].double()) if len(s) > 1 else float(s[0])
        if gap <= float(s[0]) * TOL["weight_relative_gap"]:
            raise ValueError(f"{name}: tied leading weight singular values")
        v, eig = common_axis(means)
        self.receipt = dict(
            shape=list(self.module.weight.shape),
            weight_sigma=float(s[0]),
            weight_gap=gap,
            weight_relative_gap=gap / float(s[0]),
            gram=eig,
        )
        self.axes, self.coeffs, self.right = {}, {}, {}
        for key, direction in (("W", _unit(u[:, 0])), ("A", v)):
            axis, coeff, repaired, rows = projected_table(means, direction)
            self.receipt[key] = rows
            self.axes[key] = axis.to(self.down)
            self.coeffs[key + "F"] = coeff.to(self.down)
            self.coeffs[key + "N"] = repaired.to(self.down)
            self.right[key] = _project_down(self.axes[key], self.up, self.down)
        if not all(v.isfinite().all() for v in (*self.coeffs.values(), *self.right.values())):
            raise ValueError(f"{name}: non-finite projected factors")
        # Precompute (I-P)mu_t. R's live branch is identical to WL at the
        # same activation, although downstream states may subsequently diverge.
        self.residual = self.means - self.coeffs["WF"][:, None] * self.axes["W"]

    def correction(self, arm, step, x=None):
        from s63_engine import _branch

        if arm == "M":
            return _broadcast(self.means[step], self.down)
        if arm in COMPACT:
            return _broadcast(self.axes[arm[0]] * self.coeffs[arm][step], self.down)
        if arm == "F":
            return _branch(self.module, x, self.down, self.up)
        if arm not in ("WL", "AL", "R"):
            raise ValueError("unknown site intervention")
        key = "A" if arm == "AL" else "W"
        dx = _branch(self.module, x, self.right[key], self.axes[key][:, None])
        if arm == "R":
            dx = dx + _broadcast(self.residual[step], self.down)
        return dx

    def check_live(self, x, step, *, full=None):
        if full is None:
            full = self.correction("F", step, x)
        spatial = self.down.ndim == 4
        # Only here can a large unprojected vector cancel almost entirely.
        # Account for FP32 product reassociation against the original length.
        # This allowance does not apply to PEFT layer or trajectory parity.
        err = {"unprojected_l2": float(full.norm())}
        for key in ("W", "A"):
            axis = self.axes[key]
            y = full.movedim(1, -1) if spatial else full
            explicit = (y @ axis)[..., None] * axis
            explicit = explicit.movedim(-1, 1) if spatial else explicit
            err[key] = _checked_layer(
                self.correction(key + "L", step, x),
                explicit,
                key + "L",
                unprojected_l2=err["unprojected_l2"],
            )
        return err


class Engine(s67.Engine):
    """Use S67's encoder, scheduler, FP32 denoiser, mean-calibration trace and decoder."""

    def __init__(self, backend, *, release=None, component_init=None, learned=None):
        from s63_engine import _prepare

        super().__init__(backend)
        self.release = Path(release) if release else None
        if isinstance(backend, s67.Native) and (self.release is None or not self.release.is_file()):
            raise ValueError("need the pinned local release for independent QA")
        self.initial = {}
        self.component = None
        self.parts = backend.parts
        self.fits = {}
        if component_init is not None or learned is not None:
            if component_init is None or learned is None:
                raise ValueError(
                    "component panel requires independent initialization AND learned files"
                )
            audit, initial, trained = _components(backend, release, component_init, learned)
            if not audit["operator_validated"]:
                raise ValueError(
                    "independent component mapping did not reproduce the combined release"
                )
            self.component = audit
            self.initial = _on_model(self.net, initial)
            self.parts = {k: _svd(*pair) for k, pair in trained.items()}
            self.sites = _prepare(
                SimpleNamespace(unet=self.net, device=next(self.net.parameters()).device),
                self.parts,
            )
            self._weights = self.versions()

    @contextmanager
    def hooks(self, arm, trace):
        import torch
        from s63_engine import _branch

        if arm not in (*ARMS, "calibrate"):
            raise ValueError(f"unknown S68 arm {arm}")
        if arm not in ("B", "F", "calibrate") and not self.fits:
            raise RuntimeError("calibration required")
        if self.versions() != self._weights or any(
            m._forward_hooks for m, _, _ in self.sites.values()
        ):
            raise RuntimeError("unexpected adapter or weight change")
        seen, step = set(), 0

        def register(name, down, up):
            def update(module, args, out):
                if out.shape[0] != 1 or step >= 4 or name in seen:
                    raise ValueError(f"invalid batch layout or repeated site {name}")
                seen.add(name)
                if name in self.initial:
                    out = out + _branch(module, args[0], *self.initial[name])
                if arm == "B":
                    return out
                if arm in ("F", "calibrate"):
                    dx = _branch(module, args[0], down, up)
                    if dx.shape != out.shape:
                        raise ValueError("misaligned live branch")
                    if arm == "calibrate":
                        key = name, step
                        count = dx.numel() // up.shape[0]
                        if self.positions.setdefault(key, count) != count:
                            raise ValueError("variable position count during calibration")

                        def pool(y):
                            y = y.movedim(1, -1) if down.ndim == 4 else y
                            return y.reshape(-1, up.shape[0]).mean(0).double()

                        one = _branch(module, args[0], down[:1], up[:, :1])
                        self.sums[key] = self.sums.get(key, 0) + torch.stack((pool(dx), pool(one)))
                    return out + dx
                # Fixed arms only read their table. The optional initialization
                # belongs to the base model, separately live in all its arms.
                x = None if arm in (*COMPACT, "M") else args[0]
                return out + self.fits[name].correction(arm, step, x)

            return update

        def advance(module, args, output):
            nonlocal step
            if seen != self.sites.keys():
                raise RuntimeError("incomplete S68 site coverage")
            pred = output[0] if isinstance(output, tuple) else output
            if not pred.isfinite().all():
                raise ValueError("non-finite denoiser prediction")
            if trace:
                trace.predictions.append(pred.detach().cpu().clone())
            seen.clear()
            step += 1

        with ExitStack() as stack:
            for name, (m, down, up) in self.sites.items():
                stack.callback(m.register_forward_hook(register(name, down, up)).remove)
            stack.callback(self.net.register_forward_hook(advance).remove)
            yield
            if step != 4:
                raise RuntimeError("expected four denoiser calls")

    def _fit(self):
        import torch

        for name, factors in self.sites.items():
            means = torch.stack([self.fixed[name, i][0] for i in range(4)])
            self.fits[name] = Site(name, factors, self.parts[name], means)

    def calibrate(self, examples):
        slots = [_slot(x) for x in examples]
        if isinstance(self.backend, s67.Native) and len(slots) != 32:
            raise ValueError("need exactly 32 real calibration examples")
        if len({text for text, _ in slots}) != len(slots):
            raise ValueError("repeated calibration prompt")
        info = super().calibrate(slots)
        self._fit()
        return info

    def restore(self, tensors):
        if any(not value.isfinite().all() for value in tensors.values()):
            raise ValueError("non-finite calibration")
        # Do not let the caller mutate the live tables via a cache alias.
        err = super().restore({k: v.detach().clone() for k, v in tensors.items()})
        self._fit()
        return err

    def tensors(self):
        if self.fits.keys() != self.sites.keys():
            raise RuntimeError("incomplete calibration")
        return {
            f"{n}/{i}": v.detach().cpu().contiguous().clone() for (n, i), v in self.fixed.items()
        }

    def compact(self, arm):
        """Export exactly one FP32 direction and four signed FP32 scalars per site."""
        if arm not in COMPACT or self.fits.keys() != self.sites.keys():
            raise ValueError("expected a calibrated fixed-axis table")
        out = {}
        for name, site in self.fits.items():
            out[name + "/axis"] = site.axes[arm[0]].cpu().contiguous().clone()
            out[name + "/coefficients"] = site.coeffs[arm].cpu().contiguous().clone()
        return out

    def audit(self):
        if not self.fits or self.fits.keys() != self.sites.keys():
            raise RuntimeError("incomplete calibration")
        by_site = {name: site.receipt for name, site in self.fits.items()}
        axes = {k: _summarize([row for v in by_site.values() for row in v[k]]) for k in ("W", "A")}
        return dict(
            sites=len(self.sites),
            site_steps=len(self.fixed),
            by_site=by_site,
            axes=axes,
            equal_norm_all=not any(v["undefined"]["count"] for v in axes.values()),
            compact_fp32_bytes={
                arm: sum(t.nbytes for t in self.compact(arm).values()) for arm in COMPACT
            },
            sign="first maximum absolute axis entry positive; sign of float64 projection",
            normalization="signed original lengths for nonzero projections, zero otherwise",
            operator="scaled up @ down with flattened input channels and kernel dimensions",
            denoiser="float32",
            tolerances=dict(TOL),
            component=self.component,
        )

    def generate(self, example, arm):
        from PIL import Image

        if arm not in ARMS:
            raise ValueError("unplanned S68 arm")
        image = self.run(arm, [_slot(example)])
        if isinstance(self.backend, s67.Native):
            return image.resize((512, 512), Image.Resampling.LANCZOS)
        return image

    def parity(self, example):
        from s63_engine import _errors

        slot = _slot(example)
        # The two passes are sequential. Never install branch interventions
        # on the official PEFT pipeline.
        full = self.run("F", [slot], trace=True)
        reference, receipt = _reference(
            self.backend, self.release, slot, self.sites, self.initial, self.fits
        )
        errors = _errors(full, 0, reference)
        path = errors["prediction_relative_l2"] + errors["latent_relative_l2"]
        if (
            not all(x <= TOL["path_relative_l2"] for x in path)
            or not errors["image_mae_255"] <= TOL["rgb_mae_255"]
            or self.versions() != self._weights
        ):
            raise RuntimeError(f"F vs independent reference parity failed: {errors}")
        return dict(
            passed=True,
            **receipt,
            **errors,
            times=list(self.backend.times),
            token_lengths=list(self.backend.lengths),
            tolerances=dict(TOL),
        )

    def close(self):
        self.fits.clear()
        self.initial.clear()
        self.parts = None
        super().close()


def _on_model(net, matrices):
    result = {}
    for name, (up, down) in matrices.items():
        w = net.get_submodule(name).weight
        if up.shape != (w.shape[0], down.shape[0]) or down.shape[1] != w[0].numel():
            raise ValueError(f"{name}: invalid component orientation or shape")
        result[name] = down.reshape(-1, *w.shape[1:]).to(w), up.to(w)
    return result


def _official_image(backend, slot, record):
    """Exercise stock SD3 generation, including the pipeline's own VAE decode.

    S67's experimental path requests latents and decodes them itself. The
    reference shares the pinned text encoding and RNG policy, not that code.
    """
    import torch

    text, rng = slot
    tokens, pooled = backend.encoded[text]
    device = next(backend.net.parameters()).device
    if (
        tokens.ndim != 3
        or pooled.ndim != 2
        or tokens.shape[0] != 1
        or pooled.shape[0] != 1
        or {tokens.dtype, pooled.dtype, backend.pipe.vae.dtype} != {torch.float32}
    ):
        raise ValueError("unexpected SD3 conditioning layout or FP32 policy")
    size = backend.h["size"]
    sigmas = backend.h.get("sigmas")
    schedule = {} if sigmas is None else {"sigmas": list(sigmas)}

    def observe(pipe, i, t, values):
        z = values["latents"]
        if z.ndim != 4 or z.shape[0] != 1 or z.dtype != torch.float32:
            raise RuntimeError("unexpected reference latent layout or dtype")
        record(z)
        return {}

    images = backend.pipe(
        prompt_embeds=tokens.to(device),
        pooled_prompt_embeds=pooled.to(device),
        generator=[torch.Generator("cpu").manual_seed(rng["latent"])],
        num_inference_steps=4,
        guidance_scale=1.0,
        height=size,
        width=size,
        callback_on_step_end=observe,
        output_type="pil",
        **schedule,
    ).images
    times = backend.pipe.scheduler.timesteps.tolist()
    if (
        len(times) != 4
        or not all(map(math.isfinite, times))
        or backend.times not in (None, times)
        or len(images) != 1
        or images[0].size != (size, size)
        or images[0].mode != "RGB"
    ):
        raise RuntimeError("reference schedule, size or RGB image mismatch")
    backend.times = times
    return images


def _reference(backend, release, slot, sites, initial, fits):
    """Observe the unmodified reference on its own QA states. No write hook on PEFT.

    Native uses the public Diffusers loader on a local safetensors file.
    Synthetic uses direct dense products of the toy's original factors.
    """
    import numpy as np
    import torch
    from s63_engine import _branch, Trace

    net = backend.net
    native = isinstance(backend, s67.Native)
    trace = Trace([], [], [])
    layers = {}
    counts = dict.fromkeys(sites, 0)
    tag = "s68_reference"
    if any(m._forward_hooks for m, _, _ in sites.values()):
        raise RuntimeError("reference must not have intervention hooks")

    def observe(name, official):
        original, down, up = sites[name]

        def check(module, args, out):
            x = args[0]
            i = counts[name]
            if i >= 4 or x.shape[0] != 1:
                raise RuntimeError("reference layer count or batch mismatch")
            counts[name] += 1
            if official:
                scaling = float(module.scaling[tag])
                if scaling != layers[name]["effective_scale"]:
                    raise RuntimeError(f"{name}: PEFT scale changed during the reference draw")
                expected = module.lora_B[tag](module.lora_A[tag](x)) * scaling
                target = out
                base = original(x)
            else:
                a, b = backend.originals[name]
                dense = (a.double() @ b.double()).to(x).reshape_as(original.weight)
                if down.ndim == 4:
                    expected = torch.nn.functional.conv2d(
                        x,
                        dense,
                        stride=original.stride,
                        padding=original.padding,
                        dilation=original.dilation,
                    )
                else:
                    expected = torch.nn.functional.linear(x, dense)
                base = out
                target = out + expected
            live = _branch(original, x, down, up)
            dx = live
            if initial:
                dx = dx + _branch(original, x, *initial[name])
            row = dict(
                step=i,
                branch_l2_and_reference=_checked_layer(dx, expected, name + "/branch"),
                output_l2_and_reference=_checked_layer(base + dx, target, name + "/output"),
            )
            if fits:
                row["live_l2_and_reference"] = fits[name].check_live(x, i, full=live)
            layers[name]["checks"].append(row)
            # A native hook is always passive. The toy deliberately injects
            # the independently computed dense product instead of PEFT.
            if not official:
                return target

        return check

    def prediction(m, args, out):
        y = out[0] if isinstance(out, tuple) else out
        trace.predictions.append(y.detach().cpu().clone())

    def record(z):
        trace.latents.append(z.detach().cpu().clone())

    with torch.no_grad(), s67._precision(net), ExitStack() as stack:
        if native:
            from importlib.metadata import version
            from safetensors import safe_open

            pipe = backend.pipe
            if any(hasattr(m, "lora_A") for m in net.modules()):
                raise RuntimeError("cannot load reference onto an adapted transformer")
            with safe_open(str(release), framework="pt", device="cpu") as f:
                stored_dtypes = sorted({f.get_slice(k).get_dtype() for k in f.keys()})
            # Loading itself can raise *after* some modules were wrapped.
            stack.callback(pipe.unload_lora_weights)
            pipe.load_lora_weights(
                str(release.parent),
                weight_name=release.name,
                adapter_name=tag,
                local_files_only=True,
                use_safetensors=True,
                # Avoid a meta-device load retaining serialized half-precision
                # factors. Use normal FP32 parameter copies, then verify them.
                low_cpu_mem_usage=False,
            )
            # Both selected releases use their unmodified official scale.
            if backend.h["scale"] != 1:
                raise RuntimeError("unexpected S67 external release scale")
            wrappers = {n: m for n, m in net.named_modules() if tag in getattr(m, "lora_A", {})}
            # S67 excludes identically zero updates from the site inventory.
            # Account for such official targets, and reject any other mismatch.
            zero_sites = []
            for name in sorted(wrappers.keys() - sites.keys()):
                module = wrappers[name]
                if (
                    not module.lora_A[tag].weight.count_nonzero()
                    or not module.lora_B[tag].weight.count_nonzero()
                ):
                    zero_sites.append(name)
                    del wrappers[name]
            if wrappers.keys() != sites.keys():
                raise RuntimeError("official and hooked target sets differ")
            for name, m in wrappers.items():
                if (
                    m.get_base_layer() is not sites[name][0]
                    or m.merged
                    or list(m.active_adapters) != [tag]
                    or m.disable_adapters
                ):
                    raise ValueError(f"{name}: inactive, merged or mismatched reference module")
                alpha, r = float(m.lora_alpha[tag]), int(m.r[tag])
                scale = float(m.scaling[tag])
                if (
                    r <= 0
                    or not math.isfinite(scale)
                    or scale <= 0
                    or not math.isclose(alpha / r, scale, rel_tol=1e-7)
                ):
                    raise ValueError(f"{name}: unsupported effective scaling")
                w = m.get_base_layer().weight
                down, up = m.lora_A[tag].weight, m.lora_B[tag].weight
                if any(t.dtype != torch.float32 or t.device != w.device for t in (down, up, w)):
                    raise ValueError(f"{name}: official base and LoRA must share FP32 and device")
                if (
                    down.shape != (r, *w.shape[1:])
                    or up.shape[:2] != (w.shape[0], r)
                    or up[0, 0].numel() != 1
                ):
                    raise ValueError(f"{name}: unexpected official LoRA orientation")
                layers[name] = dict(
                    alpha=alpha,
                    rank=r,
                    alpha_over_rank=alpha / r,
                    effective_scale=scale,
                    operator_l2_and_reference=_operator_parity(backend, name, up, down, scale),
                    up_shape=list(m.lora_B[tag].weight.shape),
                    down_shape=list(m.lora_A[tag].weight.shape),
                    dtype=str(m.lora_A[tag].weight.dtype),
                    checks=[],
                )
            net.eval()
            source = dict(
                loader="StableDiffusion3Pipeline.load_lora_weights",
                active_adapter=tag,
                low_cpu_mem_usage=False,
                peft=version("peft"),
                diffusers=version("diffusers"),
                sha256=sha(release),
                stored_dtypes=stored_dtypes,
                zero_sites=zero_sites,
                adapter_revision=backend.h.get("rev"),
                external_scale=1.0,
                file=release.name,
                resolution=backend.h["size"],
                sigmas=backend.h.get("sigmas"),
                guidance=1.0,
                text="fp16",
                denoiser_vae="fp32, TF32 disabled",
                output="stock pipeline PIL vs S67 latent decode at native resolution; scored PIL Lanczos 512x512",
            )
        else:
            wrappers = {n: tup[0] for n, tup in sites.items()}
            layers = {n: {"checks": []} for n in wrappers}
            source = dict(loader="synthetic dense", synthetic=True)
        for name, module in wrappers.items():
            stack.callback(module.register_forward_hook(observe(name, native)).remove)
        stack.callback(net.register_forward_hook(prediction).remove)
        images = (
            _official_image(backend, slot, record) if native else backend.draw([slot], record, 0)
        )
        trace.images = [np.asarray(img) for img in images]
    if (
        set(counts.values()) != {4}
        or len(trace.predictions) != 4
        or len(trace.latents) != 4
        or len(trace.images) != 1
        or not all(v.isfinite().all() for v in trace.predictions + trace.latents)
        or any(net.get_submodule(n) is not site[0] for n, site in sites.items())
    ):
        raise RuntimeError("incomplete reference coverage or failure to unload adapter")
    return trace, dict(reference=source, sites=len(sites), layers=layers, synthetic=not native)


def _read_component(file, expected_rank):
    """Map independently released, uniform PEFT LoRAs. Never split the root factors."""
    import re
    from safetensors.torch import load_file
    from s63_plan import read

    file = Path(file)
    cfg_path = file.with_name("adapter_config.json")
    cfg = read(cfg_path)
    rank, alpha = cfg["r"], cfg["lora_alpha"]
    targets = cfg["target_modules"]
    if (
        file.suffix != ".safetensors"
        or rank != expected_rank
        or not math.isfinite(alpha)
        or alpha <= 0
        or not isinstance(targets, list)
        or not targets
        or len(targets) != len(set(targets))
        or cfg.get("bias", "none") != "none"
        or cfg.get("peft_type", "LORA") != "LORA"
        or any(
            cfg.get(k)
            for k in (
                "fan_in_fan_out",
                "use_dora",
                "use_rslora",
                "modules_to_save",
                "alpha_pattern",
                "rank_pattern",
                "lora_bias",
                "target_parameters",
            )
        )
    ):
        raise ValueError("unsupported or inconsistent independent PEFT configuration")
    scale = alpha / rank
    raw = load_file(str(file), device="cpu")
    mapped = {}
    consumed = set()
    covered = set()
    for key, a in raw.items():
        match = re.fullmatch(r"(?:base_model\.model\.|transformer\.)?(.+)\.lora_A\.weight", key)
        if not match:
            continue
        name = match.group(1)
        up_key = key.replace(".lora_A.", ".lora_B.")
        b = raw.get(up_key)
        target = [t for t in targets if t == name or name.endswith("." + t)]
        if (
            name in mapped
            or len(target) != 1
            or b is None
            or a.ndim not in (2, 4)
            or a.shape[0] != rank
            or b.ndim not in (2, 4)
            or b.flatten(1).shape[1] != rank
            or not a.is_floating_point()
            or not b.is_floating_point()
            or not a.isfinite().all()
            or not b.isfinite().all()
        ):
            raise ValueError(f"{key}: mismatched component coverage, dtype, rank or orientation")
        mapped[name] = b.flatten(1).double() * scale, a.flatten(1).double()
        consumed.update((key, up_key))
        covered.add(target[0])
    if not mapped or consumed != raw.keys() or covered != set(targets):
        raise ValueError("missing or extra component keys")
    return mapped, dict(
        sha256=sha(file),
        config_sha256=sha(cfg_path),
        alpha=alpha,
        rank=rank,
        alpha_over_rank=scale,
        targets=sorted(targets),
        modules=sorted(mapped),
        dtypes=sorted({str(v.dtype) for v in raw.values()}),
        orientation="lora_B [out,r] @ lora_A [r,flattened_in]",
    )


def _svd(up, down):
    """S67 thin QR factorization in FP64, including small residual singular values."""
    import torch

    a, ra = torch.linalg.qr(up.double(), mode="reduced")
    b, rb = torch.linalg.qr(down.double().T, mode="reduced")
    u, s, vt = torch.linalg.svd(ra @ rb.T, full_matrices=False)
    return (a @ u).float(), s.float(), (vt @ b.T).float()


def _components(backend, release, init, learned):
    """Factor D_root-D_init without assuming a contiguous slice or a shared alpha."""
    import torch

    release = Path(release)
    initial, init_info = _read_component(init, 160)
    if not math.isclose(float(init_info["alpha"]), 64.0):
        raise ValueError("unexpected StepX initialization alpha")
    independent = learned is not None
    if independent:
        trained, trained_info = _read_component(learned, 32)
        if len({sha(release), init_info["sha256"], trained_info["sha256"]}) != 3:
            raise ValueError("components must be independently supplied files")
    else:
        trained, trained_info = {}, None
    if initial.keys() != backend.originals.keys() or (
        independent and trained.keys() != initial.keys()
    ):
        raise ValueError("StepX component and root module sets differ")
    if isinstance(backend, s67.Native) and backend.h["repo"] != "ShimaRinC/StepX-OPD-SD3.5":
        raise ValueError("component controls are defined only for StepX")
    sites = {}
    all_ok = independent
    for name, (root_b, root_a) in backend.originals.items():
        b, a = initial[name]
        if root_b.shape[0] != b.shape[0] or root_a.shape[1] != a.shape[1]:
            raise ValueError(f"{name}: component orientation does not match root")
        up = torch.cat((root_b.double().cpu(), -b), dim=1)
        down = torch.cat((root_a.double().cpu(), a))
        u, s, vt = _svd(up, down)
        energy = float(s.double().square().sum())
        tail = float(s[32:].double().square().sum())
        cutoff = 1e-8 + float(s[0]) * 1e-5
        rank = int((s > cutoff).sum())
        row = dict(
            effective_rank=rank,
            rank_cutoff=cutoff,
            residual_energy=energy,
            tail_energy_after_32=tail,
            tail_share=tail / energy if energy else None,
            root_factor_width=int(root_a.shape[0]),
        )
        if independent:
            # Residual minus independently released learned factors. QR
            # computes a Frobenius norm without forming a dense weight matrix.
            lb, la = trained[name]
            if lb.shape[0] != b.shape[0] or la.shape[1] != a.shape[1]:
                raise ValueError(f"{name}: independent learned orientation mismatch")
            diff = _svd(torch.cat((up, -lb), 1), torch.cat((down, la)))[1].double().norm()
            norm = _svd(root_b, root_a)[1].double().norm()
            row.update(rebuilt_l2=float(diff), root_l2=float(norm))
            if not (
                rank <= 32 and diff <= TOL["layer_absolute_l2"] + TOL["layer_relative_l2"] * norm
            ):
                all_ok = False
        else:
            # A rank-32 residual reconstruction can *falsify* a mapping on
            # held-out activations. It can never validate component identity.
            trained[name] = (u[:, :32] * s[:32]), vt[:32]
        sites[name] = row
    return (
        dict(
            root_sha256=sha(release),
            initialization=init_info,
            learned=trained_info,
            independent=independent,
            operator_validated=all_ok,
            by_site=sites,
            reconstruction="independent learned file"
            if independent
            else "rank-32 residual diagnostic only",
        ),
        initial,
        trained,
    )


def audit_stepx(backend, release, init, *, learned=None, example=None):
    """Optional, separately budgeted StepX composition diagnostic.

    Without an independently released training file, a low residual rank
    or successful truncated recomposition is not independent evidence.
    """
    report, initial, trained = _components(backend, release, init, learned)
    report.update(status="unverified", passed=False)
    if example is not None:
        sites = {
            n: (backend.net.get_submodule(n), down, up)
            for n, (down, up) in _on_model(backend.net, trained).items()
        }
        try:
            _, reference = _reference(
                backend, Path(release), _slot(example), sites, _on_model(backend.net, initial), {}
            )
            report["qa"] = reference
        except RuntimeError as exc:
            report.update(status="qa_failed", error=str(exc))
            return report
        if report["operator_validated"]:
            report.update(status="independent_qa_passed", passed=True)
    return report
