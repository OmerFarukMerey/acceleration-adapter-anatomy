"""S65/S66. Four-step restoration, exact byte accounting and standalone adapters.

See docs/S66_COMPACT.md for the artifact format. Planning uses shape metadata only.
A live site always evaluates the branch on its current input and never adds a mean.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import tempfile

import s63_engine as engine

GROUPS = engine.GROUPS
STEPS = engine.STEPS
ALL = (1 << (len(GROUPS) * STEPS)) - 1
SCHEMA = "s66.v1"


def _json(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _check(mask):
    if type(mask) is not int or not 0 <= mask <= ALL:
        raise ValueError("expected a 12-bit integer mask")


def _bits(mask, group):
    return (mask >> (STEPS * GROUPS.index(group))) & 15


def catalog(e):
    """Minimal pinned base and factor shapes. Safe to retain on a CPU after unloading e."""
    layers = {
        n: {"group": engine._group(n), "shape": list(m.weight.shape), "rank": len(down)}
        for n, (m, down, _) in sorted(e.runner.sites.items())
    }
    p = e.provenance
    return {
        "host": e.host,
        "base": p["base"],
        "base_revision": p["base_revision"],
        "sampler": p["sampler"],
        "dtype": "float32",
        "latent_shape": list(e.runner.shape),
        "layers": layers,
    }


def toy_catalog(host):
    """Synthetic storage example for offline workflow checks. Never a model measurement."""
    return {
        "host": host,
        "base": "toy",
        "base_revision": "toy",
        "sampler": "toy",
        "dtype": "float32",
        "latent_shape": [3, 32, 32],
        "layers": {
            name: {"group": engine._group(name), "shape": [64, 64], "rank": 16}
            for name in ("toy.attn1.to_q", "toy.attn2.to_v", "toy.proj")
        },
    }


def _cost(row):
    out, *tail = row["shape"]
    return out + math.prod(tail), out * (2 if row["group"] == "text_kv" else 1)


def _spec(cat, mask, ranks=None):
    """The same canonical description for on-disk routing and byte estimates."""
    if ranks is None:
        _check(mask)
    elif mask != ALL or set(ranks) != set(cat["layers"]):
        raise ValueError("bad truncated-SVD layout")
    return {
        "schema": SCHEMA,
        "groups": list(GROUPS),
        "steps": STEPS,
        "catalog": cat,
        "mask": mask,
        "ranks": ranks,
    }


def _raw_header(spec, numel):
    # safetensors stores an 8-byte size and a space-padded JSON header. One
    # contiguous vector makes its byte count independent of tensor name order.
    return len(
        _json(
            {
                "__metadata__": {"s66": _json(spec)},
                "weights": {"dtype": "F32", "shape": [numel], "data_offsets": [0, numel * 4]},
            }
        )
    )


def _padded(length):
    return 8 + (length + 7) // 8 * 8


def _summary(spec):
    mask, ranks = spec["mask"], spec["ranks"]
    live = shifts = modules = calls = 0
    for name, row in spec["catalog"]["layers"].items():
        per_rank, per_shift = _cost(row)
        active = _bits(mask, row["group"]).bit_count()
        if active:
            rank = ranks[name] if ranks else row["rank"]
            if type(rank) is not int or not 1 <= rank <= row["rank"]:
                raise ValueError(f"bad stored rank for {name}")
            live += rank * per_rank
            modules += 1
            calls += active
        shifts += (STEPS - active) * per_shift
    n = live + shifts
    header = _padded(_raw_header(spec, n))
    return {
        "kind": "svd" if ranks else "hybrid",
        "mask": mask,
        "rank": min(ranks.values()) if ranks else None,
        "ranks": ranks,
        "live_layers": modules,
        "live_calls": calls,
        "live_parameters": live,
        "shift_parameters": shifts,
        "data_bytes": n * 4,
        "metadata_bytes": header,
        "total_bytes": n * 4 + header,
        "dtype": "float32",
    }


def estimate(cat, mask):
    return _summary(_spec(cat, mask))


def _size(header, n):
    # header was computed for shape [1] and data_offsets [0,4].
    return 4 * n + _padded(header + len(str(n)) + len(str(4 * n)) - 2)


def sizes(cat):
    """Exact 4096 artifact sizes from three 16-entry tables and a header template."""
    cost = {group: [0] * 16 for group in GROUPS}
    for row in cat["layers"].values():
        per_rank, per_shift = _cost(row)
        for bits in range(16):
            cost[row["group"]][bits] += (row["rank"] * per_rank if bits else 0) + (
                STEPS - bits.bit_count()
            ) * per_shift
    header = _raw_header(_spec(cat, 0), 1)
    return [
        _size(header + len(str(mask)) - 1, sum(cost[g][_bits(mask, g)] for g in GROUPS))
        for mask in range(ALL + 1)
    ]


def estimate_svd(cat, budget):
    """Largest feasible uniform rank, then distribute remaining bytes round-robin.

    Within each pass prefer the cheapest next rank, breaking ties by layer name.
    Includes the exact rank-map header, even when additions cross a digit boundary.
    """
    if type(budget) is not int or budget <= 0:
        raise ValueError("supply a positive integer byte budget")
    layers = cat["layers"]
    order = sorted((_cost(row)[0], n) for n, row in layers.items())
    ranks = {n: 1 for n in layers}
    spec = _spec(cat, ALL, ranks)
    raw = _raw_header(spec, 1)
    count = sum(c for c, _ in order)
    if _size(raw, count) > budget:
        raise ValueError(f"rank one needs at least {_size(raw, count)} bytes, budget is {budget}")
    while True:
        before = count
        for cost, name in order:
            rank = ranks[name]
            if rank >= layers[name]["rank"]:
                continue
            larger = raw + len(str(rank + 1)) - len(str(rank))
            if _size(larger, count + cost) <= budget:
                ranks[name] += 1
                count += cost
                raw = larger
        if before == count:
            break
    result = _summary(spec)
    if result["total_bytes"] > budget:
        raise RuntimeError("SVD byte accounting failed")
    return result


def _pack(e, spec, n):
    """For each site in name order: [down, up] if active, then inactive means."""
    import torch

    payload = torch.empty(n, dtype=torch.float32, device="cpu")
    pos = 0

    def append(x):
        nonlocal pos
        if x.dtype != torch.float32:
            raise ValueError("this format stores only FP32 parameters")
        payload[pos : pos + x.numel()].copy_(x.detach().reshape(-1))
        pos += x.numel()

    for name, row in sorted(spec["catalog"]["layers"].items()):
        bits = _bits(spec["mask"], row["group"])
        if bits:
            _, down, up = e.runner.sites[name]
            rank = spec["ranks"][name] if spec["ranks"] else row["rank"]
            append(down[:rank])
            append(up[:, :rank])
        for step in range(STEPS):
            if not bits & (1 << step):
                v = e.runner.means[name][step]
                append(v[0, :2] if row["group"] == "text_kv" else v)
    if pos != n or not torch.isfinite(payload).all():
        raise ValueError("incorrect packed length or non-finite parameters")
    return payload


def _save(e, spec, path):
    from safetensors.torch import save_file

    stats = _summary(spec)
    payload = _pack(e, spec, stats["data_bytes"] // 4)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        save_file({"weights": payload}, str(tmp), metadata={"s66": _json(spec)})
        actual = tmp.stat().st_size
        if actual != stats["total_bytes"]:
            raise RuntimeError("predicted and serialized byte counts differ")
        sha = engine._sha(tmp)
        try:
            os.link(tmp, path)
        except FileExistsError:
            if engine._sha(path) != sha:
                raise ValueError(f"refusing to overwrite different artifact at {path}")
        return dict(stats, actual_bytes=actual, sha256=sha)
    finally:
        tmp.unlink(missing_ok=True)


def export(e, mask, path):
    return _save(e, _spec(catalog(e), mask), path)


def export_svd(e, budget, path):
    cat = catalog(e)
    return _save(e, _spec(cat, ALL, estimate_svd(cat, budget)["ranks"]), path)


def _read(path):
    import torch
    from safetensors import safe_open

    with safe_open(str(path), framework="pt", device="cpu") as f:
        if f.keys() != ["weights"] or set(f.metadata() or {}) != {"s66"}:
            raise ValueError("expected one S66 payload")
        spec = json.loads(f.metadata()["s66"])
        if spec != _spec(spec["catalog"], spec["mask"], spec["ranks"]):
            raise ValueError("incompatible routing metadata")
        cat = spec["catalog"]
        if cat["dtype"] != "float32" or not cat["layers"]:
            raise ValueError("unsupported dtype or empty layer list")
        for name, row in cat["layers"].items():
            if row["group"] != engine._group(name) or type(row["rank"]) is not int or row["rank"] <= 0:
                raise ValueError(f"bad layer metadata: {name}")
        stats = _summary(spec)
        payload = f.get_tensor("weights")
        if (
            payload.dtype != torch.float32
            or payload.shape != (stats["data_bytes"] // 4,)
            or Path(path).stat().st_size != stats["total_bytes"]
            or not torch.isfinite(payload).all()
        ):
            raise ValueError("invalid payload dimensions, bytes, dtype or values")
    return spec, payload


class Compact(engine.Runner):
    """Shared sampler, but only the stored live modules and shifts are accessible."""

    @classmethod
    def from_engine(cls, e, mask):
        """In-memory S65 routing views. Never copy 12 full adapters to the GPU."""
        _check(mask)
        r = e.runner
        if r.busy or r._versions() != r._base_versions:
            raise RuntimeError("masked views require the original unmerged base")
        obj = cls.__new__(cls)
        sites, shifts = {}, {}
        for name, (m, down, up) in r.sites.items():
            bits = _bits(mask, engine._group(name))
            sites[name] = (m, down, up) if bits else (m, None, None)
            for t in range(STEPS):
                if not bits & (1 << t):
                    shifts[name, t] = r.means[name][t]
        obj._setup(r.b, sites, r.scheduler, r.stochastic, r.shape)
        obj.shifts, obj.host, obj.mask = shifts, e.host, mask
        return obj

    @classmethod
    def load(cls, path, bench=None, *, scheduler=None, expected_sha256=None):
        """Load the self-contained adapter over a clean SD 1.5 base. No full adapter lookup."""
        import torch

        if expected_sha256 is not None and engine._sha(path) != expected_sha256:
            raise ValueError("artifact checksum mismatch")
        spec, payload = _read(path)
        cat = spec["catalog"]
        if scheduler is None:
            with torch.no_grad():
                import adapters

                if (
                    cat["base"] != adapters.BASE
                    or cat["base_revision"] != adapters.BASE_REV
                    or cat["host"] not in engine.HOSTS
                    or cat["sampler"] != adapters.ADAPTERS[cat["host"]].sampler
                    or cat["latent_shape"] != [4, 64, 64]
                ):
                    raise ValueError("incompatible pinned base, host, scheduler or resolution")
                if bench is None:
                    bench = adapters.bench(n_prompts=0)
                scheduler = adapters.SAMPLERS[cat["sampler"]]
        if bench is None:
            raise ValueError("a custom scheduler requires a compatible unmerged bench")

        pos = 0
        payload = payload.to(bench.device)

        def take(*shape):
            nonlocal pos
            size = math.prod(shape)
            x = payload[pos : pos + size].view(*shape)
            pos += size
            return x

        sites, shifts = {}, {}
        for name, row in sorted(cat["layers"].items()):
            m = bench.unet.get_submodule(name)
            if (
                not isinstance(m, (torch.nn.Conv2d, torch.nn.Linear))
                or list(m.weight.shape) != row["shape"]
                or m.weight.dtype != torch.float32
                or m.weight.device != payload.device
                or isinstance(m, torch.nn.Conv2d)
                and (m.groups != 1 or m.padding_mode != "zeros")
            ):
                raise ValueError(f"stored adapter incompatible with base layer {name}")
            bits = _bits(spec["mask"], row["group"])
            width, *tail = row["shape"]
            rank = spec["ranks"][name] if spec["ranks"] else row["rank"]
            if bits:
                down, up = take(rank, *tail), take(width, rank)
                if down.ndim == 2:
                    # The engine holds a linear down factor in the transposed layout
                    # that adapters.factorize returns. A row-major copy takes another
                    # CUDA matmul path, and its roundoff grows past the reload bound.
                    down = down.t().contiguous().t()
                sites[name] = m, down, up
            else:
                sites[name] = m, None, None
            for step in range(STEPS):
                if bits & (1 << step):
                    continue
                if row["group"] == "text_kv":
                    v = take(2, width)
                    shift = torch.cat([v[:1], v[1:].expand(76, -1)])[None]
                elif isinstance(m, torch.nn.Conv2d):
                    shift = take(1, width, 1, 1)
                else:
                    shift = take(width)
                shifts[name, step] = shift
        if pos != payload.numel():
            raise ValueError("unused weights in artifact")
        obj = cls.__new__(cls)
        obj._setup(bench, sites, scheduler, cat["sampler"] != "ddim", tuple(cat["latent_shape"]))
        obj.shifts, obj.host, obj.mask = shifts, cat["host"], spec["mask"]
        return obj

    def _update(self, name, step, module, down, up, x, out):
        fixed = self.shifts.get((name, step))
        if fixed is not None:
            return fixed.expand_as(out)
        return engine._branch(module, x, down, up)

    def _draw(self, case, *, trace=False):
        if case.get("host", self.host) != self.host:
            raise ValueError("case belongs to another adapter")
        case = dict({"partner": case["target"], "alternate": case["stream"]}, **case)
        _, slots = engine.inputs(case, "full")
        return self.run(self._update, slots, trace=trace)

    def generate(self, case):
        from PIL import Image

        return Image.fromarray(self._draw(case).images[0])


def _verify(got, ref):
    errors = engine._errors(got, 0, ref)
    if (
        not all(v <= 1e-5 for v in errors["latent_relative_l2"] + errors["prediction_relative_l2"])
        or not errors["image_mae_255"] <= 0.05
    ):
        raise RuntimeError(f"compact parity failed: {errors}")
    return errors


def parity(e, case):
    """Four single-image draws on a separate sanity case, never evaluation captions."""
    out = {}
    for mask, arm in ((0, "mean"), (ALL, "full")):
        ref = e.runner.run(*engine.inputs(case, arm), trace=True)
        out[arm] = _verify(Compact.from_engine(e, mask)._draw(case, trace=True), ref)
    return {"passed": True, "checks": out}


def roundtrip(e, case, mask, path):
    """Two draws. Reload from disk before comparing with the original in-memory route."""
    expected = Compact.from_engine(e, mask)._draw(case, trace=True)
    loaded = Compact.load(path, e.runner.b, scheduler=e.runner.scheduler)
    if loaded.mask != mask:
        raise ValueError("loaded mask differs from the requested mask")
    return {"passed": True, "errors": _verify(loaded._draw(case, trace=True), expected)}


def _merged(c):
    """Fuse a loaded all-live FP32 artifact once. Do not time merging as a sampling step."""
    import torch

    if c.shifts:
        raise ValueError("merging requires an all-live artifact")
    with torch.no_grad():
        c.b.install(
            {n: (up, up.new_ones(len(down)), down.flatten(1)) for n, (_, down, up) in c.sites.items()}
        )
    # Bare denoiser execution. No hooks or GPU-resident LoRA factors are needed.
    sampler = engine.Runner.__new__(engine.Runner)
    sampler._setup(c.b, {}, c.scheduler, c.stochastic, c.shape)
    return sampler


def _measure(e, case, name, artifact, warmups, repeats):
    import gc
    import statistics
    import time
    import torch

    cuda = torch.cuda
    b = e.runner.b
    gc.collect()
    cuda.empty_cache()
    cuda.synchronize()
    base = cuda.memory_allocated()
    cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    model = Compact.load(artifact, b)
    if model.host != e.host:
        raise ValueError("benchmark adapter/host mismatch")
    if name == "merged_full":
        model = _merged(model)
    cuda.synchronize()
    load = time.perf_counter() - start
    load_peak = cuda.max_memory_allocated()
    resident = cuda.memory_allocated()

    def generation():
        if name == "merged_full":
            from PIL import Image

            return Image.fromarray(model.run(*engine.inputs(case, "base")).images[0])
        return model.generate(case)

    for _ in range(warmups):
        generation()
    cuda.synchronize()
    cuda.reset_peak_memory_stats()
    seconds = []
    for _ in range(repeats):
        cuda.synchronize()
        start = time.perf_counter()
        generation()
        cuda.synchronize()
        seconds.append(time.perf_counter() - start)
    return {
        "load_seconds": load,
        "seconds": seconds,
        "median_seconds": statistics.median(seconds),
        "mean_seconds": statistics.mean(seconds),
        "file_bytes": Path(artifact).stat().st_size,
        "before_load_bytes": base,
        "load_peak_allocated_bytes": load_peak,
        "resident_allocated_bytes": resident,
        "peak_allocated_bytes": cuda.max_memory_allocated(),
        "peak_reserved_bytes": cuda.max_memory_reserved(),
    }


def benchmark(e, case, path, warmups=2, repeats=5):
    """Single-GPU, batch-one benchmark of comparable exported FP32 adapters.

    The base is already loaded. Offload the engine's own live/mean tensors before
    timing independent loads so peak memory doesn't silently include a second LoRA.
    """
    import torch

    r = e.runner
    if (
        not torch.cuda.is_available()
        or torch.device(r.b.device).type != "cuda"
        or torch.device(r.b.device).index not in (None, torch.cuda.current_device())
    ):
        raise RuntimeError("benchmark requires the active CUDA device")
    if warmups < 1 or repeats < 1:
        raise ValueError("warmups and repeats must be positive")
    if r.busy or r._versions() != r._base_versions or getattr(e, "active_model", None) is not None:
        raise RuntimeError("use a fresh idle engine for timing")
    path = Path(path)
    report = {
        "gpu": torch.cuda.get_device_name(),
        "batch": 1,
        "dtype": "float32",
        "warmups": warmups,
        "repeats": repeats,
        "scope": "prompt encoding through decoded RGB, base preloaded",
        "host": e.host,
        "sha256": engine._sha(path),
        "variants": {},
    }
    with tempfile.TemporaryDirectory(dir=path.parent) as td:
        full, mean = Path(td) / "full.safetensors", Path(td) / "mean.safetensors"
        export(e, ALL, full)
        export(e, 0, mean)
        cpu = {n: v.cpu() for n, v in r.means.items()}
        r.sites, r.means = {}, {}
        try:
            for name, source in (
                ("merged_full", full),
                ("unmerged_full", full),
                ("mean", mean),
                ("compact", path),
            ):
                try:
                    report["variants"][name] = _measure(e, case, name, source, warmups, repeats)
                finally:
                    if name == "merged_full":
                        with torch.no_grad():
                            r.b.install(None)
        finally:
            r.sites = engine._prepare(r.b, r.parts)
            r.means = {n: v.to(r.b.device) for n, v in cpu.items()}
            r._base_versions = r._versions()
    return report
