"""Offline S68 intervention checks. Never construct a pipeline or read real weights."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest
import torch
from safetensors.torch import save_file

STUDY = Path(__file__).resolve().parents[1] / "scripts/study"
sys.path[:0] = [str(STUDY / "s68"), str(STUDY)]
from s67_engine import Synthetic  # noqa: E402
from s68_engine import (  # noqa: E402
    ARMS,
    COMPACT,
    Engine,
    Site,
    _operator_parity,
    _checked_layer,
    _summarize,
    audit_stepx,
    common_axis,
    projected_table,
)

EXAMPLES = [{"target": f"fixture {i}", "stream": {"latent": i}} for i in range(4)]


def _rand(*shape, seed):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed))


def test_uncentered_shared_axis_equals_direct_svd_and_is_not_leave_one_out():
    means = _rand(4, 13, seed=13).double() + 1.5
    v, receipt = common_axis(means)
    u, s, _ = torch.linalg.svd(means.T, full_matrices=False)
    assert v[v.abs().argmax()] > 0
    assert torch.allclose(torch.outer(v, v), torch.outer(u[:, 0], u[:, 0]), atol=1e-12)
    assert receipt["gap"] == pytest.approx(float(s[0] ** 2 - s[1] ** 2))
    assert torch.allclose(v, common_axis(-means)[0])
    assert all(
        abs(float(v @ torch.linalg.svd(torch.cat((means[:i], means[i + 1 :])).T)[0][:, 0]))
        < 0.99999
        for i in range(4)
    )
    with pytest.raises(ValueError, match="tied"):
        common_axis(torch.eye(4))
    zero, info = common_axis(torch.zeros_like(means))
    assert not torch.count_nonzero(zero) and info["relative_gap"] is None
    for bad in (means[:3], means * torch.nan):
        with pytest.raises(ValueError, match="finite"):
            common_axis(bad)


def test_norm_degeneracies_sign_and_reporting():
    # First mean zero, second orthogonal, third nonzero but nearly orthogonal.
    means = torch.tensor([[0, 0], [0, 2], [-1e-17, 3], [3, 4]], dtype=torch.float64)
    axis = torch.tensor([1.0, 0.0])
    u, coeff, norm, rows = projected_table(means, axis)
    assert torch.allclose(norm, torch.tensor([0.0, 0.0, -3.0, 5.0]))
    assert coeff[2] < 0 and coeff[3] == 3
    info = _summarize(rows)
    assert info["zero_mean"]["count"] == 1
    assert info["undefined"] == {"count": 1, "energy": 4.0, "energy_share": pytest.approx(4 / 38)}
    assert info["near_zero"]["count"] == 1 and info["would_rescale"]["1"] > 1e16
    flipped, inv, swapped, _ = projected_table(means, -axis)
    assert torch.equal(swapped[:, None] * flipped, norm[:, None] * u)
    assert torch.equal(inv[:, None] * flipped, coeff[:, None] * u)
    assert torch.equal(norm[2:].abs().double(), means[2:].norm(dim=1))
    with pytest.raises(ValueError, match="length validation"):
        projected_table(torch.full_like(means, 1e-55), axis)


def test_projection_roundoff_floor_is_local_and_finite():
    # Near cancellation in the algebraic projection has error proportional
    # to the original vector. The official layer comparison has no such floor.
    actual = torch.tensor([2e-6])
    expected = torch.zeros_like(actual)
    assert _checked_layer(actual, expected, "AL", unprojected_l2=10)[0] > 0
    with pytest.raises(RuntimeError, match="layer parity"):
        _checked_layer(actual, expected, "official")
    with pytest.raises(RuntimeError, match="layer parity"):
        _checked_layer(100 * actual, expected, "AL", unprojected_l2=10)
    with pytest.raises(RuntimeError, match="layer parity"):
        _checked_layer(actual, expected, "AL", unprojected_l2=float("inf"))
    with pytest.raises(RuntimeError, match="shapes"):
        _checked_layer(actual[:, None], expected, "official")


@pytest.mark.parametrize("conv", [False, True])
def test_operators_match_dense_projections_and_restoration(conv):
    with torch.random.fork_rng(devices=[]):
        module = torch.nn.Conv2d(3, 5, 2, stride=2) if conv else torch.nn.Linear(3, 5)
    matrix = _rand(5, module.weight[0].numel(), seed=99)
    u, s, vh = torch.linalg.svd(matrix, full_matrices=False)
    down = vh.view(-1, *module.weight.shape[1:])
    means = _rand(4, 5, seed=45)
    live = Site("test", (module, down, u * s), (u, s, vh), means)
    v = torch.linalg.svd(means.T)[0][:, 0]
    p, q = torch.outer(u[:, 0], u[:, 0]), torch.outer(v, v)
    x = _rand(1, 3, 6, 6, seed=65) if conv else _rand(1, 6, 3, seed=65)
    dx = (
        (torch.nn.functional.conv2d(x, matrix.view_as(module.weight), stride=2).movedim(1, -1))
        if conv
        else x @ matrix.T
    )
    for i, mu in enumerate(means):
        for arm, expected in (
            ("F", dx),
            ("WL", dx @ p),
            ("AL", dx @ q),
            ("R", mu + (dx - mu) @ p),
            ("M", mu),
            ("WF", p @ mu),
            ("AF", q @ mu),
            ("WN", (p @ mu) * mu.norm() / (p @ mu).norm()),
            ("AN", (q @ mu) * mu.norm() / (q @ mu).norm()),
        ):
            actual = live.correction(arm, i, x)
            if conv:
                actual = actual.movedim(1, -1)
            assert torch.allclose(actual, expected, atol=5e-6, rtol=2e-5), arm
        for arm in ("M", *COMPACT):
            # Even poison and absent input produce the same fixed correction.
            assert torch.equal(live.correction(arm, i, x * torch.nan), live.correction(arm, i))
        live.check_live(x, i)
    with pytest.raises(ValueError, match="tied"):
        Site("tied", (module, down, u * s), (u, torch.ones_like(s), vh), means)


def test_nonlinear_full_calibration_cache_and_coverage():
    toy = Synthetic()
    engine = Engine(toy)
    second = []
    handle = toy.net[2].register_forward_pre_hook(lambda m, args: second.append(args[0].clone()))
    for ex in EXAMPLES:
        engine.generate(ex, "F")
    handle.remove()
    engine.calibrate(EXAMPLES)
    w = toy.originals["2"][0] @ toy.originals["2"][1]
    for i in range(4):
        observed = torch.stack(second[i::4]).mean((0, 1, 2))
        assert torch.allclose(engine.fixed["2", i][0], w @ observed, atol=1e-6)
    receipt = engine.parity(EXAMPLES[0])
    assert receipt["passed"] and receipt["synthetic"]
    assert all(len(layer["checks"]) == 4 for layer in receipt["layers"].values())
    calibrated = Engine(Synthetic())
    cache = engine.tensors()
    calibrated.restore(cache)
    a = calibrated.audit()
    assert a == engine.audit()
    json.dumps(a, allow_nan=False)
    assert len(set(a["compact_fp32_bytes"].values())) == 1
    for arm in COMPACT:
        table = engine.compact(arm)
        assert sorted(v.numel() for v in table.values()) == [3, 4, 4, 4]
    for arm in ARMS:
        assert (
            engine.generate(EXAMPLES[1], arm).tobytes()
            == calibrated.generate(EXAMPLES[1], arm).tobytes()
        )
    cache["0/0"][0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        Engine(Synthetic()).restore(cache)
    with pytest.raises(RuntimeError, match="calibration"):
        Engine(Synthetic()).generate(EXAMPLES[1], "R")
    with pytest.raises(RuntimeError, match="projected"):
        # Corrupt a rank-one mean in a fresh copy but preserve shapes.
        stale = engine.tensors()
        stale["0/1"][1].add_(5)
        Engine(Synthetic()).restore(stale)
    with pytest.raises(RuntimeError, match="layer parity"):
        toy.originals["0"][0].add_(0.2)
        engine.parity(EXAMPLES[0])
    assert not any(m._forward_hooks for m in toy.net.modules())
    engine.close()
    calibrated.close()


def test_incomplete_calls_fail_and_hooks_are_removed():
    toy = Synthetic()
    engine = Engine(toy)
    toy.times = toy.times[:3]
    with pytest.raises(RuntimeError, match="four denoiser"):
        engine.generate(EXAMPLES[1], "F")
    assert not any(m._forward_hooks for m in toy.net.modules())
    with pytest.raises(RuntimeError, match="incomplete"):
        with engine.hooks("F", None):
            toy.net.forward = lambda x: toy.net[0](x)
            toy.net(torch.ones(1, 3))
    assert not any(m._forward_hooks for m in toy.net.modules())


def _component(tmp_path, toy, name, rank, alpha):
    folder = tmp_path / name
    folder.mkdir()
    (folder / "adapter_config.json").write_text(
        json.dumps(
            dict(
                r=rank,
                lora_alpha=alpha,
                target_modules=["0", "2"],
                peft_type="LORA",
            )
        )
    )
    raw, matrices = {}, {}
    for key, (up, down) in toy.originals.items():
        prefix = f"base_model.model.{key}."
        a = _rand(rank, down.shape[1], seed=rank + 1) * 0.05
        b = _rand(up.shape[0], rank, seed=rank + 2) * 0.05
        raw[prefix + "lora_A.weight"] = a
        raw[prefix + "lora_B.weight"] = b
        matrices[key] = (b @ a) * (alpha / rank)
    file = folder / "adapter_model.safetensors"
    save_file(raw, str(file))
    return file, matrices


def test_component_mapping_requires_independent_scaled_training_file(tmp_path):
    toy = Synthetic()
    init, before = _component(tmp_path, toy, "init", 160, 64)
    learned, trained = _component(tmp_path, toy, "independent", 32, 16)
    release = tmp_path / "root.safetensors"
    # Rotate the factors arbitrarily. This root has no meaningful factor slice.
    for name in toy.originals:
        matrix = before[name] + trained[name]
        rot = torch.linalg.qr(_rand(matrix.shape[1], matrix.shape[1], seed=104))[0]
        toy.originals[name] = (matrix @ rot, rot.T)
        toy.parts[name] = torch.linalg.svd(matrix, full_matrices=False)
    save_file({n: ab[0] for n, ab in toy.originals.items()}, str(release))
    diag = audit_stepx(toy, release, init, example=EXAMPLES[2])
    assert not diag["passed"] and not diag["independent"]
    assert all(r["effective_rank"] <= 32 for r in diag["by_site"].values())
    assert not audit_stepx(toy, release, init, learned=learned)["passed"]
    validated = audit_stepx(toy, release, init, learned=learned, example=EXAMPLES[2])
    assert validated["passed"] and validated["independent"]
    engine = Engine(toy, release=release, component_init=init, learned=learned)
    engine.calibrate(EXAMPLES)
    assert engine.parity(EXAMPLES[2])["passed"]
    for name in engine.fits:
        _, down, up = engine.sites[name]
        assert torch.allclose(up @ down, trained[name], atol=1e-6)
    cfg = learned.with_name("adapter_config.json")
    data = json.loads(cfg.read_text())
    data["lora_alpha"] *= 2
    cfg.write_text(json.dumps(data))
    assert not audit_stepx(toy, release, init, learned=learned)["operator_validated"]
    with pytest.raises(ValueError, match="independent"):
        Engine(toy, release=release, component_init=init, learned=learned)
    data["fan_in_fan_out"] = True
    cfg.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="configuration"):
        audit_stepx(toy, release, init, learned=learned)


@pytest.mark.parametrize("conv", [False, True])
def test_effective_scale_parity_on_unexcited_subspace_and_equivalent_bases(conv):
    """A wrong scale can give identical activations on every QA trajectory."""
    from types import SimpleNamespace

    b = _rand(7, 3, seed=173)
    a = _rand(3, 20, seed=174)
    a[:, :10] = 0
    x = _rand(4, 20, seed=175)
    x[:, 10:] = 0
    assert torch.count_nonzero(x @ (b @ a).T) == 0
    backend = SimpleNamespace(
        originals={"layer": (b, a)},
        parts={"layer": torch.linalg.svd(b @ a, full_matrices=False)},
    )
    with pytest.raises(RuntimeError, match="operator: layer parity"):
        _operator_parity(backend, "layer", b, a, 0.5)

    # Extra zero component, orthogonal basis change and external scale.
    basis = torch.linalg.qr(_rand(4, 4, seed=176))[0]
    up = 2 * torch.cat((b, torch.zeros(7, 1)), dim=1) @ basis
    down = basis.T @ torch.cat((a, torch.zeros(1, 20)), dim=0)
    if conv:
        up, down = up.reshape(7, 4, 1, 1), down.reshape(4, 5, 2, 2)
    err, ref = _operator_parity(backend, "layer", up, down, 0.5)
    dense = (up.flatten(1).double() @ down.flatten(1).double()) * 0.5
    assert err == pytest.approx(float((b.double() @ a.double() - dense).norm()), abs=1e-12)
    assert ref == pytest.approx(float(dense.norm()), abs=1e-12)


def test_observer_reads_reference_layers_and_unloads_on_failure(tmp_path, monkeypatch):
    """Exercise reference loader plumbing, not the real PEFT library or any checkpoint."""
    from importlib import metadata
    from types import SimpleNamespace
    from s67_engine import Native

    monkeypatch.setattr(metadata, "version", lambda name: "toy")
    release = tmp_path / "toy.safetensors"
    save_file({"toy": torch.tensor([1.0])}, str(release))

    class Wrapped(torch.nn.Module):
        def __init__(self, base, factors, tag, ratio):
            super().__init__()
            self.base = base
            b, a = factors
            r = a.shape[0]
            self.lora_A = {tag: torch.nn.Linear(a.shape[1], r, bias=False)}
            self.lora_B = {tag: torch.nn.Linear(r, b.shape[0], bias=False)}
            self.lora_A[tag].weight.copy_(a)
            self.lora_B[tag].weight.copy_(b)
            self.scaling = {tag: ratio}
            self.lora_alpha = {tag: r * ratio}
            self.r = {tag: r}
            self.merged = self.disable_adapters = False
            self.active_adapters = [tag]

        def get_base_layer(self):
            return self.base

        def forward(self, x):
            tag = self.active_adapters[0]
            return self.base(x) + self.lora_B[tag](self.lora_A[tag](x)) * self.scaling[tag]

    class Backend(Native):
        def __init__(self):
            Synthetic.__init__(self)
            self.pipe = self
            self.h = {"size": 5, "scale": 1.0, "sigmas": [1, 0.75, 0.5, 0.25]}
            self.vae = SimpleNamespace(dtype=torch.float32)
            self.scheduler = SimpleNamespace(timesteps=torch.tensor(self.times))
            self.encoded = {
                case["target"]: (torch.full((1, 2, 3), float(i)), torch.zeros(1, 3))
                for i, case in enumerate(EXAMPLES)
            }
            self.ratio = 1.0
            self.trigger = False
            self.broken_decoder = False
            self.half = False
            self.rescale = False

        def draw(self, slots, record, decode):
            return Synthetic.draw(
                self, slots, lambda z: record(z.reshape(-1, 5, 5, 3).movedim(-1, 1)), decode
            )

        def __call__(self, **kw):
            if self.rescale:
                self.net[0].scaling["s68_reference"] = 0.5
            assert kw["output_type"] == "pil" and kw["guidance_scale"] == 1
            assert kw["height"] == kw["width"] == 5
            assert kw["num_inference_steps"] == 4
            assert kw.get("sigmas") == self.h.get("sigmas")
            text = EXAMPLES[int(kw["prompt_embeds"][0, 0, 0])]["target"]
            slot = text, {"latent": kw["generator"][0].initial_seed()}

            def record(z):
                kw["callback_on_step_end"](self, None, None, {"latents": z})

            images = self.draw([slot], record, 0)
            if self.broken_decoder:
                images[0] = images[0].point(lambda x: 0)
            return SimpleNamespace(images=images)

        def load_lora_weights(
            self,
            path,
            *,
            weight_name,
            adapter_name,
            local_files_only,
            use_safetensors,
            low_cpu_mem_usage,
        ):
            assert Path(path) / weight_name == release
            assert local_files_only and use_safetensors and not low_cpu_mem_usage
            for n, factors in self.originals.items():
                self.net[int(n)] = Wrapped(self.net[int(n)], factors, adapter_name, self.ratio)
                if self.half:
                    self.net[int(n)].lora_A[adapter_name].half()
                if self.trigger:
                    raise ValueError("partial loader failure")

        def unload_lora_weights(self):
            for n in self.originals:
                module = self.net[int(n)]
                if isinstance(module, Wrapped):
                    self.net[int(n)] = module.get_base_layer()

    toy = Backend()
    original = list(toy.net)
    with torch.random.fork_rng(devices=[]):
        engine = Engine(toy, release=release)
        calibrated = Engine(Synthetic())
        calibrated.calibrate(EXAMPLES)
        engine.restore(calibrated.tensors())
        toy.h["rev"] = "local-test"
        toy.lengths = [10, 10, 12]
        report = engine.parity(EXAMPLES[0])
        assert report["passed"] and report["reference"]["stored_dtypes"] == ["F32"]
        assert report["layers"]["0"]["alpha_over_rank"] == 1
        assert report["layers"]["0"]["operator_l2_and_reference"] == pytest.approx(
            [0.0, float((toy.originals["0"][0] @ toy.originals["0"][1]).norm())]
        )
        # Replay a mock native receipt, with the maximum token lengths changing
        # when the new prompts are encoded alongside the disjoint QA examples.
        from copy import deepcopy
        import s68_parity
        from s63_plan import sha, digest

        source = dict(adapter_revision=toy.h["rev"], adapter_sha256=sha(release), scale=1.0)
        model = dict(source=source, sites=2, times=toy.times)
        monkeypatch.setattr(s68_parity, "settings", lambda host: (host, {}, model))
        reference = dict(
            parity=[report],
            qa_cases=[digest(EXAMPLES[0])],
            calibration=digest(EXAMPLES),
            dtype="torch.float32",
            times=toy.times,
            source=source,
            means="toy",
            table_files={},
        )
        check = deepcopy(reference)
        check["parity"][0]["token_lengths"] = [20, 20, 25]
        kwargs = dict(host="mock", toy=False, qa_cases=EXAMPLES[:1], calibration=EXAMPLES)
        s68_parity.validate(check, reference, **kwargs)
        check["parity"][0]["layers"]["0"]["operator_l2_and_reference"] = [1.0, 1.0]
        with pytest.raises(ValueError, match="incompatible generation parity"):
            s68_parity.validate(check, reference, **kwargs)
        assert list(toy.net) == original
        toy.h["sigmas"] = None
        assert engine.parity(EXAMPLES[1])["passed"]
        toy.half = True
        with pytest.raises(ValueError, match="FP32"):
            engine.parity(EXAMPLES[1])
        toy.half = False
        toy.broken_decoder = True
        with pytest.raises(RuntimeError, match="image_mae"):
            engine.parity(EXAMPLES[1])
        toy.broken_decoder = False
        toy.scheduler.timesteps.add_(1)
        with pytest.raises(RuntimeError, match="schedule"):
            engine.parity(EXAMPLES[1])
        toy.scheduler.timesteps.sub_(1)
        toy.rescale = True
        with pytest.raises(RuntimeError, match="scale changed"):
            engine.parity(EXAMPLES[1])
        toy.rescale = False
        toy.ratio = 0.5
        with pytest.raises(RuntimeError, match="operator: layer parity"):
            engine.parity(EXAMPLES[1])
        assert list(toy.net) == original
        toy.trigger = True
        with pytest.raises(ValueError, match="partial loader"):
            engine.parity(EXAMPLES[2])
        assert list(toy.net) == original
        assert not any(m._forward_hooks for m in toy.net.modules())
