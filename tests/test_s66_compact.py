"""Mask and byte-budget checks on the S63 CPU fixture. No model assets needed."""

import json
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from test_s63_engine import CASE, Scheduler, draw, runner, same_steps  # noqa: F401
import s63_engine as s63
import s66_compact as compact


@pytest.fixture
def e(runner):  # noqa: F811 - pytest injects the imported fixture
    return SimpleNamespace(
        host="lcm", runner=runner, provenance={"base": "toy", "base_revision": "toy", "sampler": "toy"}
    )


def test_toy_arm_extremes_and_each_cell_has_an_effect():
    def image(mask):
        return s63.toy_generate(CASE, "compact", mask=mask).tobytes()

    assert image(0) == s63.toy_generate(CASE, "mean").tobytes()
    assert image(compact.ALL) == s63.toy_generate(CASE, "full").tobytes()
    assert len({image(1 << i) for i in range(12)}) == 12


def test_fast_estimator_matches_every_mask(e):
    cat = compact.catalog(e)
    assert cat["layers"]["attn2.to_v"]["group"] == "text_kv"
    assert cat["layers"]["attn1.to_q"]["group"] == "self_attn"
    assert cat["layers"]["proj"]["group"] == "rest"
    table = compact.sizes(cat)
    assert len(table) == 4096
    for mask in range(4096):
        assert table[mask] == compact.estimate(cat, mask)["total_bytes"]
    # A single live step costs all of the factors once. Steps 2..4 save shifts.
    first, all_four = compact.estimate(cat, 16), compact.estimate(cat, 240)
    assert first["live_parameters"] == all_four["live_parameters"] == 18
    assert first["shift_parameters"] - all_four["shift_parameters"] == 3 * 2 * 3
    assert compact.estimate(cat, 0)["live_parameters"] == 0
    assert compact.estimate(cat, 4095)["shift_parameters"] == 0
    sparse = compact.toy_catalog("toy")
    del sparse["layers"]["toy.attn1.to_q"]
    assert compact.estimate(sparse, 15)["live_parameters"] == 0


def test_parity_and_selection_on_current_input_only(e):
    assert compact.parity(e, CASE)["passed"]
    for i in range(12):
        view = compact.Compact.from_engine(e, 1 << i)
        group = compact.GROUPS[i // 4]
        for name, (module, down, up) in view.sites.items():
            assert (up is not None) == (s63._group(name) == group)
            if up is not None:
                assert up is e.runner.sites[name][2] and down is e.runner.sites[name][1]
            for t in range(4):
                active = s63._group(name) == group and t == i % 4
                assert ((name, t) not in view.shifts) == active
                if not active:
                    assert view.shifts[name, t].data_ptr() == e.runner.means[name][t].data_ptr()
        got = view._draw(CASE, trace=True)
        mean = draw(e.runner, "mean")
        for t in range(i % 4):
            torch.testing.assert_close(got.predictions[t], mean.predictions[t])
        assert not torch.allclose(got.predictions[i % 4], mean.predictions[i % 4])
    # At the selected step K/V use exactly the live branch, with no residual mean.
    view = compact.Compact.from_engine(e, 32)
    name = "attn2.to_v"
    m = view.sites[name][0]
    x = view.b.encode(CASE["target"])
    ref = m(x)
    with view._hooks(view._update) as (before, _):
        before(1)
        live = m(x)
        before(2)
        fixed = m(x)
    torch.testing.assert_close(live, ref + x * e.runner.parts[name][1])
    torch.testing.assert_close(fixed, ref + e.runner.means[name][2])


@pytest.mark.parametrize("mask", [0, 1, 16, 0x123, 0x777, 0xFED, 4095])
def test_portable_artifact_exact_storage_and_independent_reload(e, tmp_path, mask):
    path = tmp_path / "adapter.safetensors"
    info = compact.export(e, mask, path)
    assert info["actual_bytes"] == path.stat().st_size == compact.sizes(compact.catalog(e))[mask]
    assert info["data_bytes"] + info["metadata_bytes"] == path.stat().st_size
    assert compact.export(e, mask, path) == info
    assert compact.roundtrip(e, CASE, mask, path)["passed"]
    with safe_open(path, framework="pt") as f:
        assert f.keys() == ["weights"]
        assert f.get_tensor("weights").numel() == info["live_parameters"] + info["shift_parameters"]
        spec = json.loads(f.metadata()["s66"])
        assert spec["mask"] == mask and spec["catalog"]["dtype"] == "float32"
    base = e.runner.b
    expected = compact.Compact.from_engine(e, mask)._draw(CASE, trace=True)
    e.runner.parts.clear()
    e.runner.means.clear()
    e.runner.sites.clear()
    del e.runner
    got = compact.Compact.load(path, base, scheduler=Scheduler, expected_sha256=info["sha256"])
    assert not hasattr(got, "parts") and not hasattr(got, "means")
    same_steps(got._draw(CASE, trace=True), 0, expected)
    assert got.generate(CASE).size == (4, 4)
    assert sum(u is not None for _, _, u in got.sites.values()) == info["live_layers"]


def test_svd_allocation_obeys_serialized_budget_and_truncated_factors(e, tmp_path):
    cat = compact.catalog(e)
    # The fixture uses small factors. Exact byte budgets include the layer-rank map.
    ranks = dict.fromkeys(cat["layers"], 1)
    low = compact._summary(compact._spec(cat, compact.ALL, ranks))["total_bytes"]
    with pytest.raises(ValueError, match="rank one"):
        compact.estimate_svd(cat, low - 1)
    assert compact.estimate_svd(cat, low)["ranks"] == ranks
    budget = low + 2 * 6 * 4
    stats = compact.estimate_svd(cat, budget)
    assert stats["rank"] == 1 and sorted(stats["ranks"].values()) == [1, 1, 2, 2]
    path = tmp_path / "svd.safetensors"
    info = compact.export_svd(e, budget, path)
    assert info["actual_bytes"] == path.stat().st_size == stats["total_bytes"] <= budget
    svd = compact.Compact.load(path, e.runner.b, scheduler=Scheduler)
    assert not svd.shifts
    for name, (_, down, up) in svd.sites.items():
        r = stats["ranks"][name]
        _, d, u = e.runner.sites[name]
        torch.testing.assert_close(down, d[:r])
        torch.testing.assert_close(up, u[:, :r])
    assert not torch.allclose(svd._draw(CASE, trace=True).latents[-1], draw(e.runner, "full").latents[-1])
    all_path = tmp_path / "all.safetensors"
    compact.export_svd(e, 10_000, all_path)
    all_svd = compact.Compact.load(all_path, e.runner.b, scheduler=Scheduler)
    same_steps(all_svd._draw(CASE, trace=True), 0, draw(e.runner, "full"))


def test_rank_metadata_digits_and_largest_feasible_uniform_rank():
    cat = compact.toy_catalog("lcm")
    cat["layers"]["toy.proj"]["shape"] = [64, 64, 3, 3]
    for layer in cat["layers"].values():
        layer["rank"] = 128
    for r in (1, 9, 10, 15, 99, 100, 128):
        ranks = dict.fromkeys(cat["layers"], r)
        cost = compact._summary(compact._spec(cat, compact.ALL, ranks))["total_bytes"]
        assert compact.estimate_svd(cat, cost)["ranks"] == ranks
        if r > 1:
            assert compact.estimate_svd(cat, cost - 1)["rank"] == r - 1


def test_bad_mask_header_and_cache_mismatch_fail_closed(e, tmp_path):
    for m in [-1, 4096, True, 3.5]:
        with pytest.raises(ValueError, match="12-bit"):
            compact.Compact.from_engine(e, m)
    path = tmp_path / "test.safetensors"
    compact.export(e, 3, path)
    with pytest.raises(ValueError, match="refusing"):
        compact.export(e, 4, path)
    with pytest.raises(ValueError, match="checksum"):
        compact.Compact.load(path, e.runner.b, scheduler=Scheduler, expected_sha256="wrong")
    with safe_open(path, framework="pt") as f:
        data = f.get_tensor("weights")
        spec = json.loads(f.metadata()["s66"])
    spec["catalog"]["layers"]["proj"]["group"] = "text_kv"
    damaged = tmp_path / "bad.safetensors"
    save_file({"weights": data}, damaged, metadata={"s66": compact._json(spec)})
    with pytest.raises(ValueError, match="layer metadata"):
        compact.Compact.load(damaged, e.runner.b, scheduler=Scheduler)


def test_benchmark_merged_execution_is_hook_free(e, tmp_path):
    path = tmp_path / "full.safetensors"
    compact.export(e, compact.ALL, path)
    ref = draw(e.runner, "full")
    model = compact.Compact.load(path, e.runner.b, scheduler=Scheduler)
    sampler = compact._merged(model)
    del model
    assert not sampler.sites
    fused = sampler.run(*s63.inputs(CASE, "base"), trace=True)
    same_steps(fused, 0, ref)
    assert all(not m._forward_hooks for m in sampler.b.unet.modules())
    with pytest.raises(RuntimeError, match="CUDA"):
        compact.benchmark(e, CASE, path)
