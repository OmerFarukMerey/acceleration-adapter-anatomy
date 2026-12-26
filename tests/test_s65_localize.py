"""Small offline checks for scene-paired localization and deployment comparisons."""

import csv
import json
from pathlib import Path

import pytest


@pytest.fixture
def loc(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts/study"))
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "mpl"))
    import s65_localize

    return s65_localize


def _grid(offsets):
    from s64_manifest import make_manifest

    rows = []
    for c in make_manifest("sanity", hosts=["lcm"])["cases"]:
        # The common scene signal is large. It cancels only in paired contrasts.
        shared = int(c["pair"][-1]) + c["direction"] + c["seed"]
        for arm, (pick, dino, correct) in offsets.items():
            label = "target" if correct else "missing"
            rows.append(
                dict(
                    **c,
                    arm=arm,
                    pick=shared + pick,
                    dino=shared / 20 + dino,
                    semantic=None if c["task"] == "unrelated" else label,
                )
            )
    return rows


def _artifact(size):
    return dict(total_bytes=size, metadata_bytes=1)


def test_layer_coverage_and_calibration_prediction(loc):
    cat = {"layers": {"a": {"group": "text_kv"}, "b": {"group": "rest"}}}
    layout = loc.layer_map(cat, cat)
    assert layout["groups"]["rest"] == ["b"] and layout["empty"] == list(loc.CELLS[:4])
    with pytest.raises(ValueError, match="coverage"):
        loc.layer_map(cat, {"layers": {}})
    with pytest.raises(ValueError, match="invalid group"):
        loc.layer_map(cat, {"layers": {"a": {"group": "rest"}, "b": {"group": "rest"}}})
    offsets = dict(mean=(0, 0.6, False), full=(1, 0.0, True))
    offsets.update({arm: (0, 0.6 - i / 100, False) for i, arm in enumerate(loc.CELLS)})
    arms = {a: _artifact(20) for a in offsets}
    arms["mean"] = _artifact(10)
    energy = {g: [12 - 4 * i - t for t in range(4)] for i, g in enumerate(loc.GROUPS)}
    rows = loc.summarize(_grid(offsets), {"lcm": dict(arms=arms, map=layout, energy=energy)}, draws=5000)
    obs = {r["arm"]: r for r in rows}
    assert obs["self_attn_1"]["empty"] and obs["self_attn_1"]["recovery_per_byte"] is None
    assert obs["rest_3"]["recovery"] == pytest.approx(0.11)
    assert obs["rest_3"]["recovery_per_byte"] == pytest.approx(0.011)
    result = loc.diagnose(rows)["lcm"]
    assert result["valid_cells"] == 8 and result["spearman"] == pytest.approx(-1.0)
    assert result["largest_rank_errors"][0]["error"] == 7
    for r in rows:
        if r.get("recovery_per_byte") is not None:
            r["recovery_per_byte"] = 0.0
    assert loc.diagnose(rows)["lcm"]["spearman"] is None


@pytest.fixture
def comparison(loc):
    offsets = dict(
        mean=(0, 0.6, False),
        full=(1, 0.0, True),
        chosen_0=(3, 0.1, True),
        svd_0=(1, 0.3, False),
        random1_0=(0, 0.4, False),
        random2_0=(0, 0.4, False),
        random3_0=(3, 0.1, True),
    )
    plans = dict(mean=_artifact(10), full=_artifact(100))
    for name, size, mask in [
        ("chosen_0", 45, 1),
        ("svd_0", 44, 4095),
        ("random1_0", 48, 2),
        ("random2_0", 48, 2),
        ("random3_0", 45, 1),
    ]:
        plans[name] = dict(**_artifact(size), fraction=0.5, cap=50, target=45, mask=mask)
    return _grid(offsets), {"lcm": {"arms": plans}}


def test_paired_differences_and_tied_controls(loc, comparison, tmp_path):
    raw, plans = comparison
    rows = loc.summarize(raw, plans, draws=5000)
    obs = {r["arm"]: r for r in rows}
    chosen = obs["chosen_0"]
    assert chosen["unique_random_masks"] == 2 and chosen["random_includes_chosen"]
    assert all(obs[f"random{i}_0"]["duplicate_control"] for i in (1, 2, 3))
    assert chosen["random_mean_minus_chosen_bytes"] == 2
    assert chosen["svd_minus_chosen_bytes"] == -1
    assert chosen["pick_hi"] > chosen["pick_lo"]
    for key, value in (
        ("pick_minus_svd", 2),
        ("pick_minus_random_mean", 2),
        ("dino_minus_svd", -0.2),
        ("dino_minus_random_mean", -0.2),
        ("accuracy_minus_svd", 1),
        ("accuracy_minus_random_mean", 2 / 3),
    ):
        assert all(chosen[key + suffix] == pytest.approx(value) for suffix in ("", "_lo", "_hi"))
    loc.tables(tmp_path, rows, "s66", True)
    report = json.loads((tmp_path / "summary.json").read_text())
    assert report["synthetic"] and len(report["paired_controls"]) == 6
    with (tmp_path / "paired_controls.csv").open() as f:
        assert [r["pairs"] for r in csv.DictReader(f)] == ["8", "8", "7"] * 2


def test_incomplete_and_descriptive_reports(loc, comparison):
    raw, plans = comparison
    pending = [dict(r, semantic=None) for r in raw]
    result = loc.summarize(pending, plans, draws=5000)
    chosen = next(r for r in result if r["arm"] == "chosen_0")
    assert "accuracy_minus_svd" not in chosen and "pick_minus_svd" in chosen
    with pytest.raises(ValueError, match="unpaired"):
        loc.summarize(raw[:-1], plans)
    with pytest.raises(ValueError, match="duplicate"):
        loc.summarize(raw + raw[:1], plans)
    plans["lcm"]["arms"]["svd_0"]["target"] = 40
    with pytest.raises(ValueError, match="unmatched comparator"):
        loc.summarize(raw, plans)
