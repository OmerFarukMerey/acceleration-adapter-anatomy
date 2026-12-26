"""Paired scene inference tests with known synthetic interaction and matched host effects."""

import base64
import json
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def stats(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts/study"))
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "mpl"))
    import s64_stats

    return s64_stats


@pytest.fixture
def rows(stats):
    from s64_manifest import make_manifest

    result = []
    for r in make_manifest("sanity", hosts=["lcm", "flash"])["cases"]:
        p, d, s = int(r["pair"][-4:]), r["direction"], r["seed"]
        scale = 1 if r["host"] == "lcm" else -1
        # Opposite pair effects cancel within every pooled draw.
        scores = {"both": scale * p + s + d, "reciprocal": 2, "prompt_only": 3, "noise_only": 4}
        v = base64.b64encode(np.asarray([1 - s, s], dtype="<f4")).decode()
        for arm in stats.ARMS:
            label = None if r["task"] == "unrelated" else "target"
            if r["task"] == "color" and arm == "full":
                label = "missing" if d else "other"
            if r["task"] == "color" and arm == "prompt_only":
                label = "donor" if d else "ambiguous"
            result.append(
                dict(
                    **r,
                    arm=arm,
                    pick=5 + s + d + scores.get(arm, 0),
                    dino=0.0,
                    semantic=label,
                    foil_hit=label == "other",
                    dino_embedding=v,
                    synthetic=True,
                )
            )
    return result


def _get(result, name, task="all", host="pooled"):
    return next(
        r for r in result["contrasts"] if r["contrast"] == name and r["task"] == task and r["host"] == host
    )


def test_paired_panel_and_reports(stats, rows, tmp_path):
    result = stats.report(rows, tmp_path, draws=5000, seed=2)
    assert result == json.loads((tmp_path / "report.json").read_text())
    for out in (
        "arm_means.csv",
        "contrasts.csv",
        "semantic_rates.csv",
        "semantic_rates.png",
        "reciprocal.png",
    ):
        assert (tmp_path / out).stat().st_size > 100
    assert result["synthetic"] and result["semantic_complete"]
    assert result["coverage"] == dict(eligible=392, scored=392, errors=0, pending=0)
    assert result["task_pairs"] == {"color": 4, "count": 2, "spatial": 1, "unrelated": 1}
    assert all(r["diversity"] == pytest.approx(1.0) for r in result["arm_means"])
    assert _get(result, "both_minus_reciprocal")["estimate"] == -1
    assert _get(result, "both_minus_full")["estimate"] == 1
    assert _get(result, "interaction")["estimate"] == -6
    assert _get(result, "both_minus_full", host="lcm")["se"] > 0
    assert _get(result, "both_minus_full")["se"] == pytest.approx(0.0)
    assert [p["required_pairs"] for p in result["planning"]] == [None] * 3
    assert _get(result, "donor_minus_foil", "color")["estimate"] == 1
    assert _get(result, "donor_change", "color")["estimate"] == 0.5
    rate = next(
        r
        for r in result["semantic_rates"]
        if r["task"] == "color" and r["arm"] == "full" and r["host"] == "pooled"
    )
    assert rate["missing"] == rate["foil_hit"] == 0.5 and rate["target"] == 0 and rate["images"] == 32
    assert len([r for r in result["contrasts"] if r["p_holm"] is not None]) == 3


def test_pending_labels_block_confirmation_and_holm(stats, rows, tmp_path, monkeypatch):
    monkeypatch.setattr(stats, "_outputs", lambda *args: None)
    with pytest.raises(ValueError, match="real"):
        stats.report(rows, tmp_path, confirmatory=True)
    pending = [dict(r, synthetic=False) for r in rows]
    pending[0].update(semantic=None, detector_error="failed")
    with pytest.raises(ValueError, match="complete"):
        stats.report(pending, tmp_path, confirmatory=True)
    result = stats.report(pending, tmp_path, draws=5000)
    assert not result["semantic_complete"] and result["coverage"]["errors"] == 1
    assert result["semantic_rates"] == []
    assert all(r["p_holm"] is None for r in result["contrasts"])


def test_paired_resampling_alignment_and_planning(stats, rows, tmp_path, monkeypatch):
    monkeypatch.setattr(stats, "_outputs", lambda *args: None)
    for row in rows:
        if row["arm"] == "both":
            row["pick"] += int(row["pair"][-1]) / 5
    first = stats.report(rows, tmp_path, seed=11, draws=5000)
    assert first == stats.report(rows[::-1], tmp_path, seed=11, draws=5000)
    assert _get(first, "both_minus_full")["estimate"] == pytest.approx(1.7)
    assert _get(first, "both_minus_full")["se"] == pytest.approx(_get(first, "both_minus_reciprocal")["se"])
    assert all(p["required_design_pairs"] % 8 == 0 for p in first["planning"][:2])
    assert stats._holm({"a": 0.03, "b": 0.001, "c": 0.031}) == {"a": 0.06, "b": 0.003, "c": 0.06}
    tasks = np.asarray([r for r in stats.TASKS for _ in range(3)])
    w = stats._weights(tasks, 5000, 10)
    for t in stats.TASKS:
        assert np.all(w[:, tasks == t].sum(axis=1) == 3)


def test_errors_and_guard(stats, rows, tmp_path):
    for bad in (
        rows[1:],
        rows + rows[:1],
        [dict(rows[0], stream={})] + rows[1:],
        [dict(rows[0], pick=float("nan"))] + rows[1:],
        [dict(rows[0], semantic="missing", foil_hit=True)] + rows[1:],
    ):
        with pytest.raises(ValueError):
            stats.report(bad, tmp_path)
    with pytest.raises(ValueError, match="5000"):
        stats.report(rows, tmp_path, draws=999)
    assert stats.guarded_ratio(1, 2, 0.1) == 0.5
    for d in (-2, 0, 1e-15, 0.4, float("nan"), float("inf")):
        assert stats.guarded_ratio(1, d, 0.05) is None
