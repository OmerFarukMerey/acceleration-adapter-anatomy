"""Offline checks specific to the S68 revision. The older workshop checks are separate."""

import csv
import gzip
import io
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
from zipfile import ZipFile

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper/rankone"


def test_review_kit_is_anonymous_and_reproducible(tmp_path):
    build = runpy.run_path(str(PAPER / "build.py"))
    files = build["packet"]()
    build["source_check"](files)
    blob = build["zip_bytes"](files)
    assert blob == build["zip_bytes"](files)
    with ZipFile(io.BytesIO(blob)) as review:
        assert review.testzip() is None
        assert len([n for n in review.namelist() if n.endswith(".png")]) == 20
        assert all(
            n.endswith((".png", ".tex", ".pdf", ".bst", ".bib", ".sty"))
            for n in review.namelist()
        )
        assert "preprint.tex" not in review.namelist()
        assert review.read("main.tex") == (PAPER / "main.tex").read_bytes()
    altered = tmp_path / "main.tex"
    altered.write_bytes(
        files["main.tex"].read_bytes() + (PAPER / "preprint.tex").read_bytes()
    )
    with pytest.raises(ValueError, match="main.tex"):
        build["source_check"]({**files, "main.tex": altered})


def test_ledger_and_rendered_numbers_replay_from_archived_evidence(tmp_path):
    env = dict(
        os.environ,
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MPLCONFIGDIR=str(tmp_path),
        XDG_CACHE_HOME=str(tmp_path),
        HF_HUB_OFFLINE="1",
    )
    for script in ("legacy.py", "index67.py", "ledger.py"):
        subprocess.run(
            [sys.executable, "-B", PAPER / script, "--check"],
            cwd=ROOT,
            env=env,
            check=True,
        )
    with (PAPER / "claims.csv").open() as f:
        entries = list(csv.DictReader(f))
    (primary,) = [r for r in entries if "sole primary" in r["status"]]
    p = json.loads(primary["value_json"])
    assert (p["host"], p["contrast"], p["metric"], p["pairs"]) == (
        "stepx4",
        "AN_minus_WN",
        "pick",
        128,
    )
    assert (p["mean"], p["low"], p["high"]) == pytest.approx(
        (2.9644, 2.7795, 3.1510), abs=5e-5
    )
    key = "results.main.by_host.stepx4.all."
    rows = {r["key_or_formula"]: r for r in entries if r["study"] == "S68"}
    assert rows[key + "estimates.AN_minus_M"]["status"] == "exploratory, pointwise"
    assert "pick" not in json.loads(rows[key + "estimates.AN_minus_WN"]["value_json"])
    flips = json.loads(rows[key + "transitions.AN_minus_F"]["value_json"])
    assert flips["images"] == sum(flips["counts"].values()) == 448
    assert flips["counts"]["success_to_failure"] == 51
    assert flips["counts"]["failure_to_success"] == 36
    descriptive = [
        r
        for r in entries
        if r["study"] == "S68" and r["status"] == "post-hoc description, no test"
    ]
    eligibility = {
        r["source"].split("/")[-2]: json.loads(r["value_json"])
        for r in entries
        if r["metric"] == "detector decisions across executions"
    }
    assert eligibility == {
        "stepx4": {"eligible": 4480, "matched": 4480, "null": 640},
        "turbo4": {"eligible": 4480, "matched": 4477, "null": 640},
    }
    assert len(descriptive) == 3
    for r in descriptive:
        assert r["source"].endswith("results/records.jsonl.gz")
        counts = json.loads(r["value_json"])
        assert counts["positive_pairs"] == counts["pairs"] == 128
        if "AN_minus_WN" in r["key_or_formula"]:
            assert counts["positive_cases"] == 510 and counts["cases"] == 512
    for arm, n in (("F", 355), ("AN", 340), ("WN", 111)):
        hits = json.loads(rows[key + "labels." + arm]["value_json"])
        assert hits["counts"]["target"] == n
        assert sum(hits["counts"].values()) == 448
    for ref, gains, losses, interval in (
        ("WN", 239, 10, (51.12, 45.31, 56.92)),
        ("F", 36, 51, (-3.35, -8.48, 1.56)),
    ):
        transitions = json.loads(
            rows[key + "transitions.AN_minus_" + ref]["value_json"]
        )
        assert transitions["counts"]["failure_to_success"] == gains
        assert transitions["counts"]["success_to_failure"] == losses
        entry = rows[key + "estimates.AN_minus_" + ref]
        assert entry["status"] == "exploratory, pointwise"
        target = json.loads(entry["value_json"])["target"]
        assert target["mean"] == pytest.approx((gains - losses) / 448)
        assert [100 * target[k] for k in ("mean", "low", "high")] == pytest.approx(
            interval, abs=0.005
        )


def test_stepx_signs_require_whole_aligned_scene_pairs(monkeypatch):
    monkeypatch.syspath_prepend(str(PAPER))
    import ledger

    d = ledger.derive
    panel = d.get(d.SUMMARY)["results"]["main"]["by_host"]["stepx4"]["all"]
    with gzip.open(ROOT / d.RECORDS, "rt") as f:
        rows = [r for r in map(json.loads, f) if r["host"] == "stepx4"]
    np.random.default_rng(3).shuffle(rows)
    counts = d.stepx_counts(panel, rows)
    assert set(counts) == {"AN_minus_WN", "AL_minus_WL", "R_minus_WL"}
    assert all(c["positive_pairs"] == c["pairs"] == 128 for c in counts.values())
    assert counts["AN_minus_WN"]["positive_cases"] == 510
    with pytest.raises(ValueError, match="incomplete StepX"):
        d.stepx_counts(panel, rows[:-1])
    with pytest.raises(ValueError, match="duplicate StepX"):
        d.stepx_counts(panel, rows + [rows[0]])
    rows[0]["stream"]["latent"] += 1
    with pytest.raises(ValueError, match="case alignment"):
        d.stepx_counts(panel, rows)


def test_replay_checks_scores_even_when_all_embeddings_match(monkeypatch):
    monkeypatch.syspath_prepend(str(PAPER))
    import ledger

    stem = ROOT / "results/study/s68/incident"
    for suffix in ("a", "b"):
        replay = json.loads(
            (stem / f"rescore_compare_turbo4_{suffix}.json").read_bytes()
        )
        counts = ledger.score_replay(replay, "turbo4", identical=False)
        assert len(counts["any_difference"]) == 14
        assert len(counts["embedding_or_pick"]) == 13
        assert counts["dino_only"] == [3352]
    retained = stem / "rescore_compare_turbo4_c.json"
    for metric in ("pick", "dino"):
        replay = json.loads(retained.read_bytes())
        exact = ledger.score_replay(replay, "turbo4", identical=True)
        assert exact["exact_batches"] == 640
        batch = replay["batches"][0]
        batch[metric + "_rows"][0] = 1e-9
        with pytest.raises(ValueError, match="replay errors"):
            ledger.score_replay(replay, "turbo4", identical=True)
        batch[metric] = 1e-9
        with pytest.raises(ValueError, match="rescoring differed"):
            ledger.score_replay(replay, "turbo4", identical=True)


def test_central_exploratory_estimates_against_locked_summary():
    by_host = json.loads(
        (ROOT / "results/study/s68/results/summary.json").read_bytes()
    )["results"]["main"]["by_host"]
    expected = {
        "AF_minus_WF": (2.8810, 2.7061, 3.0567),
        "AL_minus_WL": (2.8777, 2.7028, 3.0532),
        "WN_minus_WF": (-0.0582, -0.0888, -0.0288),
        "R_minus_WL": (2.8562, 2.6794, 3.0352),
        "AN_minus_M": (0.0446, 0.0008, 0.0887),
        "AN_minus_F": (-0.1257, -0.2019, -0.0516),
        "M_minus_F": (-0.1703, -0.2402, -0.1039),
        "AN_minus_WN": (0.0133, -0.0074, 0.0334),  # secondary Turbo panel
    }
    for key, interval in expected.items():
        host = "turbo4" if key == "AN_minus_WN" else "stepx4"
        pick = by_host[host]["all"]["estimates"][key]["pick"]
        assert [pick[k] for k in ("mean", "low", "high")] == pytest.approx(
            interval, abs=0.00005
        )


def test_training_gap_is_a_paired_caption_interval():
    from wspd.metrics import paired_bootstrap

    def scores(arm):
        return np.load(
            PAPER / "data" / f"samerecipe_pick__{arm}.npy", allow_pickle=False
        )

    delta = scores("ownr1_full") - scores("own_rank1")
    assert delta.shape == (500,)
    stats = paired_bootstrap(delta, n=10_000, seed=0)
    assert [stats[k] for k in ("mean", "lo", "hi")] == pytest.approx(
        [0.514, 0.461, 0.569], abs=0.0005
    )
    assert "post-hoc comparison" in (PAPER / "main.tex").read_text()


def test_task_weighting_is_distinct_from_trial_weighting():
    with (PAPER / "data/tcd.csv").open() as f:
        table = list(csv.DictReader(f))
    totals = [sum(int(r[k]) for r in table) for k in ("trials", "lost", "gained")]
    assert totals == [4424, 247, 280]
    lost, gained = [
        100 * np.mean([int(r[k]) / int(r["trials"]) for r in table])
        for k in ("lost", "gained")
    ]
    assert [lost, gained, gained - lost, gained + lost] == pytest.approx(
        [5.69, 6.39, 0.70, 12.08], abs=0.005
    )
    assert abs(lost - 100 * 247 / 4424) > 0.1
