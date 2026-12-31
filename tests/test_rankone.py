"""Offline checks specific to the S68 revision. The older workshop checks are separate."""

import csv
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
