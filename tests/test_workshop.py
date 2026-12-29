"""Reproduce the workshop analysis and verify the anonymous review materials."""

import csv
import io
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
WORKSHOP = ROOT / "paper/workshop"


def run(folder, script, *args):
    return subprocess.run(
        [sys.executable, "-B", script, *args],
        cwd=folder,
        check=True,
        text=True,
        capture_output=True,
    ).stdout


def test_rendered_tables_and_example_receipts():
    assert "Verified" in run(WORKSHOP, "render.py", "--check")


def test_static_reference_scores_and_evaluation_counts(monkeypatch):
    monkeypatch.syspath_prepend(str(WORKSHOP))
    import earlier

    held = earlier.read("s45_heldout")
    score, gaps = earlier.static_comparisons(held, "flash")
    assert score == pytest.approx(21.027, abs=0.0005)
    assert gaps == pytest.approx([3.167, 0.507, -0.261, -0.465], abs=0.0005)
    rows = [earlier.static_comparisons(held, h)[1] for h in earlier.NAMES]
    assert [sum(row[i] > 0 for row in rows) for i in range(4)] == [5, 5, 3, 2]
    held["network_evaluations"]["unipc_s4_g5"] = 4
    with pytest.raises(ValueError, match="denoiser evaluations"):
        earlier.static_comparisons(held, "flash")


def test_rank_controls_use_each_studys_fitted_reference(monkeypatch):
    monkeypatch.syspath_prepend(str(WORKSHOP))
    import earlier

    path = earlier.read("s35_same_recipe")
    consistency = earlier.read("s50_consistency_training")
    rows = earlier.training_rows(path, consistency)
    assert [row[2] for row in rows[:3]] == ["21.175", "20.648", "21.162"]
    assert [row[2] for row in rows[4:7]] == ["21.009", "20.244", "20.987"]
    consistency["arms"]["lcdlora_full"]["pick"] = path["arms"]["own_full"]["pick"]
    with pytest.raises(ValueError, match="Wrong reference"):
        earlier.training_rows(path, consistency)


def test_study_sources_and_order(monkeypatch):
    monkeypatch.syspath_prepend(str(WORKSHOP))
    import study_index

    text = study_index.INDEX.read_text()
    rows = study_index.rows(text)
    lines = text.splitlines()
    for invalid in (lines[:-1], [*lines, lines[-1]], [lines[0], *reversed(lines[1:])]):
        with pytest.raises(ValueError, match="exactly once"):
            study_index.rows("\n".join(invalid))
    with pytest.raises(ValueError, match="primary source for S1"):
        study_index.rows(text.replace(rows[0]["sources"], rows[1]["sources"], 1))
    with pytest.raises(ValueError, match="Unknown source path"):
        study_index.rows(text.replace(rows[0]["sources"], rows[0]["sources"] + ";/tmp/results", 1))


def test_directions_against_direct_projection(monkeypatch):
    monkeypatch.syspath_prepend(str(WORKSHOP))
    import directions

    x = np.random.default_rng(321).normal(size=(4, 23))
    expected = []
    for t in range(4):
        axis = np.linalg.svd(np.delete(x, t, axis=0), full_matrices=False)[2][0]
        expected.append((axis @ x[t]) ** 2 / (x[t] @ x[t]))
    np.testing.assert_allclose(directions.retained(x @ x.T), expected, atol=1e-12)
    with pytest.raises(ValueError, match="unique"):
        directions.retained(np.eye(4))
    with pytest.raises(ValueError, match="Invalid"):
        directions.retained(-np.eye(4))
    original = directions.CSV.read_text()
    with pytest.raises(ValueError, match="Incomplete"):
        directions.summarize(original[: original.rfind("\n", 0, -1)])


def test_pair_design_and_distances(monkeypatch):
    monkeypatch.syspath_prepend(str(WORKSHOP))
    import paired

    text = paired.CSV.read_text()
    lines = text.splitlines()
    shuffled = "\n".join([lines[0], *reversed(lines[1:])])
    results = paired.summarize(shuffled)
    for host, above, change in (("stepx4", 41, 0.024214), ("turbo4", 0, -0.276024)):
        points = paired.paired_distances(shuffled, "native", host)
        assert sum(y > x for x, y in points) == above
        assert results["native", host][1][0] == pytest.approx(change, abs=1e-6)
    with pytest.raises(ValueError, match="Incomplete"):
        paired.summarize("\n".join(lines[:-1]))
    with pytest.raises(ValueError, match="Duplicate"):
        paired.summarize(text + lines[-1])


def test_anonymous_archives_and_standalone_checks(tmp_path):
    first = run(WORKSHOP, "package.py", "--out", tmp_path)
    assert first == run(WORKSHOP, "package.py", "--out", tmp_path)
    with ZipFile(io.BytesIO((tmp_path / "overleaf.zip").read_bytes())) as src:
        assert {"main.tex", "appendix.tex", "short.tex", "icml2027.sty"} <= set(src.namelist())
        assert "preprint.tex" not in src.namelist()
        assert {"earlier.tex", "studies.tex", "figures/removal.pdf"} <= set(src.namelist())
        assert len([k for k in src.namelist() if k.endswith(".png")]) == 14
    folder = tmp_path / "supplement"
    with ZipFile(tmp_path / "supplement.zip") as evidence:
        assert "reports/s67/native/manifest.json" in evidence.namelist()
        evidence.extractall(folder)
    guide = (folder / "EVIDENCE.md").read_text()
    records = list(csv.DictReader((folder / "data/studies.csv").read_text().splitlines()))
    assert [int(row["study"]) for row in records] == list(range(1, 68))
    for row in records:
        for report in row["sources"].split(";"):
            assert (folder / report).is_file()
            assert f"]({report})" in guide
    for file, option in [
        ("earlier.py", "--check"),
        ("paired.py", "--check"),
        ("calibration.py", "--csv-only"),
        ("directions.py", "--check"),
    ]:
        assert run(folder, file, option) == run(WORKSHOP, file, "--check")
    (folder / "data/pairs.csv").write_bytes(b"altered")
    with pytest.raises(subprocess.CalledProcessError):
        run(folder, "paired.py", "--check")
