"""Reproduce the workshop analysis and verify the anonymous review materials."""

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
        assert len([k for k in src.namelist() if k.endswith(".png")]) == 10
    folder = tmp_path / "supplement"
    with ZipFile(tmp_path / "supplement.zip") as evidence:
        assert "reports/s67/native/manifest.json" in evidence.namelist()
        evidence.extractall(folder)
    for file, option in [
        ("paired.py", "--check"),
        ("calibration.py", "--csv-only"),
        ("directions.py", "--check"),
    ]:
        assert run(folder, file, option) == run(WORKSHOP, file, "--check")
    (folder / "data/pairs.csv").write_bytes(b"altered")
    with pytest.raises(subprocess.CalledProcessError):
        run(folder, "paired.py", "--check")
