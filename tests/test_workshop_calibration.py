"""S67 workshop diagnostics use only the published compact records."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest

path = Path(__file__).resolve().parents[1] / "paper/workshop/calibration.py"
spec = spec_from_file_location("workshop_calibration", path)
calibration = module_from_spec(spec)
spec.loader.exec_module(calibration)


def test_offline_calibration():
    stats = calibration.summary()
    stepx = stats["native", "stepx4"]
    assert stepx["site_steps"] == 391 * 4
    assert stepx["bytes_per_alternative"] == 19_833_856
    assert stepx["median"] == pytest.approx(0.26897979575)
    assert stepx["ratio_of_sums"] == pytest.approx(0.59514469363)
    for setting, expected in (("native", 0.99844675851), ("matched-stepx", 0.99883872958)):
        turbo = stats[setting, "turbo4"]
        assert turbo["site_steps"] == 320 * 4
        assert turbo["bytes_per_alternative"] == 18_064_384
        assert turbo["median"] == pytest.approx(expected)


def test_reject_incomplete_duplicate_or_changed_data():
    text = calibration.CSV.read_text()
    header, row, rest = text.split("\n", 2)
    with pytest.raises(ValueError, match="Incomplete"):
        calibration.summarize(header + "\n" + rest)
    with pytest.raises(ValueError, match="Invalid"):
        calibration.summarize(text + row + "\n")
    with pytest.raises(ValueError, match="digest mismatch"):
        calibration.summarize(text.replace("context_embedder", "wrong_site"))
    with pytest.raises(ValueError, match="Invalid"):
        calibration.summarize(text.replace(row, row.rsplit(",", 1)[0] + ",nan"))


def test_reject_wrong_run(monkeypatch):
    monkeypatch.setitem(calibration.RUNS, "native", "unrelated")
    with pytest.raises(ValueError, match="Unverified"):
        calibration.summary()
