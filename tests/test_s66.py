"""Budget and selection logic, without model access."""

from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/study"))
from s63_plan import DEV, digest, publish, read, sha  # noqa: E402
from s63_run import lock_contents  # noqa: E402
from s64_manifest import make_manifest  # noqa: E402
from s64_metrics import detector_versions  # noqa: E402
from s66 import CELLS, ALL, choose, learn, stage_policy  # noqa: E402
from s66_compact import sizes, toy_catalog  # noqa: E402


def test_choose_against_complete_feasible_set():
    sizes_by_mask = sizes(toy_catalog("lcm"))
    utility = [0.5, -0.6, 0.3, 0, 0.2, 0.05, 0.1, 0.13, -1, 0, 0.05, 0.1]
    chosen, controls, cap = choose(sizes_by_mask, utility, ["self_attn_0"], 0.5)
    assert not chosen & 1 and all(sizes_by_mask[m] <= cap for m in [chosen, *controls])
    assert len(set([chosen, *controls])) == 4
    assert (chosen, controls, cap) == choose(sizes_by_mask, utility, ["self_attn_0"], 0.5)

    def gain(m):
        return sum(v for i, v in enumerate(utility) if m >> i & 1)

    assert gain(chosen) == pytest.approx(
        max(gain(m) for m in range(ALL + 1) if sizes_by_mask[m] <= cap and not m & 1)
    )
    assert choose(sizes_by_mask, [-1] * 12, [], 0.5)[0] == 0
    with pytest.raises(ValueError, match="no feasible"):
        choose(sizes_by_mask, utility, [], 0.00001)


def test_development_only(tmp_path):
    obs = [dict(arm=cell, host=h, empty=False, recovery=0.1) for cell in CELLS for h in DEV]
    args = ([0.25, 0.5], 0.5, "src", "config", "analysis", "table", "receipt", True)
    assert learn(obs, *args) == learn(obs[::-1], *args)
    for bad in (obs[:-1], obs + [dict(obs[0], host="tcd")]):
        with pytest.raises(ValueError):
            learn(bad, *args)


def test_freeze_binds_development_and_evaluator(tmp_path):
    # Fabricate only small metadata fixtures isolated under pytest's temporary path.
    a = SimpleNamespace(
        toy=False,
        root=tmp_path,
        amendments=tmp_path / "notes",
        split="confirmation",
        evaluator=tmp_path / "fixture.py",
        weights=tmp_path / "det",
        audit_n=100,
    )
    a.evaluator.write_text("# detector fixture")
    a.weights.mkdir()
    w = a.weights / "fixture.pth"
    w.write_text("version1")
    a.amendments.write_text("no changes")
    root = tmp_path / "s63-67/real"
    pilot = make_manifest("pilot", 8)
    confirm = make_manifest("confirmation", 8)
    conf = dict(analysis=dict(audit_n=100))
    publish(root / "pilot/manifest.json", pilot)
    for stage, arms in (("s63", 7), ("s65", 12)):
        folder = root / "pilot" / stage
        proposal = dict(manifest=digest(pilot), config=conf, stage=stage)
        publish(folder / "run.json", proposal)
        n = arms * len(pilot["cases"])
        publish(
            folder / "detector/manifest.json",
            dict(images=n * 7 // 8, detector=detector_versions(a.evaluator, a.weights)),
        )
        publish(
            folder / "analysis/complete.json",
            dict(
                run=digest(proposal),
                synthetic=False,
                records=n,
                eligible=n * 7 // 8,
                coverage=n * 7 // 8,
            ),
        )
    folder = root / "pilot/s65/analysis"
    rows = [dict(arm=c, host=h, empty=False, recovery=0.1) for c in CELLS for h in DEV]
    publish(folder / "summary.json", dict(estimates=rows))
    rule = learn(
        rows,
        [0.25, 0.5, 0.75],
        0.5,
        digest(pilot),
        digest(conf),
        "analysis",
        sha(folder / "summary.json"),
        sha(folder / "complete.json"),
        False,
    )
    publish(root / "rule.json", rule)
    lock = lock_contents(a, confirm, conf)
    assert lock["policy"] == digest(rule)
    stage = SimpleNamespace(root=root, conf=conf, stage="s66", lock=digest(lock), toy=False)
    assert len(stage_policy(stage)["arms"]) == 5
    stage.lock = None
    assert len(stage_policy(stage)["arms"]) == 15
    a.amendments.write_text("changed")
    assert digest(lock_contents(a, confirm, conf)) != digest(lock)
    w.write_text("changed")
    with pytest.raises(ValueError, match="provenance"):
        lock_contents(a, confirm, conf)
    broken = read(root / "rule.json")
    broken["utility"][0] = 0.7
    publish(root / "rule.json", broken, replace=True)
    with pytest.raises(ValueError, match="inconsistent"):
        stage_policy(stage)


def test_refuse_synthetic_or_stale_reference_detector(tmp_path, monkeypatch):
    import s64_metrics
    from s66 import report

    refs = SimpleNamespace(path=tmp_path, records=lambda: [], binding=lambda rows: ([], {"run": "current"}))
    study = SimpleNamespace(toy=False, refs=refs, args=SimpleNamespace(evaluator=None, weights=None))
    folder = tmp_path / "analysis"
    config = tmp_path / "detector/manifest.json"
    publish(config, dict(detector={"toy": True}))
    with pytest.raises(ValueError, match="synthetic reference"):
        report(study, [], folder)
    publish(config, dict(detector={}), replace=True)
    publish(folder / "complete.json", dict(run="stale"))
    monkeypatch.setattr(s64_metrics, "import_detector", lambda *a, **kw: [])
    with pytest.raises(ValueError, match="stale reference"):
        report(study, [], folder)
