"""CPU checks for S68 pair inference. No response or human review is fabricated."""

from __future__ import annotations

import csv
from itertools import product
import json
from pathlib import Path

import numpy as np
import pytest

STUDY = Path(__file__).parents[1] / "scripts/study"


@pytest.fixture
def stats(monkeypatch):
    monkeypatch.syspath_prepend(str(STUDY))
    monkeypatch.syspath_prepend(str(STUDY / "s68"))
    import s68_stats

    return s68_stats


def _fixture(stats, hosts=("stepx4", "turbo4"), n=8):
    tasks = ["color"] * 4 + ["count"] * 2 + ["spatial", "unrelated"]
    arms = stats.LEARNED if hosts == ("stepx_learned",) else stats.ARMS
    cases, rows = [], []
    for p, h, d, s in product(range(n), hosts, range(2), range(2)):
        pair = f"synthetic-{p:03d}"
        task = tasks[p % 8]
        cid = f"{h}-{pair}-{d}-{s}"
        cases.append(
            dict(
                id=cid,
                host=h,
                pair=pair,
                task=task,
                direction=d,
                seed=s,
                cluster=pair,
                family=pair,
                target=f"synthetic {p}/{d}",
                stream={"latent": 2 * p + s},
            )
        )
        # Matched, large shared offsets cancel. Arm differences remain clustered by pair.
        changes = dict(
            B=-3,
            F=0,
            WL=-2,
            WF=-7,
            M=-1,
            AL=2,
            AF=3,
            R=4,
            WN=0,
            AN=(1 if h == "stepx4" else -1) * (p + 2 * d + 0.5 * s),
        )
        for a in arms:
            if task == "unrelated":
                label = None
            elif a == "F":
                label = "target" if not d else "missing"
            elif a == "WN":
                label = "target" if not s else "ambiguous"
            else:
                label = "target"
            rows.append(
                dict(
                    case_id=cid,
                    host=h,
                    arm=a,
                    synthetic=True,
                    pick=10 * p + s + 100 * d + changes[a],
                    label=label,
                    dino={"F": 0.0, "AN": 0.2, "WN": 0.7}.get(a, 1.1),
                    diversity=0.1 + d / 5 if a == "F" else 0.4,
                )
            )
    return dict(split="synthetic", hosts=list(hosts), cases=cases, pairs=n, seeds=2), rows


def _sum(stats, manifest, rows):
    return stats.summarize(manifest, manifest["hosts"], rows, synthetic=True)


def test_scene_bootstrap_and_contrasts(stats):
    m, rows = _fixture(stats)
    result = _sum(stats, m, rows)
    assert result == json.loads(json.dumps(result, allow_nan=False))
    assert result["complete"] and result["synthetic"] and result["primary"] is None
    assert "No empirical estimates" in stats.report(result)
    m["cases"].reverse()
    assert _sum(stats, m, rows[::-1])["by_host"] == result["by_host"]
    assert _sum(stats, m, rows)["by_host"] == result["by_host"]

    # Independent reference using the four stratified draws, with exactly one
    # weight per pair even though each pair contributes four image-level gaps.
    rng = np.random.default_rng(68001)
    draws = np.zeros(10_000)
    for ids in [range(4), range(4, 6), range(6, 7), range(7, 8)]:
        n = len(ids)
        counts = rng.multinomial(n, [1 / n] * n, 10_000)
        draws += counts @ (np.array(ids) + 1.25) / 8
    all_tasks = result["by_host"]["stepx4"]["all"]
    estimates = all_tasks["estimates"]
    primary = estimates["AN_minus_WN"]["pick"]
    assert primary["mean"] == 4.75
    assert (primary["low"], primary["high"]) == pytest.approx(np.quantile(draws, [0.025, 0.975]))
    assert primary["se"] == pytest.approx(draws.std(ddof=1))
    turbo = result["by_host"]["turbo4"]["all"]["estimates"]["AN_minus_WN"]["pick"]
    assert turbo["low"] == pytest.approx(-primary["high"])
    assert turbo["high"] == pytest.approx(-primary["low"])
    assert estimates["WF_minus_M"]["pick"]["mean"] == -6
    assert estimates["WL_minus_F"]["pick"]["mean"] == -2
    assert estimates["interaction"]["pick"]["mean"] == -4
    assert estimates["R_minus_WL"]["pick"]["mean"] == 6
    assert estimates["R_minus_M"]["pick"]["mean"] == 5
    assert estimates["AN_minus_WN"]["dino"]["mean"] == pytest.approx(-0.5)
    assert estimates["AN"]["dino_minus_F_diversity"]["mean"] == pytest.approx(0)
    assert all_tasks["F_between_seed"]["mean"] == pytest.approx(0.2)
    assert estimates["AN"]["diversity"]["mean"] == pytest.approx(0.4)


def test_exploratory_an_minus_m_uses_same_whole_pair_draws(stats):
    manifest, rows = _fixture(stats)
    cases = {c["id"]: c for c in manifest["cases"]}
    for r in rows:
        case = cases[r["case_id"]]
        p = int(case["pair"].removeprefix("synthetic-"))
        if r["arm"] == "M":
            r.update(dino=0.3 + 0.1 * p, diversity=0.5 + 0.05 * p)
            if p in (0, 4, 6):
                r["label"] = "missing"
        if r["arm"] == "AN" and p == 1 and case["direction"] == 1:
            r["label"] = "ambiguous"

    result = _sum(stats, manifest, rows)
    assert stats.PRIMARY == "AN_minus_WN"
    assert result["primary"] is None and result["bootstrap"]["draws"] == 10_000
    rng = np.random.default_rng(68001)
    counts = np.hstack([rng.multinomial(n, [1 / n] * n, 10_000) for n in (4, 2, 1, 1)])
    ids = np.arange(8)
    for host, sign in (("stepx4", 1), ("turbo4", -1)):
        panels = result["by_host"][host]
        changes = panels["all"]["estimates"]["AN_minus_M"]
        for metric, differences in {
            "pick": 1 + sign * (ids + 1.25),
            "dino": -0.1 - 0.1 * ids,
            "diversity": -0.1 - 0.05 * ids,
            # Unrelated scenes never enter semantic denominators.
            "target": np.array([1, -0.5, 0, 0, 1, 0, 1]),
        }.items():
            n = len(differences)
            draws = counts[:, :n] @ differences / n
            low, high = np.quantile(draws, [0.025, 0.975])
            assert changes[metric] == pytest.approx(
                dict(mean=differences.mean(), low=low, high=high, se=draws.std(ddof=1))
            )
        assert "target" not in panels["unrelated"]["estimates"]["AN_minus_M"]
        assert panels["color"]["estimates"]["AN_minus_M"]["target"]["mean"] == 0.125
        flips = panels["all"]["transitions"]["AN_minus_M"]
        assert flips["images"] == 28
        assert flips["counts"]["failure_to_success"] == 12
        assert flips["counts"]["success_to_failure"] == 2
        table = "\n".join(stats._panel_table(panels["all"], stats.ARMS))
        assert "| AN − M |" in table
        assert (
            "From M to AN, 2/28 (7.14%) lost a target hit and 12/28 (42.86%) gained one." in table
        )


def test_semantic_failures_and_coverage(stats):
    manifest, rows = _fixture(stats, ("stepx4",))
    result = _sum(stats, manifest, rows)
    by_task = result["by_host"]["stepx4"]
    assert by_task["all"]["eligible_per_arm"] == 28
    assert by_task["unrelated"]["eligible_per_arm"] == 0
    assert "target" not in by_task["unrelated"]["estimates"]["F"]
    color = by_task["color"]
    assert color["eligible_per_arm"] == 16
    assert color["labels"]["F"]["counts"]["missing"] == 8
    assert color["labels"]["WN"]["counts"]["ambiguous"] == 8
    assert color["estimates"]["WN_minus_F"]["target"]["mean"] == 0
    flips = color["transitions"]["WN_minus_F"]
    assert flips["counts"]["failure_to_success"] == 4
    assert flips["counts"]["success_to_failure"] == 4
    assert sum(flips["counts"].values()) == flips["images"] == 16
    assert flips["rates"]["success_to_failure"] == 0.25
    assert color["transitions"]["AN_minus_WN"]["rates"]["failure_to_success"] == 0.5
    assert "4/16 (25.00%)" in "\n".join(stats._panel_table(color, stats.ARMS))

    rows[0].update(detector_error="timeout", label=None)
    rows[1].update(score_error="failed")
    rows[2]["label"] = None
    incomplete = _sum(stats, manifest, rows[:-1])
    assert not incomplete["complete"] and not incomplete["by_host"]
    coverage = incomplete["coverage"]["stepx4"]
    assert coverage["B"]["detector_errors"] == coverage["F"]["score_errors"] == 1
    assert coverage["M"]["pending_labels"] == coverage["R"]["absent"] == 1
    assert set(coverage) == set(stats.ARMS)
    assert "withheld" in stats.report(incomplete)


@pytest.mark.parametrize(
    "change",
    [
        {"pick": float("inf")},
        {"diversity": -0.1},
        {"dino": float("nan")},
        {"direction": 1},
        {"label": "fabricated"},
        {"synthetic": False},
        {"arm": "fake"},
    ],
)
def test_invalid_rows_fail_closed(stats, change):
    manifest, rows = _fixture(stats)
    rows[0].update(change)
    with pytest.raises(ValueError):
        _sum(stats, manifest, rows)


def test_grid_and_mode_guards(stats):
    manifest, rows = _fixture(stats)
    with pytest.raises(ValueError, match="Duplicate"):
        _sum(stats, manifest, [*rows, rows[0]])
    with pytest.raises(ValueError, match="split"):
        stats.summarize(manifest, manifest["hosts"], rows, synthetic=False)
    with pytest.raises(ValueError, match="arm"):
        stats.summarize(manifest, manifest["hosts"], rows, synthetic=True, arms=stats.ARMS[:-1])
    rows[1]["dino"] = 0.123
    with pytest.raises(ValueError, match="dino"):
        _sum(stats, manifest, rows)
    rows[1]["dino"] = 0.0
    rows[1]["diversity"] += 0.1
    with pytest.raises(ValueError, match="Diversity"):
        _sum(stats, manifest, rows)
    manifest["cases"][-1]["stream"] = {"latent": 120}
    with pytest.raises(ValueError, match="unaligned"):
        _sum(stats, manifest, rows)


def test_component_panel_has_no_primary(stats):
    manifest, rows = _fixture(stats, ("stepx_learned",))
    result = stats.summarize(manifest, manifest["hosts"], rows, synthetic=True, arms=stats.LEARNED)
    assert result["complete"] and not result["primary"]
    estimates = result["by_host"]["stepx_learned"]["all"]["estimates"]
    assert "WF_minus_M" in estimates and "AN_minus_WN" not in estimates
    assert "AN_minus_M" not in estimates
    assert "interaction" in estimates


def test_audit_sampling_and_privacy_guards(stats, tmp_path):
    import s68_audit as audit

    manifest, _ = _fixture(stats, ("stepx4",), 128)
    cases = manifest["cases"]
    selected = audit._sample(cases)
    assert audit._sample(cases[::-1]) == selected
    assert len({item["pair"] for item in selected}) == 32
    assert [sum(c["task"] == task for c in selected) for task in stats.TASKS] == [16, 8, 4, 4]
    with pytest.raises(ValueError, match="split"):
        audit.export(
            manifest, ["stepx4"], [], tmp_path / "public", tmp_path / "private", run_id="test"
        )
    with pytest.raises(ValueError, match="outside"):
        audit._roots(tmp_path, tmp_path / "private")
    assert not list(tmp_path.iterdir())


def test_confirmatory_coverage_before_generation(stats):
    from s68_manifest import make_manifest
    from s68_plan import COMPONENT

    m = make_manifest("confirmation", ["stepx4", "turbo4", "turbo4_matched", COMPONENT])
    hosts = m["hosts"][:-1]
    result = stats.summarize(m, hosts, [], synthetic=False, run_id="dry-check")
    assert result["coverage"]["stepx4"]["F"]["planned"] == 512
    assert result["coverage"]["turbo4_matched"]["R"]["absent"] == 512
    assert not result["by_host"] and not result["primary"]
    assert "Incomplete design" in stats.report(result)
    with pytest.raises(ValueError, match="identity"):
        stats.summarize(m, hosts, [], synthetic=False)
    m["cases"][0]["target"] += " changed"
    with pytest.raises(ValueError):
        stats.summarize(m, hosts, [], synthetic=False, run_id="dry-check")


def test_anonymous_packet_blank_sheet_and_key_integrity(stats, tmp_path):
    from PIL import Image
    import s68_audit as audit

    # Exercise file handling with blank responses and a synthetic image only.
    manifest, _ = _fixture(stats, ("stepx4",), 128)
    chosen = audit._sample(manifest["cases"])
    src = tmp_path / "fixture.png"
    Image.new("RGB", (4, 3)).save(src)
    paths = {(c["id"], arm): {"image": str(src)} for c in chosen for arm in ("F", "AN", "WN")}
    public, private = tmp_path / "blind", tmp_path / "private"
    args = (chosen, paths, public, private, "fixture", "fixture")
    assert audit._packet(*args) == audit._packet(*args)
    assert len(list(public.glob("*.png"))) == 96 and not (public / "key.json").exists()
    sheet = public / "template.csv"
    entries = list(csv.DictReader(sheet.read_text().splitlines()))
    assert len(entries) == 32
    assert all(not any(row[q] for q in audit.FIELDS[2:]) for row in entries)
    key = json.loads((private / "key.json").read_text())["key"]
    assert sum(i["A"] == "AN" for i in key["items"]) == 16
    result = audit.analyze(public, private, sheet, run_id="fixture")
    assert not result["complete"] and result["missing"] == 32 and not result["by_task"]
    with pytest.raises(ValueError, match="mismatch"):
        audit.analyze(public, private, sheet, run_id="different")
    duplicate = tmp_path / "duplicate.csv"
    duplicate.write_text(sheet.read_text() + sheet.read_text().splitlines()[1] + "\n")
    with pytest.raises(ValueError, match="Duplicate"):
        audit.analyze(public, private, duplicate, run_id="fixture")
    next(public.glob("*.png")).write_bytes(b"changed")
    with pytest.raises(ValueError, match="Changed audit inputs"):
        audit.analyze(public, private, sheet, run_id="fixture")
