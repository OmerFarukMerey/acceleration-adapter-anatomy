"""S68 offline scene, historical disjointness and crossed-design checks."""

from collections import Counter
from itertools import combinations
import json
from pathlib import Path

import pytest

STUDY = Path(__file__).parents[1] / "scripts/study"


@pytest.fixture
def m(monkeypatch):
    monkeypatch.syspath_prepend(str(STUDY))
    monkeypatch.syspath_prepend(str(STUDY / "s68"))
    import s68_manifest

    return s68_manifest


def test_fresh_scene_grid_and_detector_queries(m):
    from s64_metrics import _requests, query_count

    plan = m.make_manifest()
    m.validate(json.loads(json.dumps(plan)))
    cases = plan["cases"]
    assert len(cases) == len({r["id"] for r in cases}) == 1024
    assert len({r["cluster"] for r in cases}) == len({r["family"] for r in cases}) == 128
    assert len({r["target"] for r in cases}) == 256
    assert len({r["template"] for r in cases}) == 128 + 16
    targets = [r for r in cases if r["host"] == "stepx4" and r["seed"] == 0]
    assert Counter(r["task"] for r in targets) == {
        "color": 128,
        "count": 64,
        "spatial": 32,
        "unrelated": 32,
    }
    colors = [r for r in targets if r["task"] == "color"]
    assert {frozenset([r["target_attribute"], r["donor_attribute"]]) for r in colors} == {
        frozenset(pair) for pair in combinations(m.old.COLORS, 2)
    }
    for field in ("target_attribute", "donor_attribute", "foil"):
        assert Counter(r[field] for r in colors) == dict.fromkeys(m.old.COLORS, 16)
    assert len({(r["object"], r["target_attribute"]) for r in colors}) == 128
    for obj in {r["object"] for r in colors}:
        assert (
            len(
                {
                    r[key]
                    for r in colors
                    if r["object"] == obj
                    for key in ("target_attribute", "foil")
                }
            )
            == 6
        )
    assert len({r["object"] for r in targets if r["task"] == "count"}) == 32
    for task, values, n in (("count", m.old.COUNTS, 16), ("spatial", m.old.SPATIAL, 8)):
        assert Counter(
            r["target_attribute"] for r in targets if r["task"] == task
        ) == dict.fromkeys(values, n)
    for r in targets:
        if r["task"] == "unrelated":
            continue
        a, b = r["target_attribute"], r["donor_attribute"]
        meta = dict(_requests(r))[a]
        assert meta["include"][-1]["class"] == r["object"]
        assert meta["prompt"] == r["target"]
        if r["task"] == "color":
            assert r["foil"] not in (a, b)
            assert r["target"].replace(f" {a} ", f" {b} ") == r["partner"]
        elif r["task"] == "count":
            assert m.WORDS[a] in r["target"].lower().split()
            assert meta["exclude"][0]["count"] == int(a) + 1
        else:
            assert r["reference"] in r["target"] and a in r["target"]
            assert meta["include"][0]["class"] == r["reference"]
    assert query_count([dict(r, arm="AN") for r in cases]) == 1280 * 2


def test_reuse_only_across_hosts_directions_and_arms(m):
    seen_prompts, seen_seeds, seen_ids = set(), set(), set()
    for split, count in (("confirmation", 128), ("qa", 4), ("synthetic", 4)):
        manifest = m.make_manifest(split, m.HOSTS)
        m.validate(manifest)
        grid = {(r["host"], r["pair"], r["direction"], r["seed"]): r for r in manifest["cases"]}
        assert len(grid) == count * 4 * len(m.HOSTS)
        for host in m.HOSTS:
            reduced = m.make_manifest(split, [host])
            assert reduced["cases"] == [r for r in manifest["cases"] if r["host"] == host]
        for (h, p, d, s), r in grid.items():
            assert (
                r["stream"] == grid["stepx4", p, d, s]["stream"] == grid[h, p, d ^ 1, s]["stream"]
            )
            assert r["partner"] == grid[h, p, d ^ 1, s]["target"]
            assert r["alternate"] == grid[h, p, d, s ^ 1]["stream"] != r["stream"]
            assert r["cluster"] == p
        for key, seen, size in (
            ("target", seen_prompts, 2),
            ("rng_id", seen_ids, 2),
            ("stream", seen_seeds, 4),
        ):
            items = (
                {r[key] for r in grid.values()}
                if key != "stream"
                else {seed for r in grid.values() for seed in r["stream"].values()}
            )
            assert len(items) == size * count
            assert items.isdisjoint(seen)
            seen.update(items)
    calibration = m.calibration()
    assert len(calibration) == 32
    assert seen_prompts.isdisjoint(x["target"] for x in calibration)
    assert seen_seeds.isdisjoint(v for item in calibration for v in item["stream"].values())
    assert m.digest(calibration) == m.read(m.S67 / "models/stepx4.json")["model"]["calibration"]
    reserved = m.old.make_manifest("confirmation", hosts=["lcm"])
    assert seen_prompts.isdisjoint(r["target"] for r in reserved["cases"])
    assert seen_seeds.isdisjoint(v for r in reserved["cases"] for v in r["stream"].values())


@pytest.mark.parametrize(
    "edit",
    [
        lambda a: a.pop(),
        lambda a: a.append(a[0]),
        lambda a: a[0].update(target=a[-1]["target"]),
        lambda a: a[0].update(template="different frame"),
        lambda a: a[0].pop("target_attribute"),
        lambda a: a[0]["stream"].update(latent=float(a[0]["stream"]["latent"])),
        lambda a: a[0].update(stream=a[1]["stream"]),
        lambda a: a[0].update(direction=False),
        lambda a: a[0].update(family=a[-1]["family"]),
    ],
)
def test_incomplete_or_mutated_manifest_is_rejected(m, edit):
    plan = m.make_manifest("qa")
    edit(plan["cases"])
    with pytest.raises(ValueError):
        m.validate(plan)


def test_screen_paraphrases_and_low32_collisions(m):
    plan = m.make_manifest(hosts=["stepx4"])
    index = m._Screen([plan])
    first = plan["cases"][0]
    with pytest.raises(ValueError, match="near-duplicate"):
        index.check_text(
            "At the canal towpath a blue bike is leaning against the sluice gate.", "old"
        )
    with pytest.raises(ValueError, match="near-duplicate"):
        index.check_text(first["partner"], "reserved")
    with pytest.raises(ValueError, match="RNG"):
        index.check_stream([first["stream"]["latent"] + 2**32])
    with pytest.raises(ValueError, match="collision"):
        index.check_prior(plan)


def test_screen_receipt_is_bound_and_fail_closed(m, tmp_path, monkeypatch):
    plan = m.make_manifest(hosts=["stepx4"])
    proof = m.disjointness(plan, strict=True)
    assert proof["complete"] and proof["screening"] == m.digest(m.read(m.HISTORY))
    assert proof["screening"] == m.disjointness(m.make_manifest(), strict=True)["screening"]
    with pytest.raises(ValueError, match="missing"):
        m.disjointness(plan, tmp_path, strict=True)
    receipt = tmp_path / "screen.json"
    bad = dict(m.read(m.HISTORY), collisions=1)
    receipt.write_bytes(m.canon(bad) + b"\n")
    monkeypatch.setattr(m, "HISTORY", receipt)
    with pytest.raises(ValueError, match="receipt"):
        m.disjointness(plan, strict=True)


def test_full_screen_rejects_changed_local_inputs(m, tmp_path):
    for source in m.SOURCES:
        path = tmp_path / source
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}")
    with pytest.raises(ValueError, match="Historical source"):
        m.disjointness(m.make_manifest(), tmp_path, strict=True)


@pytest.mark.parametrize(
    "split,hosts",
    [
        ("pilot", ("stepx4",)),
        ("confirmation", ()),
        ("qa", ("stepx4", "stepx4")),
        ("qa", ("stepx",)),
    ],
)
def test_invalid_design(m, split, hosts):
    with pytest.raises(ValueError):
        m.make_manifest(split, hosts)
