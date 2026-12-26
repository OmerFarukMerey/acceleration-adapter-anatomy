"""Offline S64 checks. No tokenizer assets or model imports required."""

from collections import Counter
import json
from pathlib import Path
import re

import pytest


@pytest.fixture
def m(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts/study"))
    import s64_manifest

    return s64_manifest


@pytest.mark.parametrize(
    "split,n,seeds,hosts",
    [
        ("pilot", 64, 2, ["lcm", "hyper4", "flash"]),
        ("confirmation", 256, 4, ["lcm", "hyper4", "flash", "tcd", "pcm"]),
    ],
)
def test_full_crossing_and_balanced_roles(m, split, n, seeds, hosts):
    plan = m.make_manifest(split)
    m.validate(json.loads(json.dumps(plan)))
    cases = plan["cases"]
    assert plan["hosts"] == hosts
    assert plan["pairs"] == n and plan["seeds"] == seeds
    assert len(cases) == len({row["id"] for row in cases}) == 2 * seeds * n * len(hosts)
    assert all(re.fullmatch("[a-z0-9_-]+", row["id"]) for row in cases)
    assert len({row["cluster"] for row in cases}) == n
    assert len({row["family"] for row in cases}) == n
    assert len({row["target"] for row in cases}) == len({row["prompt_id"] for row in cases}) == 2 * n
    assert len({row["sample_id"] for row in cases}) == 2 * seeds * n
    rows = [r for r in cases if r["host"] == hosts[0] and not r["seed"] and not r["direction"]]
    assert len({r["pair"] for r in rows}) == n
    assert Counter(r["task"] for r in rows) == {
        "color": n // 2,
        "count": n // 4,
        "spatial": n // 8,
        "unrelated": n // 8,
    }
    colors = [r for r in rows if r["task"] == "color"]
    for field in ("target_attribute", "donor_attribute", "foil"):
        assert Counter(r[field] for r in colors) == dict.fromkeys(m.COLORS, n // 16)
    for row in rows:
        a, b = row["target_attribute"], row["donor_attribute"]
        assert a and b and a != b and row["object"] in row["target"]
        if row["task"] == "color":
            assert len({a, b, row["foil"]}) == 3
            assert row["target"].replace(f" {a} ", f" {b} ") == row["partner"]
        elif row["task"] == "count":
            assert {a, b} <= set("1234")
        elif row["task"] == "spatial":
            assert row["reference"] and row["reference"] != row["object"]
            assert row["reference"] in row["target"]
            assert {a, b} in ({"left of", "right of"}, {"above", "below"})
        else:
            assert a == row["object"] and b in row["partner"]


def test_independent_text_and_stream_axes(m):
    plan = m.make_manifest("confirmation", pairs=8)
    assert plan["seed_map"] == [1, 0, 3, 2]
    rows = {(r["host"], r["pair"], r["direction"], r["seed"]): r for r in plan["cases"]}
    streams = {}
    for (host, pair, direction, seed), row in rows.items():
        reverse = rows[host, pair, direction ^ 1, seed]
        alt = rows[host, pair, direction, seed ^ 1]
        assert row["stream"] == reverse["stream"] == rows["lcm", pair, direction, seed]["stream"]
        assert row["stream"] == streams.setdefault(row["rng_id"], row["stream"])
        assert row["alternate"] == alt["stream"] and row["alternate_rng_id"] == alt["rng_id"]
        assert alt["alternate"] == row["stream"] and alt["target"] == row["target"]
        assert reverse["target"] == row["partner"] and reverse["prompt_id"] == row["partner_id"]
        assert reverse["target_attribute"] == row["donor_attribute"]
        assert reverse["foil"] == row["foil"]
    assert len(streams) == 8 * 4
    seeds = [s for r in streams.values() for s in r.values()]
    assert all(0 <= seed < 2**32 for seed in seeds)
    assert len({seed % 2**32 for seed in seeds}) == 2 * len(streams)
    # Reducing the design cannot resample cases or change random streams.
    small = m.make_manifest("confirmation", pairs=8, seeds=2, hosts=["flash"])
    assert small["cases"] == [row for row in plan["cases"] if row["host"] == "flash" and row["seed"] < 2]


def test_scene_disjointness_and_excluded_example(m):
    plans = [m.make_manifest(split, hosts=["lcm"]) for split in m.DEFAULTS]
    m.validate_splits(*plans)
    scenes, streams, captions = set(), set(), set()
    for plan in plans:
        rows = plan["cases"]
        sets = (
            {part for r in rows for part in r["family"].split(" / ")},
            {seed for r in rows for seed in r["stream"].values()},
            {r["target"] for r in rows},
        )
        for used, current in zip((scenes, streams, captions), sets):
            assert used.isdisjoint(current)
            used.update(current)
    with pytest.raises(ValueError):
        m.validate_splits(plans[0], plans[0])
    bus = m.make_manifest("pilot", pairs=8)["cases"][0]
    assert "red bus" in bus["target"] and "blue bus" in bus["partner"]
    diag = m.diagnostic()
    assert diag["excluded_from_evaluation"] and diag["host"] == "hyper4"
    assert [r["image_id"] for r in diag["items"]] == [355817, 371861]
    assert not captions.intersection(r["prompt"] for r in diag["items"])


def test_inventory_and_stable_prefix(m):
    all_plans = []
    for split in m.DEFAULTS:
        cap = m.max_pairs(split)
        plan = m.make_manifest(split, pairs=cap, hosts=["lcm"])
        with pytest.raises(ValueError):
            m.make_manifest(split, pairs=cap + 8, hosts=["lcm"])
        first = m.make_manifest(split, pairs=8, hosts=["lcm"])
        assert first["cases"] == plan["cases"][: len(first["cases"])]
        all_plans.append(plan)
    m.validate_splits(*all_plans)


@pytest.mark.parametrize(
    "mutation",
    [
        lambda x: x["cases"].pop(),
        lambda x: x["seed_map"].reverse(),
        lambda x: x["cases"][0].pop("donor_attribute"),
        lambda x: x["cases"][0].update(foil=x["cases"][0]["target_attribute"]),
        lambda x: x["cases"][0].update(stream=x["cases"][1]["stream"]),
        lambda x: x["cases"][0].update(alternate=x["cases"][0]["stream"]),
        lambda x: x["cases"][0]["alternate"].update(latent=float(x["cases"][0]["alternate"]["latent"])),
        lambda x: x["cases"][0].update(family=x["cases"][-1]["family"]),
        lambda x: x["cases"][0].update(target=x["cases"][-1]["partner"], partner=x["cases"][-1]["target"]),
        lambda x: x["cases"].__setitem__(0, x["cases"][1]),
    ],
)
def test_reject_edited_or_incomplete_grid(m, mutation):
    manifest = m.make_manifest("sanity")
    mutation(manifest)
    with pytest.raises(ValueError):
        m.validate(manifest)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"pairs": 0},
        {"pairs": 9},
        {"seeds": 1},
        {"seeds": 3},
        {"hosts": []},
        {"hosts": ["bad"]},
        {"hosts": ["lcm", "lcm"]},
    ],
)
def test_bad_parameters(m, kwargs):
    with pytest.raises(ValueError):
        m.make_manifest("pilot", **kwargs)


def test_native_padding_and_truncation_path(m):
    class Tokens:
        model_max_length = 77

        def __call__(self, text, *, truncation, padding, max_length=None):
            ids = [0, *text.encode(), 1]
            if truncation:
                assert padding == "max_length" and max_length == self.model_max_length
                ids = (ids + [1] * max_length)[:max_length]
            return {"input_ids": ids}

    tokenizer = Tokens()
    manifest = m.make_manifest("sanity")
    m.validate(manifest, tokenizer)
    tokenizer.model_max_length = 8
    with pytest.raises(ValueError, match="truncation"):
        m.validate(manifest, tokenizer)
