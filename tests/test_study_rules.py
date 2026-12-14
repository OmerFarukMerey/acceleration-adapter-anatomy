"""Offline rules and report tests. All rows and filenames are synthetic."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "study"))
import evaluation_cache as cache  # noqa: E402
import s47_geneval as ge  # noqa: E402
import s52_rules as rules  # noqa: E402


def result(rule):
    outcome, detail, numbers = rule()
    return {"outcome": outcome, "detail": detail, "numbers": numbers}


@pytest.fixture
def scores(monkeypatch):
    data = {}
    monkeypatch.setattr(rules, "get", data.__getitem__)
    return data


def test_s44_short_screen_is_not_an_exclusion(tmp_path, monkeypatch):
    import s44_guidance_outside as guidance

    monkeypatch.setattr(guidance, "FEATS", tmp_path)
    monkeypatch.setattr(guidance, "RESULT", tmp_path / "summary.json")
    key = "pcmn4g3"
    for arm, offset in (("none", 0), ("full", 1), ("const2", 1)):
        np.save(tmp_path / f"{guidance.TAG}_pick__{key}_{arm}.npy", offset * np.linspace(0.95, 1.05, 100))
    guidance.table()
    row = json.loads(guidance.RESULT.read_text())["settings"][key]
    assert row["room"]["counts"] is None
    assert row["room"]["captions"] == 100
    monkeypatch.setattr(sys, "argv", ["script", "--settings", "pcmn4g3=pcm,4,1"])
    with pytest.raises(ValueError, match="new key"):
        guidance.settings()


@pytest.fixture
def guidance(scores):
    settings, means = {}, {}
    for k, (name, steps, scale) in rules.GUIDED_SETTINGS.items():
        arms = {a: {"gain_kept": {"share": s, "lo": s - .05, "hi": s + .05, "gain_in_standard_errors": 15}} for a, s in (("const2", .94), ("nc64", .10))}
        settings[k] = {"adapter": name, "steps": steps, "guidance": scale, "captions": 1000, "room": {"gain": {"mean": .5}, "captions": 200, "counts": True}, "arms": arms}
        means[k] = {"r64": {"read_from": rules.READ_FROM, "moved_per_round": [.006]}}
    scores["s44_guidance_outside"] = {"settings": settings, "means": means}
    scores["s28_factorial"] = {
        "n_captions": 500,
        "training": {k: {"train_captions": n} for k, n in (("g_to_4", 2000), ("u_to_4", 2000), ("g_to_20", 500), ("g_to_4g", 1000))},
        "readings": {
            "fewer steps only, no guidance": {"gain": {"mean": .7}},
            "fewer steps only, guidance outside": {"gain": {"mean": .7}},
            "guidance-only bias moved to 4 steps": {"share": .3, "of": "g_to_4"},
        },
    }
    return settings


def guidance_result():
    panel = {"guidance_outside": result(rules.guidance_outside), "factorial": result(rules.factorial)}
    return rules.guidance(panel, {"mostly guidance": rules.guidance_flag(panel)})["reading"]


def test_guidance_complete_panel_and_pilot(guidance, scores):
    assert rules.guidance_outside()[0] == rules.remainder_guidance_outside()[0] == "holds"
    assert guidance_result() == "small"
    guidance["pcmn4g3"]["arms"]["const2"]["gain_kept"].update(share=.60, lo=.50)
    assert guidance_result() == "mostly guidance"
    guidance["pcmn4g3"]["room"].update(counts=False, gain={"mean": .49})
    assert guidance_result() == "small"
    scores["s28_factorial"]["n_captions"] = 50
    assert guidance_result() == "undetermined"


@pytest.mark.parametrize("missing", ["host", "arm", "wrong_scale", "partial", "pilot", "no_eligible", "weak"])
def test_guidance_flags_do_not_clear_on_partial_evidence(guidance, missing):
    row = guidance["pcmn4g3"]
    if missing == "host":
        del guidance["pcmn4g3"]
    elif missing == "arm":
        row["arms"].clear()
    elif missing == "wrong_scale":
        row["guidance"] = 1
    elif missing == "partial":
        row["room"]["captions"] = 199
    elif missing == "pilot":
        row["captions"] = 200
    elif missing == "weak":
        for arm in row["arms"].values():
            arm["gain_kept"] = None
    else:
        for setting in guidance.values():
            setting["room"].update(counts=False, gain={"mean": .49})
    assert guidance_result() == "undetermined"
    assert rules.guidance_outside()[0] in rules.UNDECIDED
    assert rules.remainder_guidance_outside()[0] in rules.UNDECIDED


def test_geneval_layout_checks_manifest_and_tracks_actual_pairs(tmp_path, monkeypatch):
    prompts = tmp_path / "prompts.jsonl"
    rows = [{"prompt": p} for p in ("a", "b")]
    prompts.write_text("\n".join(map(json.dumps, rows)))
    monkeypatch.setattr(ge, "STUDY", tmp_path)
    monkeypatch.setattr(ge, "PROMPTS", prompts)
    monkeypatch.setattr(ge, "OUT", tmp_path / "judgments")
    monkeypatch.setattr(ge, "RESULT", tmp_path / "summary.json")
    monkeypatch.setattr(ge, "RESAMPLES", 5)
    for seed in (0, 1):
        root = tmp_path / f"quality_geneval_s{seed}"
        root.mkdir()
        items = [{"caption": r["prompt"], "image_id": i} for i, r in enumerate(rows)]
        data = cache.identity(cache.evaluation_items(items, seed))
        (root / "manifest.json").write_text(json.dumps({"tag": f"geneval_s{seed}", **data}))
        for arm in ("lcm_full", "lcm_const2"):
            (root / arm).mkdir()
            for i in range(2):
                (root / arm / f"{i:05d}.png").touch()
    ge.layout()
    for folder in ge.OUT.iterdir():
        lines = [json.dumps({"filename": str(p), "tag": "test", "correct": True}) for p in folder.glob("*/samples/*.png")]
        (folder / "results.jsonl").write_text("\n".join(lines))
    ge.table()
    row = json.loads(ge.RESULT.read_text())["arms"]["lcm_const2"]
    assert row["prompts_with_full"] == 2
    assert row["seed_ids_with_full"] == ["0000", "0001"]
    assert ge.seed_ids([["0000"], ["0001"]]) is None
    prompts.write_text("\n".join(map(json.dumps, reversed(rows))))
    with pytest.raises(ValueError, match="order"):
        ge.layout()


@pytest.fixture
def grid(scores):
    arms = {}
    for h in rules.HOSTS:
        for form, n in rules.GENEVAL_SEEDS.items():
            ids = [f"{i:04d}" for i in range(n)]
            delta = {"mean": 0., "lo": -.01, "hi": .01}
            arms[f"{h}_{form}"] = {"prompts": 553, "prompts_in_order": True, "seeds": n, "seed_ids": ids,
                                   "prompts_with_full": 553, "seeds_with_full": n, "seed_ids_with_full": ids,
                                   "overall_minus_full": delta, "pass_at_minus_full": {"8": delta}}
    scores["s47_geneval"] = {"arms": arms}
    return arms


def test_geneval_requires_all_five_methods_complete_prompts_and_exact_paired_seeds(grid):
    assert rules.geneval()[0] == rules.geneval_bias()[0] == rules.geneval_coverage()[0] == "holds"
    grid["lcm_const"]["seed_ids_with_full"] = ["0001", "0002", "0003", "0004"]
    assert rules.geneval()[0] == "incomplete"
    grid["lcm_b64"]["prompts_with_full"] = 552
    assert rules.geneval_bias()[0] == rules.geneval_coverage()[0] == "incomplete"
    grid.pop("flash_full")
    assert rules.geneval()[0] == rules.geneval_bias()[0] == rules.geneval_coverage()[0] == "incomplete"


def test_geneval_coverage_uses_only_pass8(grid):
    for h in ("lcm", "tcd"):
        grid[f"{h}_const2"]["pass_at_minus_full"]["8"]["mean"] = -.04
    assert rules.geneval_coverage()[0] == "fails"
    grid["lcm_const2"]["pass_at_minus_full"] = {"4": {"mean": 0.0}}
    assert rules.geneval_coverage()[0] == "incomplete"


def test_specificity_never_compares_pickscore_to_clip():
    panel = {
        "specificity": {"outcome": "reported", "numbers": {"readings": {}, "without_bias": {"style": .1}, "family": {"style": "style"}}},
        "necessity": {"outcome": "holds", "numbers": {"without_bias": {"lcm": {"share": .2}}}},
    }
    assert rules.specificity_flag(panel)["state"] == "undetermined"


@pytest.mark.parametrize("seed,ratio,joint", [(-.001, None, "indeterminate"), (0., None, "indeterminate"), (1., 1.6, "fails"), (1., 1.5, "holds")])
def test_primary_pickscore_independent_of_cmmd(scores, seed, ratio, joint):
    methods = {}
    for h in rules.HOSTS:
        form = {"pick_minus_full": {"within_0.1": h != "flash", "within_0.2": True}, "cmmd_to_full": ratio or .05}
        if ratio is not None:
            form["cmmd_to_full_in_seed_distances"] = ratio
        methods[h] = {"forms": {"const2": form, "b64": form}, "cmmd_between_two_seeds": seed}
    scores["s45_heldout"] = {"n_captions": 5000, "methods": methods}
    for rule in (rules.heldout, rules.heldout_bias):
        outcome, _, nums = rule()
        assert outcome == nums["pickscore"] == "holds"
        assert nums["set_distance"] == nums["original_joint"] == joint
    del methods["flash"]
    assert rules.heldout()[0] == "incomplete"


def test_skipped_remainders_do_not_count_as_passes(scores):
    fit = {"read_from": rules.READ_FROM, "moved_per_round": [.005]}
    assert rules.remainders({"lcm": (fit, None), "tcd": (fit, {"share": .05, "hi": .1})})[0] == "indeterminate"
    verdict = {"share": .10, "upper_end": .15, "acts_as": True}
    fitted = {"read_from": [10000, 64], "captions": 64, "moved_per_round": [.003]}
    methods = {h: {"forms": {"nc64": {"necessity": verdict, "s40_fit": fitted}}} for h in rules.HOSTS}
    scores["s45_heldout"] = {"n_captions": 5000, "methods": methods}
    assert rules.heldout_without_bias()[0] == "holds"
    del methods["lcm"]["forms"]["nc64"]["s40_fit"]
    assert rules.heldout_without_bias()[0] == "indeterminate"
    methods["lcm"]["forms"]["nc64"]["necessity"] = {"not_read": "unsettled fit"}
    assert rules.heldout_without_bias()[0] == "indeterminate"


def test_nullable_s40_shares_and_all_fifteen_controls(scores):
    def row(host, arms):
        return {"arms": {f"{host}_{arm}": {"gain_kept": {"share": .05, "hi": .10}, "gain_kept_against_ddim": None, "pick": 19.} for arm in arms},
                "none": 18., "full": 20.}

    scores["s22_necessity"] = {"n_captions": 1000, "hosts": {h: row(h, ("nc64", "flip2", "rand2", "shuf2")) for h in rules.HOSTS}}
    fit = {h: {"moved_per_round": [.002]} for h in rules.HOSTS}
    hosts = {h: row(h, ("nc64c", "b64c", "nc64o")) for h in rules.HOSTS}
    scores["s40_caption_means"] = {"n_captions": 1000, "hosts": hosts, "fit": {**fit, "read_from": rules.READ_FROM}}
    assert not rules.against_ddim(hosts, "nc64c")
    assert rules.necessity()[0] == "holds"
    scores["s22_necessity"]["hosts"]["pcm"]["arms"]["pcm_rand2"]["gain_kept"] = None
    assert rules.necessity()[0] == "incomplete"
    for arm in hosts["lcm"]["arms"].values():
        arm["gain_kept"] = None
    assert rules.necessity()[0] == "indeterminate"
    assert rules.verb({"necessity": result(rules.necessity)})["verb"] == "undetermined"


def test_incomplete_geneval_does_not_become_no_loss(grid):
    del grid["flash_full"]
    panel = {"geneval": result(rules.geneval), "geneval_bias": result(rules.geneval_bias),
             "nonphoto": {"outcome": "holds"}, "nonphoto_bias": {"outcome": "holds"}}
    flags = rules.flags_of(panel)
    said = rules.verb(panel)
    rows = rules.framing(panel, flags, said, rules.are(panel, flags, said), rules.guidance(panel, flags))
    assert next(row for row in rows if "GenEval" in row["row"])["state"] == "undetermined"


def test_matched_replay_and_original_control_reported_separately(scores):
    host = {"b64": {"explained": [.8] * 4}, "rand2": {"explained_all_steps": -.1}}
    host.update({k: {"explained_all_steps": v} for k, v in
                 (("b64c", .91), ("rot64c", -.9), ("nc64o", .15), ("nrot64c", .75))})
    scores["s26_fidelity"] = {"n_captions": 200, "hosts": {h: host for h in rules.HOSTS}}
    outcome, _, numbers = rules.fidelity()
    assert outcome == "holds"  # original rule preserved
    assert numbers["random"]["lcm"] == -.1
    assert numbers["matched_replay"]["lcm"]["rot64c"] == -.9
    del host["nrot64c"]
    assert rules.fidelity()[2]["matched_replay"] == {}
