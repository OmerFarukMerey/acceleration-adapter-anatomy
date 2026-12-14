"""S45 generation and scoring contracts, exercised with tiny synthetic caches only."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "study"))
import evaluation_cache as cache  # noqa: E402
import s7_score as score  # noqa: E402
import s22_necessity as shares  # noqa: E402
import s45_heldout as held  # noqa: E402


def test_kernel_pairing_matches_direct_sum():
    rng = np.random.default_rng(751)
    # Include a block boundary crossing in the trace check.
    x, y = rng.normal(size=(2, 515, 3))
    xx, yy, xy = [np.exp(-((a[:, None] - b) ** 2).sum(-1) / 200) for a, b in ((x, x), (y, y), (x, y))]
    off = ~np.eye(len(x), dtype=bool)
    estimates = score.mmd_estimates(x, y)
    assert estimates["paired"] == pytest.approx(1000 * (xx + yy - 2 * xy)[off].mean(), abs=1e-10)
    assert estimates["with_diagonal"] == pytest.approx(1000 * (xx + yy - 2 * xy).mean(), abs=1e-10)
    assert estimates["legacy"] == pytest.approx(1000 * ((xx + yy)[off].mean() - 2 * xy.mean()), abs=1e-10)
    assert score.mmd_estimates(x[:4], y[:3])["paired"] is None
    with pytest.raises(ValueError):
        score.mmd_estimates(x[:1], y[:1])


@pytest.mark.parametrize("scale", [-1.0, 0.0, np.nan, -np.inf, np.inf, None, .5])
def test_distance_print_and_json(scale):
    host = {} if scale is None else {"cmmd_between_two_seeds": scale}
    r = {"cmmd_to_full": 2.0, "cmmd_to_full_paired": 1.9}
    r.update(held.distance_ratios(r, host))
    text = held.distance_text(r)
    assert ("4.0 legacy seed distances" in text) == (scale == .5)
    assert r.get("cmmd_to_full_in_seed_distances") == (4 if scale == .5 else None)
    json.dumps(r, allow_nan=False)


def test_safe_kept_and_convergence():
    floor = np.zeros(12)
    strong = np.linspace(1, 1.1, 12)
    with np.errstate(all="raise"):
        for weak in (floor, np.ones(12), -strong, np.arange(12.) - 5, floor + np.nan):
            assert shares.safe_kept(strong, floor, weak) is None
            assert "not_read" in held.necessity(None, weak)
        g = shares.safe_kept(strong / 8, floor, strong, n=100)
        assert abs(g["share"] - .125) < 1e-12 and held.necessity(g, strong)["acts_as"]
        assert held.score_margin({"lcm": 1, "hyper4": 2})["margin"] is None
    f = {"lcm": {"proj": (torch.eye(2), torch.ones(2), torch.eye(2))}}
    on = {"proj": torch.zeros(4, 2)}
    for movement in ([], [.01], [.009], [np.nan], [-.02]):
        fit = {"read_from": [10000, 64], "captions": 64, "moved_per_round": movement}
        m = {"lcm": {"on": on, "off": on, "summary": fit}}
        arms = held.bias_arms(None, ["lcm"], f, m, {})
        assert "lcm_b64" in arms
        assert ("lcm_nc64" in arms) == (movement == [.009])
    assert not held.settled_fit({"captions": 16, "moved_per_round": [.001]})


def test_separate_noise_roles_across_generation_paths(tmp_path, monkeypatch):
    monkeypatch.setattr(held, "SMOKE", "")
    monkeypatch.setattr(held, "GENEVAL", tmp_path / "prompts.jsonl")
    monkeypatch.setattr(sys, "argv", ["script"])
    held.GENEVAL.write_text("".join(json.dumps({"prompt": str(i)}) + "\n" for i in range(553)))
    items = held.prompt_items(held.GENEVAL)
    taken = set()
    for k in range(8):
        seeded = cache.evaluation_items(items, k)
        assert held.place(553, k)[0] == seeded
        for key in ("image_id", "scheduler_seed"):
            values = {it[key] for it in seeded}
            assert len(values) == 553 and not taken.intersection(values)
            taken.update(values)
    with pytest.raises(ValueError):
        cache.evaluation_items([items[0], items[0]])
    for flag in ("0", "true", ""):
        monkeypatch.setenv("WSP_HELDOUT", flag)
        with pytest.raises(SystemExit):
            held.place(1)
        with pytest.raises(SystemExit):
            score.captions_of("heldouts1", 1)


@pytest.fixture
def features(tmp_path, monkeypatch):
    monkeypatch.setattr(held, "FEATS", tmp_path / "quality_features")
    monkeypatch.setattr(held, "RESULT", tmp_path / "out.json")
    monkeypatch.setattr(cache, "PLAN_COMMIT", tmp_path / "plan.txt")
    monkeypatch.setattr(sys, "argv", ["script", "table"])
    cache.PLAN_COMMIT.write_text("aabbcc 2026-12-14")
    items = [{"image_id": i, "caption": f"artificial {i}"} for i in range(12)]
    for tag, k in (("heldout", 0), ("heldouts1", 1)):
        root = tmp_path / f"quality_{tag}"
        cache.register_images(root, cache.evaluation_items(items, k), held.HOSTS)
        if k == 0:
            (root / "lcm_nc64_fit.json").write_text(json.dumps({"read_from": [10000, 64], "captions": 64, "moved_per_round": [.001]}))
        cache.register_features(root, held.FEATS, items, tag)
        for kind in ("pick", "emb", "hps"):
            cache.scorer(held.FEATS, tag, kind, {"revision": "a"})
    return items


def test_manifests_detect_reordered_or_unpaired_data(tmp_path, features):
    root = tmp_path / "quality_heldout"
    cache.register_images(root, cache.evaluation_items(features), held.HOSTS)
    with pytest.raises(ValueError):
        cache.register_images(root, cache.evaluation_items(features[::-1]), held.HOSTS)
    with pytest.raises(ValueError):
        cache.register_features(root, held.FEATS, features[::-1], "heldout")
    with pytest.raises(ValueError):
        cache.scorer(held.FEATS, "heldout", "pick", {"revision": "b"})
    first, second = [cache.read_features(held.FEATS, t, ["emb"]) for t in ("heldout", "heldouts1")]
    cache.check_pair(first, second)
    second["ids"].reverse()
    with pytest.raises(ValueError, match="ids"):
        cache.check_pair(first, second)
    cache.PLAN_COMMIT.write_text("different")
    with pytest.raises(ValueError):
        cache.register_images(root, cache.evaluation_items(features), held.HOSTS)
    old = tmp_path / "old"
    (old / "arm").mkdir(parents=True)
    (old / "arm" / "00000.png").touch()
    with pytest.raises(ValueError):
        cache.register_images(old, cache.evaluation_items(features), held.HOSTS)


def test_s45_table_negative_seed_distance_and_incomplete_arms(features, capsys):
    n = len(features)
    x = np.linspace(1, 1.1, n)
    for arm, pick in {"lcm_full": x, "lcm_nc64": x / 10, "lcm_const2": x - .02,
                      "none_lcm": x * 0, "none_ddim": x * .05, "ddim_s2_g3": x - .5}.items():
        np.save(held.FEATS / f"heldout_pick__{arm}.npy", pick)
    np.save(held.FEATS / "heldout_hps__lcm_full.npy", x[:-1])
    # Identical samples make legacy CMMD negative. The paired value is exactly zero.
    emb = np.arange(n * 2, dtype=float).reshape(n, 2)
    np.save(held.FEATS / "heldout_emb__lcm_full.npy", emb)
    np.save(held.FEATS / "heldouts1_emb__lcm_full.npy", emb)
    np.save(held.FEATS / "heldout_emb__lcm_const2.npy", emb + .5)
    held.table()
    result = json.loads(held.RESULT.read_text())
    assert result["analysis_plan_commit"]["commit"] == "aabbcc"
    assert result["scores_left_out"] == ["hps__lcm_full"]
    host = result["methods"]["lcm"]
    assert host["cmmd_between_two_seeds"] < 0 and not host["seed_distance_usable"]
    assert host["cmmd_between_two_seeds_paired"] == pytest.approx(0, abs=1e-10)
    form = host["forms"]["const2"]
    assert "cmmd_to_full_in_seed_distances" not in form
    assert form["pick_minus_full"]["within_0.1"]
    assert "legacy seed distances" not in capsys.readouterr().out
    remainder = host["forms"]["nc64"]
    assert remainder["necessity"]["acts_as"]
    assert remainder["gain_kept"]["share"] != remainder["gain_kept_against_ddim"]["share"]
    assert result["network_evaluations"]["ddim_s2_g3"] == 4
    # A copied cache lacking convergence evidence cannot yield a necessity verdict.
    (held.FEATS / "heldout_lcm_nc64_fit.json").unlink()
    np.save(held.FEATS / "heldouts1_emb__lcm_full.npy", emb[:-1])
    held.table()
    host = json.loads(held.RESULT.read_text())["methods"]["lcm"]
    assert "not_read" in host["forms"]["nc64"]["necessity"]
    assert "cmmd_between_two_seeds" not in host


def test_evaluation_budgets():
    assert held.evaluations("lcm_full") == held.evaluations("ddim_s4_g1") == 4
    assert held.evaluations("ref_base25") == 50
    assert held.evaluations("dpm_s4_g5") == held.evaluations("dpm_s5_g5_tr_i1-3") == 8
    assert held.evaluations("unipc_s10_g7.5_tr_i2-7") == 16


def test_s59_only_uses_matching_seed_distances(features, monkeypatch):
    import s59_readings as s59

    monkeypatch.setattr(s59, "FEATS", held.FEATS)
    monkeypatch.setattr(s59, "POD", held.FEATS)
    s59.seed_pair.cache_clear()
    emb = np.stack([np.arange(1., 13.), np.ones(12)], axis=1)
    for tag in ("", "seed1_", "heldout_"):
        np.save(held.FEATS / f"{tag}emb__lcm_full.npy", emb)
    assert s59.seed_floor("emb", "heldout", "lcm") is None
    assert s59.seed_floor("emb", "nonphoto", "lcm") is None
    assert s59.against(np.ones(12), np.zeros(12), True) is None
    np.save(held.FEATS / "heldouts1_emb__lcm_full.npy", emb[:, ::-1])
    s59.seed_pair.cache_clear()
    assert s59.seed_floor("emb", "heldout", "lcm")[1] is True
    s59.seed_pair.cache_clear()


def test_matched_specificity_requires_same_conditions_and_all_families(monkeypatch):
    import s24_matched as s24
    import s52_rules as s52

    x = np.linspace(1, 1.1, 200).reshape(200, 1)
    assert s24.shift_share(x / 5, x * 0, x)["share"] == pytest.approx(.2)
    assert s24.shift_share(x, x, x) is None
    rows = {name: {"consistent_shift_kept": {"share": .2 if name in held.HOSTS else .8, "gain_in_standard_errors": 20},
                   "moved_per_round": [.003]}
            for name in (*held.HOSTS, *(name for names in s24.CONTROL.values() for name in names))}
    data = {"manifest": {"extra": {"protocol": dict(s24.PROTOCOL)}}, "n_captions": 200, "rows": rows}
    monkeypatch.setattr(s52, "get", lambda tag: data)

    def flag():
        outcome, detail, numbers = s52.matched_specificity()
        return s52.specificity_flag({"matched_specificity": dict(outcome=outcome, detail=detail, numbers=numbers)})["state"]

    assert flag() == "not set"
    rows["spo"]["consistent_shift_kept"]["share"] = .19
    assert flag() == "set"
    rows["spo"]["moved_per_round"] = [.01]
    assert flag() == "undetermined"
    rows["spo"]["moved_per_round"] = [.009]
    data["manifest"]["extra"]["protocol"]["steps"] = 25
    assert flag() == "undetermined"
    data["manifest"]["extra"]["protocol"]["steps"] = 4
    del rows["spo"]
    assert flag() == "undetermined"


def test_s7_and_bias_sampler_draw_same_initial_and_scheduler_noise(monkeypatch, tmp_path):
    from types import SimpleNamespace

    import s7_quality as quality
    import s12_ablation as bias

    traces = []

    class Scheduler:
        init_noise_sigma = 1

        def set_timesteps(self, steps, device):
            self.timesteps = range(steps)

        def scale_model_input(self, z, t):
            return z

        def step(self, eps, t, z, generator, **kwargs):
            traces.append((t, float(z.flatten()[0]), generator.initial_seed(), float(torch.randn((), generator=generator))))
            return (z,)

    def tiny_model():
        return SimpleNamespace(
            device="cpu", conds=[], sched_cfg=None, encode=lambda _: None, install=lambda _: None,
            unet=lambda z, t, **kwargs: SimpleNamespace(sample=z),
            vae=SimpleNamespace(config=SimpleNamespace(scaling_factor=1),
                                decode=lambda z: SimpleNamespace(sample=z[:, :3, :2, :2])),
        )

    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text('{"prompt":"first"}\n{"prompt":"second"}\n')
    monkeypatch.setattr(quality, "ROOT", tmp_path / "quality")
    monkeypatch.setattr(quality, "HOSTS", ["lcm"])
    monkeypatch.setattr(quality, "bench", tiny_model)
    monkeypatch.setattr(quality, "load_factors", lambda _: {})
    monkeypatch.setattr(quality, "fit_constants", lambda *_: {})
    monkeypatch.setitem(quality.SAMPLERS, "lcm", lambda _: Scheduler())
    monkeypatch.setattr(sys, "argv", ["s7", "2", "--prompts", str(prompts), "--root", "quality_geneval_s2",
                                      "--seed", "2", "--arms", "lcm_full"])
    quality.main()
    original = traces.copy()
    traces.clear()
    for item in cache.evaluation_items(quality.prompt_items(prompts), 2):
        bias.sample(tiny_model(), item, "lcm")
    assert len(original) == 8 and traces == original
    assert original[0][2] == 102_000_000 and original[4][2] == 102_000_001
    assert original[0][3] != original[4][1]


def test_geneval_judgments_are_bound_to_detector_and_prompts(tmp_path, monkeypatch):
    import s47_geneval as ge

    script = tmp_path / "evaluate_images.py"
    script.write_text("# mock")
    detector = tmp_path / "detector"
    detector.mkdir()
    weights = detector / "detector.pth"
    weights.write_bytes(b"original")
    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text('{"prompt":"a"}\n')
    monkeypatch.setattr(ge, "PROMPTS", prompts)
    monkeypatch.setattr(ge, "OUT", tmp_path / "out")
    monkeypatch.setattr(sys, "argv", ["s47", "evaluator", str(script), str(detector)])
    ge.evaluator()
    ge.evaluator()
    weights.write_bytes(b"changed")
    with pytest.raises(ValueError, match="inconsistent"):
        ge.evaluator()


def test_preflight_rejects_missing_commit_before_reading_captions(monkeypatch, tmp_path):
    import s7_quality as quality

    monkeypatch.setenv("WSP_HELDOUT", "1")
    monkeypatch.setattr(cache, "PLAN_COMMIT", tmp_path / "absent")
    monkeypatch.setattr(sys, "argv", ["s7", "5000", "--first", "5000", "--root", "quality_heldout"])
    monkeypatch.setattr(held, "SMOKE", "")
    for module in (quality, held):
        monkeypatch.setattr(module, "coco_items", lambda n: pytest.fail("opened captions before preflight"))
    with pytest.raises(SystemExit):
        quality.main()
    with pytest.raises(SystemExit):
        held.place(5000)


def test_all_hosts_and_both_scores_still_need_a_complete_caption_set(features, monkeypatch):
    import s52_rules as rules

    monkeypatch.setattr(rules, "FOLDER", held.RESULT.parent)
    monkeypatch.setattr(held, "RESULT", held.RESULT.parent / "s45_heldout.json")
    x = np.linspace(1, 1.1, len(features))
    cache.scorer(held.FEATS, "heldout", "ir", {"revision": "a"})
    for j, h in enumerate(held.HOSTS):
        np.save(held.FEATS / f"heldout_pick__none_{held.ADAPTERS[h].sampler}.npy", x * 0)
        fit = {"captions": 64, "read_from": [10000, 64], "moved_per_round": [.005]}
        (held.FEATS / f"heldout_{h}_nc64_fit.json").write_text(json.dumps(fit))
        for kind in ("pick", "ir", "hps"):
            for form, scale in (("full", 1), ("const2", 1.01), ("b64", 1), ("nc64", .1)):
                np.save(held.FEATS / f"heldout_{kind}__{h}_{form}.npy", (x + j * .05) * scale)
    held.table()
    rows = json.loads(held.RESULT.read_text())["methods"]
    assert all(r["forms"]["const2"]["ir_minus_full"]["holm_over"] == 2 for r in rows.values())
    assert all(r["forms"]["nc64"]["necessity"]["acts_as"] for r in rows.values())
    assert rules.heldout()[0] == rules.heldout_bias()[0] == rules.heldout_without_bias()[0] == "incomplete"
    (held.FEATS / "heldout_hps__lcm_full.npy").unlink()
    held.table()
    result = json.loads(held.RESULT.read_text())
    assert result["margins_other_scores"]["hps"]["margin"] is None
    assert "passes_holm" not in result["methods"]["flash"]["forms"]["const2"]["ir_minus_full"]
