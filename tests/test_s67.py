"""Study 67 on synthetic affine modules, explicit RNG streams and temporary files only."""

import base64
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

STUDY = Path(__file__).resolve().parents[1] / "scripts/study"
sys.path.insert(0, str(STUDY))
import s67_transformers as study  # noqa: E402
from s67_engine import ARMS, Engine, Synthetic, effective_config, projected_mean  # noqa: E402


def toy(root, *argv):
    return study.main([*argv, "--toy", "--root", str(root)])


def test_stdlib_plan_and_donor_budget(tmp_path):
    def plan(*argv):
        data = subprocess.check_output(
            [sys.executable, "-B", "-S", study.__file__, "plan", "--root", str(tmp_path), *argv], cwd=tmp_path
        )
        return json.loads(data)

    p = plan()
    assert (p["cases"], p["images_scored"], p["detector_queries"]) == (512, 2560, 6400)
    assert p["calibration_calls"] == 4 * 32 * 2
    assert p["sanity_calls"] == 4 * 8 * 2
    assert p["interventions"] == list(ARMS)
    assert p["settings"]["hosts"]["stepx4"]["size"] == 512
    assert p["settings"]["hosts"]["turbo4"]["sigmas"] is None
    d = plan("--donor")
    assert d["independent_donors"] == d["images_scored"] == 64
    assert d["sample_evaluations"] == 4 * 2 * 64
    assert d["manifest"] != p["manifest"]
    assert not list(tmp_path.iterdir())


def test_effective_settings_fail_closed(tmp_path, monkeypatch):
    path = tmp_path / "study/sd35.json"
    path.parent.mkdir()
    cfg = json.loads((STUDY / "sd35_default.json").read_text())
    cfg["hosts"]["turbo4"].update(scale=0.75, revision="v2")
    path.write_text(json.dumps(cfg))
    monkeypatch.setenv("WSP_RUNS_DIR", str(tmp_path))
    native = effective_config(["turbo4"])["hosts"]["turbo4"]
    matched = effective_config(["turbo4"], "matched-stepx")["hosts"]["turbo4"]
    assert native["size"] == 1024 and native["rev"] == "v2"
    assert matched["scale"] == 0.75 and matched["size"] == 512
    assert matched["sigmas"] == cfg["hosts"]["stepx4"]["sigmas"]
    for change in (
        {"steps": 3},
        {"guidance": 2},
        {"run": False},
        {"size": 42},
        {"sigmas": [1, 1, 0.5, 0.25]},
        {"rev": "v1"},
        {"scale": None},
    ):
        bad = json.loads(json.dumps(cfg))
        bad["hosts"]["turbo4"].update(change)
        path.write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            effective_config(["turbo4"])
    with pytest.raises(ValueError):
        effective_config(["turbo8"])


def test_access_and_timing_gates(tmp_path):
    for argv in (
        ["generate"],
        ["generate", "--usd", "2"],
        ["score", "--usd", "2"],
        ["timing"],
        ["detect"],
        ["smoke", "--max-blocks", "2"],
        ["plan", "--donor", "--donor-pairs", "9"],
        ["plan", "--donor", "--hosts", "stepx4", "--donor-hosts", "turbo4"],
    ):
        with pytest.raises(SystemExit):
            study.main([*argv, "--root", str(tmp_path)])
    assert not list(tmp_path.iterdir())


def test_disjoint_calibration_and_matched_donor_cases():
    args = study.options(["plan", "--donor", "--donor-hosts", "stepx4"])
    p, d = (study.design(args, donor) for donor in (False, True))
    assert len(p["calibration"]) == 32 and p["calibration"] == d["calibration"]
    texts = {r["target"] for r in p["cases"]}
    texts.update([p["sanity"]["target"], p["sanity"]["partner"]])
    assert not texts & {r["target"] for r in p["calibration"]}
    assert not {r["stream"]["latent"] for r in p["cases"]} & {r["stream"]["latent"] for r in p["calibration"]}
    assert all(r in p["cases"] and r["host"] == "stepx4" for r in d["cases"])
    assert len(d["cases"]) == 32


def test_fixed_vectors_share_full_trajectory_and_projection():
    m = study.design(study.options(["plan"]), False)
    examples = [(r["target"], r["stream"]) for r in m["calibration"]]
    e = Engine(Synthetic())
    recorded = []
    # Independently read inputs with a pre-hook on the second layer of the full live path.
    handle = e.net[2].register_forward_pre_hook(lambda layer, args: recorded.append(args[0].clone()))
    for item in examples:
        e.run("full", [item])
    handle.remove()
    fit = e.calibrate(examples)
    assert fit["examples"] == 32 and fit["site_steps"] == 8 and fit["max_projection_error_l2"] < 1e-6
    _, down, up = e.sites["2"]
    for step in range(4):
        x = torch.stack(recorded[step::4]).mean((0, 1, 2))
        full, one = e.fixed["2", step]
        assert torch.allclose(full, up @ down @ x, atol=1e-6)
        assert torch.allclose(one, up[:, :1] @ down[:1] @ x, atol=1e-6)
    with pytest.raises(RuntimeError, match="projected"):
        projected_mean(full, one + 0.01, up[:, 0])
    with pytest.raises(ValueError, match="once"):
        e.calibrate(examples)
    with pytest.raises(ValueError, match="key mismatch"):
        Engine(Synthetic()).restore({})


def test_preflight_is_independent_and_restores_weights():
    m = study.design(study.options(["plan"]), False)
    e = Engine(Synthetic())
    e.calibrate([(r["target"], r["stream"]) for r in m["calibration"]])
    before = {k: v.clone() for k, v in e.net.state_dict().items()}
    report = e.sanity(m["sanity"])
    assert report["passed"] and len(report["checks"]["identity"]["latent_relative_l2"]) == 4
    assert max(report["checks"]["donor_invariance"]["prediction_relative_l2"]) < 1e-6
    assert max(report["recipient_effect"]) > 1e-3
    for a in ARMS:
        assert e.generate(m["cases"][0], a).size == (5, 5)
    assert all(torch.equal(w, before[k]) for k, w in e.net.state_dict().items())
    # Corrupt only the original release factors. A self-comparison would fail to catch this.
    e.backend.originals["0"][0].add_(4.0)
    with pytest.raises(RuntimeError, match="full_vs_merged"):
        e.sanity(m["sanity"])
    assert all(torch.equal(w, before[k]) for k, w in e.net.state_dict().items())
    assert all(not m._forward_hooks for m in e.net.modules())


def test_spatial_projection_with_strided_patch_embedding():
    # The patch embedding in some SD3.5 adapters is a strided convolution.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(67)
        net = torch.nn.Sequential(torch.nn.Conv2d(3, 5, 2, stride=2))
        update = torch.randn(5, 12)
        x = torch.randn(1, 3, 6, 6)
    backend = SimpleNamespace(net=net, parts={"0": torch.linalg.svd(update, full_matrices=False)})
    e = Engine(backend)
    with torch.no_grad(), e.hooks("calibrate", None):
        for _ in range(4):
            net(x)
    e.fixed = {k: v.float() for k, v in e.sums.items()}
    assert e._check_projection() < 1e-5 and set(e.positions.values()) == {9}
    with torch.no_grad():
        baseline = net(x)
        with e.hooks("rank1_mean", None):
            for step in range(4):
                assert torch.allclose(
                    net(x) - baseline, e.fixed["0", step][1][None, :, None, None], atol=1e-6
                )


def test_unaffordable_grid_rejected_before_setup(tmp_path, monkeypatch):
    args = study.options(["generate", "--toy", "--root", str(tmp_path), "--usd", "0.01"])
    run = study.Transformers(args, study.plan(args))
    # Enable only the workload guard on this synthetic fixture.
    run.toy = run.ledger.synthetic = False
    monkeypatch.setattr(run, "setup", lambda *a: pytest.fail("loaded before forecast"))
    with pytest.raises(RuntimeError, match="estimated completion"):
        run.generate()
    assert not list(tmp_path.rglob("*.png"))


def test_contrasts_diversity_and_clusters():
    m = study.design(study.options(["plan", "--hosts", "stepx4", "--pairs", "8", "--seeds", "4"]), False)
    rows = []
    for r in m["cases"]:
        # xor mates coincide. Four of the six unordered seed pairs are orthogonal.
        vector = np.eye(2, dtype="<f4")[r["seed"] // 2]
        for a, value in zip(ARMS, (0.0, 5.0, 3.0, 4.0, 1.0), strict=True):
            rows.append(
                dict(
                    **r,
                    arm=a,
                    pick=value,
                    dino=0.0,
                    dino_embedding=base64.b64encode(vector).decode(),
                    semantic=None,
                    foil_hit=None,
                )
            )
    run = SimpleNamespace(m=m, cases=m["cases"], refs=None)
    report = study.summarize(run, rows, False)["by_checkpoint"]["stepx4"]["all"]
    assert report["pairs"] == 8 and report["per_arm"] == 64
    assert report["estimates"]["interaction"]["pick"] == {"mean": -1.0, "low": -1.0, "high": -1.0}
    assert report["estimates"]["full"]["diversity"]["mean"] == pytest.approx(4 / 6)
    with pytest.raises(ValueError, match="missing"):
        study.summarize(run, rows[:-1], False)


def test_restart_sharding_and_stale_cache(tmp_path, monkeypatch):
    args = ["--hosts", "stepx4"]
    first = toy(tmp_path, "generate", *args, "--cards", "2", "--max-blocks", "1", "--block", "5")
    assert first["pending"] == 75
    assert toy(tmp_path, "audit", *args)["images"] == 5
    with pytest.raises(ValueError, match="missing"):
        toy(tmp_path, "analyze", *args)
    monkeypatch.setattr(Engine, "calibrate", lambda *a: pytest.fail("unexpected recalibration"))
    for shard in ("0", "1"):
        assert not toy(tmp_path, "generate", *args, "--cards", "2", "--shard", shard)["pending"]
    assert toy(tmp_path, "score", *args)["new"] == 160
    assert toy(tmp_path, "audit", *args)["complete"]
    with pytest.raises(ValueError, match="conflicting"):
        toy(tmp_path, "audit", *args, "--seeds", "4")
    calibration = next(tmp_path.rglob("stepx4.safetensors"))
    calibration.write_bytes(b"bad")
    with pytest.raises(ValueError, match="stale calibration"):
        toy(tmp_path, "audit", *args)


def test_independently_bound_timings(tmp_path):
    args = ["--hosts", "stepx4", "--repeats", "1"]
    t = toy(tmp_path, "timing", *args)
    assert t["synthetic"] and set(t["rates"]) == {"sd35_single", "score"}
    path = next(tmp_path.rglob("timings.json"))
    assert toy(tmp_path, "plan", *args, "--timings", str(path))["measured"]
    for settings in (["--donor"], ["--batch", "1"], ["--setting", "matched-stepx"]):
        with pytest.raises(ValueError, match="timing data"):
            toy(tmp_path, "plan", *args, *settings, "--timings", str(path))
    with pytest.raises(ValueError, match="timing data"):
        study.main(["plan", "--pairs", "8", *args, "--timings", str(path)])
    paired = toy(tmp_path, "timing", *args, "--donor")
    assert set(paired["rates"]) == {"sd35_dual", "score"}
    assert paired["models"] == t["models"] and not list(tmp_path.rglob("records"))
    t["rates"]["score"] = 0.00001
    path.write_text(json.dumps(t))
    with pytest.raises(ValueError, match="timing data"):
        toy(tmp_path, "plan", *args, "--timings", str(path))


def test_donor_subsets_larger_factorial_and_stale_image(tmp_path):
    args = ["--pairs", "16", "--donor", "--donor-hosts", "turbo4"]
    result = toy(tmp_path, "smoke", *args)
    assert result["records"] == 64 and result["coverage"] == 56
    report = json.loads((Path(result["directory"]) / "summary.json").read_text())
    assert report["synthetic"] and list(report["by_checkpoint"]) == ["turbo4"]
    stats = report["by_checkpoint"]["turbo4"]["color"]
    assert stats["pairs"] == 4 and "foil_hit" in stats["estimates"]["both_minus_full"]
    assert toy(tmp_path, "audit", "--pairs", "16")["scored"] == 640
    assert toy(tmp_path, "analyze", *args) == result
    next(tmp_path.rglob("both.png")).write_bytes(b"bad")
    with pytest.raises(ValueError, match="stale image"):
        toy(tmp_path, "analyze", *args)


def test_four_workers_and_combined_timings(tmp_path):
    opts = ["--hosts", "stepx4", "--cards", "4", "--repeats", "1"]
    preview = toy(tmp_path, "plan", *opts)
    assert preview["active_cards"] == 4 and preview["images_scored"] == 160
    records = [toy(tmp_path, "timing", *opts, "--shard", str(i)) for i in range(4)]
    folder = tmp_path / "s67/synthetic/native/s67"
    for index, record in enumerate(records):
        assert record == study.read(folder / f"timings-shard-{index}.json")
        assert (folder / f"timing-shard-{index}/stepx4/full.png").is_file()
        assert record["samples"][0]["case"] == study.timing_case("stepx4", index)["id"]
    assert len({r["samples"][0]["case"] for r in records}) == 4
    assert len({r["models"]["stepx4"]["means"] for r in records}) == 1
    assert not list(folder.glob("records"))
    combined = study.combine_timings(records[::-1])
    assert combined["rates"] == {k: max(r["rates"][k] for r in records) for k in ("score", "sd35_single")}
    path = Path(toy(tmp_path, "combine-timings", *opts)["timings"])
    assert study.read(path) == combined
    with pytest.raises(ValueError):
        study.combine_timings(records[:-1])
    with pytest.raises(ValueError):
        study.combine_timings([*records[:-1], records[2]])
    with pytest.raises(ValueError):
        study.combine_timings([*records[:-1], dict(records[-1], run="stale")])
    with pytest.raises(ValueError):
        toy(tmp_path, "plan", *opts, "--timings", str(folder / "timings-shard-0.json"))
    with pytest.raises(ValueError):
        toy(tmp_path, "plan", "--hosts", "stepx4", "--timings", str(path))
    args = [*opts, "--timings", str(path)]
    assert toy(tmp_path, "plan", *args)["measured"]
    for i in range(4):
        assert toy(tmp_path, "generate", *args, "--shard", str(i))["pending"] == 0
        assert toy(tmp_path, "audit", *opts)["images"] == 40 * (i + 1)
    for i in range(4):
        assert toy(tmp_path, "score", *args, "--shard", str(i))["new"] == 40
    assert toy(tmp_path, "audit", *opts)["complete"]
    assert toy(tmp_path, "generate", *args, "--shard", "3")["blocks"] == 0
    assert toy(tmp_path, "score", *args, "--shard", "3")["new"] == 0
    assert toy(tmp_path, "analyze", *opts)["records"] == 160


def test_parallel_calibration_only_fits_once_across_stage_and_cards(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    runs = []
    for i in range(4):
        args = study.options(
            [
                "timing",
                "--toy",
                "--root",
                str(tmp_path),
                "--hosts",
                "stepx4",
                "--cards",
                "4",
                "--shard",
                str(i),
                *(["--donor"] if i % 2 else []),
            ]
        )
        runs.append(study.Transformers(args, study.plan(args)))
    engines = [Engine(Synthetic()) for _ in runs]
    gate = Barrier(len(runs), timeout=20)

    def calibrate(i):
        gate.wait()
        return runs[i].calibration(engines[i], "stepx4", {"toy": True})

    with ThreadPoolExecutor(max_workers=len(runs)) as pool:
        results = list(pool.map(calibrate, range(len(runs))))
    assert sum("reused" in fit for fit in results) == 3
    assert len({study.sha(run.cache("stepx4")) for run in runs}) == 1
    assert all(torch.equal(e.fixed[k], v) for k, v in engines[0].fixed.items() for e in engines)
    with pytest.raises(ValueError, match="stale calibration"):
        runs[0].calibration(Engine(Synthetic()), "stepx4", {"toy": False})


def test_recover_unbound_fit_and_reject_stale_receipt(tmp_path, monkeypatch):
    args = study.options(["timing", "--toy", "--hosts", "stepx4", "--root", str(tmp_path)])
    run = study.Transformers(args, study.plan(args))
    cache = run.cache("stepx4")
    receipt = cache.with_suffix(".calibration.json")
    original = study.publish

    def fail(path, *args, **kwargs):
        if path == receipt:
            raise OSError("simulated interruption before receipt")
        return original(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(study, "publish", fail)
        with pytest.raises(OSError, match="interruption"):
            run.setup("stepx4")
    assert cache.is_file() and not receipt.exists() and not run.checkpoint("stepx4").exists()
    cache.write_bytes(b"unused orphan file")
    run.setup("stepx4").close()
    assert study.read(receipt)["means"] == study.sha(cache)
    receipt.write_text("{}")
    with pytest.raises(ValueError, match="stale calibration"):
        run.setup("stepx4")


def test_only_one_detector_or_combination_coordinator(tmp_path):
    for args in (
        ["detect", "--shard", "1"],
        ["combine-timings", "--shard", "2"],
        ["detect", "--detector-retries", "-1"],
    ):
        with pytest.raises(SystemExit):
            study.main([*args, "--cards", "4", "--usd", "4", "--root", str(tmp_path)])
    assert not list(tmp_path.iterdir())
