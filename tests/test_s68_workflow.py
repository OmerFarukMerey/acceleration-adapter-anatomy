"""Verify S68 on local CPU. No real QA, ratings, model cache access or author review."""

from __future__ import annotations

from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pytest

STUDY = Path(__file__).resolve().parents[1] / "scripts/study"


@pytest.fixture(scope="module")
def w():
    spec = importlib.util.spec_from_file_location("s68_cli", STUDY / "s68/main.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_archived_projection_and_paired_signs(w):
    import s68_archive as archive

    c = np.random.default_rng(68).normal(size=(9, 4))
    axis = np.linalg.svd(c, full_matrices=False)[0][:, 0]
    assert np.allclose(archive.common(c.T @ c)[0], (axis @ c) ** 2)
    with pytest.raises(ValueError):
        archive.common(np.eye(4))
    data = archive.diagnostic()
    saved = w.read(w.ROOT / "results/study/s68_archive/diagnostic.json")
    assert data["inputs"] == saved["inputs"]
    for name, counts in {
        "native/stepx4": (0, 0, 37, 41),
        "native/turbo4": (26, 17, 32, 0),
        "matched-stepx/turbo4": (20, 25, 40, 0),
    }.items():
        result = data["panels"][name]
        assert len(result["sign_order"]) == 64
        for c, count in zip(
            (
                "pick_WF_minus_M",
                "pick_WL_minus_F",
                "pick_M_minus_F",
                "dino_M_to_F_minus_F_between_streams",
            ),
            counts,
        ):
            assert (result["signs"][c].count("+"), result["signs"][c].count("-")) == (
                count,
                64 - count,
            )
            assert result["signs"][c] == saved["panels"][name]["signs"][c]
        geometry = result["geometry"]
        for name2 in ("common", "other_three", "weight"):
            for key in ("pooled", "median"):
                assert geometry[name2][key] == pytest.approx(
                    saved["panels"][name]["geometry"][name2][key]
                )
                assert 0 < geometry[name2]["excluding_largest"][key] <= 1.0000001


def test_planning_is_read_only_and_preserves_all_controls(w, tmp_path):
    root = tmp_path / "none"
    args = ["--root", str(root)]
    f = w.main(["dry-run", *args])
    assert not root.exists()
    assert f["qa"]["images"] == 320 and f["confirmation"]["images"] == 10240
    assert w.main(["plan", "--core", *args])["confirmation"]["images"] == 5120
    assert f["spec"]["panels"]["stepx4"]["times"] == [1000, 900, 750, 500]
    assert f["spec"]["panels"]["turbo4"]["config"]["hosts"]["turbo4"]["size"] == 1024
    for panel in f["confirmation"]["panels"].values():
        assert (panel["cases"], panel["predicates"], panel["eligible"]) == (512, 12800, 4480)
        assert panel["denoiser_calls_max"] == 20488
    opt = w.main(["plan", "--matched", "--component", *args])
    assert opt["confirmation"]["images"] == 18432
    assert opt["spec"]["panels"]["turbo4_matched"]["times"] == [1000, 900, 750, 500]
    with pytest.raises(ValueError, match="separate allowances"):
        w.check_limits(opt["confirmation"], {"main": 100})
    for value in (None, -1, True, float("nan"), 0, 0.01):
        with pytest.raises(ValueError):
            w.check_limits(f["confirmation"], {"main": value})
    with pytest.raises(ValueError):
        w.main(["plan", "--matched", "--core", *args])


def test_design_and_preflight_fail_closed(w, tmp_path, monkeypatch):
    args = ["--root", str(tmp_path)]
    out = w.main(["manifest", "--core", *args])
    folder = Path(out["root"])
    assert w.main(["validate", *args])["complete"]
    with pytest.raises(ValueError, match="conflicting"):
        w.main(["manifest", *args])
    monkeypatch.setattr(w, "environment", lambda *_: ({"archives": {}}, ["missing weights"]))
    monkeypatch.setattr(w, "gpu_identity", lambda: None)
    status = w.main(["preflight", *args])
    assert not status["qa_plan"] and not (folder / "qa-plan.json").exists()
    assert "missing weights" in status["issues"]
    for cmd in ("run", "score", "report", "analyze"):
        with pytest.raises(FileNotFoundError):
            w.main([cmd, *args, "--lock", "no"])
    assert not (folder / "confirmation").exists()
    d = w.read(folder / "design.json")
    d["confirmation"]["cases"][0]["direction"] = False
    w.publish(folder / "design.json", d, replace=True)
    with pytest.raises(ValueError, match="design changed"):
        w.main(["validate", *args])


def test_qa_requires_review_and_exact_cached_inputs(w, monkeypatch, tmp_path):
    args = ["--root", str(tmp_path)]
    folder = Path(w.main(["manifest", "--core", *args])["root"])
    data = {"archives": {}, "model": "stub"}
    monkeypatch.setattr(w, "gpu_identity", lambda: {"fixture": True})
    monkeypatch.setattr(w, "environment", lambda *_: (data, []))
    monkeypatch.setattr(w, "quality", lambda *a, **k: pytest.fail("attempt to use models"))
    out = w.main(["preflight", "--qa-hours", "1", *args])
    token = out["qa_plan"]
    assert token
    with pytest.raises(ValueError, match="digest mismatch"):
        w.main(["qa", "--reviewed-qa", "invalid", *args])
    data["model"] = "changed"
    with pytest.raises(ValueError, match="changed QA assets"):
        w.main(["qa", "--reviewed-qa", token, *args])
    qa = w.read(folder / "qa-plan.json")
    qa["spec"]["code"]["protocol"] = "stale"
    w.publish(folder / "qa-plan.json", qa, replace=True)
    with pytest.raises(ValueError, match="protocol changed"):
        w.check_plan(folder, w.design_at(folder))


def test_lock_tampering_and_incomplete_report(w, tmp_path, monkeypatch):
    # Only a small, mocked verification receipt under pytest's temporary directory.
    # No generator/scorer or freeze command is invoked in this fixture.
    d = w.design_for(["stepx4"])
    rates = w.defaults("stepx4")
    f = w.forecast(d["hosts"], measured={"stepx4": rates})
    proposal = dict(
        spec=w.spec_for(d),
        limits=dict(main=20.0),
        forecast=f,
        qa={
            "stepx4": {
                "rates": rates,
                "proof": {"component_status": "unavailable", "axes": {}, "equal_norm_all": True},
            }
        },
    )
    lock = dict(
        candidate=proposal, reviewed=w.digest(proposal), author="test fixture", schema=w.VERSION
    )
    token = w.digest(lock)
    w.publish(tmp_path / "candidate.json", proposal)
    w.publish(tmp_path / "lock.json", lock)
    fresh = deepcopy(proposal)
    monkeypatch.setattr(w, "candidate", lambda *_: fresh)
    qa = {"assets": {}}
    assert w.locked(tmp_path, d, qa, token) == proposal
    out = w.analyze(tmp_path, d, qa, proposal, token, "report")
    assert out["status"] == "incomplete" and out["primary"] is None
    assert not (tmp_path / "results").exists()
    assert (
        len(w.read(tmp_path / "incomplete/summary.json")["results"]["main"]["coverage"]["stepx4"])
        == 10
    )
    with pytest.raises(ValueError, match="digest"):
        w.locked(tmp_path, d, qa, "stale")
    fresh["qa"]["stepx4"]["proof"]["equal_norm_all"] = False
    with pytest.raises(ValueError, match="stale"):
        w.locked(tmp_path, d, qa, token)
    lock["candidate"]["limits"]["main"] = 200
    w.publish(tmp_path / "lock.json", lock, replace=True)
    with pytest.raises(ValueError, match="digest"):
        w.locked(tmp_path, d, qa, w.digest(lock))


def test_meter_reservation_and_recovery(w, tmp_path):
    path = tmp_path / "meter.json"
    m = w.Meter(path, "abc", 1 / 3600)
    with pytest.raises(RuntimeError, match="insufficient"), m.block("never", 0.1, 1.1):
        pytest.fail("budget exceeded")
    with pytest.raises(ValueError, match="fixture"), m.block("error", 0.1):
        raise ValueError("fixture")
    m.state["pending"] = dict(name="power-loss", reserved=0.5, forecast=0.75)
    m._write()
    recovered = w.Meter(path, "abc", 1 / 3600)
    assert recovered.state["spent"] >= 0.5
    assert [e["status"] for e in recovered.state["events"]] == ["error", "interrupted"]
    with pytest.raises(RuntimeError, match="insufficient"), recovered.block("retry", 0.6):
        pytest.fail("budget exceeded")
    with pytest.raises(ValueError):
        w.Meter(path, "abc", 5.0)
    bad = w.read(path)
    bad["events"] = []
    bad["spent"] = 0
    w.publish(path, bad, replace=True)
    with pytest.raises(ValueError, match="corrupt"):
        w.Meter(path, "abc", 1 / 3600)


def test_smoke_reload_preserves_identity_and_checks_outputs(w, tmp_path):
    args = ["smoke", "--root", str(tmp_path)]
    result = w.main(args)
    root = tmp_path / w.VERSION / "synthetic"
    assert result["synthetic"] and result["images"] == result["qa_images"] == 160
    assert not (root.parent / "real").exists()
    assert result["primary"] is None and "No empirical estimates" in (root / "smoke.md").read_text()
    ledger = w.sha(root / "meter.json")
    assert w.main(args) == result and w.sha(root / "meter.json") == ledger
    panel = root / "synthetic/stepx4"
    score = panel / "metrics/000000.json"
    prior = score.read_bytes()
    bad = json.loads(prior)
    bad["body"]["metrics"][0]["synthetic"] = False
    bad["digest"] = w.digest([bad["binding"], bad["body"]])
    w.publish(score, bad, replace=True)
    with pytest.raises(ValueError, match="invalid score"):
        w.main(args)
    w.publish(score, prior, replace=True)
    first = next((panel / "images").glob("*/*.png"))
    first.write_bytes(b"modified")
    with pytest.raises(ValueError, match="image mismatch"):
        w.main(args)


def test_cli_does_not_read_gpu_on_plan(w, monkeypatch):
    monkeypatch.setattr(w, "gpu_identity", lambda: pytest.fail("no GPU for dry-run"))
    assert w.main(["plan"])["status"] == "planning only"
    with pytest.raises(SystemExit):
        w.arguments(["run"])


def test_offline_child_blocks_python_network(w, tmp_path):
    import subprocess
    import os
    from s68_pipeline import offline_detector

    prior = os.environ.get("PYTHONPATH")
    with offline_detector(tmp_path):
        child = subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                "import sys; sys.audit('socket.getaddrinfo','example.invalid', 0,0,0,0)",
            ],
            capture_output=True,
            text=True,
        )
        assert child.returncode and "S68 is local-cache only" in child.stderr
    assert os.environ.get("PYTHONPATH") == prior


@pytest.fixture
def interrupted(w, tmp_path, monkeypatch):
    """Stop during a batch, then restart with new objects and the same ledger."""
    from s68_engine import Engine

    hosts = ["stepx4"]
    design = dict(
        synthetic=w.make_manifest("synthetic", hosts),
        qa=w.make_manifest("qa", hosts),
        calibration=w.calibration(),
        hosts=hosts,
    )
    root = tmp_path / "toy-only"
    binding = w.digest(["test only", design])

    def panel(qa=False):
        meter = w.Meter(root / "meter.json", binding, 1)
        return w.Panel(
            root, design, {}, hosts[0], binding, meter, w.defaults(hosts[0]), qa=qa, toy=True
        )

    panel(qa=True).benchmark({})
    first = panel()
    real_generate = Engine.generate
    done = []

    def break_batch(self, example, arm):
        if len(done) == w.BATCH + 3:
            raise KeyboardInterrupt("simulated interruption")
        done.append((example["id"], arm))
        return real_generate(self, example, arm)

    with monkeypatch.context() as patch:
        patch.setattr(Engine, "generate", break_batch)
        with pytest.raises(KeyboardInterrupt):
            first.generate()
    assert len(done) == w.BATCH + 3
    return panel


def test_parity_invocations_survive_interruption_and_resume(w, interrupted):
    panel = interrupted()
    before = {}
    partial = panel.rows(partial=True, audit=before)
    assert before["generated"] == 11
    assert len(partial) == 10  # the eleventh image still lacks its paired F
    assert before["invocations"][0]["batches"] == 2
    assert partial[-1]["generation"]["batch"] == 1
    first = before["invocations"][0]["sha256"]
    panel.generate()
    panel.score()
    panel = interrupted()
    assert panel.generate() == {}
    audit = {}
    scored, _ = panel.joined(audit=audit)
    assert len(scored) == audit["generated"] == 160
    assert len(audit["invocations"]) == 2
    old, new = audit["invocations"]
    assert old["sha256"] == first and first != new["sha256"]
    assert (new["first_index"], new["images"], new["batches"]) == (11, 149, 19)
    # B of case 2 committed before the interruption and F after it.
    assert scored[10]["generation"]["parity_sha256"] == first
    assert scored[10]["full_generation"] == scored[11]["generation"]
    assert scored[11]["generation"] == dict(invocation=1, batch=0, parity_sha256=new["sha256"])
    for inv in (old, new):
        path = panel.path.parent.parent / inv["path"]
        assert w.sha(path) == inv["sha256"]
        check = w.read(path)["body"]
        assert check["context"]["previous_sha256"] == (first if inv is new else None)
        assert check["receipt"]["qa_cases"] == [w.digest(panel.checks[0])]


def _reseal(w, path, change):
    data = w.read(path)
    change(data["body"])
    data["digest"] = w.digest([data["binding"], data["body"]])
    w.publish(path, data, replace=True)


def test_interrupted_cannot_resume_with_missing_or_changed_parity(w, interrupted):
    panel = interrupted()
    check = next((panel.path / "checks").glob("*.json"))
    raw = check.read_bytes()
    check.unlink()
    with pytest.raises(ValueError, match="missing generation parity"):
        interrupted().generate()
    check.write_bytes(raw + b" ")
    with pytest.raises(ValueError, match="parity digest"):
        interrupted().generate()
    check.write_bytes(raw)
    _reseal(w, check, lambda b: b["context"].update(host="turbo4"))
    with pytest.raises(ValueError, match="incompatible generation parity"):
        interrupted().generate()


def test_parity_integrity_checked_by_analysis_and_report(w, interrupted, tmp_path, monkeypatch):
    panel = interrupted()
    panel.generate()
    panel.score()
    # Exercise the real consumer boundary, stopping before the statistics step.
    monkeypatch.setattr(w, "panels", lambda *_: [panel])
    monkeypatch.setattr(
        w, "summarize", lambda *a, **kw: pytest.fail("unverified inputs reached stats")
    )

    def rejects():
        for command in ("analyze", "report"):
            with pytest.raises(ValueError, match="parity|corrupt"):
                w.analyze(tmp_path, {}, {}, {}, "fixture", command)
        assert not (tmp_path / "results").exists()

    checks = sorted((panel.path / "checks").glob("*.json"))
    first, last = checks
    for path in checks:
        original = path.read_bytes()
        path.unlink()
        rejects()
        path.write_bytes(original)
        bad = w.read(path)
        bad["body"]["receipt"]["parity"][0]["passed"] = False
        w.publish(path, bad, replace=True)
        rejects()
        path.write_bytes(original)
    original = last.read_bytes()
    last.write_bytes(first.read_bytes())
    rejects()
    last.write_bytes(original)
    for change in (
        lambda b: b["context"].update(previous_sha256="changed"),
        lambda b: b["receipt"].update(means="different"),
        lambda b: b["receipt"].update(qa_cases=[]),
        lambda b: b["receipt"]["parity"][0].update(synthetic=False),
        lambda b: b["receipt"]["parity"][0].update(passed=False),
        lambda b: b["receipt"]["parity"][0].update(prediction_relative_l2=[0, 0, 0.031, 0]),
        lambda b: b["receipt"]["parity"][0].update(image_mae_255=2.01),
        lambda b: b["receipt"]["parity"][0].update(times=[4, 2, 1, 0]),
        lambda b: b["receipt"]["parity"][0]["layers"]["0"]["checks"][1].update(
            branch_l2_and_reference=[1.0, 1.0]
        ),
    ):
        _reseal(w, last, change)
        rejects()
        last.write_bytes(original)
    # A newly sealed image cannot be relabeled as coming from an earlier invocation.
    path = panel._image(*panel.grid[-1]).with_suffix(".json")
    original = path.read_bytes()
    _reseal(w, path, lambda r: r["generation"].update(batch=0))
    rejects()
    path.write_bytes(original)
    _reseal(w, path, lambda r: r["generation"].update(invocation=0, parity_sha256=w.sha(first)))
    rejects()


def test_scorers_accept_processor_only_and_require_complete_model_files(w, tmp_path, monkeypatch):
    import huggingface_hub as hub
    from s68_inputs import _snapshot
    from s64_metrics import PINS

    pick, processor, _ = PINS

    def local(repo, name, revision):
        assert revision == PINS[repo]
        path = tmp_path / revision / name
        return str(path) if path.exists() else None

    monkeypatch.setattr(hub, "try_to_load_from_cache", local)
    monkeypatch.setattr(
        hub, "snapshot_download", lambda *_a, **_kw: pytest.fail("full snapshot lookup")
    )
    proc = tmp_path / PINS[processor]
    proc.mkdir()
    (proc / "preprocessor_config.json").write_text("{}")
    assert _snapshot(processor, PINS[processor]) == proc
    model = tmp_path / PINS[pick]
    model.mkdir()
    (model / "config.json").write_text("{}")
    with pytest.raises(ValueError, match="weights"):
        _snapshot(pick, PINS[pick])
    (model / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "part1", "b": "part2"}})
    )
    (model / "part1").touch()
    with pytest.raises(ValueError, match="shards"):
        _snapshot(pick, PINS[pick])
    (model / "part2").touch()
    assert _snapshot(pick, PINS[pick]) == model


def test_preflight_rejects_disabled_peft_backend(w, monkeypatch):
    from types import SimpleNamespace
    from s68_inputs import _native_imports

    class Mock:
        def from_pretrained(self):
            pass

        load_lora_weights = unload_lora_weights = from_pretrained

    monkeypatch.setitem(
        sys.modules, "peft", SimpleNamespace(LoraConfig=Mock, inject_adapter_in_model=Mock)
    )
    monkeypatch.setitem(sys.modules, "diffusers", SimpleNamespace(StableDiffusion3Pipeline=Mock))
    backend = SimpleNamespace(USE_PEFT_BACKEND=False)
    monkeypatch.setitem(sys.modules, "diffusers.utils", backend)
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(AutoModel=Mock, AutoProcessor=Mock, AutoImageProcessor=Mock),
    )
    with pytest.raises(RuntimeError, match="PEFT backend"):
        _native_imports()
    backend.USE_PEFT_BACKEND = True
    _native_imports()
