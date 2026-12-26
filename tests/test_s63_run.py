"""No real models, network calls or legacy run directories."""

import json
from pathlib import Path
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/study"))
import s63  # noqa: E402
import s63_run as runner  # noqa: E402
from s63_plan import Ledger, forecast, digest, publish, read, rates  # noqa: E402


def args(root, *argv):
    return s63.options([*argv, "--root", str(root)])


def test_stdlib_forecast(tmp_path):
    out = subprocess.check_output(
        [sys.executable, "-B", "-S", s63.__file__, "plan", "--root", str(tmp_path)],
        cwd=tmp_path,
    )
    p = json.loads(out)
    assert not list(tmp_path.iterdir())
    assert (
        p["cases"],
        p["images_scored"],
        p["independent_donors"],
        p["reciprocal_partners"],
    ) == (768, 5376, 2304, 768)
    assert (p["sample_evaluations"], p["denoiser_calls"], p["total_calls"]) == (
        33792,
        21504,
        22356,
    )
    assert p["detector_queries"] == 13440
    assert p["estimated_usd"] == pytest.approx(p["gpu_hours"] * 0.89)
    assert not p["within_allowance"]
    assert forecast(pairs=8)["within_allowance"]
    assert forecast("s65")["images_scored"] == 9216
    assert forecast("s66")["images_scored"] == 11520
    assert forecast("s67-donor")["independent_donors"] == 64
    c = forecast(split="confirmation", cards=2)
    assert (c["cases"], c["images_scored"], c["independent_donors"]) == (
        10240,
        71680,
        30720,
    )
    assert c["gpu_hours"] == 2 * c["ideal_elapsed_hours"]
    assert forecast("s66", split="confirmation")["images_scored"] == 51200
    for bad in (
        dict(cards=3),
        dict(pairs=1000),
        dict(pairs=9),
        dict(hosts=["pcm"]),
        dict(usd=float("nan")),
    ):
        with pytest.raises(ValueError):
            forecast(**bad)


def test_guard_precedes_loading(tmp_path, monkeypatch):
    s63.run(args(tmp_path, "manifest"))
    monkeypatch.setattr(runner.Run, "setup", lambda *x: pytest.fail("spent before forecasting"))
    with pytest.raises(RuntimeError, match="estimated completion"):
        s63.run(args(tmp_path, "pilot"))
    with pytest.raises(ValueError, match="capped"):
        s63.run(args(tmp_path, "pilot", "--usd", "6"))


def test_ledger_concurrent_reservations_and_failed_work(tmp_path):
    a = Ledger(tmp_path, 1.0, rates(rate=1, retry=0))
    b = Ledger(tmp_path, 1.0, rates(rate=1, retry=0))
    with a.block("gpu-0", 3000):
        with pytest.raises(RuntimeError, match="exceeds"):
            with b.block("gpu-1", 602):
                pytest.fail("reservation collision")
    with pytest.raises(ArithmeticError):
        with b.block("retry", 1):
            raise ArithmeticError
    state = read(tmp_path / "ledger.json")
    assert not state["open"] and state["blocks"] == 2 and state["errors"] == 1
    assert len((tmp_path / "events.jsonl").read_text().splitlines()) == 2


def test_synthetic_restart_shards_audit_and_stale(tmp_path, monkeypatch):
    def job(*argv):
        return s63.run(args(tmp_path, *argv, "--toy"))

    job("manifest", "--pairs", "8", "--hosts", "lcm")
    first = job("pilot", "--max-blocks", "1", "--block", "5", "--cards", "2")
    assert first["pending"] == 107 and job("audit")["images"] == 5
    with pytest.raises(ValueError, match="missing score"):
        job("analyze")
    run = runner.Run(args(tmp_path, "pilot", "--toy"))
    c = run.cases[0]
    path, meta, score = run.files(c, "base")
    before = meta.stat().st_mtime_ns
    for i in ("0", "1"):
        assert not job("pilot", "--cards", "2", "--shard", i)["pending"]
        assert job("score", "--cards", "2", "--shard", i)["new"] == 112
    assert meta.stat().st_mtime_ns == before and job("pilot")["blocks"] == 0
    assert job("audit")["complete"] and job("score")["new"] == 0
    res = job("analyze")
    assert res["records"] == 224 and res["eligible"] == res["coverage"] == 196
    assert read(Path(res["directory"]) / "report.json")["synthetic"]
    assert job("analyze") == res
    for key, new in (
        ("direction", 1),
        ("stream", c["alternate"]),
        ("partner", "invalid"),
    ):
        with pytest.raises(ValueError, match="stale"):
            run.image({**c, key: new}, "base")
    orig = score.read_bytes()
    data = read(score)
    data["metrics"]["pick"] += 1
    publish(score, data, replace=True)
    with pytest.raises(ValueError, match="stale score"):
        job("audit")
    score.write_bytes(orig)
    path.write_bytes(b"not-an-image")
    with pytest.raises(ValueError, match="stale image"):
        job("analyze")
    monkeypatch.setattr(runner, "code_id", lambda: "new-revision")
    with pytest.raises(ValueError, match="conflicting"):
        job("pilot")


def test_split_gate_and_immutable_manifest(tmp_path):
    real = args(tmp_path, "manifest", "--split", "confirmation", "--pairs", "8")
    s63.run(real)
    with pytest.raises(ValueError, match="conflicting"):
        s63.run(args(tmp_path, "manifest", "--split", "confirmation"))
    with pytest.raises(ValueError, match="explicit"):
        s63.run(args(tmp_path, "confirm", "--split", "confirmation"))
    with pytest.raises(SystemExit):
        args(tmp_path, "confirm", "--split", "confirmation", "--toy")
    with pytest.raises(ValueError, match="reviewed"):
        s63.run(args(tmp_path, "freeze", "--split", "confirmation"))
    with pytest.raises(ValueError, match="create the manifest"):
        s63.run(args(tmp_path, "pilot"))


def test_confirmation_digest_revalidated_before_any_model(tmp_path, monkeypatch):
    # Isolate the lock gate from GPU development data. Exercise actual immutable
    # freeze and re-open logic, mock only the development input bindings.
    s63.run(args(tmp_path, "manifest", "--split", "confirmation", "--pairs", "8"))
    monkeypatch.setattr(
        runner,
        "lock_contents",
        lambda a, m, c: dict(manifest=digest(m), config=c, amendment=a.audit_n),
    )
    result = s63.run(args(tmp_path, "freeze", "--split", "confirmation", "--reviewed"))
    launch = args(tmp_path, "confirm", "--split", "confirmation", "--lock", result["digest"])
    assert runner.Run(launch).lock == result["digest"]
    launch.audit_n += 1
    with pytest.raises(ValueError, match="lock mismatch"):
        runner.Run(launch)
    launch.command = "pilot"
    with pytest.raises(ValueError, match="explicit"):
        runner.Run(launch)
