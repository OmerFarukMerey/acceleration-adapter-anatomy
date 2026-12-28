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


def test_four_card_work_is_paired_and_rotated():
    from collections import Counter
    from s64_manifest import make_manifest

    m = make_manifest("pilot", 64, 2, ["lcm", "flash"])
    workers = [[c for c in m["cases"] if runner.assigned(c, i, 4)] for i in range(4)]
    pairs = [{c["pair"] for c in worker} for worker in workers]
    assert len(set.union(*pairs)) == sum(map(len, pairs)) == 64
    for i, worker in enumerate(workers):
        assert len(worker) == len(m["cases"]) // 4
        assert all(runner.assigned(c, i % 2, 2) for c in worker)
        assert Counter(c["task"] for c in worker) == dict(color=64, count=32, spatial=16, unrelated=16)
    p = forecast(cards=4, pairs=8, cfg={"rate": 1.266 / 4})
    assert p["cases"] == 96 and p["detector_starts_upper"] == 4
    assert p["machine_usd_per_hour"] == 1.266
    assert p["estimated_usd"] == pytest.approx(p["ideal_elapsed_hours"] * 1.266)


def test_worker_visibility_and_cross_grid_locks(tmp_path, monkeypatch):
    from s63_plan import device_ids, producer_lock

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert device_ids(4) == ["0", "1", "2", "3"]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-abc,7, 2,4")
    assert device_ids(4) == ["GPU-abc", "7", "2", "4"]
    for bad in ("", "1,2", "1,3,4,1", "-1,0,1,2", "0,01,2,3"):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", bad)
        with pytest.raises(ValueError):
            device_ids(4)
    with producer_lock(tmp_path, 4, 3):
        with producer_lock(tmp_path, 2, 0):
            pass
        for cards, worker in ((1, 0), (2, 1), (4, 3)):
            with pytest.raises(RuntimeError, match="overlapping"):
                with producer_lock(tmp_path, cards, worker):
                    pytest.fail("overlapping card")
    with producer_lock(tmp_path, 1, 0):
        pass


def test_four_card_timing_and_scoring_from_same_grid(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from s63_plan import timing_suffix

    s63.run(args(tmp_path, "manifest", "--pairs", "8", "--hosts", "lcm", "--toy"))

    def invoke(command, shard, *extra):
        return s63.run(args(tmp_path, command, "--toy", "--cards", "4", "--shard", str(shard), *extra))

    base = tmp_path / "s63-67/synthetic/pilot/s63"
    with ThreadPoolExecutor(max_workers=4) as pool:
        measurements = list(pool.map(lambda i: invoke("timing", i, "--repeats", "1"), range(4)))
        for i, item in enumerate(measurements):
            assert item == read(base / f"timings{timing_suffix(4, i)}.json")
            assert runner.timing_image(base, "lcm", "full", 4, i).is_file()
            assert item["samples"][0]["case"] == runner.timing_case("lcm", i)["id"]
            assert item["shard"] == i
        assert {runner.timing_case("lcm", i)["task"] for i in range(4)} == {"color", "count", "spatial"}
        result = runner.combine_timings(measurements[::-1])
        for k, v in result["rates"].items():
            assert v == max(r["rates"][k] for r in measurements)
        with pytest.raises(ValueError):
            runner.combine_timings(measurements[:-1])
        with pytest.raises(ValueError):
            runner.combine_timings(measurements[:3] + measurements[:1])
        with pytest.raises(ValueError):
            runner.combine_timings([{**measurements[0], "rates": {"single": 0}}] + measurements[1:])
        out = tmp_path / "combined.json"
        publish(out, result)
        with pytest.raises(SystemExit):
            args(tmp_path, "plan", "--timings", str(out))
        assert (
            args(tmp_path, "plan", "--toy", "--cards", "4", "--timings", str(out), "--single", "1e-9").cfg[
                "single"
            ]
            == result["rates"]["single"]
        )
        assert invoke("pilot", 0, "--max-blocks", "1", "--block", "4")["pending"] == 52
        assert all(
            r["pending"] == 0 for r in pool.map(lambda i: invoke("pilot", i, "--timings", str(out)), range(4))
        )
        assert all(
            r["new"] == 56 for r in pool.map(lambda i: invoke("score", i, "--timings", str(out)), range(4))
        )
    assert s63.run(args(tmp_path, "audit", "--toy"))["complete"]


def test_detector_coordinator_uses_visible_cards_and_budget(tmp_path, monkeypatch):
    import s64_metrics

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "5,2,3,0")
    s63.run(args(tmp_path, "manifest", "--pairs", "8", "--hosts", "lcm"))
    monkeypatch.setattr(runner.Run, "records", lambda self: [])
    monkeypatch.setattr(s64_metrics, "export_detector", lambda *a, **k: None)

    def stub(*a, devices, callback, retries, **kw):
        assert devices == ["5", "2", "3", "0"] and retries == 2
        for i in range(4):
            with callback(i, 1, 4 - i, shard=i, remaining_blocks=4 - i):
                pass
        return "ok"

    monkeypatch.setattr(s64_metrics, "run_detector", stub)
    assert s63.run(args(tmp_path, "detect", "--cards", "4", "--detector-retries", "2")) == "ok"
    events = (tmp_path / "s63-67/real/pilot/s63/events.jsonl").read_text().splitlines()
    assert [json.loads(e)["shard"] for e in events] == list(range(4))
    with pytest.raises(SystemExit):
        args(tmp_path, "detect", "--cards", "4", "--shard", "3")


def test_four_card_simultaneous_reservations(tmp_path):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    ledger = Ledger(tmp_path, 1.0, rates(rate=1.0, retry=0.0), cards=4)
    barrier = threading.Barrier(4, timeout=4)

    def job(i):
        with ledger.block("parallel", 900, shard=i):
            barrier.wait()
            if i == 0:
                with pytest.raises(RuntimeError, match="exceeds"):
                    with ledger.block("excess", 0.01):
                        pytest.fail("overbooked ledger")
            barrier.wait()

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(job, range(4)))
    state = read(tmp_path / "ledger.json")
    assert not state["open"] and state["blocks"] == 4


def test_peer_forecast_tracks_each_worker_without_waiting_for_slow_shard(tmp_path):
    s63.run(args(tmp_path, "manifest", "--toy", "--pairs", "8", "--hosts", "lcm"))
    run = runner.Run(args(tmp_path, "pilot", "--cards", "4", "--toy"))
    # Track three peers independently, even with unfinished earlier pair IDs.
    peers = runner._OtherWorkers()
    jobs = [(c, "full") for c in run.cases]
    peers.add(run, jobs, 1, lambda _: 2.0)
    assert peers.remaining() == 48
    for c in run.cases:
        if runner.assigned(c, 3, 4):
            publish(run.files(c, "full")[1], {"fixture": True})
    assert peers.remaining() == 32
    assert peers.remaining() == 32
    # A fresh worker resuming with a partial grid sees the same outstanding work.
    resumed = runner._OtherWorkers()
    resumed.add(run, jobs, 1, lambda _: 2.0)
    assert resumed.remaining() == peers.remaining()
    assert resumed.hosts == {(1, "lcm"), (2, "lcm")}
