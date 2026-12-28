"""Offline tests of the same coordinator used on a provisioned machine."""

import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/study"))
import vast  # noqa: E402
import vast_workers as workers  # noqa: E402
from vast_bench import hardware, marginal_seconds  # noqa: E402
from s63_plan import digest, publish, read, sha  # noqa: E402


def test_standalone_plan_uses_machine_rate(tmp_path):
    raw = subprocess.check_output(
        [sys.executable, "-B", "-S", vast.__file__, "plan", "--root", str(tmp_path), "--hourly", "1.266"],
        cwd=tmp_path,
    )
    plan = json.loads(raw)
    assert not any(tmp_path.iterdir())
    assert plan["estimated_usd"] == pytest.approx(plan["ideal_hours"] * 1.266)
    assert plan["stages"]["confirm63"]["cases"] == 10240
    assert plan["stages"]["confirm66"]["images_scored"] == 51200
    for phase in plan["stages"].values():
        assert phase["active_cards"] == 4
        assert phase["assumptions"]["rate"] == pytest.approx(0.3165)
        assert phase["detector_starts_upper"] % 4 == 0


def test_stage_boundaries_and_unsafe_arguments(tmp_path):
    assert "confirm63" not in vast.CAMPAIGNS["development"]
    for args in (
        ["confirm", "--toy"],
        ["confirm"],
        ["plan", "--hourly", "nan"],
        ["benchmark", "--toy", "--lock", "bad"],
        ["plan", "--cards", "3"],
    ):
        with pytest.raises(SystemExit):
            vast.options(args)
    opts = vast.options(["development", "--toy", "--usd", "20"])
    assert vast.allowance(opts, "s63") == 5 and vast.allowance(opts, "s65") == 20
    for x in ("s67-donor", "hybrid", "knockout", "restore"):
        with pytest.raises(ValueError, match="complete"):
            vast.main([x, "--toy", "--root", str(tmp_path)])
    assert not list(tmp_path.rglob("timings*.json"))


def test_hardware_gate_rejects_missing_aliased_and_small_cards(monkeypatch):
    import torch

    devices = [
        SimpleNamespace(uuid=str(i), total_memory=24 * 2**30, name="test", major=8, minor=9) for i in range(4)
    ]
    monkeypatch.setattr(torch.cuda, "device_count", lambda: len(devices))
    monkeypatch.setattr(torch.cuda, "get_device_properties", devices.__getitem__)
    monkeypatch.setattr(torch.cuda, "device", lambda i: torch.device("cpu"))
    cpu_ones = torch.ones
    monkeypatch.setattr(torch, "ones", lambda n, device: cpu_ones(n, device="cpu"))
    assert len(hardware(4)["devices"]) == 4
    devices[3].uuid = "0"
    with pytest.raises(ValueError, match="duplicate"):
        hardware(4)
    devices[3].total_memory = 16 * 2**30
    with pytest.raises(RuntimeError, match="22 GiB"):
        hardware(4)
    devices.pop()
    with pytest.raises(RuntimeError, match="got 3"):
        hardware(4)


def test_short_and_long_detector_launches():
    devices = ["1", "7", "6", "4"]

    def trial(n):
        return dict(
            timings=[dict(device=g, queries=n, seconds=30 + n * (i + 1) / 10) for i, g in enumerate(devices)]
        )

    assert marginal_seconds(trial(10), trial(100), devices) == pytest.approx(0.48)
    with pytest.raises(ValueError):
        marginal_seconds(trial(10), trial(10), devices)
    bad = trial(100)
    bad["timings"][0]["device"] = "4"
    with pytest.raises(RuntimeError, match="every detector device"):
        marginal_seconds(trial(10), bad, devices)


def test_no_stale_machine_profile(tmp_path):
    profile = dict(synthetic=False, gpu="one")
    for f in ("timings.json", "genEval.json"):
        publish(tmp_path / f, {"probe": f})
    body = dict(
        identity=profile, timings=sha(tmp_path / "timings.json"), detector=sha(tmp_path / "genEval.json")
    )
    publish(tmp_path / "benchmark.json", dict(body, digest=digest(body)))
    assert vast.verified_profile(tmp_path, profile) == body
    with pytest.raises(ValueError):
        vast.verified_profile(tmp_path, dict(profile, gpu="two"))
    publish(tmp_path / "genEval.json", {}, replace=True)
    with pytest.raises(ValueError):
        vast.verified_profile(tmp_path, profile)


def test_recover_just_the_failed_shard_on_another_device(tmp_path):
    stub = tmp_path / "stub.py"
    stub.write_text("""import os,sys
from pathlib import Path
p=Path(sys.argv[1])/sys.argv[2]
d=os.environ['CUDA_VISIBLE_DEVICES']
assert ',' not in d
assert os.environ['WSP_DEVICE']=='cuda'
assert os.environ['HF_HUB_OFFLINE']=='1'
with p.open('a') as f:
    print(d,file=f)
if sys.argv[2]=='1' and d=='7':
    sys.exit(42)
""")
    devices = ["1", "7", "6", "4"]
    jobs = [
        workers.Job(f"probe-{i}", (sys.executable, str(stub), str(tmp_path), str(i)), i) for i in range(4)
    ]
    with workers.exclusive(tmp_path) as fd:
        with pytest.raises(RuntimeError, match="active"):
            with workers.exclusive(tmp_path):
                pytest.fail("allowed two coordinators")
        pool = workers.Workers(tmp_path, devices, lock_fd=fd, meter=workers.Meter(tmp_path, 1, 5), retries=1)
        assert len(pool.run(jobs)) == 4
        with pytest.raises(ValueError, match="shard"):
            pool.run([jobs[1], workers.Job("duplicate", jobs[1].command, 1)])
        bad = workers.Job("reject", (sys.executable, "-c", "raise ValueError('invalid input')"), 0)
        with pytest.raises(RuntimeError, match="invalid input"):
            pool.run([bad])
    for i, d in enumerate(devices):
        results = (tmp_path / str(i)).read_text().splitlines()
        assert results[0] == d
        if i == 1:
            assert len(results) == 2 and results[1] != d
        else:
            assert results == [d]
    events = [json.loads(r) for r in (tmp_path / "events.jsonl").read_text().splitlines()]
    assert len([e for e in events if e["job"] == "reject" and e["event"] == "start"]) == 1


def test_wall_meter_cumulative_pilot_cap(tmp_path, monkeypatch):
    counter = [0]
    monkeypatch.setattr(workers.time, "monotonic", lambda: counter[0])
    ledger = workers.Meter(tmp_path, 1.25, 20)
    ledger.enter("s63", pilot=True)
    counter[0] += 3600
    ledger.snapshot(force=True)
    assert read(tmp_path / "wall.json")["usd"] == 1.25
    again = workers.Meter(tmp_path, 1.25, 20)
    again.enter("s63", pilot=True)
    assert again.remaining() == 3.75
    counter[0] += 3 * 3600
    with pytest.raises(RuntimeError, match="exhausted"):
        again.check()
    again.enter("s65")
    assert again.remaining() == 15


def test_benchmark_failure_prevents_dispatch(tmp_path, monkeypatch):
    def refuse(*args):
        raise RuntimeError("probe failed")

    monkeypatch.setattr(vast.Campaign, "benchmark", refuse)
    with pytest.raises(RuntimeError, match="probe failed"):
        vast.main(["pilot", "--root", str(tmp_path), "--toy"])
    assert not list(tmp_path.rglob("records"))


def test_four_process_pilot_and_restart(tmp_path):
    opts = ["pilot", "--root", str(tmp_path), "--toy", "--block", "64", "--repeats", "1"]
    result = vast.main(opts)
    assert result["synthetic"] and result["completed"][0]["scored"] == 672
    path = result["completed"][0]["analysis"]
    assert read(path / "complete.json")["coverage"] == 588
    summary = read(result["profiles"]["s63"]["path"])
    assert len(summary["workers"]) == 4
    assert read(result["forecast"])["measured_families"] == []
    image = next((path.parent / "records").rglob("*.png"))
    initial = image.stat().st_mtime_ns
    again = vast.main(opts)
    assert again["profiles"] == result["profiles"]
    assert initial == image.stat().st_mtime_ns
    assert not (tmp_path / "s63-67/real").exists()
    assert not list(tmp_path.rglob("confirmation"))
    assert len(list(result["logs"].glob("*-s63-timing-*.log"))) == 4
    model = path.parent / "models/lcm.json"
    publish(model, {**read(model), "model": {"changed": True}}, replace=True)
    with pytest.raises(ValueError, match="model record changed"):
        vast.main(opts)
