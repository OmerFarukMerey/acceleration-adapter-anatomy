"""Run a local studies 63–67 campaign on an already allocated GPU box. See docs/VAST.md."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import signal
import sys
import time

from s63_plan import (
    CARD_COUNTS,
    ROOT,
    code_id,
    design,
    device_ids,
    digest,
    forecast,
    publish,
    rates,
    read,
    sha,
    timing_suffix,
)
from vast_workers import Job, Meter, Workers, exclusive

HERE = Path(__file__).resolve().parent
CAMPAIGNS = {
    "benchmark": (),
    "pilot": ("s63",),
    "development": ("s63", "s65", "s66"),
    "restore": ("s65",),
    "hybrid": ("s66",),
    "knockout": ("knockout",),
    "confirm": ("confirm63", "confirm66"),
    "s67": ("s67",),
    "s67-donor": ("s67-donor",),
    "s67-matched": ("s67-matched",),
    "smoke": ("s63", "s65", "s66", "knockout", "s67", "s67-donor"),
}
ALL_STAGES = (*CAMPAIGNS["development"], "knockout", *CAMPAIGNS["confirm"], "s67", "s67-donor", "s67-matched")
GENERATE = dict(
    s63="pilot", s65="restore", s66="hybrid", knockout="restore", confirm63="confirm", confirm66="confirm"
)
TIMING = {"s67": "s67", "s67-donor": "s67-donor", "s67-matched": "s67-matched"}


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["plan", *CAMPAIGNS], nargs="?", default="benchmark")
    parser.add_argument("--root", type=Path, default=Path(os.getenv("VAST_STUDY_ROOT", ROOT / "runs/vast")))
    parser.add_argument("--cards", type=int, choices=CARD_COUNTS, default=4)
    parser.add_argument(
        "--hourly", type=float, default=1.266, help="USD per hour for the entire allocated machine"
    )
    parser.add_argument(
        "--usd", type=float, default=5.0, help="cumulative allowance for this root, tracked across retries"
    )
    parser.add_argument("--pairs", type=int, help="development pairs, default 64 (8 in smoke)")
    parser.add_argument("--seeds", type=int, choices=(2, 4), default=2)
    parser.add_argument("--retries", type=int, default=1)
    parser.add_argument("--timeout", type=float, help="optional seconds per child process")
    parser.add_argument("--queries", type=int, default=4096)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--block", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--refresh", action="store_true", help="re-measure instead of reusing a verified machine profile"
    )
    parser.add_argument("--captions", type=Path, default=os.environ.get("COCO_CAPTIONS"))
    parser.add_argument("--evaluator", type=Path, default=os.environ.get("GENEVAL_SCRIPT"))
    parser.add_argument("--weights", type=Path, default=os.environ.get("GENEVAL_WEIGHTS"))
    parser.add_argument("--detector-python", default=os.getenv("GENEVAL_PYTHON", sys.executable))
    parser.add_argument("--sd35", type=Path)
    parser.add_argument("--lock")
    parser.add_argument("--amendments", type=Path)
    parser.add_argument("--toy", action="store_true", help="isolated synthetic development only")
    a = parser.parse_args(argv)
    a.toy = a.toy or a.action == "smoke"
    if a.action == "confirm":
        if a.toy or not a.lock or not a.amendments or not a.amendments.is_file():
            parser.error("confirm requires a reviewed real lock and amendments")
        if a.pairs is not None:
            parser.error("confirmation counts come from the two locked manifests")
    elif a.lock or a.amendments:
        parser.error("lock arguments are only valid with the separate confirm action")
    if a.pairs is None:
        a.pairs = 8 if a.toy else 64
    if (
        min(a.repeats, a.batch, a.block) < 1
        or a.queries < 4
        or a.retries < 0
        or any(not math.isfinite(x) or x <= 0 for x in (a.hourly, a.usd))
        or (a.timeout is not None and (not math.isfinite(a.timeout) or a.timeout <= 0))
    ):
        parser.error("invalid workload parameters")
    design("pilot", a.pairs, a.seeds)
    a.root = a.root.resolve()
    a.kind = "synthetic" if a.toy else "real"
    if a.action != "plan" and not a.toy:
        if os.environ.get("WSP_HELDOUT"):
            parser.error("unset WSP_HELDOUT for these studies")
        if not a.evaluator or not a.evaluator.is_file() or not a.weights or not a.weights.is_dir():
            parser.error("set GENEVAL_SCRIPT and GENEVAL_WEIGHTS to local GenEval assets")
        exe = shutil.which(a.detector_python)
        if not exe:
            parser.error("set GENEVAL_PYTHON to the installed evaluator Python")
        # Do not resolve the Python symlink. Its virtual environment matters.
        a.detector_python = os.path.abspath(exe)
        if not a.action.startswith("s67"):
            if not a.captions:
                a.captions = (
                    Path(os.getenv("WSP_RUNS_DIR", ROOT / "runs"))
                    / "study/coco/annotations/captions_val2014.json"
                )
            if not a.captions.is_file():
                parser.error("set COCO_CAPTIONS to captions_val2014.json")
    return a


def stage_name(key):
    return {"confirm63": "s63", "confirm66": "s66", "s67-matched": "s67"}.get(key, key)


def directory(a, key):
    if key.startswith("s67"):
        setting = "matched-stepx" if key == "s67-matched" else "native"
        return a.root / "s67" / a.kind / setting / stage_name(key)
    split = "confirmation" if key.startswith("confirm") else "pilot"
    return a.root / "s63-67" / a.kind / split / stage_name(key)


def allowance(a, key):
    return min(a.usd, 5.0) if key == "s63" else a.usd


def estimate(a, key, measured=None):
    split = "confirmation" if key.startswith("confirm") else "pilot"
    sizes = dict(pairs=8 if key == "s67-donor" else a.pairs, seeds=a.seeds) if split == "pilot" else {}
    if split == "confirmation" and a.action == "confirm":
        manifest = read(directory(a, key).parent / "manifest.json")
        sizes = dict(pairs=manifest["pairs"], seeds=manifest["seeds"], hosts=manifest["hosts"])
    cfg = rates(rate=a.hourly / a.cards, **(measured or {}))
    return forecast(
        stage_name(key),
        split=split,
        **sizes,
        cards=a.cards,
        cfg=cfg,
        usd=allowance(a, key),
        block_queries=a.queries,
    )


def schedule(a, measured=None):
    stages = {k: estimate(a, k, (measured or {}).get(TIMING.get(k, "s63"))) for k in ALL_STAGES}
    return dict(
        stages=stages,
        hourly_machine_usd=a.hourly,
        measured_families=sorted(measured or {}),
        ideal_hours=sum(s["ideal_elapsed_hours"] for s in stages.values()),
        estimated_usd=sum(s["estimated_usd"] for s in stages.values()),
        disk_gb=sum(s["estimated_disk_GB_excluding_checkpoints"] for s in stages.values()),
        note="Standalone phase estimates. Extra benchmarks, imbalance, downloads, idle time, storage and bandwidth can cost more.",
    )


def command(a, key, action, *, shard=None, timings=None, query=None):
    tr = key.startswith("s67")
    cards = 1 if action == "select" else a.cards
    base = HERE / ("s67_transformers.py" if tr else "s63.py")
    args = [
        sys.executable,
        "-B",
        base,
        action,
        "--root",
        a.root,
        "--cards",
        cards,
        "--rate",
        a.hourly / a.cards,
        "--usd",
        allowance(a, key),
        "--batch",
        a.batch,
        "--block",
        a.block,
        "--repeats",
        a.repeats,
        "--queries",
        a.queries,
    ]
    if shard is not None:
        args += ["--shard", shard]
    if tr:
        args += ["--pairs", a.pairs, "--seeds", a.seeds]
        if a.sd35:
            args += ["--sd35", a.sd35]
        if key == "s67-donor":
            args += ["--donor"]
        if key == "s67-matched":
            args += ["--setting", "matched-stepx"]
    else:
        args += ["--stage", stage_name(key)]
        if key.startswith("confirm"):
            args += ["--split", "confirmation", "--lock", a.lock, "--amendments", a.amendments]
        elif a.action != "confirm":
            args += ["--pairs", a.pairs, "--seeds", a.seeds]
        if a.captions:
            args += ["--captions", a.captions]
    if a.toy:
        args += ["--toy"]
    else:
        args += ["--evaluator", a.evaluator, "--weights", a.weights, "--detector-python", a.detector_python]
    if action == "detect":
        args += ["--detector-retries", a.retries]
    if timings is not None:
        args += ["--timings", timings]
    if query is not None:
        args += ["--query", query]
    suffix = "" if shard is None else f"-{shard}"
    return Job(f"{key}-{action}{suffix}", tuple(map(str, args)), shard)


def verified_profile(folder, identity):
    report = read(folder / "benchmark.json")
    if (
        report.pop("digest", None) != digest(report)
        or report["identity"] != identity
        or report["timings"] != sha(folder / "timings.json")
        or (not identity["synthetic"] and report["detector"] != sha(folder / "genEval.json"))
    ):
        raise ValueError("invalid benchmark profile or timing digest")
    return report


def verify_workers(summary, stage, identity):
    """Bind even a cached measurement to the actual stage, hosts and GPU order."""
    records = summary.get("workers", [summary])
    devices = identity["machine"]["devices"]
    key = identity["stage"]
    if (
        summary["run"] != digest(read(stage / "run.json"))
        or summary["stage"] != stage_name(key)
        or summary["cards"] != len(devices)
        or summary["synthetic"] != identity["synthetic"]
        or [r["visible_devices"] for r in records] != devices
        or not summary["models"]
    ):
        raise ValueError("worker benchmark does not match this run or its devices")
    for host, measured in summary["models"].items():
        saved = read(stage / "models" / f"{host}.json")
        actual = saved["model"] if key.startswith("s67") else digest(saved)
        if actual != measured or saved["run"] != summary["run"] or saved["host"] != host:
            raise ValueError(f"worker benchmark model record changed for {host}")


class Campaign:
    def __init__(self, args, workers):
        self.a = args
        self.workers = workers
        self.base = workers.folder
        self.meter = workers.meter
        self.profiles = {}

    def one(self, key, action, **kwargs):
        job = command(self.a, key, action, **kwargs)
        logs = self.workers.run([job], retry=action != "detect")
        return logs[job.name]

    def shards(self, key, action, **kwargs):
        jobs = [command(self.a, key, action, shard=i, **kwargs) for i in range(self.a.cards)]
        self.workers.run(jobs, retry=action != "timing")

    def probe(self, mode, value, path):
        job = Job(mode, (sys.executable, "-B", str(HERE / "vast_bench.py"), mode, str(value), str(path)))
        self.workers.run([job], retry=False)
        return read(path)

    def check_machine(self):
        a = self.a
        if a.toy:
            return dict(devices=self.workers.devices, synthetic=True)
        from s64_metrics import detector_versions

        device_info = self.probe("hardware", a.cards, self.base / "hardware" / f"{time.time_ns()}.json")
        detector = detector_versions(a.evaluator, a.weights)
        return dict(
            hardware=device_info,
            devices=self.workers.devices,
            detector=detector,
            detector_python=a.detector_python,
            detector_python_sha=sha(a.detector_python),
        )

    def benchmark(self, key):
        """Only matching device, code, sampling, protocol and evaluator identities can resume."""
        a = self.a
        stage = directory(a, key)
        tr = key.startswith("s67")
        if tr:
            import s67_transformers as module

            args = module.options(list(command(a, key, "timing", shard=0).command[3:]))
            config = module.plan(args)["key"]
        else:
            import s63_run as module

            config = digest([module.config(a), read(stage.parent / "manifest.json")])
        identity = dict(
            machine=self.machine,
            code=code_id(),
            config=config,
            stage=key,
            batch=a.batch,
            repeats=a.repeats,
            synthetic=a.toy,
            python=sys.version,
        )
        folder = self.base / "probes" / key / digest(identity)
        pointer = folder / "current.json"
        if pointer.exists() and not a.refresh:
            active = read(pointer)
            if type(active) is not int:
                raise ValueError("invalid timing pointer")
            location = folder / str(active)
            report = verified_profile(location, identity)
            verify_workers(read(location / "timings.json"), stage, identity)
        else:
            self.meter.enter(key, pilot=key == "s63")
            started = time.time_ns()
            location = folder / str(started)
            self.shards(key, "timing")
            records = [
                read(stage / ("timings" + timing_suffix(a.cards, i) + ".json")) for i in range(a.cards)
            ]
            summary = module.combine_timings(records)
            verify_workers(summary, stage, identity)
            publish(location / "timings.json", summary)
            measured = summary["rates"].copy()
            detector_hash = None
            if not a.toy:
                spec = dict(
                    stage_dir=str(stage),
                    stage=stage_name(key),
                    cards=a.cards,
                    ledger=str(stage.parents[1] if tr else stage),
                    usd=allowance(a, key),
                    rates=rates(rate=a.hourly / a.cards),
                    evaluator=str(a.evaluator.resolve()),
                    weights=str(a.weights.resolve()),
                    detector_python=a.detector_python,
                )
                publish(location / "inputs.json", spec)
                result = self.probe("detector", location / "inputs.json", location / "genEval.json")
                measured["query"] = result["query"]
                detector_hash = sha(location / "genEval.json")
            report = dict(
                identity=identity,
                timings=sha(location / "timings.json"),
                rates=measured,
                detector=detector_hash,
                seconds=(time.time_ns() - started) / 1e9,
            )
            publish(location / "benchmark.json", dict(report, digest=digest(report)))
            verified_profile(location, identity)
            publish(pointer, started, replace=True)
        self.profiles[key] = dict(path=location / "timings.json", rates=report["rates"])
        return self.profiles[key]

    def stage(self, key):
        a = self.a
        profile = self.profiles[TIMING.get(key, "s63")]
        path = directory(a, key)
        self.meter.enter(key, pilot=key == "s63")
        # A fresh phase must fit before dispatch. On restart the core ledger
        # forecasts the actual unfinished work from individual receipts.
        cold = estimate(a, key, None if a.toy else profile["rates"])
        remaining = self.meter.remaining()
        if not a.toy and not (path / "records").exists():
            if cold["estimated_usd"] > remaining:
                raise RuntimeError(
                    f"{key} forecast exceeds ${remaining:.2f} remaining. See {self.base / 'forecast.json'}."
                )
            if shutil.disk_usage(a.root).free < 1e9 * cold["estimated_disk_GB_excluding_checkpoints"]:
                raise RuntimeError("insufficient disk for cold stage estimate")
        timed = dict(timings=profile["path"], query=profile["rates"].get("query"))
        self.shards(key, GENERATE.get(key, "generate"), **timed)
        self.shards(key, "score", **timed)
        log = self.one(key, "audit")
        status = read(log)
        if not status["complete"] or status["scored"] != cold["images_scored"] or status["failed"]:
            raise ValueError(f"incomplete {key} audit: {status}")
        if not a.toy:
            self.one(key, "detect", query=timed["query"])
        self.one(key, "select" if key == "s65" else "analyze")
        receipt = read(path / "analysis/complete.json")
        if (
            receipt["synthetic"] != a.toy
            or receipt["coverage"] != receipt["eligible"]
            or receipt["run"] != digest(read(path / "run.json"))
            or key.startswith("confirm")
            and receipt["lock"] != a.lock
        ):
            raise ValueError("invalid or incomplete final analysis")
        if not key.startswith("s67"):
            self.one(key, "blind")
        self.workers.event(event="verified", stage=key, run=receipt["run"], scored=status["scored"])
        return dict(stage=key, scored=status["scored"], analysis=path / "analysis")

    def prerequisites(self):
        a = self.a
        if a.action not in ("s67-donor", "hybrid", "restore", "knockout"):
            return
        required = "s67" if a.action == "s67-donor" else "s63"
        path = directory(a, required)
        marker = path / "analysis/complete.json"
        if not marker.is_file():
            raise ValueError(f"complete {required} with detector labels before {a.action}")
        record = read(marker)
        if (
            record["synthetic"] != a.toy
            or record["run"] != digest(read(path / "run.json"))
            or not record["eligible"]
            or record["coverage"] != record["eligible"]
        ):
            raise ValueError("invalid prerequisite analysis")
        if a.action in ("hybrid", "knockout"):
            import s63_run
            from s66 import selected_rule
            from types import SimpleNamespace

            selected_rule(SimpleNamespace(root=s63_run.root_path(a), conf=s63_run.config(a), toy=a.toy))
        status = read(self.one(required, "audit"))
        if not status["complete"]:
            raise ValueError("missing reference images or scores")

    def execute(self):
        a = self.a
        tasks = CAMPAIGNS[a.action]
        self.meter.enter(
            "s63" if a.action in ("pilot", "benchmark", "development") else "preflight",
            pilot=a.action in ("pilot", "benchmark", "development"),
        )
        self.prerequisites()
        if a.action == "confirm":
            # Revalidate the locked transfer design before starting even a timing worker.
            self.one("confirm63", "audit")
        elif not a.action.startswith("s67"):
            self.one("s63", "manifest")
        self.machine = self.check_machine()
        completed = []
        for key in tasks or ("s63",):
            family = TIMING.get(key, "s63")
            if family not in self.profiles:
                self.benchmark(family)
                measured = {k: v["rates"] for k, v in self.profiles.items()} if not a.toy else {}
                report = schedule(a, measured)
                report.update(remaining_usd=self.meter.remaining(), synthetic=a.toy)
                if family == "s63" and not a.toy:
                    pilot_usd = report["stages"]["s63"]["estimated_usd"]
                    report["cold_pilot_fits"] = pilot_usd <= min(
                        report["remaining_usd"], 5 - self.meter.state["stages"].get("s63", 0)
                    )
                publish(self.base / "forecast.json", report, replace=True)
            if tasks:
                completed.append(self.stage(key))
        return dict(
            action=a.action,
            synthetic=a.toy,
            completed=completed,
            profiles=self.profiles,
            hardware=self.machine.get("hardware"),
            cold_pilot_fits=report.get("cold_pilot_fits"),
            cold_pilot_usd=report["stages"]["s63"]["estimated_usd"],
            all_stages_ideal_hours=report["ideal_hours"],
            all_stages_estimated_usd=report["estimated_usd"],
            measured_families=report["measured_families"],
            forecast=self.base / "forecast.json",
            meter=self.base / "wall.json",
            logs=self.workers.logs,
            warning="Check provider billing. This command cannot stop the rented instance.",
        )


def main(argv=None):
    a = options(argv)
    if a.action == "plan":
        return schedule(a)
    devices = list(map(str, range(a.cards))) if a.toy else device_ids(a.cards)
    folder = a.root / "coordinator" / a.kind
    with exclusive(folder) as lock:
        meter = Meter(folder, a.hourly, a.usd, synthetic=a.toy)
        workers = Workers(folder, devices, lock_fd=lock, meter=meter, retries=a.retries, timeout=a.timeout)
        try:
            return Campaign(a, workers).execute()
        finally:
            meter.snapshot(force=True)


if __name__ == "__main__":

    def stop(signum, frame):
        raise SystemExit(128 + signum)

    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, stop)
    print(json.dumps(main(), indent=2, default=str, allow_nan=False))
