"""Disposable machine and evaluator probes. Launched as local subprocesses by vast.py."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import time

from s63_plan import Ledger, device_ids, publish, read


def hardware(cards):
    """Check logical devices after CUDA_VISIBLE_DEVICES remapping in a fresh process."""
    import torch

    if torch.cuda.device_count() != cards:
        raise RuntimeError(f"need {cards} visible CUDA devices, got {torch.cuda.device_count()}")
    devices = []
    for i in range(cards):
        p = torch.cuda.get_device_properties(i)
        uuid = str(getattr(p, "uuid", ""))
        if not uuid or uuid == "None" or p.total_memory < 22 * 2**30:
            raise RuntimeError(f"device {i} must expose a UUID and at least 22 GiB of VRAM")
        with torch.cuda.device(i):
            # Detect unusable devices before any model initialization.
            check = torch.ones(32, device="cuda").sum().item()
            if check != 32:
                raise RuntimeError("CUDA device arithmetic failed")
        devices.append(dict(uuid=uuid, name=p.name, bytes=p.total_memory, compute=[p.major, p.minor]))
    if len({d["uuid"] for d in devices}) != cards:
        raise ValueError("duplicate visible GPU UUIDs")
    return dict(devices=devices, torch=str(torch.__version__), cuda=torch.version.cuda)


def timing_rows(path, stage, cards):
    from s63_run import timing_image

    if stage.startswith("s67"):
        from s67_transformers import timing_case
    else:
        from s63_run import timing_case
    from s63_plan import timing_suffix

    rows = []
    for shard in range(cards):
        sample = read(path / ("timings" + timing_suffix(cards, shard) + ".json"))
        if sample["synthetic"] or sample["shard"] != shard or sample["stage"] != stage:
            raise ValueError("GenEval benchmark requires real, matching timing rows")
        for info in sample["samples"]:
            host = info["host"]
            case = timing_case(host, shard)
            for arm in info["arms"]:
                image = timing_image(path, host, arm, cards, shard)
                rows.append(dict(**case, arm=arm, image=str(image)))
    return rows


def marginal_seconds(small, large, devices):
    """Estimate incremental query time in fresh processes, excluding fixed launch cost."""

    def lookup(probe):
        records = probe["timings"]
        if len(records) != len(devices) or {r["device"] for r in records} != set(devices):
            raise RuntimeError("benchmark did not exercise every detector device once")
        if any(not math.isfinite(r["seconds"]) or r["seconds"] <= 0 or r["queries"] <= 0 for r in records):
            raise ValueError("invalid detector timing")
        return {r["device"]: r for r in records}

    a, b = lookup(small), lookup(large)
    slopes = []
    for device in devices:
        extra = b[device]["queries"] - a[device]["queries"]
        if extra <= 0:
            raise ValueError("incomplete detector timing grid")
        slopes.append((b[device]["seconds"] - a[device]["seconds"]) / extra)
    # Cold initialization can mask marginal work. Keep the planning floor.
    return max(0.0, max(slopes)) * 1.2


def detector(spec, folder):
    import s64_metrics

    devices = device_ids(spec["cards"])
    rows = timing_rows(Path(spec["stage_dir"]), spec["stage"], len(devices))
    cfg = spec["rates"]
    ledger = Ledger(Path(spec["ledger"]), spec["usd"], cfg, cards=len(devices))
    kw = dict(evaluator=Path(spec["evaluator"]), weights=Path(spec["weights"]))
    runs = []
    # Aim for at least ~100 additional predicates per device. Repeated
    # sanity images are for throughput only and never enter study records.
    n = s64_metrics.query_count(rows)
    copies = 1 + math.ceil(100 * len(devices) / n)
    for mult in (1, copies):
        r = [dict(row, id=f"{row['id']}-probe-{j}") for j in range(mult) for row in rows]
        dest = folder / f"detector-{mult}"
        s64_metrics.export_detector(r, dest, **kw)

        def charge(block, queries, remaining, *, shard=0, remaining_blocks=None):
            load = cfg["setup"] / 6
            return ledger.block(
                "probe-detector-" + str(block),
                load + cfg["query"] * queries,
                (remaining_blocks or 1) * load + remaining * cfg["query"],
                shard=shard,
            )

        start = time.monotonic()
        timed = s64_metrics.run_detector(
            dest,
            **kw,
            python=spec["detector_python"],
            callback=charge,
            devices=devices,
            block_size=max(4096, n * mult + 3),
        )
        timed["wall_seconds"] = time.monotonic() - start
        if any(
            row.get("detector_error") or row["semantic"] is None
            for row in s64_metrics.import_detector(r, dest, **kw)
        ):
            raise RuntimeError("invalid GenEval benchmark verdicts")
        runs.append(timed)
    return dict(probes=runs, query=max(cfg["query"], marginal_seconds(*runs, devices)))


if __name__ == "__main__":
    mode, value, out = sys.argv[1:]
    path = Path(out)
    if mode == "hardware":
        result = hardware(int(value))
    elif mode == "detector":
        result = detector(read(value), path.parent)
    else:
        raise ValueError("unknown benchmark mode")
    publish(path, result)
