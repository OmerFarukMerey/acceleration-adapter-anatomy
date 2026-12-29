"""Fixed S68-v1 design, conservative workload forecasts and persistent one-GPU limits."""

from __future__ import annotations

from contextlib import contextmanager
import fcntl
import math
from pathlib import Path
import time

from s63_plan import ROOT, code_id, digest, publish, read, sha

VERSION = "s68-v1"
HERE = Path(__file__).resolve().parent
PROTOCOL = ROOT / "docs/S68_PROTOCOL.md"
S67 = ROOT / "results/study/s63_67/s67"
ARMS = ("B", "F", "M", "WL", "WF", "AL", "AF", "WN", "AN", "R")
COMPONENT = "stepx_learned"
BATCH = 8
QUERIES = 1024
RATE = 0.89
STATISTICS = dict(
    primary="stepx4:AN-WN:pick",
    seed=68001,
    draws=10000,
    alpha=0.05,
    unit="scene pair",
    mixture=[64, 32, 16, 16],
    audit_seed=68002,
)
# Byte digests disallow changing a model receipt while retaining its original run id.
SOURCES = {
    "stepx4": (
        "native",
        "stepx4",
        "caaac82afaaad48fdbb91b65a912ace325c4ab10d3d568e03902d486d8bd4066",
    ),
    "turbo4": (
        "native",
        "turbo4",
        "4b91571c3385f403eb15698e05eaafa23792cf6ed4563da3349b2d63254e089c",
    ),
    "turbo4_matched": (
        "matched-stepx",
        "turbo4",
        "ed126684a552540cfce6080044e768b1e0a28f49c039b7b59e6ebe9f46c8ed92",
    ),
}
RUNS = {
    "native": "90a93f4f65c274d82034a319e2dae3676fbc4062b8861d9ce81ccee7fdc6a056",
    "matched-stepx": "569b2c7dc2560a44e8ba3823384b5dfae41406680d3f5e267508470ab301dde7",
}


def arms(host):
    return ("B", "F", "M", "WL", "WF", "AF") if host == COMPONENT else ARMS


def settings(host):
    setting, key, expected = SOURCES["stepx4" if host == COMPONENT else host]
    src = S67 / setting / "models" / (key + ".json")
    receipt = read(src)
    plan = read(S67 / setting / "run.json")
    if (
        sha(src) != expected
        or receipt["synthetic"]
        or digest(plan) != RUNS[setting]
        or receipt["run"] != RUNS[setting]
    ):
        raise ValueError("invalid S67 source")
    model = receipt["model"]
    cfg = plan["settings"]
    h = dict(cfg["hosts"][key], rev=model["source"]["adapter_revision"])
    spec = dict(
        base=cfg["base"], rev=model["source"]["base_revision"], setting=setting, hosts={key: h}
    )
    return key, spec, model


def identity():
    paths = sorted(
        p for p in HERE.rglob("*") if p.is_file() and p.suffix in (".py", ".csv", ".json")
    )
    return dict(
        protocol=sha(PROTOCOL),
        dependencies=code_id(),
        files={str(p.relative_to(HERE)): sha(p) for p in paths},
    )


def choices(core=False, matched=False, component=False):
    if core and matched:
        raise ValueError("matched Turbo requires native Turbo")
    return (
        ["stepx4"]
        + ([] if core else ["turbo4"])
        + (["turbo4_matched"] if matched else [])
        + ([COMPONENT] if component else [])
    )


def positive(x):
    if type(x) not in (int, float) or not math.isfinite(x) or x <= 0:
        raise ValueError("explicit positive finite workload limit or rate required")
    return x


def defaults(host):
    # S67 benchmark_s67[-matched].json had 3.158 / 0.779s generation,
    # ~0.04s scoring and a 0.35s planning allowance per detector query.
    return dict(
        generate=4.0 if host == "turbo4" else 1.5, score=0.10, query=0.45, setup=600.0, png=900_000
    )


def forecast(hosts, *, qa=False, measured=None, rate=RATE):
    """One active GPU. QA reserves all 32 calibration trajectories even if reusable."""
    items = {}
    for host in hosts:
        r = measured[host] if measured is not None else defaults(host)
        for v in r.values():
            positive(v)
        n_arms = len(arms(host))
        pairs = 4 if qa else 128
        n = 4 * pairs * n_arms
        q = (36 if qa else 1280) * n_arms
        # QA: one trusted pair of trajectories for two disjoint examples, extra
        # component parity and a warmup. Confirmation rechecks parity on QA.
        extra = (
            32 + 4 + 1 + int(host in ("stepx4", COMPONENT)) if qa else 2 + int(host == COMPONENT)
        )
        generation = (n + extra) * r["generate"]
        scoring = (n + (BATCH if qa else 0)) * r["score"]
        detection = q * r["query"]
        reserve = 1.20 * (generation + scoring + detection + r["setup"])
        disk = math.ceil(n * (r["png"] + 24_000) + q * 32_768 + 150_000_000)
        items[host] = dict(
            pairs=pairs,
            cases=pairs * 4,
            arms=list(arms(host)),
            images=n,
            eligible=(12 if qa else 448) * n_arms,
            predicates=q,
            extra_paths_max=extra,
            denoiser_calls_max=4 * (n + extra),
            generation_seconds=generation,
            score_seconds=scoring,
            detector_seconds=detection,
            setup_seconds=r["setup"],
            bytes=disk,
            gpu_hours=reserve / 3600,
            usd=reserve / 3600 * rate,
            rates=r,
        )
    groups = {}
    for g in ("main", "component"):
        panels = [row for h, row in items.items() if (h == COMPONENT) == (g == "component")]
        if panels:
            groups[g] = sum(p["gpu_hours"] for p in panels)
    return dict(
        phase="qa" if qa else "confirmation",
        basis="disjoint QA" if measured else "planning only",
        panels=items,
        hours_by_allowance=groups,
        gpu_hours=sum(groups.values()),
        elapsed_hours_single_gpu=sum(groups.values()),
        usd=sum(groups.values()) * positive(rate),
        usd_per_hour=rate,
        workload_reserve=0.20,
        images=sum(r["images"] for r in items.values()),
        bytes_excluding_local_models=sum(r["bytes"] for r in items.values()),
    )


def check_limits(forecast, limits):
    if limits.keys() != forecast["hours_by_allowance"].keys():
        raise ValueError("separate allowances required for selected panels")
    for k, v in forecast["hours_by_allowance"].items():
        if positive(limits[k]) < v:
            raise ValueError(f"{k} needs {v:.4f} GPU hours before launch; budget refused")


@contextmanager
def exclusive(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".writer").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


class Meter:
    """One writer. An abrupt exit conservatively debits the interrupted reservation."""

    def __init__(self, path, binding, hours):
        self.path = path
        limit = positive(hours) * 3600
        marker = path.with_suffix(".started")
        if not path.exists():
            if marker.exists():
                raise ValueError("missing workload ledger")
            self.state = dict(binding=binding, limit=limit, spent=0, events=[], pending=None)
            self._write()
        publish(marker, dict(binding=binding, limit=limit))
        self.state = read(path)
        s = self.state
        signature = s.pop("digest")
        if digest(s) != signature:
            raise ValueError("corrupt workload ledger")
        if (
            s["binding"] != binding
            or s["limit"] != limit
            or sum(e["seconds"] for e in s["events"]) != s["spent"]
        ):
            raise ValueError("stale budget")
        if s["pending"]:
            self._finish(s["pending"]["reserved"], "interrupted")

    def _write(self):
        publish(self.path, dict(**self.state, digest=digest(self.state)), replace=True)

    def _finish(self, seconds, status):
        s = self.state
        s["events"].append(dict(**s["pending"], seconds=seconds, status=status))
        s.update(spent=sum(e["seconds"] for e in s["events"]), pending=None)
        self._write()

    @contextmanager
    def block(self, name, seconds, remaining=None):
        s = self.state
        seconds = positive(seconds)
        if s["pending"] or s["spent"] + max(seconds, positive(remaining or seconds)) > s["limit"]:
            raise RuntimeError(f"insufficient remaining GPU-hour allowance before {name}")
        s["pending"] = dict(name=name, reserved=seconds, forecast=remaining or seconds)
        self._write()
        start = time.monotonic()
        try:
            yield
        except BaseException:
            self._finish(time.monotonic() - start, "error")
            raise
        else:
            self._finish(time.monotonic() - start, "ok")
            if s["spent"] > s["limit"]:
                raise RuntimeError("workload allowance consumed; stopping after this block")
