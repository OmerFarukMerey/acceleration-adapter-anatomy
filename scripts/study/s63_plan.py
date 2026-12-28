"""Offline plans and a shared, fail-closed workload ledger for Studies 63–67."""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import re
from contextlib import ExitStack, contextmanager
from pathlib import Path
import tempfile
import time
import uuid

ARMS = ("base", "full", "mean", "reciprocal", "prompt_only", "noise_only", "both")
CARD_COUNTS = (1, 2, 4)
PAIRED = frozenset(ARMS[3:])
DEV = ("lcm", "hyper4", "flash")
ALL = DEV + ("tcd", "pcm")
# Planning placeholders in seconds, not measurements. Scoring includes full-reference reads.
DEFAULTS = dict(
    single=3.0,
    dual=5.0,
    score=0.35,
    query=0.35,
    setup=900.0,
    sd35_single=12.0,
    sd35_dual=22.0,
    retry=0.10,
    rate=0.89,
)
ROOT = Path(__file__).resolve().parents[2]


def _worker(cards, shard):
    if type(cards) is not int or cards not in CARD_COUNTS or type(shard) is not int or not 0 <= shard < cards:
        raise ValueError("expected 1, 2 or 4 cards and a valid zero-based shard")


def validate_devices(ids):
    if isinstance(ids, (str, bytes)):
        raise ValueError("expected a sequence of GPU identifiers")
    ids = [str(s).strip() for s in ids]
    if (
        not ids
        or len(set(ids)) != len(ids)
        or any(not re.fullmatch(r"0|[1-9][0-9]*|(?:GPU|MIG)-[A-Za-z0-9][A-Za-z0-9/-]*", s) for s in ids)
    ):
        raise ValueError("expected distinct CUDA GPU identifiers")
    return ids


def device_ids(cards):
    """Select visible physical identifiers before forking isolated CUDA workers."""
    _worker(cards, 0)
    visible = os.getenv("CUDA_VISIBLE_DEVICES")
    if visible is None:
        return list(map(str, range(cards)))
    ids = validate_devices(visible.split(","))
    if len(ids) < cards:
        raise ValueError(f"CUDA_VISIBLE_DEVICES must provide {cards} distinct usable GPU identifiers")
    return ids[:cards]


def timing_suffix(cards, shard):
    _worker(cards, shard)
    return f"-shard-{shard}" if cards > 1 else ""


@contextmanager
def producer_lock(path, cards, shard):
    """Refuse overlapping generation/score/timing workers, even across different card counts.

    Pair assignments are nested modulo 1, 2 and 4. Lock each of this shard's
    four-way residues. The OS releases the locks even on an unhandled exit.
    """
    _worker(cards, shard)
    folder = Path(path) / "workers"
    folder.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        for lane in range(shard, max(CARD_COUNTS), cards):
            f = stack.enter_context((folder / f"{lane}.lock").open("a"))
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(f"overlapping worker on {path} (shard {shard}/{cards})") from exc
        yield


def detector_starts(queries, block_queries, cards):
    """Upper bound on evaluator starts. Keep up to four predicates per recipient together."""
    if block_queries < 4 or queries < 0:
        raise ValueError("invalid detector work size")
    return cards * math.ceil(queries / (cards * (block_queries - 3)))


def canon(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(obj):
    return hashlib.sha256(canon(obj)).hexdigest()


def sha(path):
    with Path(path).open("rb") as f:
        return (
            hashlib.file_digest(f, "sha256").hexdigest()
            if hasattr(hashlib, "file_digest")
            else hashlib.sha256(f.read()).hexdigest()
        )


def read(path):
    return json.loads(Path(path).read_bytes())


def publish(path, data, *, replace=False):
    """Flush then publish. A second writer can only agree with an existing immutable record."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = data if isinstance(data, bytes) else canon(data) + b"\n"
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    try:
        if replace:
            os.replace(tmp, path)
        else:
            try:
                os.link(tmp, path)
            except FileExistsError:
                if path.read_bytes() != payload:
                    raise ValueError(f"conflicting cached data: {path}. Use a fresh run root.")
    finally:
        tmp.unlink(missing_ok=True)


def code_id():
    # Do not invalidate a run just because unrelated README text changed.
    files = [
        *Path(__file__).parent.glob("*.py"),
        *(ROOT / "src/wspd").glob("*.py"),
        ROOT / "data/prompts_pool.json",
        ROOT / "scripts/study/sd35_default.json",
    ]
    return digest({str(f.resolve().relative_to(ROOT)): sha(f) for f in files})


def rates(**changes):
    cfg = {**DEFAULTS, **{k: v for k, v in changes.items() if v is not None}}
    if set(cfg) != set(DEFAULTS) or any(
        not math.isfinite(v) or v < 0 or (v == 0 and k not in ("setup", "retry")) for k, v in cfg.items()
    ):
        raise ValueError("invalid rate, setup or retries")
    return cfg


def design(split, pairs=None, seeds=None, hosts=None):
    if split not in ("pilot", "confirmation", "sanity"):
        raise ValueError("unexpected split")
    confirm = split == "confirmation"
    n = pairs if pairs is not None else (256 if confirm else 8 if split == "sanity" else 64)
    s = seeds if seeds is not None else (4 if confirm else 2)
    h = list(hosts) if hosts is not None else list(ALL if confirm else DEV)
    from s64_manifest import max_pairs

    if (
        type(n) is not int
        or n <= 0
        or n > max_pairs(split)
        or n % 8
        or type(s) is not int
        or s not in (2, 4)
        or not h
        or len(set(h)) != len(h)
        or not set(h) <= set(ALL if confirm or split == "sanity" else DEV)
    ):
        raise ValueError(
            "positive multiple of eight pairs, two or four streams and distinct permitted hosts required"
        )
    return dict(split=split, pairs=n, seeds=s, hosts=h)


def forecast(
    phase="s63",
    *,
    split="pilot",
    pairs=None,
    seeds=None,
    hosts=None,
    cards=1,
    cfg=None,
    variants=None,
    usd=5.0,
    calibration=True,
    block_queries=4096,
):
    """Cold standalone workload, no reciprocal reuse. Setup covers launches and imports."""
    cfg = rates(**(cfg or {}))
    _worker(cards, 0)
    if not math.isfinite(usd) or usd <= 0:
        raise ValueError("a finite positive dollar allowance is required")
    if phase not in ("s63", "s65", "knockout", "s66", "s67", "s67-donor"):
        raise ValueError("unknown phase")
    tr = phase.startswith("s67")
    if block_queries < 4 or (split == "confirmation" and phase not in ("s63", "s66")):
        raise ValueError("invalid detector block size or confirmation stage")
    if phase == "s67-donor" and pairs is None:
        pairs = 8
    d = design(split, pairs, seeds, None if tr else hosts)
    if tr:
        d["hosts"] = ["stepx4", "turbo4"] if hosts is None else list(hosts)
        if (
            not d["hosts"]
            or len(set(d["hosts"])) != len(d["hosts"])
            or not set(d["hosts"]) <= {"stepx4", "turbo4"}
        ):
            raise ValueError("invalid transformer hosts")
    n = d["pairs"] * 2 * d["seeds"] * len(d["hosts"])
    count = {
        "s63": 7,
        "s65": 12,
        "knockout": 1,
        "s66": 5 if split == "confirmation" else 15,
        "s67": 5,
        "s67-donor": 1,
    }[phase]
    if variants is not None:
        if variants <= 0 or phase not in ("knockout", "s66") or split == "confirmation":
            raise ValueError("vary only development masks")
        count = variants
    outputs = count * n
    dual = n * (4 if phase == "s63" else 1 if phase == "s67-donor" else 0)
    # Four color pairs x3, two count pairs x2, one spatial x4, one unrelated x0.
    queries = outputs * 20 // 8
    prefix = "sd35_" if tr else ""
    single, paired = cfg[prefix + "single"], cfg[prefix + "dual"]
    jobs = outputs - dual
    # Each device loads each assigned host. Cold plans pessimistically duplicate calibration.
    workers = len(d["hosts"]) * cards
    cal = (32 if tr else 64) * workers if calibration else 0
    checks, paired_checks = workers * (4 if not tr else 5), workers * 3
    if phase in ("s65", "knockout", "s66"):
        checks += workers * (4 + (2 * (count // 5) if phase == "s66" else 0))
    starts = detector_starts(queries, block_queries, cards)
    setup = cfg["setup"] * (cards * 1.25 + starts / 6)
    work = dict(
        generation=jobs * single + dual * paired,
        scoring=outputs * cfg["score"],
        detector=queries * cfg["query"],
        calibration=cal * single,
        sanity=checks * single + paired_checks * paired,
    )
    if phase in ("s65", "knockout", "s66"):
        setup += workers * cfg["setup"] / 6
    total = (sum(work.values()) + setup) * (1 + cfg["retry"]) / 3600
    # PNG upper planning allowance + JSON/embedding + separate detector staging/copies.
    # Assume same-volume hard links for staging. Include compact artifacts separately.
    disk = outputs * 0.85 + queries * 0.05 + workers * (4000 if tr else 750)
    if phase == "s66":
        disk += count * len(d["hosts"]) * 550
    return {
        **d,
        "phase": phase,
        "cases": n,
        "arms": count,
        "images_scored": outputs,
        "independent_donors": dual - (n if phase == "s63" else 0),
        "reciprocal_partners": n if phase == "s63" else 0,
        "denoiser_calls": outputs * 4,
        "sample_evaluations": (outputs + dual) * 4,
        "calibration_calls": 4 * cal,
        "sanity_calls": 4 * (checks + paired_checks),
        "total_calls": 4 * (outputs + cal + checks + paired_checks),
        "total_sample_evaluations": 4 * (outputs + dual + cal + checks + 2 * paired_checks),
        "detector_queries": queries,
        "active_cards": cards,
        "assumptions": cfg,
        "setup_gpu_seconds": setup,
        "detector_starts_upper": starts,
        "work_gpu_seconds": work,
        "gpu_hours": total,
        "ideal_elapsed_hours": total / cards,
        "machine_usd_per_hour": cards * cfg["rate"],
        "estimated_usd": total * cfg["rate"],
        "allowance_usd": usd,
        "within_allowance": total * cfg["rate"] <= usd,
        "estimated_disk_GB_excluding_checkpoints": disk / 1000,
        "warning": "Planning estimate only. Workload guards cannot stop provider billing while a pod is allocated.",
    }


class Ledger:
    """Share a workload allowance across processes on one POSIX volume.

    Reserve before work, settle observed active time on return, retain a crashed
    process's reservation. A reservation is an estimate, not a provider cap.
    """

    def __init__(self, root, usd, cfg, *, synthetic=False, cards=1, shard=0):
        _worker(cards, shard)
        self.cards, self.shard = cards, shard
        if not math.isfinite(usd) or usd <= 0:
            raise ValueError("positive finite budget required")
        self.root, self.usd, self.cfg, self.synthetic = (
            Path(root),
            usd,
            rates(**cfg),
            synthetic,
        )

    @contextmanager
    def state(self):
        self.root.mkdir(parents=True, exist_ok=True)
        with (self.root / "ledger.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            file = self.root / "ledger.json"
            data = read(file) if file.exists() else dict(spent=0.0, open={}, blocks=0, errors=0)
            yield data
            publish(file, data, replace=True)

    @contextmanager
    def block(self, name, seconds, remaining=None, *, shard=None):
        shard = self.shard if shard is None else shard
        _worker(self.cards, shard)
        if self.synthetic:
            yield
            return
        remaining = seconds if remaining is None else max(seconds, remaining)
        if not math.isfinite(seconds + remaining) or seconds <= 0:
            raise ValueError("invalid reservation")
        key = uuid.uuid4().hex
        unit = self.cfg["rate"] / 3600
        with self.state() as state:
            used = state["spent"] + sum(r["cost"] for r in state["open"].values())
            forecast = used + unit * remaining * (1 + self.cfg["retry"])
            cost = unit * seconds * (1 + self.cfg["retry"])
            if forecast > self.usd:
                raise RuntimeError(
                    f"{name}: estimated completion ${forecast:.4f} exceeds ${self.usd:.2f}; checkpoint preserved. "
                    "Reduce --max-blocks, check timing estimates and stop idle pods manually."
                )
            state["open"][key] = dict(
                name=name,
                cost=cost,
                start=time.time(),
                pid=os.getpid(),
                cards=self.cards,
                shard=shard,
                remaining_seconds=remaining,
                rate_usd_per_hour=self.cfg["rate"],
                retry_fraction=self.cfg["retry"],
            )
        start = time.monotonic()
        ok = False
        try:
            yield
            ok = True
        finally:
            elapsed = time.monotonic() - start
            with self.state() as state:
                entry = state["open"].pop(key)
                state["spent"] += unit * elapsed
                state["blocks"] += 1
                state["errors"] += int(not ok)
                with (self.root / "events.jsonl").open("ab") as log:
                    log.write(
                        canon(
                            dict(
                                **entry,
                                seconds=elapsed,
                                success=ok,
                                charged=unit * elapsed,
                                forecast=forecast,
                                rate=self.cfg["rate"],
                                id=key,
                            )
                        )
                        + b"\n"
                    )
