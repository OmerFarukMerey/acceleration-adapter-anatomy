"""S63–66 orchestration. No model imports at module scope. Run through s63.py."""

from __future__ import annotations

import gc
import fcntl
import io
import math
import os
import time
from collections import defaultdict
from functools import wraps
from importlib.metadata import version

from s63_plan import (
    ARMS,
    CARD_COUNTS,
    DEV,
    ALL,
    PAIRED,
    ROOT,
    Ledger,
    canon,
    forecast,
    code_id,
    design,
    detector_starts,
    device_ids,
    digest,
    producer_lock,
    publish,
    rates,
    read,
    sha,
    timing_suffix,
    validate_devices,
)
from s64_manifest import make_manifest, validate, validate_splits

PROTOCOL = ROOT / "docs/STUDIES_63_67_PROTOCOL.md"
ANALYSIS = dict(
    draws=10000,
    seed=63064,
    effect=0.10,
    color_effect=0.05,
    audit_n=100,
    family="paired pooled primary Holm 0.05",
    weights=[4, 2, 1, 1],
)
SAMPLERS = dict(lcm="lcm", flash="lcm", hyper4="ddim-trailing", tcd="tcd", pcm="ddim-trailing")


def root_path(args):
    # Never use a caller-supplied path as a raw output filename.
    return args.root.resolve() / "s63-67" / ("synthetic" if args.toy else "real")


def config(args):
    from s64_metrics import scorer_versions

    return dict(
        code=code_id(),
        protocol=sha(PROTOCOL),
        analysis=ANALYSIS,
        synthetic=args.toy,
        sampler=SAMPLERS,
        steps=4,
        guidance=1,
        scale="released alpha/rank",
        rank="full",
        calibration=[10000, 10064],
        packages={}
        if args.toy
        else {p: version(p) for p in ("torch", "diffusers", "transformers", "safetensors")},
        scorers=scorer_versions(args.toy),
    )


def path_for(args):
    return root_path(args) / args.split


def create_manifest(args):
    m = make_manifest(**design(args.split, args.pairs, args.seeds, args.hosts))
    validate(m)
    path = path_for(args) / "manifest.json"
    publish(path, m)
    return {"manifest": str(path), "sha256": digest(m), "cases": len(m["cases"])}


def manifest(args):
    path = path_for(args) / "manifest.json"
    if not path.is_file():
        raise ValueError("create the manifest first")
    m = read(path)
    validate(m)
    if args.split != m["split"] or any(
        getattr(args, k) is not None and getattr(args, k) != m[k] for k in ("hosts", "seeds", "pairs")
    ):
        raise ValueError("wrong split, hosts or counts for this manifest")
    design(**{k: m[k] for k in ("split", "hosts", "seeds", "pairs")})
    return m


def lock_contents(args, m, conf):
    if args.toy or args.split != "confirmation":
        raise ValueError("only a real confirmation can be locked")
    from s64_metrics import detector_versions

    pilot = read(root_path(args) / "pilot/manifest.json")
    validate_splits(pilot, m, make_manifest("calibration"), make_manifest("sanity"))
    if pilot["hosts"] != list(DEV) or m["hosts"] != list(ALL):
        raise ValueError("lock requires all development/transfer hosts in canonical order")
    root = root_path(args)
    from types import SimpleNamespace
    from s66 import selected_rule

    policy = selected_rule(SimpleNamespace(root=root, conf=conf, toy=False))
    if (
        policy.get("source") != digest(pilot)
        or policy.get("config") != digest(conf)
        or policy.get("synthetic") is not False
    ):
        raise ValueError("mask rule must come from a matching real pilot")
    if not args.amendments or not args.amendments.is_file() or not args.amendments.read_text().strip():
        raise ValueError("supply a reviewed --amendments file (write 'none' if unchanged)")
    if policy["analysis"] != "analysis" or args.audit_n != conf["analysis"]["audit_n"]:
        raise ValueError("need complete development analysis and planned audit size")
    detector = detector_versions(args.evaluator, args.weights)
    development = {}
    for stage, num_arms in (("s63", 7), ("s65", 12)):
        folder = root / "pilot" / stage
        record = read(folder / "analysis/complete.json")
        proposal = read(folder / "run.json")
        source = read(folder / "detector/manifest.json")
        total = len(pilot["cases"]) * num_arms
        if (
            record["synthetic"]
            or proposal["manifest"] != digest(pilot)
            or proposal["config"] != conf
            or proposal["stage"] != stage
            or record["run"] != digest(proposal)
            or source["detector"] != detector
            or source["images"] != record["eligible"]
            or record["records"] != total
            or record["eligible"] != total * 7 // 8
            or record["coverage"] != record["eligible"]
        ):
            raise ValueError("development evaluator or run provenance mismatch")
        development[stage] = digest([proposal, source, record])
    return dict(
        manifest=digest(m),
        pilot=digest(pilot),
        policy=digest(policy),
        config=conf,
        amendments=sha(args.amendments),
        detector=detector,
        development=development,
    )


def freeze(args):
    m = manifest(args)
    if not args.reviewed:
        raise ValueError("freeze requires explicit --reviewed after reviewing pilot and amendments")
    lock = lock_contents(args, m, config(args))
    path = path_for(args) / "lock.json"
    publish(path, lock)
    return {"lock": str(path), "digest": digest(lock)}


def _owner(case, count):
    # Rotate the owner of each task position across eight-pair blocks. A plain
    # modulo would give the same worker every spatial or unrelated scene.
    i = int(case["pair"].rsplit("p", 1)[1])
    return (i + i // 8) % count


def assigned(case, index, count):
    return _owner(case, count) == index


def _exclusive(method):
    @wraps(method)
    def run(self, *args, **kwargs):
        if self.args.cards > 1 and not self.toy:
            visible = os.getenv("CUDA_VISIBLE_DEVICES")
            if not visible or len(validate_devices(visible.split(","))) != 1:
                raise ValueError("pin each producer to a single CUDA_VISIBLE_DEVICES identifier")
        with producer_lock(self.path, self.args.cards, self.args.shard):
            return method(self, *args, **kwargs)

    return run


def timing_case(host, shard):
    """Disjoint sanity scenes across workers. Include all predicate types on four cards."""
    return make_manifest("sanity", hosts=[host])["cases"][4 * (0, 4, 6, 1)[shard]]


def timing_image(path, host, arm, cards, shard):
    return path / ("timing" + timing_suffix(cards, shard)) / host / (arm + ".png")


def combine_timings(records):
    """Require a complete, homogeneous set of probes and price with worst per-item times."""
    if len(records) not in CARD_COUNTS:
        raise ValueError("expected 1, 2 or 4 timing records")
    rows = sorted(records, key=lambda row: row["shard"])
    first = rows[0]
    common = {
        k: first[k]
        for k in ("stage", "code", "run", "synthetic", "cards", "batch", "models", "repeats", "block_queries")
    }
    if (
        common["stage"] != "s63"
        or common["code"] != code_id()
        or common["cards"] != len(rows)
        or type(common["synthetic"]) is not bool
    ):
        raise ValueError("missing or incompatible timing workers")
    if not common["synthetic"] and len(rows) > 1:
        validate_devices([r["visible_devices"] for r in rows])
    for shard, r in enumerate(rows):
        if (
            r["shard"] != shard
            or any(r[k] != v for k, v in common.items())
            or r["digest"] != digest({k: v for k, v in r.items() if k != "digest"})
            or set(r["rates"]) != {"single", "dual", "score"}
            or [sample["host"] for sample in r["samples"]] != first["forecast"]["hosts"]
        ):
            raise ValueError("duplicate, stale or inconsistent timing record")
        rates(**r["rates"])
    if len(rows) == 1:
        return dict(first)
    measured = {k: max(r["rates"][k] for r in rows) for k in first["rates"]}
    prior = first["forecast"]
    updated = forecast(
        pairs=prior["pairs"],
        seeds=prior["seeds"],
        hosts=prior["hosts"],
        cards=len(rows),
        cfg={**prior["assumptions"], **measured},
        usd=prior["allowance_usd"],
        block_queries=first["block_queries"],
    )
    payload = dict(
        **common, rates=measured, forecast=updated, workers=rows, worker_digests=[r["digest"] for r in rows]
    )
    payload["digest"] = digest(payload)
    return payload


def split_blocks(rows, size):
    for start in range(0, len(rows), size):
        yield rows[start : start + size]


class _OtherWorkers:
    """Track incomplete receipts in each peer's execution order.

    Resume costs one scan. Between blocks only the next unobserved receipt on
    each peer needs checking, plus the records that worker just completed.
    """

    def __init__(self):
        self.queues = defaultdict(list)
        self.hosts = set()
        self.seconds = 0.0

    def add(self, run, ordered_jobs, receipt_index, seconds):
        if run.args.cards == 1:
            return
        for case, arm in ordered_jobs:
            owner = _owner(case, run.args.cards)
            if owner == run.args.shard:
                continue
            path = run.files(case, arm)[receipt_index]
            if not path.exists():
                cost = seconds(arm)
                self.queues[owner].append((path, cost))
                self.seconds += cost
                self.hosts.add((owner, case["host"]))
        for queue in self.queues.values():
            queue.reverse()

    def remaining(self):
        for queue in self.queues.values():
            while queue and queue[-1][0].exists():
                self.seconds -= queue.pop()[1]
        return max(0.0, self.seconds)


def sync(toy):
    if not toy:
        import torch

        torch.cuda.synchronize()


def require_gpu():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Use smoke or plan for model-free checks.")
    if os.getenv("WSP_HELDOUT"):
        raise ValueError("unset WSP_HELDOUT; the reserved COCO split is never used here")


def dispose(engine=None):
    if engine is not None:
        engine.close()
    gc.collect()


def timer(toy, fn):
    sync(toy)
    start = time.perf_counter()
    value = fn()
    sync(toy)
    return value, time.perf_counter() - start


class Run:
    setup_singles = 68
    reference_arms = ("base", "mean", "full")

    def __init__(self, args, stage="s63"):
        self.args = args
        self.stage = stage
        self.toy = args.toy
        self.root = root_path(args)
        self.path = path_for(args) / stage
        self.m = manifest(args)
        self.conf = config(args)
        self.lock = None
        if args.split == "confirmation":
            if self.toy or not args.lock or args.command in {"pilot", "smoke", "timing", "sanity", "restore"}:
                raise ValueError("confirmation requires an explicit launch and lock digest")
            lock = lock_contents(args, self.m, self.conf)
            if digest(lock) != args.lock or read(self.path.parent / "lock.json") != lock:
                raise ValueError("confirmation lock mismatch")
            self.lock = args.lock
        elif args.command == "confirm":
            raise ValueError("confirm requires --split confirmation")
        if args.split == "pilot" and stage == "s63" and args.stage == "s63" and args.usd > 5 and not self.toy:
            raise ValueError("S63 pilot capped at $5 including timing and scoring")
        self.plan = dict(manifest=digest(self.m), config=self.conf, stage=stage, lock=self.lock)
        self.policy = {}
        if stage != "s63":
            from s66 import stage_policy

            self.policy = stage_policy(self)
            self.plan["routing"] = self.policy
        self.key = digest(self.plan)
        publish(self.path / "run.json", self.plan)
        self.ledger = Ledger(
            self.path,
            args.usd,
            args.cfg,
            synthetic=self.toy,
            cards=args.cards,
            shard=args.shard,
        )
        self.arms = list(ARMS) if stage == "s63" else self.policy["arms"]
        if len(set(self.arms)) != len(self.arms) or not self.arms:
            raise ValueError("invalid grid")
        self.cases = self.m["cases"]
        self.shard = [r for r in self.cases if assigned(r, args.shard, args.cards)]
        self.refs = None
        if stage != "s63":
            self.refs = Run(args)
        self.provenance = {}
        self.done = 0

    def checkpoint(self, host):
        return self.path / "models" / f"{host}.json"

    def identity(self, case, arm):
        host = case["host"]
        if host not in self.provenance:
            spec = read(self.checkpoint(host))
            if spec["run"] != self.key or spec["host"] != host or spec["synthetic"] != self.toy:
                raise ValueError("changed model metadata")
            self.provenance[host] = digest(spec)
        return digest([self.key, self.provenance[host], case, arm])

    def files(self, case, arm):
        base = self.path / "records" / case["host"] / case["pair"] / case["id"] / arm
        return tuple(base.with_suffix(e) for e in (".png", ".json", ".score.json"))

    def image(self, case, arm, required=True):
        image, meta, _ = self.files(case, arm)
        if not meta.exists():
            if required:
                raise ValueError(f"missing image receipt {meta}")
            return None
        receipt = read(meta)
        if receipt["identity"] != self.identity(case, arm) or receipt["sha256"] != sha(image):
            raise ValueError(f"stale image {image}")
        return receipt

    def save(self, case, arm, image, seconds):
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        file, meta, _ = self.files(case, arm)
        publish(file, buf.getvalue())
        publish(
            meta,
            dict(identity=self.identity(case, arm), sha256=sha(file), seconds=seconds),
        )

    def row(self, c, a):
        receipt = self.image(c, a)
        source = self.refs or self
        ref = source.image(c, "full")
        return dict(
            **c,
            arm=a,
            image=str(self.files(c, a)[0]),
            full_image=str(source.files(c, "full")[0]),
            synthetic=self.toy,
            model=self.provenance[c["host"]],
            image_hash=receipt["sha256"],
            record=digest(
                [
                    self.key,
                    receipt["identity"],
                    receipt["sha256"],
                    ref["identity"],
                    ref["sha256"],
                ]
            ),
        )

    def scored(self, row, required=True):
        file = self.files(row, row["arm"])[2]
        if not file.exists():
            if not required:
                return None
            raise ValueError(f"missing score {file}")
        saved = read(file)
        if saved["record"] != row["record"] or saved["digest"] != digest([row["record"], saved["metrics"]]):
            raise ValueError(f"stale score {file}")
        metrics = saved["metrics"]
        if metrics.keys() & row.keys():
            raise ValueError("unexpected metric name")
        return {**row, **metrics}

    def records(self):
        # Only the exact complete cartesian product enters any report.
        rows = []
        for c in self.cases:
            for a in self.arms:
                r = self.scored(self.row(c, a))
                if r.get("score_error") or not all(math.isfinite(r[k]) for k in ("pick", "dino")):
                    raise ValueError(f"scoring failure {c['id']}/{a}")
                rows.append(r)
        return rows

    def audit(self):
        status = dict(
            expected=len(self.cases) * len(self.arms),
            images=0,
            scored=0,
            failed=0,
            complete=False,
        )
        for c in self.cases:
            for a in self.arms:
                if self.image(c, a, False) is None:
                    continue
                status["images"] += 1
                if (self.refs or self).image(c, "full", False) is None:
                    continue
                r = self.scored(self.row(c, a), False)
                if r:
                    valid = not r.get("score_error") and all(
                        isinstance(r.get(k), (int, float)) and math.isfinite(r[k]) for k in ("pick", "dino")
                    )
                    status["scored" if valid else "failed"] += 1
                elif (self.path / "errors" / (self.row(c, a)["record"] + ".json")).exists():
                    status["failed"] += 1
        status["complete"] = status["scored"] == status["expected"]
        return status

    def setup(self, host):
        cases = [r for r in self.cases if r["host"] == host]
        from s64_manifest import make_manifest

        sanity = make_manifest("sanity", hosts=[host])["cases"][0]
        if self.toy:
            engine = None
            info = {"type": "synthetic"}
        else:
            from s63_engine import Engine

            require_gpu()
            # Calibration is recomputed once per verified cache. Reserve cold time on resume too.
            t = self.args.cfg
            reserve = t["setup"] / len(self.m["hosts"]) + 68 * t["single"] + 3 * t["dual"]
            with self.ledger.block("setup-" + host, reserve):
                engine = Engine(
                    host,
                    self.root / "engine_cache" / self.conf["code"],
                    captions=self.args.captions,
                )
                tokens = engine.validate_prompts(cases)
                checks = engine.sanity(sanity)
                if not checks.get("passed"):
                    raise RuntimeError("missing parity checks")
                publish(
                    self.path / "sanity" / f"{host}-{self.args.shard}.json",
                    {"run": self.key, "checks": checks, "tokens": tokens},
                    replace=True,
                )
                info = engine.provenance
        if self.stage != "s63":
            from s66 import prepare

            if read(self.refs.checkpoint(host))["model"] != info:
                raise ValueError("reference model, calibration or sampler differs")
            cfg = self.args.cfg
            runs = 4 + 2 * len(self.policy.get("budgets", []))
            with self.ledger.block("prepare-" + host, runs * cfg["single"] + cfg["setup"] / 6):
                # A compact artifact can be hundreds of MB. Elect a single
                # exporter, then let every peer verify bytes and numeric parity.
                routing = self.path / "routing" / host
                storage = routing / "storage.json"
                prepared = None
                if self.stage == "s66" and self.args.cards > 1 and not storage.exists():
                    routing.mkdir(exist_ok=True, parents=True)
                    with (routing / "export.lock").open("a") as lock:
                        fcntl.flock(lock, fcntl.LOCK_EX)
                        if not storage.exists():
                            prepared = prepare(self, engine, host, sanity)
                info = {**info, "compact": prepared or prepare(self, engine, host, sanity)}
        publish(
            self.checkpoint(host),
            dict(run=self.key, host=host, synthetic=self.toy, model=info),
        )
        return engine

    def generate_one(self, e, c, a):
        if self.stage != "s63":
            from s66 import routed

            return routed(self, e, c, a)
        if not self.toy:
            return e.generate(c, a)
        from s63_engine import toy_generate

        return toy_generate(c, a)

    def stop(self):
        return self.args.max_blocks is not None and self.done >= self.args.max_blocks

    @_exclusive
    def generate(self, checks_only=False):
        cfg = self.args.cfg
        if self.refs:
            for c in self.shard:
                for a in self.reference_arms:
                    self.refs.image(c, a)
        queue = [(c, a) for c in self.shard for a in self.arms if not self.image(c, a, False)]

        def order(ca):
            # Avoid loading an exported file per target.
            return self.m["hosts"].index(ca[0]["host"]), ca[1] if self.stage == "s66" else ""

        queue.sort(key=order)

        def cost(a):
            return cfg["dual" if a in PAIRED else "single"]

        if self.args.max_blocks is not None:
            queue = queue[: self.args.max_blocks * self.args.block]
        left = sum(cost(a) for _, a in queue)
        peers = _OtherWorkers()

        if not self.toy and queue and not checks_only and self.args.max_blocks is None:
            # Each shard checks the remaining grid. Active blocks reserve against
            # the same ledger; unfinished outputs include future scorer work.
            all_jobs = [(c, a) for c in self.cases for a in self.arms]
            peers.add(self, sorted(all_jobs, key=order), 1, cost)
            missing = sum(not self.files(c, a)[2].exists() for c, a in all_jobs)
            q = len(all_jobs) * 20 // 8
            starts = detector_starts(q, self.args.queries, self.args.cards)
            left += (
                missing * cfg["score"] + q * cfg["query"] + cfg["setup"] * (self.args.cards / 4 + starts / 6)
            )
            overhead = (
                cfg["setup"] / len(self.m["hosts"]) + self.setup_singles * cfg["single"] + 3 * cfg["dual"]
            )
            if self.stage in ("s65", "s66", "knockout"):
                runs = 4 + 2 * len(self.policy.get("budgets", []))
                overhead += runs * cfg["single"] + cfg["setup"] / 6
            hosts = len({c["host"] for c, _ in queue}) + len(peers.hosts)
            with self.ledger.block("grid-forecast", 0.01, left + peers.remaining() + hosts * overhead):
                pass
        for host in self.m["hosts"]:
            jobs = [(c, a) for c, a in queue if c["host"] == host]
            if not checks_only and (not jobs or self.stop()):
                continue
            if not self.toy and not checks_only:
                # Decline an unaffordable queue before model loading.
                with self.ledger.block(
                    "forecast", 0.01, left + peers.remaining() + cfg["setup"] / len(self.m["hosts"])
                ):
                    pass
            engine = self.setup(host)
            try:
                if checks_only:
                    continue
                for block in split_blocks(jobs, self.args.block):
                    if self.stop():
                        break
                    with self.ledger.block(
                        "generate-" + host, sum(cost(a) for _, a in block), left + peers.remaining()
                    ):
                        for c, a in block:
                            image, sec = timer(self.toy, lambda: self.generate_one(engine, c, a))
                            self.save(c, a, image, sec)
                            left -= cost(a)
                    self.done += 1
            finally:
                dispose(engine)
                engine = None
        return dict(
            blocks=self.done,
            shard=self.args.shard,
            pending=len(queue)
            if checks_only
            else sum(not self.files(c, a)[1].exists() for c in self.shard for a in self.arms),
        )

    @_exclusive
    def score(self):
        from s64_metrics import Scorer

        if not self.toy:
            require_gpu()
        jobs = []
        for c in self.shard:
            for a in self.arms:
                row = self.row(c, a)
                if not self.scored(row, False):
                    jobs.append(row)
        if self.args.max_blocks:
            jobs = jobs[: self.args.max_blocks * self.args.block]
        scorer = Scorer("cuda", toy=self.toy, batch_size=self.args.batch)
        sec = self.args.cfg["score"]
        peers = _OtherWorkers()
        if not self.toy and jobs and not self.args.max_blocks:
            peers.add(self, ((c, a) for c in self.cases for a in self.arms), 2, lambda _: sec)
        for start, block in enumerate(split_blocks(jobs, self.args.block)):
            n = len(block)
            overhead = self.args.cfg["setup"] / 4 if start == 0 else 0
            with self.ledger.block(
                "score",
                sec * n + overhead,
                sec * (len(jobs) - start * self.args.block)
                + overhead * (1 + len(peers.queues))
                + peers.remaining(),
            ):
                results, elapsed = timer(self.toy, lambda: scorer.score(block))
                for row, r in zip(block, results, strict=True):
                    if r["record"] != row["record"]:
                        raise ValueError("scorer reordered rows")
                    metrics = {k: v for k, v in r.items() if k not in row}
                    if metrics.get("score_error"):
                        publish(
                            self.path / "errors" / (r["record"] + ".json"),
                            metrics,
                            replace=True,
                        )
                        raise RuntimeError(f"image scoring failed: {metrics['score_error']}")
                    publish(
                        self.files(row, row["arm"])[2],
                        dict(
                            record=row["record"],
                            metrics=metrics,
                            seconds=elapsed / n,
                            digest=digest([row["record"], metrics]),
                        ),
                    )
            self.done += 1
        return {"blocks": self.done, "new": len(jobs)}

    def binding(self, rows):
        labels = [{k: r[k] for k in ("record", "id", "arm", "semantic", "foil_hit")} for r in rows]
        info = {
            "run": self.key,
            "synthetic": self.toy,
            "lock": self.lock,
            "records": len(rows),
            "coverage": sum(x["semantic"] is not None for x in labels),
            "eligible": sum(r["task"] != "unrelated" for r in rows),
            "digest": digest(labels),
            "scores": digest(
                [(r["record"], r["pick"], r["dino"], digest(r["dino_embedding"])) for r in rows]
            ),
        }
        return labels, info

    def report(self):
        import s64_metrics as metrics

        args = self.args
        rows = self.records()
        detector = self.path / "detector"
        dest = self.path / "analysis"
        if not self.toy:
            dkw = dict(evaluator=args.evaluator, weights=args.weights)
            if args.command == "export-detector":
                return metrics.export_detector(rows, detector, **dkw)
            if args.command == "detect":
                devices = device_ids(args.cards)
                metrics.export_detector(rows, detector, **dkw)

                def charge(block, queries, remaining, *, shard=0, remaining_blocks=None):
                    cfg = args.cfg
                    one = cfg["setup"] / 6
                    if remaining_blocks is None:
                        remaining_blocks = detector_starts(remaining, args.queries, args.cards)
                    return self.ledger.block(
                        "detector-" + str(block),
                        one + queries * cfg["query"],
                        remaining * cfg["query"] + one * remaining_blocks,
                        shard=shard,
                    )

                return metrics.run_detector(
                    detector,
                    python=args.detector_python,
                    block_size=args.queries,
                    devices=devices,
                    retries=args.detector_retries,
                    callback=charge,
                    **dkw,
                )
            if (detector / "results.jsonl").exists():
                binding = read(detector / "manifest.json")
                if binding.get("detector", {}).get("toy"):
                    raise ValueError("synthetic labels prohibited")
                rows = metrics.import_detector(rows, detector, **dkw)
                failures = [
                    dict(id=r["id"], arm=r["arm"], error=r["detector_error"])
                    for r in rows
                    if r.get("detector_error")
                ]
                publish(detector / "failures.json", failures, replace=True)
                if failures:
                    raise ValueError("incomplete detector run, see failures.json")
            elif self.lock or args.command in {"review", "import-detector"}:
                raise ValueError("required detector results missing")
            else:
                dest = self.path / "preliminary"
        if args.command == "blind":
            return metrics.export_audit(rows, self.path / "audit", n=args.audit_n, seed=ANALYSIS["seed"])
        if args.command == "review":
            return metrics.import_audit(rows, self.path / "audit")
        if self.lock and any(r["task"] != "unrelated" and r["semantic"] is None for r in rows):
            raise ValueError("incomplete label grid")
        dest.mkdir(exist_ok=True, parents=True)
        labels, info = self.binding(rows)
        publish(dest / "labels.jsonl", b"".join(canon(x) + b"\n" for x in labels))
        publish(dest / "binding.json", info)
        if args.command == "import-detector":
            return info
        if self.stage == "s63":
            from s64_stats import report, examples

            report(
                rows,
                dest,
                draws=ANALYSIS["draws"],
                seed=ANALYSIS["seed"],
                effect=ANALYSIS["effect"],
                color_effect=ANALYSIS["color_effect"],
                confirmatory=bool(self.lock),
                synthetic=self.toy,
            )
            examples(rows, dest, self.toy)
        else:
            from s66 import report

            report(self, rows, dest)
        publish(dest / "complete.json", info)
        return dict(**info, directory=str(dest))

    @_exclusive
    def timing(self):
        """Measure the actual routed sampler and separate scoring pass on disposable sanity inputs."""
        from s64_metrics import Scorer

        if self.stage != "s63" or self.args.split != "pilot":
            raise ValueError("time the S63 pilot using sanity prompts only")
        if not self.toy:
            require_gpu()

        cfg = self.args.cfg
        cards, shard = self.args.cards, self.args.shard
        samples = []
        rows = []
        for h in self.m["hosts"]:
            case = timing_case(h, shard)
            engine, setup = timer(self.toy, lambda: self.setup(h))
            sample = {"host": h, "case": case["id"], "setup": setup, "arms": {}}
            try:
                for arm in ARMS:
                    sec = cfg["dual" if arm in PAIRED else "single"]
                    with self.ledger.block("timing-" + arm, (self.args.repeats + 1) * sec):
                        self.generate_one(engine, case, arm)
                        values = []
                        for i in range(self.args.repeats):
                            image, dt = timer(self.toy, lambda: self.generate_one(engine, case, arm))
                            values.append(dt)
                        sample["arms"][arm] = values
                        file = timing_image(self.path, h, arm, cards, shard)
                        buf = io.BytesIO()
                        image.save(buf, format="PNG")
                        publish(file, buf.getvalue(), replace=True)
                        rows.append(
                            dict(
                                **case,
                                arm=arm,
                                image=str(file),
                                full_image=str(file.with_name("full.png")),
                            )
                        )
                samples.append(sample)
            finally:
                dispose(engine)
                engine = None
        scorer = Scorer("cuda", toy=self.toy, batch_size=self.args.batch)

        def timed_scores():
            result = scorer.score(rows)
            if len(result) != len(rows) or any(r["score_error"] for r in result):
                raise RuntimeError("timing scorer failed")
            return result

        with self.ledger.block(
            "timing-score",
            cfg["setup"] * 0.25 + len(rows) * cfg["score"] * (self.args.repeats + 1),
        ):
            _, load = timer(self.toy, timed_scores)
            times = [timer(self.toy, timed_scores)[1] / len(rows) for _ in range(self.args.repeats)]

        def upper(dual):
            return 1.2 * max(
                max(vals) for s in samples for a, vals in s["arms"].items() if (a in PAIRED) == dual
            )

        observed = dict(single=upper(False), dual=upper(True), score=max(times) * 1.2)
        payload = dict(
            code=code_id(),
            run=self.key,
            stage=self.stage,
            cards=cards,
            shard=shard,
            repeats=self.args.repeats,
            visible_devices=os.getenv("CUDA_VISIBLE_DEVICES"),
            block_queries=self.args.queries,
            models={h: digest(read(self.checkpoint(h))) for h in self.m["hosts"]},
            synthetic=self.toy,
            samples=samples,
            load_and_score_warmup=load,
            batch=self.args.batch,
            score_seconds_per_image=times,
            rates=observed,
            forecast=forecast(
                split="pilot",
                pairs=self.m["pairs"],
                hosts=self.m["hosts"],
                seeds=self.m["seeds"],
                cards=self.args.cards,
                block_queries=self.args.queries,
                cfg={**cfg, **observed},
                usd=self.args.usd,
            ),
        )
        with self.ledger.state() as state:
            spent = state["spent"] + sum(e["cost"] for e in state["open"].values())
        payload["spent_or_reserved_usd"] = spent
        payload["remaining_usd"] = self.args.usd - spent
        payload["fits_remaining"] = payload["forecast"]["estimated_usd"] <= payload["remaining_usd"]
        payload["digest"] = digest(payload)
        publish(self.path / f"timings{timing_suffix(cards, shard)}.json", payload, replace=True)
        return payload
