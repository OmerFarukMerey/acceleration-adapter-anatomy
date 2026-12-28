"""Study 67. SD3.5 rank by conditioning, then an optional independent donor. See docs/S67.md."""

from __future__ import annotations

import argparse
import fcntl
from importlib.metadata import version
import io
import json
import math
import os
from pathlib import Path

from s63_plan import (
    CARD_COUNTS,
    DEFAULTS,
    ROOT,
    Ledger,
    code_id,
    digest,
    forecast,
    producer_lock,
    publish,
    rates,
    read,
    sha,
    timing_suffix,
)
from s63_run import Run, assigned, dispose, require_gpu, timer
from s64_manifest import make_manifest, validate_splits
from s67_engine import ARMS, HOSTS, Engine, Native, Synthetic, effective_config, local_files


def options(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "command",
        choices=(
            "plan",
            "smoke",
            "sanity",
            "timing",
            "combine-timings",
            "generate",
            "score",
            "audit",
            "analyze",
            "export-detector",
            "detect",
        ),
    )
    p.add_argument("--root", type=Path, default=Path(os.environ.get("WSP_RUNS_DIR", ROOT / "runs")))
    p.add_argument("--sd35", type=Path, help="explicit replacement for S20's sd35.json")
    p.add_argument("--hosts", type=lambda s: s.split(","), default=list(HOSTS))
    p.add_argument("--setting", choices=("native", "matched-stepx"), default="native")
    p.add_argument("--pairs", type=int, help="number of pairs in the factorial (also for donor references)")
    p.add_argument("--seeds", type=int, choices=(2, 4), default=2)
    p.add_argument("--donor", action="store_true", help="use a partner with different prompt and latent")
    p.add_argument("--donor-pairs", type=int, default=8)
    p.add_argument("--donor-hosts", type=lambda s: s.split(","))
    p.add_argument("--toy", action="store_true")
    p.add_argument("--cards", type=int, choices=CARD_COUNTS, default=1)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--block", type=int, default=32)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--queries", type=int, default=4096)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--max-blocks", type=int)
    p.add_argument("--evaluator", type=Path)
    p.add_argument("--weights", type=Path)
    p.add_argument("--detector-python", default="python")
    p.add_argument("--detector-retries", type=int, default=0)
    p.add_argument("--timings", type=Path)
    p.add_argument("--usd", type=float, help="total S67 allowance, shared across native, matched and donor")
    for k in sorted(DEFAULTS.keys() - {"single", "dual"}):
        p.add_argument("--" + k.replace("_", "-"), type=float)
    a = p.parse_args(argv)
    if (
        not 0 <= a.shard < a.cards
        or min(a.block, a.batch, a.repeats) < 1
        or a.queries < 4
        or a.detector_retries < 0
        or (a.max_blocks is not None and a.max_blocks < 1)
    ):
        p.error("invalid shard, repeat count or block size")
    if a.command == "smoke":
        a.toy = True
        if a.cards != 1 or a.max_blocks is not None:
            p.error("smoke needs a complete one-worker synthetic run")
    if a.toy and a.command in ("export-detector", "detect"):
        p.error("toy scores already include synthetic labels")
    if a.shard and a.command not in ("timing", "generate", "score"):
        p.error("shard only the timing, image and scoring passes")
    if a.command == "combine-timings" and (a.cards == 1 or a.timings):
        p.error("combine-timings requires multiple cards and no --timings input")
    if a.pairs is None:
        a.pairs = 8 if a.toy else 64
    if not a.donor and (a.donor_hosts or a.donor_pairs != 8):
        p.error("specify --donor to change the donor subset")
    if a.donor_pairs > a.pairs or a.donor_pairs <= 0 or a.donor_pairs % 8:
        p.error("donor pairs must be a balanced subset of the factorial")
    if a.donor_hosts is None:
        a.donor_hosts = a.hosts
    if not set(a.donor_hosts) <= set(a.hosts) or len(a.donor_hosts) != len(set(a.donor_hosts)):
        p.error("donor hosts must be a distinct subset of --hosts")
    if a.usd is None:
        if not a.toy and a.command in ("sanity", "timing", "generate", "score", "detect"):
            p.error("specify a separate S67 --usd allowance")
        a.usd = 5.0
    if not a.toy and a.command in ("generate", "score") and not a.timings:
        p.error("measure this stage first, then supply its --timings file")
    return a


def design(args, donor):
    """Only the host names change from S64. Reuse no SD1.5 images or confirmation items."""
    pilot = make_manifest("pilot", args.pairs, args.seeds, ["lcm"])
    calibration = make_manifest("calibration", 16, 2, ["lcm"])
    sanity = make_manifest("sanity", hosts=["lcm"])
    validate_splits(pilot, calibration, sanity)
    hosts = args.donor_hosts if donor else args.hosts
    pairs = args.donor_pairs if donor else args.pairs
    pool = pilot["cases"][: pairs * 2 * args.seeds]
    cases = [dict(r, host=h, id=h + "-" + r["sample_id"]) for h in hosts for r in pool]
    examples = [
        {k: r[k] for k in ("sample_id", "target", "stream")} for r in calibration["cases"] if r["seed"] == 0
    ]
    check = {k: v for k, v in sanity["cases"][0].items() if k not in ("host", "id")}
    return dict(pilot, hosts=hosts, pairs=pairs, cases=cases, calibration=examples, sanity=check)


def timing_case(host, shard):
    """Exercise color, count and spatial queries on disjoint sanity inputs."""
    from s63_run import timing_case as sd15_case

    row = sd15_case("lcm", shard)
    return dict(row, host=host, id=host + "-" + row["sample_id"])


def _timing_body(record):
    data = dict(record)
    if data.pop("digest", None) != digest(data):
        raise ValueError("unverified timing data")
    return data


def combine_timings(records):
    """Use the slowest measured rate for each component of a complete matched grid."""
    workers = sorted(records, key=lambda x: x["shard"])
    cards = len(workers)
    if cards not in CARD_COUNTS or [w["shard"] for w in workers] != list(range(cards)):
        raise ValueError("missing or duplicate timing shard")
    first = workers[0]
    fields = ("cards", "code", "key", "run", "stage", "synthetic", "batch", "models", "repeats")
    common = {k: first[k] for k in fields}
    if first["cards"] != cards or first["stage"] not in ("s67", "s67-donor") or first["code"] != code_id():
        raise ValueError("incomplete S67 timing grid")
    if not first["synthetic"] and cards > 1 and len({r["visible_devices"] for r in workers}) != cards:
        raise ValueError("expected independent physical GPUs for timing")
    metric = "sd35_single" if first["stage"] == "s67" else "sd35_dual"
    for w in workers:
        _timing_body(w)
        if any(w[k] != v for k, v in common.items()) or set(w["rates"]) != {metric, "score"}:
            raise ValueError("timing data disagree across workers")
        if not all(math.isfinite(x) and x > 0 for x in w["rates"].values()):
            raise ValueError("invalid timing rate")
    if cards == 1:
        return dict(first)
    payload = dict(
        **common,
        workers=workers,
        worker_digests=[w["digest"] for w in workers],
        rates={k: max(w["rates"][k] for w in workers) for k in (metric, "score")},
    )
    return dict(payload, digest=digest(payload))


def plan(args):
    """No runtime packages, weights, GPU or output files needed."""
    m = design(args, args.donor)
    cfg = effective_config(args.hosts, args.setting, args.sd35)
    stage = "s67-donor" if args.donor else "s67"
    key = digest([code_id(), args.toy, stage, m, cfg, args.batch, args.cards])
    assumptions = {k: getattr(args, k, None) for k in DEFAULTS}
    rates(**assumptions)
    args.measured = None
    if args.timings:
        original = read(args.timings)
        measured = _timing_body(original)
        if (
            measured.get("cards") != args.cards
            or combine_timings(measured.get("workers", [original])) != original
            or measured["key"] != key
            or measured["synthetic"] != args.toy
            or measured["stage"] != stage
            or set(measured["models"]) != set(m["hosts"])
        ):
            raise ValueError("timing data do not match code, models, sampling design, batch or stage")
        args.measured = measured
        timings = measured["rates"]
        if set(timings) != {"sd35_dual" if args.donor else "sd35_single", "score"}:
            raise ValueError("incomplete timing rates")
        # Do not let manual guesses silently reduce measured costs.
        for k, v in timings.items():
            assumptions[k] = max(v, assumptions[k] or v)
    args.cfg = rates(**assumptions)
    f = forecast(
        stage,
        pairs=m["pairs"],
        seeds=m["seeds"],
        hosts=m["hosts"],
        cards=args.cards,
        cfg=args.cfg,
        usd=args.usd,
        block_queries=args.queries,
    )
    args.cfg.update(single=args.cfg["sd35_single"], dual=args.cfg["sd35_dual"])
    return dict(
        **f,
        key=key,
        synthetic=args.toy,
        settings=cfg,
        interventions=["both"] if args.donor else list(ARMS),
        measured=bool(args.timings),
        calibration_examples=len(m["calibration"]),
        reference_pairs=args.pairs,
        manifest=digest(m),
        requires_local_access=not args.toy,
    )


class Transformers(Run):
    """Same sharding, ledger, atomic image and score receipts, and GenEval bridge as S63."""

    setup_singles = 37
    reference_arms = ("full",)

    def __init__(self, args, preview, donor=None):
        from s64_metrics import scorer_versions

        if donor is None:
            donor = args.donor
        self.args, self.toy = args, args.toy
        self.stage = "s67-donor" if donor else "s67"
        self.root = args.root.resolve() / "s67" / ("synthetic" if self.toy else "real")
        self.path = self.root / args.setting / self.stage
        self.m = design(args, donor)
        self.cases = self.m["cases"]
        self.arms = ["both"] if donor else list(ARMS)
        self.shard = [r for r in self.cases if assigned(r, args.shard, args.cards)]
        self.refs = Transformers(args, preview, False) if donor else None
        self.lock, self.done, self.provenance = None, 0, {}
        self.ledger = Ledger(
            self.root, args.usd, args.cfg, synthetic=args.toy, cards=args.cards, shard=args.shard
        )
        self.spec, self.timing_key = preview["settings"], preview["key"]
        self.plan = dict(
            code=code_id(),
            stage=self.stage,
            arms=self.arms,
            manifest=digest(self.m),
            synthetic=self.toy,
            settings=self.spec,
            scores=scorer_versions(self.toy),
            references=self.refs.key if donor else None,
            packages={} if self.toy else {p: version(p) for p in ("diffusers", "safetensors")},
        )
        self.key = digest(self.plan)
        publish(self.path / "manifest.json", self.m)
        publish(self.path / "run.json", self.plan)
        if args.timings and donor == args.donor and args.measured["run"] != self.key:
            raise ValueError("timing environment or reference run changed")
        self.examples = [(r["target"], r["stream"]) for r in self.m["calibration"]]
        # Each worker only needs the prompts in its own shard plus calibration
        # and preflight. Standalone sanity still validates the entire grid.
        prompts = self.cases if args.command == "sanity" else self.shard
        timed = timing_case(self.m["hosts"][0], args.shard) if args.command == "timing" else self.m["sanity"]
        self.texts = sorted(
            {r[k] for r in [*prompts, self.m["sanity"], timed] for k in ("target", "partner")}
            | {t for t, _ in self.examples}
        )

    def cache(self, host):
        return self.path / "models" / (host + ".safetensors")

    def identity(self, case, arm):
        h = case["host"]
        if h not in self.provenance:
            info = read(self.checkpoint(h))["model"]
            owner = self.refs or self
            receipt = owner.cache(h).with_suffix(".calibration.json")
            if (
                sha(self.cache(h)) != info["means"]
                or (self.refs and sha(owner.cache(h)) != info["means"])
                or read(receipt)
                != dict(
                    run=owner.key,
                    host=h,
                    source=info["source"],
                    examples=info["calibration"],
                    means=info["means"],
                )
            ):
                raise ValueError("stale calibration")
            if (
                self.args.timings
                and self.stage == self.args.measured["stage"]
                and self.args.measured["models"][h] != info
            ):
                raise ValueError("timing models differ from scored models")
        return super().identity(case, arm)

    def sanity_case(self, host):
        r = self.m["sanity"]
        return dict(r, id=host + "-" + r["sample_id"], host=host)

    def calibration(self, engine, host, source):
        """Fit once across all GPUs. The donor also uses the factorial calibration.

        The first successful fit and its bound digest are serialized under
        one POSIX lock. Each worker separately verifies projection and parity.
        A failed worker cannot leave a partial cache that peers trust.
        """
        from safetensors.torch import load, save

        owner = self.refs or self
        cache = owner.cache(host)
        cache.parent.mkdir(parents=True, exist_ok=True)
        receipt = cache.with_suffix(".calibration.json")
        binding = dict(run=owner.key, host=host, source=source, examples=digest(self.m["calibration"]))
        with cache.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            for src in [owner, self] if self.refs else [self]:
                if not src.checkpoint(host).exists():
                    continue
                prior = read(src.checkpoint(host))
                info = prior["model"]
                if (
                    not receipt.is_file()
                    or prior["run"] != src.key
                    or prior["synthetic"] != src.toy
                    or prior["host"] != host
                    or info["source"] != source
                    or info["calibration"] != binding["examples"]
                    or not src.cache(host).is_file()
                    or info["means"] != sha(src.cache(host))
                ):
                    raise ValueError("stale calibration binding")
            if receipt.is_file():
                if not cache.is_file() or read(receipt) != dict(binding, means=sha(cache)):
                    raise ValueError("stale calibration binding")
                data = cache.read_bytes()
                error = engine.restore(load(data))
                fit = dict(
                    examples=len(self.examples),
                    site_steps=len(engine.fixed),
                    max_projection_error_l2=error,
                    grouping="all positions per site and step",
                    reused=owner.key,
                )
            else:
                # An interrupted fit can leave unbound tensor bytes, never
                # accepted records. Replace those bytes only under the lock.
                fit = engine.calibrate(self.examples)
                data = save(
                    {f"{name}/{step}": v.contiguous().cpu() for (name, step), v in engine.fixed.items()}
                )
                publish(cache, data, replace=True)
                publish(receipt, dict(binding, means=sha(cache)))
            if self.refs:
                publish(self.cache(host), data)
            return fit

    def setup(self, host):
        import torch

        if not self.toy:
            require_gpu()
        cfg = self.args.cfg
        reserve = cfg["setup"] / len(self.m["hosts"]) + self.setup_singles * cfg["single"] + 3 * cfg["dual"]
        with self.ledger.block("setup-" + host, reserve), torch.no_grad():
            source = {"toy": True} if self.toy else local_files(self.spec, host)[2]
            if (
                self.args.timings
                and self.stage == self.args.measured["stage"]
                and self.args.measured["models"][host]["source"] != source
            ):
                raise ValueError("checkpoint changed since timing")
            backend = Synthetic() if self.toy else Native(self.spec, host, self.texts, source)
            engine = Engine(backend)
            fit = self.calibration(engine, host, source)
            checks = engine.sanity(self.sanity_case(host))
            if not checks["passed"] or fit["site_steps"] != 4 * len(engine.sites):
                raise RuntimeError("incomplete S67 checks or calibration")
            info = dict(
                source=source,
                times=backend.times,
                means=sha(self.cache(host)),
                calibration=digest(self.m["calibration"]),
                sites=len(engine.sites),
            )
            if (
                self.args.timings
                and self.stage == self.args.measured["stage"]
                and self.args.measured["models"][host] != info
            ):
                raise ValueError("timed checkpoint or calibration changed")
            if self.refs and self.args.command not in ("sanity", "timing"):
                if read(self.refs.checkpoint(host))["model"] != info:
                    raise ValueError("donor checkpoint, schedule or calibration differs from reference")
            publish(self.checkpoint(host), dict(run=self.key, host=host, synthetic=self.toy, model=info))
            publish(
                self.path / "sanity" / f"{host}-{self.args.shard}.json",
                dict(run=self.key, checks=checks, calibration=fit),
                replace=True,
            )
        return engine

    def generate_one(self, e, c, a):
        return e.generate(c, a)

    def preflight(self):
        with producer_lock(self.path, self.args.cards, self.args.shard):
            for host in self.m["hosts"]:
                dispose(self.setup(host))
        return dict(run=self.key, preflight="passed", hosts=self.m["hosts"], synthetic=self.toy)

    def timing(self):
        """Time only disposable sanity scenes and never count the donor as a scored image."""
        with producer_lock(self.path, self.args.cards, self.args.shard):
            return self._timing()

    def _timing(self):
        from s64_metrics import Scorer
        from s63_run import timing_image

        samples, rows = [], []
        args, cfg = self.args, self.args.cfg
        if not self.toy:
            if args.cards > 1 and (
                not os.getenv("CUDA_VISIBLE_DEVICES") or "," in os.getenv("CUDA_VISIBLE_DEVICES", "")
            ):
                raise ValueError("pin each S67 worker to one CUDA_VISIBLE_DEVICES identifier")
            require_gpu()
        for host in self.m["hosts"]:
            c = timing_case(host, args.shard)
            engine, load = timer(self.toy, lambda: self.setup(host))
            sample = dict(host=host, case=c["id"], load_calibration_and_checks=load, arms={})
            try:
                for a in ["full", "both"] if self.refs else self.arms:
                    reference = self.refs and a == "full"
                    sec = cfg["dual" if a == "both" else "single"]
                    repeats = 0 if reference else args.repeats
                    with self.ledger.block("timing-" + a, (repeats + 1) * sec):
                        image = engine.generate(c, a)
                        draws = []
                        for _ in range(repeats):
                            image, dt = timer(self.toy, lambda: engine.generate(c, a))
                            draws.append(dt)
                        file = timing_image(self.path, host, a, args.cards, args.shard)
                        data = io.BytesIO()
                        image.save(data, format="PNG")
                        publish(file, data.getvalue(), replace=True)
                        if not reference:
                            sample["arms"][a] = draws
                            rows.append(
                                dict(**c, arm=a, image=str(file), full_image=str(file.with_name("full.png")))
                            )
                samples.append(sample)
            finally:
                dispose(engine)
                engine = None
        scorer = Scorer("cuda", toy=self.toy, batch_size=args.batch)
        with self.ledger.block(
            "timing-score", cfg["setup"] / 4 + (args.repeats + 1) * len(rows) * cfg["score"]
        ):
            times = []
            for i in range(args.repeats + 1):
                scored, sec = timer(self.toy, lambda: scorer.score(rows))
                if len(scored) != len(rows) or any(r["score_error"] for r in scored):
                    raise RuntimeError("timing scorer failed")
                if not i:
                    warmup = sec
                else:
                    times.append(sec / len(rows))
        arm_max = max(max(ds) for s in samples for ds in s["arms"].values())
        observed = {"sd35_dual" if self.refs else "sd35_single": 1.2 * arm_max, "score": 1.2 * max(times)}
        payload = dict(
            code=self.plan["code"],
            key=self.timing_key,
            stage=self.stage,
            synthetic=self.toy,
            run=self.key,
            models={h: read(self.checkpoint(h))["model"] for h in self.m["hosts"]},
            cards=args.cards,
            shard=args.shard,
            repeats=args.repeats,
            visible_devices=os.getenv("CUDA_VISIBLE_DEVICES"),
            samples=samples,
            load_and_score_warmup=warmup,
            score_seconds_per_image=times,
            batch=args.batch,
            rates=observed,
        )
        payload["digest"] = digest(payload)
        publish(
            self.path / ("timings" + timing_suffix(args.cards, args.shard) + ".json"), payload, replace=True
        )
        return payload


def labeled(run):
    """No partial semantic grids and no implicit conversion of technical errors to misses."""
    from s64_metrics import import_detector

    rows = run.records()
    folder = run.path / "detector"
    if not run.toy and (folder / "results.jsonl").is_file():
        if read(folder / "manifest.json")["detector"].get("toy"):
            raise ValueError("synthetic detector labels prohibited")
        rows = import_detector(rows, folder, evaluator=run.args.evaluator, weights=run.args.weights)
        if any(r["detector_error"] for r in rows):
            raise ValueError("incomplete GenEval results")
    return rows


def contrasts(scores):
    """Signed raw contrasts. Positive PickScore means higher, positive DINO means farther."""
    if "both" in scores:
        return {"both_minus_full": scores["both"] - scores["full"]}
    b, f, r, m, p = (scores[a] for a in ARMS)
    return dict(
        full_minus_base=f - b,
        rank1_minus_full=r - f,
        mean_minus_full=m - f,
        rank1_mean_minus_rank1=p - r,
        rank1_mean_minus_mean=p - m,
        rank1_mean_minus_full=p - f,
        interaction=(p - r) - (m - f),
    )


def summarize(run, rows, complete):
    import numpy as np
    from s64_metrics import LABELS, RESPONSES, decode_embedding
    from s64_stats import TASKS, _intervals, _weights

    arms = ["full", "both"] if run.refs else list(ARMS)
    index = {(r["host"], r["pair"], r["direction"], r["seed"], r["arm"]): r for r in rows}
    seeds = run.m["seeds"]
    if len(index) != len(rows) or len(rows) != len(run.cases) * len(arms):
        raise ValueError("missing or duplicate SD3.5 outcomes")
    pairs = sorted({r["pair"] for r in run.cases})
    tasks = np.array([index[run.m["hosts"][0], p, 0, 0, "full"]["task"] for p in pairs])
    draws, seed = 10000, 67064
    weights = _weights(tasks, draws, seed)
    output = {}
    upper = np.triu_indices(seeds, 1)
    for host in run.m["hosts"]:
        values = np.empty((len(pairs), len(arms), 4 + len(LABELS)))
        for i, pair in enumerate(pairs):
            for j, arm in enumerate(arms):
                obs = [index[host, pair, d, s, arm] for d in (0, 1) for s in range(seeds)]
                vec = np.stack([decode_embedding(r["dino_embedding"]) for r in obs]).reshape(2, seeds, -1)
                dist = 1 - np.clip(vec @ vec.transpose(0, 2, 1), -1, 1)
                values[i, j] = [
                    np.mean([r["pick"] for r in obs]),
                    np.mean([r["dino"] for r in obs]),
                    dist[:, upper[0], upper[1]].mean(),
                    *(np.mean([r["semantic"] == label for r in obs]) for label in LABELS),
                    np.mean([bool(r["foil_hit"]) for r in obs]),
                ]
        tables = {}
        for task in ("all", *TASKS):
            mask = np.ones(len(pairs), bool) if task == "all" else tasks == task
            metrics = ["pick", "dino", "diversity"]
            if complete and task in RESPONSES:
                metrics.extend(LABELS)
                if task == "color":
                    metrics.append("foil_hit")
            arm_values = {a: values[mask, i, : len(metrics)] for i, a in enumerate(arms)}
            grid = {**arm_values, **contrasts(arm_values)}
            estimate, low, high = _intervals(np.stack(list(grid.values()), axis=1), weights[:, mask])[:3]
            result = {
                a: {
                    k: dict(mean=float(estimate[i, j]), low=float(low[i, j]), high=float(high[i, j]))
                    for j, k in enumerate(metrics)
                }
                for i, a in enumerate(grid)
            }
            tables[task] = dict(pairs=int(mask.sum()), per_arm=int(mask.sum()) * 2 * seeds, estimates=result)
        output[host] = tables
    return dict(draws=draws, bootstrap_seed=seed, by_checkpoint=output)


def analyze(run):
    rows = labeled(run)
    if run.refs:
        wanted = {r["id"] for r in run.cases}
        rows += [r for r in labeled(run.refs) if r["arm"] == "full" and r["id"] in wanted]
    eligible = sum(r["task"] != "unrelated" for r in rows)
    coverage = sum(r["semantic"] is not None for r in rows)
    if coverage not in (0, eligible):
        raise ValueError("incomplete semantic labels across compared arms")
    complete = eligible == coverage
    status = dict(
        run=run.key,
        synthetic=run.toy,
        stage=run.stage,
        setting=run.args.setting,
        records=len(rows),
        coverage=coverage,
        eligible=eligible,
        semantic_complete=complete,
        inputs=digest(rows),
    )
    folder = run.path / ("analysis" if complete else "preliminary")
    report = summarize(run, rows, complete)
    publish(folder / "summary.json", {**status, **report})
    publish(folder / "complete.json", status)
    return dict(**status, directory=str(folder))


def main(argv=None):
    args = options(argv)
    preview = plan(args)
    if args.command == "plan":
        return preview
    if args.command == "combine-timings":
        folder = (
            args.root.resolve()
            / "s67"
            / ("synthetic" if args.toy else "real")
            / args.setting
            / preview["phase"]
        )
        with producer_lock(folder, 1, 0):
            combined = combine_timings(
                [
                    read(folder / ("timings" + timing_suffix(args.cards, i) + ".json"))
                    for i in range(args.cards)
                ]
            )
            if combined["key"] != preview["key"] or combined["synthetic"] != args.toy:
                raise ValueError("timing data do not match the requested run")
            path = folder / f"timings-{args.cards}-cards.json"
            publish(path, combined, replace=True)
            return dict(timings=str(path), digest=combined["digest"], rates=combined["rates"])
    run = Transformers(args, preview)
    if args.command == "smoke":
        if run.refs:
            run.refs.generate()
            run.refs.score()
        run.generate()
        run.done = 0
        run.score()
        return analyze(run)
    if args.command == "sanity":
        return run.preflight()
    if args.command in ("export-detector", "detect"):
        return run.report()
    if args.command == "analyze":
        return analyze(run)
    return getattr(run, args.command)()


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
