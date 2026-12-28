"""Paired corrections study. See docs/STUDIES_63_67.md for the run order."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

from s63_plan import CARD_COUNTS, DEFAULTS, ROOT, code_id, digest, forecast, rates, read
from s63_run import Run, combine_timings, create_manifest, freeze


def options(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "command",
        choices=(
            "plan",
            "manifest",
            "smoke",
            "sanity",
            "timing",
            "pilot",
            "score",
            "audit",
            "analyze",
            "export-detector",
            "detect",
            "import-detector",
            "blind",
            "review",
            "restore",
            "select",
            "export",
            "hybrid",
            "benchmark",
            "freeze",
            "confirm",
            "diagnostic",
        ),
    )
    p.add_argument("--root", type=Path, default=Path(os.environ.get("WSP_RUNS_DIR", ROOT / "runs")))
    p.add_argument("--split", choices=("pilot", "confirmation", "sanity"), default="pilot")
    p.add_argument(
        "--stage",
        choices=("s63", "s65", "s66", "knockout", "s67", "s67-donor"),
        default="s63",
    )
    p.add_argument("--pairs", type=int)
    p.add_argument("--seeds", type=int, choices=(2, 4))
    p.add_argument("--hosts", type=lambda x: x.split(","))
    p.add_argument("--cards", type=int, choices=CARD_COUNTS, default=1)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--usd", type=float, default=5.0)
    for k in DEFAULTS:
        p.add_argument("--" + k.replace("_", "-"), type=float)
    p.add_argument("--timings", type=Path)
    p.add_argument("--block", type=int, default=32)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--max-blocks", type=int)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--captions", type=Path)
    p.add_argument("--toy", action="store_true")
    p.add_argument("--weights", type=Path)
    p.add_argument("--evaluator", type=Path)
    p.add_argument("--detector-python", default="python")
    p.add_argument("--detector-retries", type=int, default=0)
    p.add_argument("--queries", type=int, default=4096)
    p.add_argument("--audit-n", type=int, default=100)
    p.add_argument("--amendments", type=Path)
    p.add_argument("--reviewed", action="store_true")
    p.add_argument("--lock")
    p.add_argument(
        "--budgets",
        type=lambda s: [float(v) for v in s.split(",")],
        default=[0.25, 0.5, 0.75],
    )
    p.add_argument("--budget", type=float, default=0.5)
    a = p.parse_args(argv)
    if (
        not 0 <= a.shard < a.cards
        or min(a.block, a.repeats, a.batch, a.audit_n) < 1
        or a.queries < 4
        or a.detector_retries < 0
        or (a.max_blocks is not None and a.max_blocks < 1)
    ):
        p.error("bad shard or block size")
    if a.command == "detect" and a.shard:
        p.error("detect uses one coordinator with --cards and all requested devices visible")
    if not all(math.isfinite(b) and 0 < b < 1 for b in [*a.budgets, a.budget]) or len(set(a.budgets)) != len(
        a.budgets
    ):
        p.error("storage budget fractions must be distinct and in (0,1)")
    if a.command == "smoke":
        if a.split != "pilot" or a.cards != 1 or a.max_blocks:
            p.error("use smoke on a complete synthetic pilot with one CPU")
        a.toy = True
        a.pairs = a.pairs or 8
    if a.toy and a.split == "confirmation":
        p.error("synthetic runs cannot use confirmation")
    known = {}
    if a.timings:
        original = read(a.timings)
        data = dict(original)
        if (
            data.pop("digest", None) != digest(data)
            or data["synthetic"] is not a.toy
            or data["code"] != code_id()
            or data["batch"] != a.batch
            or data["cards"] != a.cards
            or data.get("stage") != "s63"
            or a.stage.startswith("s67")
            or combine_timings(data.get("workers", [original])) != original
        ):
            p.error("unverified or incompatible timing data")
        known = data["rates"]
        if set(known) != {"single", "dual", "score"}:
            p.error("incomplete timing data")
        rates(**known)
    cfg = rates(**{k: getattr(a, k) for k in DEFAULTS})
    for k, value in known.items():
        cfg[k] = value if getattr(a, k) is None else max(cfg[k], value)
    a.cfg = cfg
    return a


def run(a):
    if a.command == "plan":
        return forecast(
            a.stage,
            split=a.split,
            pairs=a.pairs,
            seeds=a.seeds,
            hosts=a.hosts,
            cards=a.cards,
            cfg=a.cfg,
            usd=a.usd,
            block_queries=a.queries,
            variants=5 * len(a.budgets) if a.stage == "s66" and a.split == "pilot" else None,
        )
    if a.command == "diagnostic":
        from s64_manifest import diagnostic

        return diagnostic()
    if a.command == "manifest":
        return create_manifest(a)
    if a.command == "freeze":
        return freeze(a)
    if a.stage.startswith("s67"):
        raise ValueError("use s67_transformers.py for SD3.5")
    if a.command == "smoke":
        create_manifest(a)
    study = Run(a, a.stage)
    if a.command == "smoke":
        study.generate()
        study.done = 0
        study.score()
        result = study.audit()
        if not result["complete"]:
            raise RuntimeError(result)
        return dict(**result, synthetic=True, analysis=study.report())
    if a.command == "sanity":
        return study.generate(checks_only=True)
    if a.command == "pilot":
        if a.stage != "s63" or a.split != "pilot":
            raise ValueError("pilot requires S63 pilot")
        return study.generate()
    if a.command == "confirm":
        if a.stage not in ("s63", "s66") or a.split != "confirmation":
            raise ValueError("confirm requires --split confirmation and S63 or S66")
        return study.generate()
    if a.command == "score":
        return study.score()
    if a.command == "timing":
        return study.timing()
    if a.command == "audit":
        return study.audit()
    if a.command in (
        "export-detector",
        "detect",
        "import-detector",
        "blind",
        "review",
        "analyze",
    ):
        return study.report()
    from s66 import dispatch

    return dispatch(study)


if __name__ == "__main__":
    print(json.dumps(run(options()), indent=2, sort_keys=True, allow_nan=False, default=str))
