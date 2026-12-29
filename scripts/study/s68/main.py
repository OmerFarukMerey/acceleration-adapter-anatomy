"""S68-v1 • CPU checks, disjoint GPU QA, author freeze and explicit confirmation."""

# ruff: noqa: E402
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sys

# This entry point never populates caches. Set the offline options before any ML import.
os.environ.update(
    HF_HUB_OFFLINE="1",
    TRANSFORMERS_OFFLINE="1",
    HF_HUB_DISABLE_TELEMETRY="1",
    OMP_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
)
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parents[2] / "src")]

from s63_plan import canon, digest, publish, read, sha
from s68_inputs import archived_model, environment, gpu_identity, paths_for
from s68_manifest import calibration, disjointness, make_manifest
from s68_pipeline import Panel, dataset_digest
from s68_plan import (
    BATCH,
    COMPONENT,
    QUERIES,
    RATE,
    ROOT,
    STATISTICS,
    VERSION,
    Meter,
    arms,
    check_limits,
    choices,
    defaults,
    exclusive,
    forecast,
    identity,
    positive,
    settings,
)
from s68_stats import report, summarize


def design_for(hosts, history=None):
    if hosts != choices("turbo4" not in hosts, "turbo4_matched" in hosts, COMPONENT in hosts):
        raise ValueError("invalid host order or selection")
    manifest = make_manifest("confirmation", hosts)
    return dict(
        schema=VERSION,
        hosts=hosts,
        confirmation=manifest,
        qa=make_manifest("qa", hosts),
        calibration=calibration(),
        screen=disjointness(manifest, history, strict=True),
    )


def design_at(root, history=None):
    saved = read(root / "design.json")
    if canon(saved) != canon(design_for(saved["hosts"], history)):
        raise ValueError("design changed")
    return saved


def spec_for(design):
    panels = {}
    for h in design["hosts"]:
        key, spec, model = settings(h)
        panels[h] = dict(
            config=spec,
            release=key,
            source=model["source"],
            sites=model["sites"],
            times=model["times"],
            arms=list(arms(h)),
        )
    return dict(
        schema=VERSION,
        design=digest(design),
        screen=design["screen"],
        panels=panels,
        statistics=STATISTICS,
        preprocessing=dict(
            text="fp16",
            denoiser="fp32",
            vae="fp32",
            image="512px square PIL RGB Lanczos",
            guidance=1.0,
            batch=1,
            scores=BATCH,
            detector_block=QUERIES,
        ),
        code=identity(),
    )


def limits_for(hosts, main, component):
    if COMPONENT not in hosts and component is not None:
        raise ValueError("component allowance without component selection")
    return {
        "main": positive(main),
        **({"component": positive(component)} if COMPONENT in hosts else {}),
    }


def disk(root, estimate):
    if shutil.disk_usage(root).free < estimate["bytes_excluding_local_models"]:
        raise RuntimeError("insufficient free space for forecast")


def preflight(root, design, args):
    paths = paths_for(args)
    paths["learned_origin"] = (args.learned_origin or "").strip()
    if (paths["learned"] or paths["learned_origin"]) and COMPONENT not in design["hosts"]:
        raise ValueError("independent learned factors require a declared component panel")
    assets, errors = environment(design, paths)
    qa = forecast(design["hosts"], qa=True, rate=args.rate)
    result = dict(
        spec=spec_for(design), forecast=qa, paths=paths, assets=assets, device=None, limits=None
    )
    try:
        result["device"] = gpu_identity()
    except (ImportError, ValueError, RuntimeError) as exc:
        errors.append(f"GPU: {exc}")
    try:
        result["limits"] = limits_for(design["hosts"], args.qa_hours, args.component_qa_hours)
        check_limits(qa, result["limits"])
        disk(root, qa)
    except (ValueError, RuntimeError) as exc:
        errors.append(f"QA: {exc}")
    if not errors:
        publish(root / "qa-plan.json", result)
    status = dict(
        qa_plan=digest(result) if not errors else None,
        issues=errors,
        qa_forecast=qa,
        archived_means=assets["archives"],
    )
    publish(root / "preflight.json", dict(**status, inspection=result), replace=True)
    return status


def check_plan(root, design, *, gpu=False):
    qa = read(root / "qa-plan.json")
    if canon(qa["spec"]) != canon(spec_for(design)):
        raise ValueError("design, model, code or protocol changed")
    f = forecast(design["hosts"], qa=True, rate=qa["forecast"]["usd_per_hour"])
    if qa["forecast"] != f or not qa["device"]:
        raise ValueError("invalid QA plan")
    check_limits(f, qa["limits"])
    if gpu:
        if gpu_identity() != qa["device"]:
            raise ValueError("GPU changed since preflight")
        assets, errors = environment(design, qa["paths"])
        if errors or assets != qa["assets"]:
            raise ValueError(f"changed QA assets or software {errors}")
    return qa


def meters(root, stage, binding, limits):
    return {
        k: Meter(root / stage / ("meter-" + k + ".json"), binding, v) for k, v in limits.items()
    }


def host_meter(pool, host):
    return pool.get("component" if host == COMPONENT else "main")


def quality(root, design, qa, *, run=False):
    binding = digest(qa)
    pool = meters(root, "qa", binding, qa["limits"]) if run else {}
    results = {}
    for h in design["hosts"]:
        panel = Panel(
            root, design, qa["assets"], h, binding, host_meter(pool, h), defaults(h), qa=True
        )
        results[h] = panel.benchmark(qa["paths"], verify=not run)
        if results[h]["synthetic"] or not results[h]["rates"]:
            raise ValueError("real GPU QA required")
    return results


def candidate(root, design, qa, limits):
    results = quality(root, design, qa)
    forecasted = forecast(
        design["hosts"],
        measured={k: r["rates"] for k, r in results.items()},
        rate=qa["forecast"]["usd_per_hour"],
    )
    return dict(
        qa_plan=digest(qa),
        spec=qa["spec"],
        qa=results,
        forecast=forecasted,
        limits=limits,
        qa_ledgers=ledger_receipts(root, "qa", digest(qa), qa["limits"]),
    )


def ledger_receipts(root, stage, binding, limits, *, required=True):
    receipts = {}
    for name, limit in limits.items():
        path = root / stage / ("meter-" + name + ".json")
        if not required and not path.exists() and not path.with_suffix(".started").exists():
            continue
        s = read(path)
        if (
            s.pop("digest") != digest(s)
            or s["binding"] != binding
            or s["limit"] != limit * 3600
            or sum(e["seconds"] for e in s["events"]) != s["spent"]
            or read(path.with_suffix(".started")) != dict(binding=binding, limit=s["limit"])
        ):
            raise ValueError("bad workload receipt")
        if required and (s["pending"] or not s["events"] or s["spent"] > s["limit"]):
            raise ValueError("incomplete or exhausted workload")
        receipts[name] = dict(
            path=str(path.relative_to(root)),
            sha256=sha(path),
            elapsed_hours=s["spent"] / 3600,
            blocks=len(s["events"]),
            retries=sum(e["status"] != "ok" for e in s["events"]),
        )
    return receipts


def require_digest(obj, expected):
    if digest(obj) != expected:
        raise ValueError("review digest mismatch")
    return expected


def freeze(root, design, qa, reviewed, author):
    proposal = read(root / "candidate.json")
    require_digest(proposal, reviewed)
    if not author.strip() or canon(proposal) != canon(
        candidate(root, design, qa, proposal["limits"])
    ):
        raise ValueError("missing author or stale candidate")
    check_limits(proposal["forecast"], proposal["limits"])
    disk(root, proposal["forecast"])
    lock = dict(candidate=proposal, reviewed=reviewed, author=author.strip(), schema=VERSION)
    publish(root / "lock.json", lock)
    return dict(lock=digest(lock), status="locked", directory=str(root))


def locked(root, design, qa, token):
    lock = read(root / "lock.json")
    require_digest(lock, token)
    plan = lock["candidate"]
    require_digest(plan, lock["reviewed"])
    if (
        lock["schema"] != VERSION
        or not lock["author"].strip()
        or canon(read(root / "candidate.json")) != canon(plan)
        or canon(plan) != canon(candidate(root, design, qa, plan["limits"]))
    ):
        raise ValueError("stale or missing author review")
    check_limits(plan["forecast"], plan["limits"])
    return plan


def panels(root, design, qa, plan, token, *, active=False):
    pool = meters(root, "confirmation", token, plan["limits"]) if active else {}
    for h in design["hosts"]:
        yield Panel(
            root,
            design,
            qa["assets"],
            h,
            token,
            host_meter(pool, h),
            plan["qa"][h]["rates"],
            qa_proof=plan["qa"][h]["proof"],
        )


def execute(root, design, qa, plan, token, command):
    receipts = {}
    for panel in panels(root, design, qa, plan, token, active=True):
        if command == "run":
            profile = panel.generate()
            panel.rows()
        else:
            profile = panel.score()
            panel.detect(qa["paths"])
            panel.joined()
        receipts[panel.host] = profile or {"already_complete": True}
        if profile:
            publish(panel.path / (command + "-profile.json"), profile)
    return receipts


def analyze(root, design, qa, plan, token, command, ratings=None):
    import s68_audit

    rows, files = [], {}
    for panel in panels(root, design, qa, plan, token):
        trail = {}
        valid, _ = panel.joined(partial=True, audit=trail)
        rows += valid
        files[panel.host] = dict(
            images=str(panel.path.relative_to(root) / "images"),
            records=len(valid),
            dataset=dataset_digest(valid),
            scored=str(panel.path.relative_to(root) / "metrics"),
            audit=f"qa/{panel.host}/geometry.json",
            generated=trail["generated"],
            generation_parity=trail,
        )
    hosts = [h for h in design["hosts"] if h != COMPONENT]
    main = [r for r in rows if r["host"] in hosts]
    manifest = design["confirmation"]
    results = {"main": summarize(manifest, hosts, main, synthetic=False, run_id=token)}
    if COMPONENT in design["hosts"]:
        results["component"] = summarize(
            manifest,
            [COMPONENT],
            [r for r in rows if r["host"] == COMPONENT],
            synthetic=False,
            arms=arms(COMPONENT),
            run_id=token,
        )
    complete = all(s["complete"] for s in results.values())
    ledgers = ledger_receipts(root, "confirmation", token, plan["limits"], required=complete)
    if command in ("blind", "ratings"):
        if not complete:
            raise ValueError("full design required before human audit")
        pub, private = root / "blind/public", root / "private"
        if command == "blind":
            return s68_audit.export(manifest, hosts, main, pub, private, run_id=token)
        outcome = s68_audit.analyze(pub, private, ratings, run_id=token)
        publish(private / ("ratings-" + sha(ratings) + ".json"), outcome)
        return outcome
    # Never treat a partially complete optional panel as a basis for choosing releases.
    if not complete:
        for result in results.values():
            result.update(complete=False, primary=None, by_host={})
    output = root / ("results" if complete else "incomplete")
    records = b"".join(
        canon({k: v for k, v in r.items() if k != "dino_embedding"}) + b"\n" for r in rows
    )
    publish(output / "records.jsonl", records, replace=not complete)
    summary = dict(
        schema=VERSION,
        status="experiment complete" if complete else "incomplete",
        lock=token,
        qa_plan=digest(qa),
        spec=plan["spec"],
        synthetic=False,
        records=sha(output / "records.jsonl"),
        files=files,
        ledgers=ledgers,
        qa={k: v["proof"] for k, v in plan["qa"].items()},
        results=results,
    )
    publish(output / "summary.json", summary, replace=not complete)
    if command == "report":
        lines = [
            "# S68 · " + summary["status"],
            "",
            "StepX estimates describe the combined release. The optional component panel "
            "requires separate independent validation. Native schedules and resolutions differ.",
            "",
            "## Calibration checks",
            "",
        ]
        for h, p in summary["qa"].items():
            lines.append(
                f"### {h}\n\nComponent audit status is {p['component_status']}. "
                f"See qa/{h}/geometry.json for site counts, gaps and quantiles.\n"
            )
            for axis, v in p["axes"].items():
                u = v["undefined"]
                lines.append(
                    f"- {axis} has {u['count']} undefined projections "
                    f"with energy {u['energy']:.6g}, {v['near_zero']['count']} "
                    f"near zero and {v['zero_mean']['count']} zero means."
                )
            if not p["equal_norm_all"]:
                lines.append("\n**Length matching excludes undefined projections.**")
            lines.append("")
        lines.extend(report(s) for s in results.values())
        publish(output / "report.md", ("\n".join(lines) + "\n").encode(), replace=not complete)
    return dict(
        status=summary["status"],
        path=str(output),
        summary_sha256=sha(output / "summary.json"),
        primary=results["main"]["primary"],
    )


def smoke(root):
    hosts = ["stepx4"]
    design = dict(
        synthetic=make_manifest("synthetic", hosts),
        qa=make_manifest("qa", hosts),
        calibration=calibration(),
        hosts=hosts,
    )
    binding = digest([design, "toy", VERSION, {p.name: sha(p) for p in HERE.glob("*.py")}])
    meter = Meter(root / "meter.json", binding, 1.0)
    args = (root, design, {}, hosts[0], binding, meter, defaults(hosts[0]))
    qa = Panel(*args, qa=True, toy=True)
    qa.benchmark({})
    panel = Panel(*args, toy=True)
    panel.generate()
    panel.score()
    trail = {}
    rows, _ = panel.joined(audit=trail)
    summary = summarize(design["synthetic"], hosts, rows, synthetic=True, run_id=binding)
    if not summary["complete"] or summary["primary"] is not None:
        raise ValueError("bad synthetic grid")
    result = dict(
        status="verified on synthetic data",
        synthetic=True,
        binding=binding,
        coverage=summary["coverage"],
        dataset=dataset_digest(rows),
        generation_parity=trail,
        images=len(rows),
        qa_images=len(qa.grid),
        primary=None,
    )
    publish(root / "smoke.json", result)
    publish(root / "smoke.md", report(summary).encode())
    return result


def verified_means(archive):
    """Post-hoc CPU check of S67 file provenance and AF/AN on archived full means."""
    import torch
    from safetensors.torch import load_file
    from s68_engine import common_axis, projected_table, _summarize
    from s68_plan import SOURCES

    diagnostic = ROOT / "results/study/s68_archive/diagnostic.json"
    data = read(diagnostic)
    if any(sha(ROOT / k) != v for k, v in data["inputs"].items()):
        raise ValueError("stale historical diagnostic")
    results = {}
    for host, (setting, key, _) in SOURCES.items():
        record = archived_model(archive, host, calibration())
        if not record:
            raise ValueError(f"missing calibration archive for {host}")
        tensors = load_file(record["path"], device="cpu")
        sites = sorted({k.rsplit("/", 1)[0] for k in tensors})
        if len(sites) != settings(host)[2]["sites"] or len(tensors) != 4 * len(sites):
            raise ValueError("incomplete historical means")
        rows, gaps = [], []
        for site in sites:
            means = torch.stack([tensors[f"{site}/{i}"][0] for i in range(4)])
            axis, eig = common_axis(means)
            rows += projected_table(means, axis)[3]
            gaps.append(eig["relative_gap"])
        stats = _summarize(rows)
        reference = data["panels"][setting + "/" + key]["geometry"]
        import numpy as np

        ratios = np.array([r["shrinkage"] ** 2 for r in rows])
        pooled = np.average(ratios, weights=[r["energy"] for r in rows])
        if not np.allclose(
            [np.median(ratios), pooled, min(gaps)],
            [
                reference["common"]["median"],
                reference["common"]["pooled"],
                reference["min_relative_eigen_gap"],
            ],
            rtol=1e-10,
            atol=1e-12,
        ):
            raise ValueError("calibration vectors disagree with Gram-only diagnostic")
        results[host] = dict(
            path=str(Path(record["path"]).relative_to(archive.resolve())),
            sha256=record["sha256"],
            run=record["run"],
            sites=len(sites),
            min_gap=min(gaps),
            calibration_axis=stats,
        )
    return dict(
        schema=VERSION,
        status="post-hoc S67 calibration check only",
        panels=results,
        diagnostic=dict(path=str(diagnostic.relative_to(ROOT)), sha256=sha(diagnostic)),
        s68_confirmation_images=0,
        primary=None,
        uncertainty=None,
    )


def arguments(argv):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    for name in (
        "plan",
        "dry-run",
        "verify-means",
        "manifest",
        "validate",
        "smoke",
        "preflight",
        "qa",
        "review",
        "freeze",
        "run",
        "score",
        "analyze",
        "report",
        "blind",
        "ratings",
    ):
        cmd = sub.add_parser(name)
        if name == "verify-means":
            cmd.add_argument("--archive", type=Path, required=True)
            continue
        cmd.add_argument("--root", type=Path, default=ROOT / "runs")
        if name in ("manifest", "plan", "dry-run"):
            cmd.add_argument("--core", action="store_true", help="StepX only before review")
            cmd.add_argument("--matched", action="store_true", help="additional matched Turbo")
            cmd.add_argument("--component", action="store_true", help="additional learned panel")
        if name in ("manifest", "validate"):
            cmd.add_argument(
                "--history", type=Path, help="replay full screening with local runs tree"
            )
        if name in ("plan", "dry-run", "preflight"):
            cmd.add_argument("--rate", type=float, default=RATE)
        if name == "preflight":
            for key in (
                "archive",
                "evaluator",
                "weights",
                "detector-python",
                "color-cache",
                "learned",
            ):
                cmd.add_argument("--" + key, type=Path)
            cmd.add_argument("--qa-hours", type=float)
            cmd.add_argument("--component-qa-hours", type=float)
            cmd.add_argument(
                "--learned-origin",
                help="source and immutable revision of independent learned factors",
            )
        if name == "qa":
            cmd.add_argument(
                "--reviewed-qa", required=True, help="digest of separately reviewed QA plan"
            )
        if name == "review":
            cmd.add_argument("--hours", type=float, required=True)
            cmd.add_argument("--component-hours", type=float)
        if name == "freeze":
            cmd.add_argument("--reviewed", required=True)
            cmd.add_argument("--author", required=True)
        if name in ("run", "score", "analyze", "report", "blind", "ratings"):
            cmd.add_argument("--lock", required=True, help="SHA-256 printed by author freeze")
        if name == "ratings":
            cmd.add_argument("--ratings", type=Path, required=True)
    return p.parse_args(argv)


def main(argv=None):
    args = arguments(argv)
    command = args.command
    if command == "verify-means":
        return verified_means(args.archive)
    root = args.root.resolve() / VERSION / ("synthetic" if command == "smoke" else "real")
    if command in ("plan", "dry-run", "manifest"):
        hosts = choices(args.core, args.matched, args.component)
        design = design_for(hosts, getattr(args, "history", None))
        if command != "manifest":
            return dict(
                status="planning only",
                spec=spec_for(design),
                qa=forecast(hosts, qa=True, rate=args.rate),
                confirmation=forecast(hosts, rate=args.rate),
            )
        with exclusive(root):
            publish(root / "design.json", design)
        return dict(root=str(root), design=digest(design), hosts=hosts, screen=design["screen"])
    if command == "validate":
        return design_at(root, args.history)["screen"]
    with exclusive(root):
        if command == "smoke":
            return smoke(root)
        design = design_at(root)
        if command == "preflight":
            return preflight(root, design, args)
        qa = check_plan(root, design, gpu=command in ("qa", "run", "score"))
        if command == "qa":
            require_digest(qa, args.reviewed_qa)
            if (root / "lock.json").exists():
                raise ValueError("QA already locked")
            rates = quality(root, design, qa, run=True)
            return dict(
                status="real QA complete",
                forecast=forecast(
                    design["hosts"],
                    measured={k: v["rates"] for k, v in rates.items()},
                    rate=qa["forecast"]["usd_per_hour"],
                ),
            )
        if command == "review":
            limits = limits_for(design["hosts"], args.hours, args.component_hours)
            proposal = candidate(root, design, qa, limits)
            check_limits(proposal["forecast"], limits)
            disk(root, proposal["forecast"])
            publish(root / "candidate.json", proposal)
            return dict(
                candidate=digest(proposal),
                path=str(root / "candidate.json"),
                forecast=proposal["forecast"],
            )
        if command == "freeze":
            return freeze(root, design, qa, args.reviewed, args.author)
        plan = locked(root, design, qa, args.lock)
        if command in ("run", "score"):
            return execute(root, design, qa, plan, args.lock, command)
        return analyze(root, design, qa, plan, args.lock, command, getattr(args, "ratings", None))


if __name__ == "__main__":
    try:
        status = main()
        print(json.dumps(status, indent=2, allow_nan=False))
        if status.get("issues"):
            sys.exit(2)
    except (ValueError, RuntimeError, OSError, KeyError, ImportError) as err:
        sys.exit(f"S68 stopped: {err}")
