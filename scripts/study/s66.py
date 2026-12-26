"""Development-only mask selection, portable exports and locked transfer."""

from __future__ import annotations

import math
import random

from s63_plan import DEV, digest, publish, read, sha
from s65_localize import CELLS, GROUPS, layer_map, summarize, tables

ALL = (1 << len(CELLS)) - 1
SEEDS = (6601, 6602, 6603)


def selected_rule(study):
    """Bind every coefficient to its development-only table and complete receipt."""
    root = study.root
    rule = read(root / "rule.json")
    if rule["config"] != digest(study.conf) or rule["synthetic"] != study.toy or rule["hosts"] != list(DEV):
        raise ValueError("invalid development rule")
    folder = root / "pilot/s65" / rule["analysis"]
    if (
        rule["source"] != digest(read(root / "pilot/manifest.json"))
        or rule["table"] != sha(folder / "summary.json")
        or rule["receipt"] != sha(folder / "complete.json")
    ):
        raise ValueError("changed or stale development data")
    if rule != learn(
        read(folder / "summary.json")["estimates"],
        rule["budgets"],
        rule["budget"],
        rule["source"],
        rule["config"],
        rule["analysis"],
        rule["table"],
        rule["receipt"],
        study.toy,
    ):
        raise ValueError("mask rule inconsistent with development inputs")
    return rule


def learn(rows, budgets, budget, source, config, analysis, table, receipt, synthetic):
    if budget not in budgets or len(budgets) < 2:
        raise ValueError("choose --budget from at least two development --budgets")
    if set(r["host"] for r in rows) != set(DEV):
        raise ValueError("selection requires exactly the three development releases")
    utility = []
    for cell in CELLS:
        obs = [r for r in rows if r["arm"] == cell]
        if len(obs) != len(DEV) or {r["host"] for r in obs} != set(DEV):
            raise ValueError("incomplete development table")
        # An empty cell was never restored, so contributes no predicted recovery.
        utility.append(math.fsum(r["recovery"] for r in obs if not r["empty"]) / len(DEV))
    return dict(
        hosts=list(DEV),
        source=source,
        config=config,
        analysis=analysis,
        table=table,
        receipt=receipt,
        synthetic=synthetic,
        budgets=budgets,
        budget=budget,
        utility=utility,
        random_seeds=list(SEEDS),
        cells=list(CELLS),
        algorithm="maximize summed single-cell development recovery under exact byte cap v1",
    )


def stage_policy(study):
    if study.stage == "s65":
        if study.m["split"] != "pilot":
            raise ValueError("restoration is development only")
        return {"arms": list(CELLS)}
    rule = selected_rule(study)
    if study.stage == "knockout":
        if study.m["split"] != "pilot":
            raise ValueError("complementary knockout is development only")
        return dict(arms=["knockout"], rule=rule)
    if study.stage != "s66":
        raise ValueError("unknown routing stage")
    budgets = [rule["budget"]] if study.lock else rule["budgets"]
    return dict(
        arms=[
            f"{a}_{i}"
            for i in range(len(budgets))
            for a in ("chosen", "random1", "random2", "random3", "svd")
        ],
        rule=rule,
        budgets=budgets,
    )


def choose(sizes, utility, empty, fraction):
    """Check all 4096 masks. Overlapping weights are priced once across steps."""
    if len(sizes) != ALL + 1 or len(utility) != 12 or not all(math.isfinite(v) for v in utility):
        raise ValueError("invalid mask costs or benefits")
    cap = math.floor(fraction * sizes[ALL])
    forbidden = sum(1 << CELLS.index(c) for c in empty)
    feasible = [m for m, b in enumerate(sizes) if b <= cap and not m & forbidden]
    if not feasible:
        raise ValueError("no feasible routing mask")

    def objective(m):
        gain = math.fsum(v for i, v in enumerate(utility) if m & (1 << i))
        return (-gain, sizes[m], m)

    chosen = min(feasible, key=objective)
    # Select closest byte counts, independently seeded tie breaks, without replacement
    # when possible. Flag degeneracy when the cap admits only a single mask.
    pool = [m for m in feasible if m != chosen]
    controls = []
    for seed in SEEDS:
        options = [m for m in pool if m not in controls] or pool or [chosen]
        error = min(abs(sizes[m] - sizes[chosen]) for m in options)
        ties = [m for m in options if abs(sizes[m] - sizes[chosen]) == error]
        controls.append(random.Random(seed).choice(ties))
    return chosen, controls, cap


def toy_energy(cat):
    # Deterministic fixtures, never measurements.
    groups = {g: [0.0] * 4 for g in GROUPS}
    layers = {}
    for i, (name, layer) in enumerate(sorted(cat["layers"].items())):
        g = layer["group"]
        residual = [(i + 1) * (t + 1) / 100 for t in range(4)]
        layers[name] = {"group": g, "residual": residual}
        groups[g] = [x + y for x, y in zip(groups[g], residual)]
    return dict(groups=groups, layers=layers)


def artifact(study, host, arm):
    return study.path / "exports" / host / (arm + ".safetensors")


def prepare(study, engine, host, sanity):
    import s66_compact as compact

    cat = compact.toy_catalog(host) if study.toy else compact.catalog(engine)
    energy = toy_energy(cat) if study.toy else engine.energy
    coverage = layer_map(cat, energy)
    plan = dict(map=coverage, energy=energy["groups"], catalog=cat, arms={})
    arms = plan["arms"]
    arms["base"] = dict(total_bytes=0, metadata_bytes=0)
    for a, m in (("mean", 0), ("full", ALL)):
        arms[a] = compact.estimate(cat, m)
    folder = study.path / "routing" / host
    publish(folder / "layers.json", coverage)
    if not study.toy:
        checks = compact.parity(engine, sanity)
        publish(folder / f"extremes-{study.args.shard}.json", checks, replace=True)
    if study.stage == "s65":
        for i, cell in enumerate(CELLS):
            arms[cell] = compact.estimate(cat, 1 << i)
    else:
        sizes = compact.sizes(cat)
        rule = study.policy["rule"]
        fractions = study.policy.get("budgets", [rule["budget"]])
        for i, budget in enumerate(fractions):
            chosen, controls, cap = choose(sizes, rule["utility"], coverage["empty"], budget)
            if study.stage == "knockout":
                arms["knockout"] = compact.estimate(cat, ALL ^ chosen)
                continue
            target = sizes[chosen]
            for prefix, mask in zip(
                ("chosen", "random1", "random2", "random3", "svd"),
                (chosen, *controls, None),
            ):
                a = f"{prefix}_{i}"
                info = compact.estimate_svd(cat, target) if mask is None else compact.estimate(cat, mask)
                path = artifact(study, host, a)
                if not study.toy:
                    # Publish extensions independently. Compact export verifies the
                    # header as well as tensor bytes. Resume only against a bound hash.
                    from s63_plan import read

                    receipt = path.with_suffix(".json")
                    if receipt.is_file():
                        if read(receipt) != {
                            "run": study.key,
                            "sha256": sha(path),
                            "estimate": info,
                        }:
                            raise ValueError("stale compact artifact")
                    else:
                        if mask is None:
                            compact.export_svd(engine, target, path)
                        else:
                            compact.export(engine, mask, path)
                        publish(
                            receipt,
                            dict(run=study.key, sha256=sha(path), estimate=info),
                        )
                    if path.stat().st_size != info["total_bytes"]:
                        raise ValueError("incorrect storage estimate")
                    if prefix == "chosen":
                        checks = compact.roundtrip(engine, sanity, mask, path)
                        publish(
                            folder / f"reload-{i}-{study.args.shard}.json",
                            checks,
                            replace=True,
                        )
                    info = {**info, "sha256": sha(path)}
                arms[a] = dict(
                    info,
                    fraction=budget,
                    cap=cap,
                    target=target,
                    duplicate_control=prefix.startswith("random")
                    and (mask == chosen or controls.count(mask) > 1),
                )
    if set(arms) != {"base", "full", "mean", *study.arms}:
        raise ValueError("incorrect export grid")
    publish(folder / "storage.json", plan)
    study.routing = plan
    return digest(plan)


def routed(study, engine, case, arm):
    art = study.routing["arms"][arm]
    if study.toy:
        from s63_engine import toy_generate

        # Only exercises file and scoring flow. Rank truncation is tested
        # numerically on a separate low-rank torch fixture.
        if arm.startswith("svd"):
            return toy_generate(case, "base")
        return toy_generate(case, "compact", mask=art["mask"])
    import s66_compact as compact

    if getattr(engine, "active_arm", None) != arm:
        engine.active_model = None
        if study.stage == "s66":
            path = artifact(study, case["host"], arm)
            if sha(path) != art["sha256"]:
                raise ValueError("modified compact weights")
            engine.active_model = compact.Compact.load(path, engine.runner.b)
        else:
            engine.active_model = compact.Compact.from_engine(engine, art["mask"])
        engine.active_arm = arm
    return engine.active_model.generate(case)


def plans(study):
    ans = {}
    for h in study.m["hosts"]:
        plan = read(study.path / "routing" / h / "storage.json")
        if read(study.checkpoint(h))["model"]["compact"] != digest(plan):
            raise ValueError("routing metadata mismatch")
        for a, info in plan["arms"].items():
            if "sha256" in info and info["sha256"] != sha(artifact(study, h, a)):
                raise ValueError("stale artifact")
        ans[h] = plan
    return ans


def report(study, rows, dest):
    references = study.refs.records()
    if not study.toy and dest.name == "analysis":
        from s64_metrics import import_detector

        if read(study.refs.path / "detector/manifest.json")["detector"].get("toy"):
            raise ValueError("synthetic reference labels prohibited")
        references = import_detector(
            references,
            study.refs.path / "detector",
            evaluator=study.args.evaluator,
            weights=study.args.weights,
        )
        if any(
            r.get("detector_error") or (r["task"] != "unrelated" and r["semantic"] is None)
            for r in references
        ):
            raise ValueError("missing reference labels")
        _, receipt = study.refs.binding(references)
        if receipt != read(study.refs.path / "analysis/complete.json"):
            raise ValueError("stale reference analysis")
    refs = [r for r in references if r["arm"] in ("base", "full", "mean")]
    estimates = summarize(
        rows + refs,
        plans(study),
        draws=study.conf["analysis"]["draws"],
        seed=study.conf["analysis"]["seed"],
    )
    tables(dest, estimates, study.stage, study.toy)


def dispatch(study):
    from s63_run import dispose

    a = study.args
    if a.split != "pilot" or a.cards != 1 and a.command in ("select", "benchmark", "export"):
        raise ValueError("use one process and pilot data for selection, benchmark or export")
    if (
        a.command == "restore"
        and study.stage in ("s65", "knockout")
        or a.command == "hybrid"
        and study.stage == "s66"
    ):
        status = study.generate()
        status["layer_map"] = {
            h: read(study.path / "routing" / h / "layers.json")
            for h in study.m["hosts"]
            if (study.path / "routing" / h / "layers.json").is_file()
        }
        return status
    if a.command == "select" and study.stage == "s65":
        result = study.report()
        if not result["coverage"] or result["coverage"] != result["eligible"]:
            raise ValueError("complete detector import before locking the development rule")
        folder = study.path / "analysis"
        rule = learn(
            read(folder / "summary.json")["estimates"],
            a.budgets,
            a.budget,
            digest(study.m),
            digest(study.conf),
            folder.name,
            sha(folder / "summary.json"),
            sha(folder / "complete.json"),
            study.toy,
        )
        publish(study.root / "rule.json", rule)
        return rule
    if a.command in ("export", "benchmark") and study.stage == "s66" and not study.toy:
        from s66_compact import benchmark
        from s64_manifest import make_manifest

        results = {}
        for h in study.m["hosts"]:
            engine = study.setup(h)
            try:
                if a.command == "export":
                    results[h] = study.routing["arms"]
                    continue
                case = make_manifest("sanity", hosts=[h])["cases"][0]
                idx = study.policy["budgets"].index(study.policy["rule"]["budget"])
                cfg = a.cfg
                with study.ledger.block("benchmark-" + h, 4 * (a.repeats + 2) * cfg["single"] + cfg["setup"]):
                    results[h] = benchmark(
                        engine,
                        case,
                        artifact(study, h, f"chosen_{idx}"),
                        warmups=2,
                        repeats=a.repeats,
                    )
            finally:
                dispose(engine)
                del engine
        publish(study.path / f"{a.command}.json", results, replace=True)
        return results
    raise ValueError("invalid command for this stage")
