"""S68. Resample aligned scene pairs without conditioning on F or a detector hit.

The caller checks the immutable run lock, image, score and detector receipts.
This module checks the analysis grid, provenance flags and metric domains. There
is no API for selecting the confirmatory endpoint or bootstrap after the run.
"""

from __future__ import annotations

from collections import Counter
from itertools import product
import math

import numpy as np

from s63_plan import digest
from s64_metrics import LABELS
from s64_stats import TASKS, _intervals, _weights
from s68_manifest import validate
from s68_plan import ARMS, COMPONENT, SOURCES, STATISTICS, arms as planned_arms

LEARNED = planned_arms(COMPONENT)
SEED = STATISTICS["seed"]
DRAWS = STATISTICS["draws"]
METRICS = ("pick", "dino", "diversity")
PRIMARY = "AN_minus_WN"
# Signs here also apply to distance (positive means *farther*).
COMPARISONS = (
    ("AN", "WN"),
    ("WF", "M"),
    ("WL", "F"),
    ("M", "F"),
    ("WF", "WL"),
    ("WF", "F"),
    ("F", "B"),
    ("AF", "WF"),
    ("WN", "WF"),
    ("AN", "AF"),
    ("AN", "M"),
    ("R", "WL"),
    ("R", "M"),
    ("AL", "WL"),
    ("AL", "F"),
    ("AF", "F"),
    ("WN", "F"),
    ("AN", "F"),
    ("R", "F"),
    ("B", "F"),
)


def _cases(manifest, hosts, arms, synthetic):
    if type(synthetic) is not bool or manifest["split"] != (
        "synthetic" if synthetic else "confirmation"
    ):
        raise ValueError("Only the matching S68 confirmation or synthetic split is allowed")
    if not synthetic:
        validate(manifest)
    learned = hosts == (COMPONENT,)
    if (
        not hosts
        or len(set(hosts)) != len(hosts)
        or not set(hosts).issubset(manifest["hosts"])
        or (not learned and not set(hosts).issubset(SOURCES))
        or arms != (LEARNED if learned else ARMS)
    ):
        raise ValueError("Unexpected S68 hosts or arm selection")
    n, designs, slots, by_id = manifest["pairs"], {}, {}, {}
    align, scenes = {}, {}
    for case in manifest["cases"]:
        h, p, d, s = (case[k] for k in ("host", "pair", "direction", "seed"))
        if h not in hosts:
            continue
        signature = case["target"], case["stream"]
        key = (h, p, d, s)
        if (
            case["id"] in by_id
            or key in slots
            or case["task"] not in TASKS
            or designs.setdefault(p, case["task"]) != case["task"]
            or case["cluster"] != p
            or scenes.setdefault(case["family"], p) != p
            or align.setdefault((p, d, s), signature) != signature
        ):
            raise ValueError(f"Duplicate or unaligned manifest case {key}")
        slots[key] = case["id"]
        by_id[case["id"]] = case
    pairs = sorted(designs)
    if (
        n != len(pairs)
        or len(scenes) != n
        or manifest["seeds"] != 2
        or set(slots) != set(product(hosts, pairs, range(2), range(2)))
        or (not synthetic and n != 128)
        or Counter(designs.values())
        != dict(zip(TASKS, (1, 1, 1, 1) if synthetic and n == 4 else (n / 2, n / 4, n / 8, n / 8)))
    ):
        raise ValueError("Incomplete or invalid S68 pair grid")
    return pairs, np.array([designs[p] for p in pairs]), slots, by_id


def _index(rows, hosts, arms, by_id, synthetic):
    index = {}
    coverage = {
        h: {
            a: dict(
                planned=len(by_id) // len(hosts),
                received=0,
                valid=0,
                score_errors=0,
                detector_errors=0,
                pending_labels=0,
            )
            for a in arms
        }
        for h in hosts
    }
    for row in rows:
        h, a, cid = (row[k] for k in ("host", "arm", "case_id"))
        case = by_id.get(cid)
        if (
            case is None
            or h != case["host"]
            or a not in arms
            or (cid, a) in index
            or row.get("synthetic") is not synthetic
            or any(
                k in row and row[k] != case[k]
                for k in ("pair", "task", "direction", "seed", "target", "stream")
            )
        ):
            raise ValueError(f"Duplicate, unexpected or incompatible observation {h, a, cid}")
        index[cid, a] = row
        counts = coverage[h][a]
        counts["received"] += 1
        if row.get("score_error") or any(row.get(k) is None for k in METRICS):
            counts["score_errors"] += 1
            continue
        for metric in METRICS:
            x = row.get(metric)
            if (
                isinstance(x, (bool, np.bool_))
                or not isinstance(x, (int, float, np.integer, np.floating))
                or not math.isfinite(x)
                or (metric != "pick" and not 0 <= x <= 2)
                or (metric == "dino" and a == "F" and x > 1e-5)
            ):
                raise ValueError(f"Invalid {metric} in {cid} {a}")
        label = row.get("label")
        if case["task"] == "unrelated":
            if label is not None or row.get("detector_error"):
                raise ValueError("Unrelated scenes have no target predicate")
        elif row.get("detector_error"):
            counts["detector_errors"] += 1
            continue
        elif label is None:
            counts["pending_labels"] += 1
            continue
        elif label not in LABELS:
            raise ValueError(f"Unknown detector label {label}")
        counts["valid"] += 1
    for host in coverage.values():
        for counts in host.values():
            counts["absent"] = counts["planned"] - counts["received"]
    return index, coverage


def _paired(index, slots, host, pairs, arms):
    # Two directions x two noise streams for every paired measurement.
    raw = np.empty((len(pairs), len(arms), 2, 2, len(METRICS)), dtype=float)
    labels = np.empty(raw.shape[:-1], dtype=object)
    for i, pair in enumerate(pairs):
        for j, arm in enumerate(arms):
            for d, s in product(range(2), range(2)):
                r = index[slots[host, pair, d, s], arm]
                raw[i, j, d, s] = [r[k] for k in METRICS]
                labels[i, j, d, s] = r.get("label")
    if not np.allclose(raw[:, :, :, 0, 2], raw[:, :, :, 1, 2], atol=1e-7, rtol=0):
        raise ValueError("Diversity must use the same two streams in either order")
    return raw.mean(axis=(2, 3)), labels


def _estimates(values, weights, arms, names):
    """One bootstrap weight matrix, shared across every panel and statistic."""
    x = {a: values[:, i] for i, a in enumerate(arms)}
    columns = dict(x)
    for a, b in COMPARISONS:
        if a in x and b in x:
            columns[a + "_minus_" + b] = x[a] - x[b]
    columns["interaction"] = (x["WF"] - x["M"]) - (x["WL"] - x["F"])
    estimates = _intervals(np.stack(list(columns.values()), axis=1), weights)[:4]
    return {
        name: {
            metric: {
                key: float(mat[i, j]) for key, mat in zip(("mean", "low", "high", "se"), estimates)
            }
            for j, metric in enumerate(names)
        }
        for i, name in enumerate(columns)
    }


def _transitions(a, b):
    """Intervention a relative to reference b, using the prompt as truth."""
    counts = {
        "success_to_failure": int(np.sum(b & ~a)),
        "failure_to_success": int(np.sum(~b & a)),
        "success_to_success": int(np.sum(b & a)),
        "failure_to_failure": int(np.sum(~b & ~a)),
    }
    return dict(images=a.size, counts=counts, rates={k: v / a.size for k, v in counts.items()})


def _summarize_host(arms, values, labels, tasks, weights):
    out = {}
    # One distance between F's two streams per prompt. Compare each arm's
    # same-stream distance against this reference within pair, before resampling.
    reference = values[:, arms.index("F"), 2]
    metrics = np.concatenate((values, (values[:, :, 1] - reference[:, None])[:, :, None]), axis=2)
    for task in ("all", *TASKS):
        mask = tasks == task if task != "all" else np.ones(len(tasks), dtype=bool)
        n = int(mask.sum())
        estimates = _estimates(
            metrics[mask], weights[:, mask], arms, (*METRICS, "dino_minus_F_diversity")
        )
        panel = out[task] = dict(
            pairs=n,
            images_per_arm=n * 4,
            estimates=estimates,
            F_between_seed=estimates["F"]["diversity"],
            eligible_per_arm=0,
        )
        eligible = mask & (tasks != "unrelated")
        if not eligible.any():
            continue
        lab = labels[eligible]
        hits = {a: lab[:, j] == "target" for j, a in enumerate(arms)}
        rates = (lab == "target").mean(axis=(2, 3))[:, :, None]
        for name, change in _estimates(rates, weights[:, eligible], arms, ("target",)).items():
            estimates[name].update(change)
        panel["eligible_per_arm"] = int(lab.shape[0] * 4)
        panel["labels"] = {}
        for j, arm in enumerate(arms):
            counts = {label: int(np.sum(lab[:, j] == label)) for label in LABELS}
            panel["labels"][arm] = dict(
                counts=counts, rates={k: v / panel["eligible_per_arm"] for k, v in counts.items()}
            )
        # F is included even when it fails. No conditional denominator.
        panel["transitions"] = {
            a + "_minus_" + b: _transitions(hits[a], hits[b])
            for a, b in COMPARISONS
            if a in hits and b in hits
        }
    return out


def summarize(manifest, hosts, rows, *, synthetic, arms=ARMS, run_id=None):
    """Return JSON data. A missing observation suppresses the entire estimate grid."""
    hosts, arms = tuple(hosts), tuple(arms)
    pairs, tasks, slots, by_id = _cases(manifest, hosts, arms, synthetic)
    if not synthetic and not run_id:
        raise ValueError("Real analysis requires a locked run identity")
    index, coverage = _index(rows, hosts, arms, by_id, synthetic)
    complete = all(
        c["planned"] == c["valid"] for by_arm in coverage.values() for c in by_arm.values()
    )
    result = dict(
        schema="s68-analysis-v1",
        run_id=run_id,
        manifest_sha256=digest(manifest),
        synthetic=synthetic,
        complete=complete,
        arms=list(arms),
        hosts=list(hosts),
        bootstrap=dict(
            seed=SEED,
            draws=DRAWS,
            unit="scene pair",
            stratified_by="task",
            interval="pointwise percentile 95%",
            task_pairs=dict(Counter(tasks.tolist())),
        ),
        coverage=coverage,
        primary=None,
        by_host={},
    )
    if not complete:
        return result
    weights = _weights(tasks, DRAWS, SEED)
    for host in hosts:
        values, labels = _paired(index, slots, host, pairs, arms)
        result["by_host"][host] = _summarize_host(arms, values, labels, tasks, weights)
    if not synthetic and "stepx4" in hosts:
        primary = result["by_host"]["stepx4"]["all"]["estimates"][PRIMARY]["pick"]
        result["primary"] = dict(
            host="stepx4", task="all", metric="pick", contrast=PRIMARY, pairs=len(pairs), **primary
        )
    # Fail on numeric overflow in contrasts even when all source metrics were finite.
    digest(result)
    return result


def _interval(x):
    return f"{x['mean']:+.4f} [{x['low']:+.4f}, {x['high']:+.4f}]"


def _rate(count, n):
    return f"{count}/{n} ({100 * count / n:.2f}%)"


def _panel_table(panel, arms):
    estimates = panel["estimates"]
    lines = [
        f"{panel['pairs']} scene pairs and {panel['images_per_arm']} images per arm. "
        f"Between-seed F distance {_interval(panel['F_between_seed'])}.",
        "",
        "| Arm or change | PickScore | Distance to F | Diversity | Target success |",
        "|---|---:|---:|---:|---:|",
    ]
    names = [
        *arms,
        *(a + "_minus_" + b for a, b in COMPARISONS if a in arms and b in arms),
        "interaction",
    ]
    for name in names:
        r = estimates[name]
        label = name.replace("_minus_", " − ")
        nums = [_interval(r[k]) if k in r else "—" for k in (*METRICS, "target")]
        lines.append("| " + " | ".join([label, *nums]) + " |")
    if not panel["eligible_per_arm"]:
        lines.extend(["", "Unrelated scenes have no target predicate."])
        return lines
    n = panel["eligible_per_arm"]
    lines.extend(
        [
            "",
            f"Detector outcomes on all {n} eligible images per arm. Missing and ambiguous labels count "
            "as misses. A flip refers to the same case, using its prompt as the target.",
            "",
            "| Arm | Target hits | Missing | Ambiguous | F success to failure | F failure to success |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for a in arms:
        cells = [
            _rate(panel["labels"][a]["counts"][k], n) for k in ("target", "missing", "ambiguous")
        ]
        if a == "F":
            cells.extend(["—", "—"])
        else:
            transition = panel["transitions"][a + "_minus_F"]["counts"]
            cells.extend(
                _rate(transition[k], n) for k in ("success_to_failure", "failure_to_success")
            )
        lines.append("| " + " | ".join([a, *cells]) + " |")
    for reference in ("WN", "M"):
        contrast = "AN_minus_" + reference
        if contrast not in panel["transitions"]:
            continue
        counts = panel["transitions"][contrast]["counts"]
        lines.extend(
            [
                "",
                f"From {reference} to AN, {_rate(counts['success_to_failure'], n)} lost a target hit "
                f"and {_rate(counts['failure_to_success'], n)} gained one.",
            ]
        )
    return lines


def report(summary):
    """Render a standalone report only from a processed summary. Never estimate from a subset."""
    if summary.get("schema") != "s68-analysis-v1" or type(summary.get("synthetic")) is not bool:
        raise ValueError("Wrong analysis schema")
    if not summary["synthetic"] and not summary["run_id"]:
        raise ValueError("Real S68 reporting requires a locked run identity")
    lines = [
        "# S68 · "
        + ("Synthetic pipeline check" if summary["synthetic"] else "Direction experiment"),
        "",
        f"Run `{summary['run_id']}` · Manifest `{summary['manifest_sha256']}`",
        "",
        "| Release | Arm | Planned | Valid | Absent | Score errors | Detector errors | Pending labels |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for host in summary["hosts"]:
        for arm in summary["arms"]:
            row = summary["coverage"][host][arm]
            cols = [
                "planned",
                "valid",
                "absent",
                "score_errors",
                "detector_errors",
                "pending_labels",
            ]
            lines.append("| " + " | ".join([host, arm, *(str(row[k]) for k in cols)]) + " |")
    if summary["synthetic"] or not summary["complete"]:
        if summary["synthetic"]:
            lines.append("\nSynthetic check only. No empirical estimates.")
        if not summary["complete"]:
            lines.append(
                "\nIncomplete design. All estimates are withheld until coverage is complete."
            )
        return "\n".join(lines) + "\n"
    if "stepx4" in summary["hosts"]:
        primary = summary["primary"]
        lines.extend(
            [
                "",
                "## Primary comparison",
                "",
                f"Native StepX, AN minus WN in PickScore over {primary['pairs']} pairs. "
                f"The paired estimate and two-sided 95% interval are **{_interval(primary)}**. "
                "Positive values favor the calibration-derived direction. Inspect the projection "
                "audit for undefined directions before interpreting length matching.",
            ]
        )
        if primary["low"] <= 0 <= primary["high"]:
            lines.append("The interval includes zero. Direction remains unresolved.")
    else:
        lines.extend(
            ["", "This panel is exploratory. The primary endpoint belongs to native StepX."]
        )
    lines.extend(
        [
            "",
            "## Reading the tables",
            "",
            f"The bootstrap uses {DRAWS:,} draws of scene pairs within tasks with seed {SEED}. "
            "All four images for each pair stay together across arms and releases. "
            "Intervals are pointwise 95% percentiles. All estimates beyond the single primary "
            "endpoint are exploratory, including task breakdowns and the WF minus M replication.",
            "",
            "PickScore and target success favor higher values. A positive DINOv2 distance "
            "change means farther from the same-stream F image. Diversity measures between-seed "
            "distance within each prompt. The interaction is (WF − M) − (WL − F). "
            "All-task target rates exclude only unrelated scenes. No equivalence margin applies.",
        ]
    )
    if "stepx_learned" in summary["hosts"]:
        lines.extend(
            ["", "This diagnostic keeps the initialization live in every arm, including B."]
        )
    elif "AN" in summary["arms"]:
        lines.extend(
            [
                "",
                "The prespecified exploratory comparison AN − M asks what changes when the full "
                "fixed mean is replaced by a single calibration direction with length restored "
                "where defined. Semantic flips run from M to AN.",
            ]
        )
    for host in summary["hosts"]:
        for task in ("all", *TASKS):
            lines.extend(
                [
                    "",
                    f"### {host} · {task}",
                    "",
                    *_panel_table(summary["by_host"][host][task], summary["arms"]),
                ]
            )
    return "\n".join(lines) + "\n"
