"""Paired S64 analysis. The experimental unit is one scene/pair.

Seeds and reciprocal directions are repeated measurements, as are the aligned
adapter releases. The fixed 4:2:1:1 task mixture is preserved in every draw.
No image is selected according to the success of the full adapter.
"""

from __future__ import annotations

import csv
import math
from collections import Counter
from pathlib import Path
from statistics import NormalDist

import numpy as np

from s63_plan import ARMS, publish
from s64_metrics import LABELS, RESPONSES, decode_embedding

TASKS = ("color", "count", "spatial", "unrelated")
PRIMARY = ("both_minus_reciprocal", "both_minus_full", "donor_minus_foil")
RATES = (*LABELS, "foil_hit")


def guarded_ratio(numerator, denominator, denominator_se):
    """Only for optional positive-gain ratios. Primary contrasts use no ratios."""
    if not all(math.isfinite(x) for x in (numerator, denominator, denominator_se)):
        return None
    if denominator_se < 0 or denominator <= max(1e-8, 10 * denominator_se):
        return None
    result = numerator / denominator
    return result if math.isfinite(result) else None


def _panel(records):
    """Check the crossed design before averaging any observations."""
    index, designs, scenes, prompts = {}, {}, {}, {}
    hosts, seeds = set(), set()
    eligible = scored = errors = 0
    for r in records:
        host, pair, d, s, arm = (r[k] for k in ("host", "pair", "direction", "seed", "arm"))
        key = (pair, host, d, s, arm)
        if key in index or arm not in ARMS or d not in (0, 1):
            raise ValueError(f"duplicate or unexpected cell {key}")
        hosts.add(host)
        seeds.add(s)
        index[key] = r
        task, cluster = r["task"], r["cluster"]
        if designs.setdefault(pair, task) != task or scenes.setdefault(cluster, pair) != pair:
            raise ValueError("need exactly one task and one independent scene per pair")
        match = (cluster, r["target"], r["partner"], r["stream"], r["alternate"])
        if prompts.setdefault((pair, d, s), match) != match:
            raise ValueError("unaligned recipient, stream or scene across arms or hosts")
        if r.get("score_error") or not all(
            isinstance(r.get(k), (float, int)) and math.isfinite(r[k]) for k in ("pick", "dino")
        ):
            raise ValueError(f"invalid score {key}")
        if task in RESPONSES:
            eligible += 1
            if r.get("detector_error"):
                errors += 1
            elif r.get("semantic") is not None:
                if (
                    r["semantic"] not in LABELS
                    or type(r["foil_hit"]) is not bool
                    or (r["foil_hit"] and (task != "color" or r["semantic"] != "other"))
                ):
                    raise ValueError("invalid detector label or foil")
                scored += 1
        elif task != "unrelated" or r.get("semantic") is not None:
            raise ValueError("invalid or ineligible semantic task")
    n = len(designs)
    if (
        not n
        or len(scenes) != n
        or Counter(designs.values()) != dict(zip(TASKS, (n / 2, n / 4, n / 8, n / 8)))
    ):
        raise ValueError("need one scene per pair and the fixed 4:2:1:1 task mixture")
    if seeds not in ({0, 1}, {0, 1, 2, 3}) or len(index) != 2 * len(seeds) * n * len(hosts) * len(ARMS):
        raise ValueError("incomplete direction, seed, host or arm grid")
    pairs, hosts, seeds = sorted(designs), sorted(hosts), sorted(seeds)
    tasks = np.array([designs[p] for p in pairs])
    # scores and labels are first averaged over seeds within direction and
    # then over both directions. Diversity uses unordered seed pairs only.
    scores = np.empty((n, len(hosts), len(ARMS), 3 + len(RATES)))
    upper = np.triu_indices(len(seeds), 1)
    for i, pair in enumerate(pairs):
        for h, host in enumerate(hosts):
            for a, arm in enumerate(ARMS):
                obs = [index[pair, host, d, s, arm] for d in (0, 1) for s in seeds]
                vectors = np.stack([decode_embedding(r["dino_embedding"]) for r in obs]).reshape(
                    2, len(seeds), -1
                )
                distances = 1 - np.clip(vectors @ vectors.transpose(0, 2, 1), -1, 1)
                diversity = distances[:, upper[0], upper[1]].mean()
                labels = Counter(r.get("semantic") for r in obs)
                scores[i, h, a] = (
                    np.mean([r["pick"] for r in obs]),
                    np.mean([r["dino"] for r in obs]),
                    diversity,
                    *(labels[t] / len(obs) for t in LABELS),
                    sum(bool(r.get("foil_hit")) for r in obs) / len(obs),
                )
    # Add the across-release average within each matched pair, never by
    # independently resampling host-specific scores or image rows.
    scores = np.concatenate((scores, scores.mean(axis=1, keepdims=True)), axis=1)
    coverage = dict(eligible=eligible, scored=scored, errors=errors, pending=eligible - scored - errors)
    return scores, tasks, [*hosts, "pooled"], len(seeds), coverage


def _weights(tasks, draws, seed):
    tasks = np.asarray(tasks)
    if tasks.ndim != 1 or not len(tasks) or not set(tasks).issubset(TASKS):
        raise ValueError("expected one known task per pair")
    rng = np.random.default_rng(seed)
    weights = np.zeros((draws, len(tasks)))
    for task in TASKS:
        subset = tasks == task
        n = int(subset.sum())
        if n:
            weights[:, subset] = rng.multinomial(n, np.full(n, 1 / n), draws)
    return weights


def _intervals(values, weights):
    """Columns are aligned contrasts, releases, metrics or arms."""
    n, *shape = values.shape
    samples = (weights @ values.reshape(n, -1) / n).reshape(len(weights), *shape)
    low, high = np.quantile(samples, [0.025, 0.975], axis=0)
    return values.mean(axis=0), low, high, samples.std(axis=0, ddof=1), samples


def _holm(pvalues):
    result, previous = {}, 0.0
    for i, (key, p) in enumerate(sorted(pvalues.items(), key=lambda item: item[1])):
        previous = min(1.0, max(previous, (len(pvalues) - i) * p))
        result[key] = previous
    return result


def _planning(row, effect):
    """Normal approximation only. Costing assumes the same streams, hosts and effect variance."""
    z = NormalDist().inv_cdf(1 - 0.05 / 6) + NormalDist().inv_cdf(0.8)
    required = None
    if row["se"] > 1e-12 and row["pairs"] >= 2:
        required = math.ceil(row["pairs"] * (z * row["se"] / effect) ** 2)
    # Half of the planned design is color. The four-task design requires blocks of eight.
    factor = 2 if row["task"] == "color" else 1
    return dict(
        contrast=row["contrast"],
        task=row["task"],
        effect=effect,
        pairs=row["pairs"],
        half_width_95=(row["high"] - row["low"]) / 2,
        required_pairs=required,
        required_design_pairs=8 * math.ceil(required * factor / 8) if required else None,
    )


def _summary(scores, tasks, hosts, seeds, complete, draws, seed, effect, color_effect):
    weights = _weights(tasks, draws, seed)
    pick = {arm: scores[:, :, i, 0] for i, arm in enumerate(ARMS)}
    contrasts, means, rates, planning = [], [], [], []
    tests = {}

    def add(task, mask, columns):
        values = np.stack(list(columns.values()), axis=-1)[mask]
        estimate, low, high, se, sampled = _intervals(values, weights[:, mask])
        for j, name in enumerate(columns):
            for h, host in enumerate(hosts):
                v = float(estimate[h, j])
                row = dict(
                    host=host,
                    contrast=name,
                    task=task,
                    pairs=len(values),
                    estimate=v,
                    low=float(low[h, j]),
                    high=float(high[h, j]),
                    se=float(se[h, j]),
                    p=None,
                    p_holm=None,
                )
                primary = (
                    name in PRIMARY
                    and host == "pooled"
                    and task == ("color" if name == PRIMARY[-1] else "all")
                )
                if primary:
                    # Center the paired bootstrap under H0. Degenerate samples
                    # carry no evidence about uncertainty; keep that family
                    # slot at p=1 and do not infer perfect precision.
                    delta = np.abs(sampled[:, h, j] - v)
                    p = (1 + np.count_nonzero(delta >= abs(v) - 1e-12)) / (draws + 1)
                    row["p"] = float(p) if row["se"] > 1e-12 else 1.0
                    tests[name] = row
                    planning.append(_planning(row, color_effect if task == "color" else effect))
                contrasts.append(row)

    for task in ("all", *TASKS):
        mask = np.ones(len(tasks), dtype=bool) if task == "all" else tasks == task
        diff = {arm + "_minus_full": pick[arm] - pick["full"] for arm in ARMS if arm != "full"}
        diff.update(
            both_minus_reciprocal=pick["both"] - pick["reciprocal"],
            interaction=pick["full"] - pick["prompt_only"] - pick["noise_only"] + pick["both"],
        )
        crossed = (
            scores[:, :, ARMS.index("both")]
            + scores[:, :, ARMS.index("full")]
            - scores[:, :, ARMS.index("prompt_only")]
            - scores[:, :, ARMS.index("noise_only")]
        )
        diff.update(dino_interaction=crossed[:, :, 1], diversity_interaction=crossed[:, :, 2])
        if complete and task in RESPONSES:
            delta = scores[:, :, ARMS.index("prompt_only")] - scores[:, :, ARMS.index("full")]
            diff.update(
                target_change=delta[:, :, 3],
                donor_change=delta[:, :, 4],
                accuracy_interaction=crossed[:, :, 3],
            )
            if task == "color":
                diff["donor_minus_foil"] = delta[:, :, 4] - delta[:, :, -1]
        add(task, mask, diff)
        data = scores[mask]
        est, lo, hi = _intervals(data[:, :, :, :3], weights[:, mask])[:3]
        for h, host in enumerate(hosts):
            for a, arm in enumerate(ARMS):
                row = dict(task=task, host=host, arm=arm, pairs=len(data))
                for k, metric in enumerate(("pick", "dino", "diversity")):
                    row[metric] = float(est[h, a, k])
                    row[metric + "_low"] = float(lo[h, a, k])
                    row[metric + "_high"] = float(hi[h, a, k])
                means.append(row)
        if complete and task in RESPONSES:
            est, lo, hi, _, _ = _intervals(data[:, :, :, 3:], weights[:, mask])
            for h, host in enumerate(hosts):
                n = 2 * seeds * len(data) * (len(hosts) - 1 if host == "pooled" else 1)
                for a, arm in enumerate(ARMS):
                    row = dict(task=task, host=host, arm=arm, pairs=len(data), images=n)
                    for k, rate in enumerate(RATES):
                        if rate == "foil_hit" and task != "color":
                            continue
                        row[rate] = float(est[h, a, k])
                        row[rate + "_low"] = float(lo[h, a, k])
                        row[rate + "_high"] = float(hi[h, a, k])
                    rates.append(row)
    if complete:
        adjusted = _holm({key: tests[key]["p"] for key in PRIMARY})
        for key, p in adjusted.items():
            tests[key]["p_holm"] = p
    return dict(contrasts=contrasts, arm_means=means, semantic_rates=rates, planning=planning)


def _outputs(path, result):
    from matplotlib.figure import Figure
    from io import BytesIO, StringIO

    def save(fig, name):
        f = BytesIO()
        fig.savefig(f, format="png", dpi=160, bbox_inches="tight")
        publish(path / name, f.getvalue(), replace=True)

    for key in ("contrasts", "arm_means", "semantic_rates"):
        rows = result[key]
        if rows:
            with StringIO(newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
                publish(path / (key + ".csv"), stream.getvalue().encode(), replace=True)
    prefix = (
        "SYNTHETIC  •  " if result["synthetic"] else ("" if result["confirmatory"] else "Exploratory  •  ")
    )
    fig = Figure(figsize=(8, 3.6), layout="constrained")
    ax = fig.subplots()
    for k, (name, color) in enumerate((("both_minus_reciprocal", "#00726c"), ("both_minus_full", "#93411f"))):
        rows = [r for r in result["contrasts"] if r["task"] == "all" and r["contrast"] == name]
        y = np.arange(len(rows)) + 0.18 * (2 * k - 1)
        ax.hlines(y, [r["low"] for r in rows], [r["high"] for r in rows], color=color)
        ax.scatter([r["estimate"] for r in rows], y, label=name.replace("_", " "), color=color, s=24)
    ax.set_yticks(np.arange(len(rows)), [r["host"] for r in rows])
    ax.axvline(0, color="#7b8088", lw=0.9, ls="--")
    ax.set_title(prefix + "Paired recipient PickScore differences")
    ax.set_xlabel("Mean difference with 95% scene bootstrap interval")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False)
    save(fig, "reciprocal.png")
    if result["semantic_complete"]:
        fig = Figure(figsize=(11, 4), layout="constrained")
        axes = fig.subplots(1, 3, sharey=True)
        for ax, task in zip(axes, RESPONSES):
            rows = [r for r in result["semantic_rates"] if r["task"] == task and r["host"] == "pooled"]
            start = np.zeros(len(rows))
            for label, color in zip(LABELS, ("#00726c", "#ca643c", "#6678b5", "#e6bf66", "#bec5cc")):
                values = np.array([r[label] for r in rows])
                ax.barh([r["arm"] for r in rows], values, left=start, label=label, color=color)
                start += values
            ax.set(xlim=(0, 1), title=task.capitalize(), xlabel="Fraction of all images")
        fig.suptitle(prefix + "Detector outcomes across releases")
        axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=5, frameon=False)
        save(fig, "semantic_rates.png")
        colors = [r for r in result["semantic_rates"] if r["task"] == "color" and r["host"] == "pooled"]
        fig = Figure(figsize=(9, 4), layout="constrained")
        axes = fig.subplots(1, 3, sharey=True)
        for ax, key, tint in zip(axes, ("target", "donor", "foil_hit"), ("#00726c", "#ca643c", "#6678b5")):
            y = np.arange(len(colors))
            ax.hlines(y, [r[key + "_low"] for r in colors], [r[key + "_high"] for r in colors], color=tint)
            ax.scatter([r[key] for r in colors], y, color=tint)
            ax.set(xlim=(0, 1), title=key.split("_")[0].capitalize(), xlabel="Hit rate")
            ax.set_yticks(y, [r["arm"] for r in colors])
        fig.suptitle(prefix + "Color hits across releases with 95% scene intervals")
        save(fig, "color_hits.png")
    publish(path / "report.json", result, replace=True)


def report(
    records,
    directory,
    *,
    draws=10000,
    seed=0,
    effect=0.1,
    color_effect=0.05,
    confirmatory=False,
    synthetic=False,
):
    if (
        type(draws) is not int
        or draws < 5000
        or not all(math.isfinite(v) and v > 0 for v in (effect, color_effect))
    ):
        raise ValueError("need at least 5000 bootstrap draws and positive planning effects")
    flags = {r.get("synthetic", synthetic) for r in records}
    if len(flags) != 1 or (synthetic and flags != {True}):
        raise ValueError("empty, mixed or mislabeled synthetic/real data")
    synthetic = flags.pop()
    scores, tasks, hosts, seeds, coverage = _panel(records)
    complete = coverage["scored"] == coverage["eligible"]
    if confirmatory and (synthetic or not complete):
        raise ValueError("confirmation requires complete real detector and score grids")
    result = dict(
        synthetic=synthetic,
        confirmatory=confirmatory,
        semantic_complete=complete,
        coverage=coverage,
        pairs=len(tasks),
        seeds=seeds,
        hosts=hosts[:-1],
        task_pairs=dict(Counter(tasks.tolist())),
        draws=draws,
        seed=seed,
        method="Stratified paired scene bootstrap, percentile 95% intervals, centered two-sided tests",
        multiplicity="Holm over three pooled primaries" if complete else "pending detector",
        planning_method="Approximate 80% power at two-sided 0.05/3 under unchanged within-pair sampling",
        **_summary(scores, tasks, hosts, seeds, complete, draws, seed, effect, color_effect),
    )
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    _outputs(root, result)
    return result


def examples(rows, dest, synthetic):
    """First pair per task, first direction and stream. No scores affect selection."""
    from PIL import Image, ImageDraw
    from io import BytesIO

    keys = {}
    for r in rows:
        if r["direction"] == r["seed"] == 0:
            key = (r["host"], r["task"], r["arm"])
            if key not in keys or r["pair"] < keys[key]["pair"]:
                keys[key] = r
    selected = []
    side = 184
    for host in sorted({r["host"] for r in rows}):
        canvas = Image.new("RGB", (side * len(ARMS), 32 + (side + 34) * len(TASKS)), "white")
        draw = ImageDraw.Draw(canvas)
        for j, a in enumerate(ARMS):
            draw.text((j * side + 6, 8), a, fill="#183039")
        for i, task in enumerate(TASKS):
            top = 32 + (side + 34) * i
            example = keys[host, task, "full"]
            prefix = "SYNTHETIC   " if synthetic else ""
            draw.text(
                (5, top + 5),
                prefix + example["id"] + "   " + example["target"] + "    |    " + example["partner"],
                fill="#183039",
            )
            selected.append(
                dict(
                    id=example["id"],
                    task=task,
                    host=host,
                    target=example["target"],
                    partner=example["partner"],
                )
            )
            for j, a in enumerate(ARMS):
                with Image.open(keys[host, task, a]["image"]) as im:
                    canvas.paste(im.convert("RGB").resize((side - 4, side - 4)), (j * side + 2, top + 27))
        buf = BytesIO()
        canvas.save(buf, format="PNG")
        publish(dest / ("examples-" + host + ".png"), buf.getvalue(), replace=True)
    publish(dest / "examples.json", dict(synthetic=synthetic, arms=list(ARMS), selection=selected))
