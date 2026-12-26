"""Pair-level S65 restoration diagnostics and S66 deployment comparisons."""

from __future__ import annotations

import csv
import io
from collections import defaultdict

import numpy as np

from s63_plan import publish
from s64_stats import _weights, _intervals

GROUPS = ("self_attn", "text_kv", "rest")
CELLS = tuple(f"{g}_{t}" for g in GROUPS for t in range(4))


def layer_map(catalog, energy):
    layers = catalog["layers"]
    if not layers or set(layers) != set(energy["layers"]):
        raise ValueError("module coverage mismatch")
    by_group = {g: [] for g in GROUPS}
    for name, layer in sorted(layers.items()):
        g = layer["group"]
        if g not in GROUPS or energy["layers"][name]["group"] != g:
            raise ValueError(f"invalid group for {name}")
        by_group[g].append(name)
    return dict(
        groups=by_group,
        empty=[c for i, c in enumerate(CELLS) if not by_group[GROUPS[i // 4]]],
    )


def _comparisons(arms, plans, data, weights, eligible):
    """Chosen minus matched controls, paired within scene before resampling.

    Random masks are the three prespecified draws, not additional observations.
    Preserve repeats in their average and report how many distinct masks remain.
    """
    fields = defaultdict(dict)
    for i, chosen in enumerate(arms):
        if not chosen.startswith("chosen_"):
            continue
        suffix = chosen.removeprefix("chosen_")
        random = [f"random{j}_{suffix}" for j in (1, 2, 3)]
        svd = f"svd_{suffix}"
        plan = plans[chosen]
        if plan["target"] != plan["total_bytes"] or plan["target"] > plan["cap"]:
            raise ValueError(f"invalid chosen size for {chosen}")
        for control in [svd, *random]:
            if control not in arms:
                raise ValueError(f"missing comparator {control}")
            other = plans[control]
            if (
                other["fraction"] != plan["fraction"]
                or other["cap"] != plan["cap"]
                or other["target"] != plan["total_bytes"]
                or other["total_bytes"] > (plan["target"] if control == svd else plan["cap"])
            ):
                raise ValueError(f"unmatched comparator budget for {control}")
        masks = [plans[a]["mask"] for a in random]
        for a, mask in zip(random, masks):
            fields[a]["duplicate_control"] = mask == plan["mask"] or masks.count(mask) > 1
        row = fields[chosen]
        row.update(
            unique_random_masks=len(set(masks)),
            random_includes_chosen=plan["mask"] in masks,
            duplicate_control=any(fields[a]["duplicate_control"] for a in random),
            svd_minus_chosen_bytes=plans[svd]["total_bytes"] - plan["total_bytes"],
            random_mean_minus_chosen_bytes=(
                sum(plans[a]["total_bytes"] for a in random) / 3 - plan["total_bytes"]
            ),
        )
        for name, controls in (("svd", [svd]), ("random_mean", random)):
            delta = data[:, i, :] - data[:, [arms.index(a) for a in controls], :].mean(axis=1)
            # All images enter preference and distance. Unrelated pairs are
            # ineligible for accuracy. Pending detector labels suppress it.
            for j, metric in enumerate(("pick", "dino", "accuracy")):
                keep = eligible if metric == "accuracy" else np.ones(len(data), dtype=bool)
                if not keep.any() or not np.isfinite(delta[keep, j]).all():
                    continue
                values = _intervals(delta[keep, j], weights[:, keep])[:3]
                key = f"{metric}_minus_{name}"
                row[key], row[key + "_lo"], row[key + "_hi"] = map(float, values)
    return fields


def summarize(rows, plans, *, draws=10000, seed=63064):
    """Estimate within-case contrasts on balanced grids. Use the same pair weights for all releases."""
    grouped = defaultdict(dict)
    tasks = {}
    cases = defaultdict(set)
    for r in rows:
        if r["pair"] in tasks and r["task"] != tasks[r["pair"]]:
            raise ValueError("mixed tasks in one cluster")
        tasks[r["pair"]] = r["task"]
        key = r["host"], r["arm"], r["pair"]
        sample = r["direction"], r["seed"]
        if sample in grouped[key]:
            raise ValueError("duplicate intervention")
        grouped[key][sample] = r
        cases[r["host"]].add(r["arm"])
    if set(cases) != set(plans):
        raise ValueError("unmatched releases")
    pairs = sorted(tasks)
    task = np.array([tasks[p] for p in pairs])
    weights = _weights(task, draws, seed)
    eligible = task != "unrelated"
    result = []
    for host, plan in plans.items():
        if cases[host] != set(plan["arms"]):
            raise ValueError("incomplete arm set")
        arms = sorted(cases[host])
        d = np.empty((len(pairs), len(arms), 3))
        for j, p in enumerate(pairs):
            baseline = sorted(grouped[host, "mean", p])
            if not baseline:
                raise ValueError("missing reference arm")
            for i, a in enumerate(arms):
                batch = grouped[host, a, p]
                if sorted(batch) != baseline:
                    raise ValueError("unpaired observations")
                obs = [batch[s] for s in baseline]
                for s, r in zip(baseline, obs):
                    if r["id"] != grouped[host, "mean", p][s]["id"]:
                        raise ValueError("unmatched recipient")
                labels = [r["semantic"] for r in obs]
                d[j, i] = (
                    np.mean([r["pick"] for r in obs]),
                    np.mean([r["dino"] for r in obs]),
                    (np.mean([x == "target" for x in labels]) if None not in labels else np.nan),
                )
        mean, full = arms.index("mean"), arms.index("full")
        vals = d[:, :, :2]
        effects = np.stack(
            (
                vals[:, :, 0],
                vals[:, :, 1],
                vals[:, mean : mean + 1, 1] - vals[:, :, 1],
                vals[:, :, 0] - vals[:, mean : mean + 1, 0],
                vals[:, :, 0] - vals[:, full : full + 1, 0],
            ),
            axis=-1,
        )
        if not np.isfinite(effects).all():
            raise ValueError("nonfinite scores")
        metrics = ["pick", "dino", "recovery", "pick_minus_mean", "pick_minus_full"]
        est, low, high = _intervals(effects, weights)[:3]
        acc = d[eligible, :, 2]
        if acc.size and np.isfinite(acc).all():
            effects = np.stack([acc, acc - acc[:, mean : mean + 1]], axis=-1)
            m = _intervals(effects, weights[:, eligible])[:3]
            est, low, high = [np.concatenate((x, y), axis=-1) for x, y in zip((est, low, high), m)]
            metrics += ["recipient_accuracy", "accuracy_minus_mean"]
        comparisons = _comparisons(arms, plan["arms"], d, weights, eligible)
        for i, a in enumerate(arms):
            art = plan["arms"][a]
            size = art["total_bytes"]
            row = dict(
                host=host,
                arm=a,
                pairs=len(pairs),
                eligible_pairs=int(eligible.sum()),
                total_bytes=size,
                extra_bytes=size - plan["arms"]["mean"]["total_bytes"],
                metadata_bytes=art["metadata_bytes"],
                mask=art.get("mask"),
                budget_fraction=art.get("fraction"),
                budget_bytes=art.get("cap"),
                difference_to_chosen_bytes=(size - art["target"] if "target" in art else None),
            )
            row.update(comparisons[a])
            for j, key in enumerate(metrics):
                row[key], row[key + "_lo"], row[key + "_hi"] = map(float, (est[i, j], low[i, j], high[i, j]))
            if a in CELLS:
                k = CELLS.index(a)
                row["empty"] = a in plan["map"]["empty"]
                row["residual_energy"] = plan["energy"][GROUPS[k // 4]][k % 4]
                for metric in ("recovery", "residual_energy"):
                    row[metric + "_per_byte"] = (
                        row[metric] / row["extra_bytes"]
                        if row["extra_bytes"] > 0 and not row["empty"]
                        else None
                    )
            result.append(row)
    return result


def diagnose(rows):
    """Descriptive over cells. Cells share observations, so no iid cell p-values."""
    from scipy.stats import rankdata

    results = {}
    for h in sorted({r["host"] for r in rows}):
        cells = [r for r in rows if r["host"] == h and r.get("recovery_per_byte") is not None]
        actual = [r["recovery_per_byte"] for r in cells]
        predicted = [r["residual_energy_per_byte"] for r in cells]
        rho = None
        if len(set(actual)) > 1 and len(set(predicted)) > 1:
            rho = float(np.corrcoef(rankdata(actual), rankdata(predicted))[0, 1])
        for r, x, y in zip(cells, rankdata(-np.asarray(actual)), rankdata(-np.asarray(predicted))):
            r.update(rank=float(x), predicted_rank=float(y), rank_error=float(abs(x - y)))
        failures = sorted(cells, key=lambda r: (-r["rank_error"], r["arm"]))[:3]
        results[h] = dict(
            spearman=rho,
            valid_cells=len(cells),
            largest_rank_errors=[dict(arm=r["arm"], error=r["rank_error"]) for r in failures],
            predicted_top_three=[r["arm"] for r in cells if r["predicted_rank"] <= 3],
            observed_top_three=[r["arm"] for r in cells if r["rank"] <= 3],
        )
    return results


def _csv(dest, rows):
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
    writer.writeheader()
    writer.writerows(rows)
    publish(dest, buffer.getvalue().encode())


def tables(dest, rows, stage, synthetic):
    from matplotlib.figure import Figure

    hosts = sorted({r["host"] for r in rows})
    summary = {"stage": stage, "synthetic": synthetic, "estimates": rows}
    if stage == "s65":
        summary["prediction"] = diagnose(rows)
    if stage == "s66":
        comparisons = []
        for row in rows:
            if not row["arm"].startswith("chosen_"):
                continue
            for control in ("svd", "random_mean"):
                for metric in ("pick", "dino", "accuracy"):
                    key = f"{metric}_minus_{control}"
                    if key not in row:
                        continue
                    comparisons.append(
                        dict(
                            host=row["host"],
                            chosen=row["arm"],
                            control=control,
                            budget_fraction=row["budget_fraction"],
                            chosen_bytes=row["total_bytes"],
                            control_minus_chosen_bytes=row[control + "_minus_chosen_bytes"],
                            unique_random_masks=(
                                row["unique_random_masks"] if control == "random_mean" else None
                            ),
                            random_includes_chosen=(
                                row["random_includes_chosen"] if control == "random_mean" else None
                            ),
                            pairs=(row["eligible_pairs"] if metric == "accuracy" else row["pairs"]),
                            metric=metric,
                            chosen_minus_control=row[key],
                            low=row[key + "_lo"],
                            high=row[key + "_hi"],
                        )
                    )
        summary["paired_controls"] = comparisons
        _csv(dest / "paired_controls.csv", comparisons)
    publish(dest / "summary.json", summary)
    _csv(dest / "estimates.csv", rows)
    if stage == "knockout":
        return
    fig = Figure(figsize=(4.3 * len(hosts), 3.6), layout="constrained")
    axes = fig.subplots(1, len(hosts), squeeze=False)
    for ax, host in zip(axes.flat, hosts):
        obs = {r["arm"]: r for r in rows if r["host"] == host}
        ax.set_title(host)
        if stage == "s65":
            data = np.array([np.nan if obs[c]["empty"] else obs[c]["recovery"] for c in CELLS]).reshape(3, 4)
            lim = max([abs(r["recovery"]) for r in rows if r["arm"] in CELLS] + [1e-8])
            heat = ax.imshow(data, cmap="RdBu", vmin=-lim, vmax=lim)
            for (g, t), x in np.ndenumerate(data):
                ax.text(
                    t,
                    g,
                    "empty" if np.isnan(x) else f"{x:.3f}",
                    ha="center",
                    va="center",
                    color="white" if abs(x) > 0.55 * lim else "black",
                )
            ax.set_yticks(range(3), GROUPS)
            ax.set_xticks(range(4), [1, 2, 3, 4])
            ax.set_xlabel("Denoising step")
            fig.colorbar(heat, ax=ax, shrink=0.7)
        else:
            for label, marker in zip(
                ("base", "full", "mean", "chosen", "random", "svd"),
                ("x", "s", "o", "D", "+", "^"),
            ):
                group = sorted(
                    [r for a, r in obs.items() if a.startswith(label)],
                    key=lambda r: r["total_bytes"],
                )
                if group:
                    ax.plot(
                        [r["total_bytes"] / 2**20 for r in group],
                        [r["dino"] for r in group],
                        marker=marker,
                        linestyle="-" if label in ("chosen", "svd") else "",
                        label=label,
                    )
            ax.set(xlabel="Stored adapter (MiB)", ylabel="DINO distance to full")
            ax.legend(fontsize=8)
    title = "DINO distance recovered from mean" if stage == "s65" else "Storage and paired fidelity"
    fig.suptitle(("SYNTHETIC • " if synthetic else "") + title)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150)
    publish(
        dest / ("heatmap.png" if stage == "s65" else "storage.png"),
        buf.getvalue(),
        replace=True,
    )
