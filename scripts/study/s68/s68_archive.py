"""Post-hoc S67 evidence only. No S68 image, weight or outcome is read."""

# ruff: noqa: E402
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "paper/workshop"))
import calibration
import directions
import paired

TOL = 1e-12


def common(gram):
    """Squared projections along the *one* uncentered all-step axis, in FP64."""
    g = np.asarray(gram, dtype=np.float64)
    if g.shape != (4, 4) or not np.isfinite(g).all() or not np.array_equal(g, g.T):
        raise ValueError("bad Gram matrix")
    w, u = np.linalg.eigh(g)
    if w[-1] <= 0 or w[0] < -1e-10 * w[-1] or w[-1] - w[-2] <= TOL * w[-1]:
        raise ValueError("non-PSD or ambiguous leading axis in archive")
    # C.T @ (C @ u / sqrt(lambda)) == sqrt(lambda)*u.
    return w[-1] * np.square(u[:, -1]), 1 - w[-2] / w[-1]


def geometry():
    text = calibration.CSV.read_text()
    calibration.summarize(text)
    directions.summarize(directions.CSV.read_text())
    grams = {}
    for row in csv.DictReader(text.splitlines()):
        key = row["setting"], row["host"], row["site"]
        g, p = grams.setdefault(key, (np.zeros((4, 4)), np.zeros(4)))
        i = int(row["step"])
        g[i, i], p[i] = float(row["full_sq"]), float(row["rank1_sq"])
    out = {p: {} for p in paired.PANELS}
    for row in csv.DictReader(directions.CSV.read_text().splitlines()):
        key = row["setting"], row["host"], row["site"]
        g, p = grams.pop(key)
        for i, j in directions.OFF_DIAGONAL:
            g[i, j] = g[j, i] = float(row[f"g{i}{j}"])
        common_energy, gap = common(g)
        out[key[:2]][key[2]] = (
            np.diag(g),
            p,
            common_energy,
            directions.retained(g) * np.diag(g),
            gap,
        )
    results = {}
    for panel, sites in out.items():
        full, weight, axis, leave, gap = [np.asarray(x) for x in zip(*sites.values())]
        mass = full.sum(1)
        largest = int(mass.argmax())
        keep = np.arange(len(mass)) != largest

        def summary(projected, mask):
            numer, denom = projected[mask], full[mask]
            return dict(
                median=float(np.median(numer / denom)), pooled=float(numer.sum() / denom.sum())
            )

        info = dict(
            sites=len(mass),
            largest_site=list(sites)[largest],
            largest_energy_fraction=float(mass.max() / mass.sum()),
            min_relative_eigen_gap=float(gap.min()),
        )
        for name, p in (("weight", weight), ("common", axis), ("other_three", leave)):
            info[name] = {**summary(p, slice(None)), "excluding_largest": summary(p, keep)}
        results[panel] = info
    return results


def projection_summary(x, tasks):
    """A descriptive precision proxy using pilot SDs, never an S68 power claim."""
    terms = []
    for task, n in paired.TASKS.items():
        y = x[tasks == task]
        if len(y) != n:
            raise ValueError("task not balanced")
        terms.append((n / 64) ** 2 * float(y.var(ddof=1)) / n)
    return dict(
        pairs=len(x),
        positive=int((x > 0).sum()),
        negative=int((x < 0).sum()),
        zero=int((x == 0).sum()),
        mean=float(x.mean()),
        approximate_halfwidth_128=1.96 * math.sqrt(sum(terms) / 2),
    )


def diagnostic():
    text = paired.CSV.read_text()
    if hashlib.sha256(text.encode()).hexdigest() != paired.CSV_SHA256:
        raise ValueError("S67 pair digest changed")
    archived = paired.summarize(text)
    axes = geometry()
    panels = {}
    for setting, host in paired.PANELS:
        calibration.run_id(setting)
        data = [
            r
            for r in csv.DictReader(text.splitlines())
            if (r["setting"], r["host"]) == (setting, host)
        ]
        ids = sorted({r["pair"] for r in data})
        lookup = {(r["pair"], r["arm"]): r for r in data}
        tasks = np.array([lookup[p, "full"]["task"] for p in ids])
        b, f, w, m, wf = (np.array([float(lookup[p, a]["pick"]) for p in ids]) for a in paired.ARMS)
        distances = np.asarray(paired.paired_distances(text, setting, host))
        values = {
            "pick_WF_minus_M": wf - m,
            "pick_WL_minus_F": w - f,
            "pick_M_minus_F": m - f,
            "pick_WF_minus_WL": wf - w,
            "pick_F_minus_B": f - b,
            "pick_interaction": (wf - m) - (w - f),
            "dino_M_to_F_minus_F_between_streams": distances[:, 1] - distances[:, 0],
        }
        detail = {key: projection_summary(x, tasks) for key, x in values.items()}
        _, interval = archived[setting, host]
        detail["dino_M_to_F_minus_F_between_streams"]["pilot_interval"] = interval[1:].tolist()
        panels[f"{setting}/{host}"] = dict(
            run=paired.RUNS[setting],
            geometry=axes[setting, host],
            comparisons=detail,
            sign_order=ids,
            signs={
                k: "".join("+" if z > 0 else "-" if z < 0 else "0" for z in v)
                for k, v in values.items()
            },
        )
    return dict(
        schema="s68-archive-v1",
        status="post-hoc S67 calibration and development evidence only",
        interpretation="Ratios of squared projections. No output directions or S68 image results can be recovered from these CSVs.",
        inputs={
            str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (paired.CSV, directions.CSV, calibration.CSV)
        },
        precision="Normal approximation conditional on S67 within-task pair variance. No AN or WN data.",
        panels=panels,
    )


def main(dest):
    data = diagnostic()
    dest.parent.mkdir(exist_ok=True, parents=True)
    payload = json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if dest.exists() and dest.read_text() != payload:
        raise ValueError("changed archive diagnostic, choose a fresh output")
    if not dest.exists():
        dest.write_text(payload)
    for name, result in data["panels"].items():
        print(name, json.dumps(result["geometry"]))
        for c, row in result["comparisons"].items():
            print(
                c,
                row["positive"],
                row["negative"],
                row["zero"],
                round(row["mean"], 6),
                round(row["approximate_halfwidth_128"], 5),
            )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT / "runs/s68-v1/archive/diagnostic.json")
    main(p.parse_args().out)
