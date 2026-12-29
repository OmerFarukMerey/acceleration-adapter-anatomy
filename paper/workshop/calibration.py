"""Exploratory S67 calibration diagnostic. No inference or evaluator calls.

--check verifies the published CSV and run bindings with the standard library.
--root PATH regenerates it from the original calibration files.
Supply both to compare a fresh extraction without writing.
--csv-only verifies and summarizes the standalone CSV without run bindings.
"""

import argparse
import csv
from hashlib import sha256
import io
import json
import math
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
CSV = HERE / "data/calibration.csv"
REPORTS = HERE.parents[1] / "results/study/s63_67/s67"
FIELDS = ("setting", "host", "site", "step", "width", "full_sq", "rank1_sq", "ratio")
# Each calibration tensor file contains both alternatives. Matched StepX repeats native StepX.
SOURCES = {
    ("native", "stepx4"): (391, "7377dec37e65554cc57cb8971db1c65b2bd2315d3256620f4332084357b4d1ce"),
    ("native", "turbo4"): (320, "c9af0fc6a8d2594760f58e711b4591287feac5b0d8326076ba1203cdff934828"),
    ("matched-stepx", "turbo4"): (
        320,
        "ca598da49cd92e9947a8cbc017c63558990dcfa27b784d0ed398ece387041534",
    ),
}
RUNS = {
    "native": "90a93f4f65c274d82034a319e2dae3676fbc4062b8861d9ce81ccee7fdc6a056",
    "matched-stepx": "569b2c7dc2560a44e8ba3823384b5dfae41406680d3f5e267508470ab301dde7",
}
CSV_SHA256 = "03981e94ac669fa4498faf3a7e61b9f7d300ba27d7f802a81308627dd911d696"


def read(path):
    return json.loads(path.read_bytes())


def digest(obj):
    return sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def run_id(setting):
    folder = REPORTS / setting
    run = read(folder / "run.json")
    report = read(folder / "summary.json")
    receipt = read(folder / "complete.json")
    if (
        run["synthetic"]
        or receipt["synthetic"]
        or receipt["stage"] != "s67"
        or receipt["setting"] != setting
        or receipt["run"] != digest(run)
        or receipt["run"] != RUNS[setting]
        or receipt["coverage"] != receipt["eligible"]
        or not receipt["semantic_complete"]
        or any(report[k] != v for k, v in receipt.items())
    ):
        raise ValueError(f"Unverified S67 report for {setting}")
    return receipt["run"]


def extract(root):
    from safetensors.numpy import load

    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(FIELDS)
    for (setting, host), (sites, expected) in SOURCES.items():
        run = run_id(setting)
        stage = root / "s67/real" / setting / "s67"
        model = stage / "models" / host
        info = read(model.with_suffix(".json"))
        receipt = read(model.with_suffix(".calibration.json"))
        binary = model.with_suffix(".safetensors").read_bytes()
        manifest = read(stage / "manifest.json")
        plan = read(stage / "run.json")
        binding = dict(
            run=run,
            host=host,
            means=expected,
            source=info["model"]["source"],
            examples=digest(manifest["calibration"]),
        )
        if (
            sha256(binary).hexdigest() != expected
            or info["model"]["means"] != expected
            or info["run"] != run
            or info["host"] != host
            or info["synthetic"]
            or info["model"]["sites"] != sites
            or receipt != binding
            or info["model"]["calibration"] != binding["examples"]
            or digest(plan) != run
            or digest(manifest) != plan["manifest"]
            or read(stage / "analysis/summary.json") != read(REPORTS / setting / "summary.json")
        ):
            raise ValueError(f"Stale or incompatible calibration for {setting} {host}")
        # s67_engine.Engine.calibrate stores full and projected means in rows 0 and 1.
        for key, vectors in sorted(load(binary).items()):
            site, step = key.rsplit("/", 1)
            if vectors.dtype != "float32" or vectors.ndim != 2 or vectors.shape[0] != 2:
                raise ValueError(f"Expected a pair of FP32 vectors at {key}")
            full, rank1 = (math.fsum(x * x for x in row.tolist()) for row in vectors)
            if not 0 < rank1 <= full * (1 + 1e-5) or not math.isfinite(full):
                raise ValueError(f"Invalid squared norms at {key}")
            writer.writerow(
                (setting, host, site, step, vectors.shape[1], full, rank1, rank1 / full)
            )
    return out.getvalue()


def summarize(text):
    rows = csv.DictReader(io.StringIO(text))
    if rows.fieldnames != list(FIELDS):
        raise ValueError("Unexpected calibration columns")
    groups = {key: {} for key in SOURCES}
    for row in rows:
        cells = groups[row["setting"], row["host"]]
        site, step, width = row["site"], int(row["step"]), int(row["width"])
        full, rank1, fraction = (float(row[k]) for k in FIELDS[-3:])
        if (
            not site
            or (site, step) in cells
            or width < 1
            or step not in range(4)
            or not 0 < rank1 <= full * (1 + 1e-5)
            or not math.isfinite(full)
            or fraction != rank1 / full
        ):
            raise ValueError(f"Invalid calibration entry for {site} step {step}")
        cells[site, step] = width, full, rank1, fraction
    results = {}
    for key, cells in groups.items():
        # Exactly one width per site and a complete four-step grid for each.
        widths = {(name, v[0]) for (name, _), v in cells.items()}
        if len(cells) != 4 * SOURCES[key][0] or len(widths) != SOURCES[key][0]:
            raise ValueError(f"Incomplete calibration grid for {key}")
        sizes, full, rank1, ratios = zip(*cells.values())
        results[key] = dict(
            site_steps=len(cells),
            median=median(ratios),
            ratio_of_sums=math.fsum(rank1) / math.fsum(full),
            bytes_per_alternative=4 * sum(sizes),
        )
    if sha256(text.encode()).hexdigest() != CSV_SHA256:
        raise ValueError("Calibration CSV digest mismatch")
    return results


def summary(path=CSV):
    for setting in RUNS:
        run_id(setting)
    return summarize(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--csv-only", action="store_true")
    args = parser.parse_args()
    if args.csv_only and (args.root or args.check):
        parser.error("Use --csv-only alone for the standalone supplement")
    if args.root:
        text = extract(args.root)
        summarize(text)
        if args.check:
            if text != CSV.read_text(encoding="utf-8"):
                raise ValueError("Calibration differs from fresh extraction")
        else:
            CSV.parent.mkdir(exist_ok=True)
            CSV.write_bytes(text.encode())
    elif not (args.check or args.csv_only):
        parser.error("Specify --check, --root PATH or --csv-only")
    results = summarize(CSV.read_text(encoding="utf-8")) if args.csv_only else summary()
    for (setting, host), stats in results.items():
        print(setting, host, json.dumps(stats))


if __name__ == "__main__":
    main()
