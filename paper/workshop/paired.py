"""Reproduce the four-step factorial comparisons with NumPy and data/pairs.csv.

--check recomputes the estimates, checking the saved reports when present.
--root PATH extracts the CSV from original score records. Add --check to
compare without writing. No model, image decoder or network is required.

Each arm has one observation per prompt pair. PickScore and DINO distance
to the matched full image average both directions and both random streams.
Diversity averages the two within-prompt distances between streams.
"""

import argparse
import base64
import csv
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CSV = HERE / "data/pairs.csv"
REPORTS = HERE / "reports/s67"
if not REPORTS.exists():
    REPORTS = HERE.parent.parent / "results/study/s63_67/s67"
RUNS = {
    "native": "90a93f4f65c274d82034a319e2dae3676fbc4062b8861d9ce81ccee7fdc6a056",
    "matched-stepx": "569b2c7dc2560a44e8ba3823384b5dfae41406680d3f5e267508470ab301dde7",
}
CSV_SHA256 = "6cc1d796632aa0cdf169cda25dd61b91070b7f21a1e766de164cc3973c7fd8ca"
# Matched StepX duplicates the native setting, so include it once.
PANELS = (("native", "stepx4"), ("native", "turbo4"), ("matched-stepx", "turbo4"))
ARMS = ("base", "full", "rank1", "mean", "rank1_mean")
METRICS = ("pick", "dino", "diversity")
TASKS = {"color": 32, "count": 16, "spatial": 8, "unrelated": 8}
FIELDS = ("setting", "host", "pair", "task", "arm", *METRICS)
SEED, DRAWS = 67064, 10000


def read(path):
    return json.loads(path.read_bytes())


def digest(obj):
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def scores(stage, run, model, case, arm):
    folder = stage / "records" / case["host"] / case["pair"] / case["id"]
    item, ref = (read(folder / f"{a}.json") for a in (arm, "full"))
    for a, row in ((arm, item), ("full", ref)):
        if row["identity"] != digest([run, model, case, a]):
            raise ValueError("Stale image receipt")
    key = digest([run, item["identity"], item["sha256"], ref["identity"], ref["sha256"]])
    score = read(folder / f"{arm}.score.json")
    metrics = score["metrics"]
    if (
        score["record"] != key
        or score["digest"] != digest([key, metrics])
        or metrics["score_error"]
    ):
        raise ValueError("Missing or invalid paired score")
    return metrics


def distance(a, b):
    # Accurate summation makes the exported CSV independent of the BLAS library.
    def vector(row):
        raw = base64.b64decode(row["dino_embedding"], validate=True)
        return np.frombuffer(raw, dtype="<f4").astype(float)

    x, y = vector(a), vector(b)
    cosine = math.fsum(x * y) / math.sqrt(math.fsum(x * x) * math.fsum(y * y))
    return 1 - np.clip(cosine, -1, 1)


def extract(root):
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(FIELDS)
    for setting, host in PANELS:
        stage = root / "s67/real" / setting / "s67"
        manifest = read(stage / "manifest.json")
        model = read(stage / "models" / f"{host}.json")
        plan = read(stage / "run.json")
        summary = read(stage / "analysis/summary.json")
        run = RUNS[setting]
        if (
            digest(plan) != run
            or digest(manifest) != plan["manifest"]
            or model["host"] != host
            or model["synthetic"]
            or model["run"] != run
            or summary["run"] != run
            or summary["synthetic"]
            or (REPORTS.exists() and summary != read(REPORTS / setting / "summary.json"))
        ):
            raise ValueError("Run, model or manifest mismatch")
        cases = [r for r in manifest["cases"] if r["host"] == host]
        index = {(r["pair"], r["direction"], r["seed"]): r for r in cases}
        if len(index) != len(cases) or len(index) != 256:
            raise ValueError("Incomplete or duplicated factorial")
        model_id = digest(model)
        for pair in sorted({r["pair"] for r in cases}):
            grid = [index[pair, d, s] for d in (0, 1) for s in (0, 1)]
            for arm in ARMS:
                rows = [scores(stage, run, model_id, r, arm) for r in grid]
                pick, dino = (math.fsum(r[k] for r in rows) / 4 for k in ("pick", "dino"))
                diversity = (distance(*rows[:2]) + distance(*rows[2:])) / 2
                writer.writerow(
                    (setting, host, pair, grid[0]["task"], arm, pick, dino, float(diversity))
                )
    return out.getvalue()


def intervals(values, weights):
    draws = weights @ values / len(values)
    return np.vstack((values.mean(axis=0), np.quantile(draws, [0.025, 0.975], axis=0))).T


def summarize(text):
    reader = csv.DictReader(io.StringIO(text))
    if tuple(reader.fieldnames or ()) != FIELDS:
        raise ValueError("Wrong column names")
    data, tasks = {}, {}
    for row in reader:
        setting, host, pair, task, arm = (row[k] for k in FIELDS[:5])
        key = (setting, host, pair, arm)
        values = [float(row[k]) for k in METRICS]
        if key in data or tasks.setdefault(pair, task) != task or not np.isfinite(values).all():
            raise ValueError("Duplicate, misaligned or nonfinite pair")
        data[key] = values
    pairs = sorted(tasks)
    expected = {(s, h, p, a) for s, h in PANELS for p in pairs for a in ARMS}
    if data.keys() != expected or len(pairs) != sum(TASKS.values()):
        raise ValueError("Incomplete paired design")
    # The same resampled pairs are used for all arms, checkpoints and settings.
    rng = np.random.default_rng(SEED)
    weights = np.zeros((DRAWS, len(pairs)))
    for task, n in TASKS.items():
        indices = [i for i, p in enumerate(pairs) if tasks[p] == task]
        if len(indices) != n:
            raise ValueError("Unexpected task mixture")
        weights[:, indices] = rng.multinomial(n, np.full(n, 1 / n), DRAWS)

    results = {}
    for setting, host in PANELS:
        arms = {a: np.array([data[setting, host, p, a] for p in pairs]) for a in ARMS}
        b, f, r, m, p = (arms[a] for a in ARMS)
        grid = dict(
            **arms,
            full_minus_base=f - b,
            rank1_minus_full=r - f,
            mean_minus_full=m - f,
            rank1_mean_minus_rank1=p - r,
            rank1_mean_minus_mean=p - m,
            rank1_mean_minus_full=p - f,
            interaction=(p - r) - (m - f),
        )
        estimates = {name: intervals(x, weights) for name, x in grid.items()}
        if REPORTS.exists():
            report = read(REPORTS / setting / "summary.json")
            if (
                report["synthetic"]
                or report["run"] != RUNS[setting]
                or report["setting"] != setting
                or report["bootstrap_seed"] != SEED
                or report["draws"] != DRAWS
            ):
                raise ValueError("Unverified report")
            old = report["by_checkpoint"][host]["all"]["estimates"]
            for name, value in estimates.items():
                ref = [[old[name][k][s] for s in ("mean", "low", "high")] for k in METRICS]
                np.testing.assert_allclose(value, ref, atol=1e-10, rtol=0, err_msg=name)
        # Exploratory difference in cosine distances, with shared pairs.
        difference = intervals(m[:, 1:2] - f[:, 2:3], weights)[0]
        results[setting, host] = estimates, difference
    return results


def paired_distances(text, setting, host):
    panel = [
        row
        for row in csv.DictReader(io.StringIO(text))
        if (row["setting"], row["host"]) == (setting, host)
    ]
    full = {r["pair"]: float(r["diversity"]) for r in panel if r["arm"] == "full"}
    fixed = {r["pair"]: float(r["dino"]) for r in panel if r["arm"] == "mean"}
    if full.keys() != fixed.keys() or len(full) != 64:
        raise ValueError("Missing prompt pair")
    return [(full[key], fixed[key]) for key in sorted(full)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--root", type=Path)
    args = parser.parse_args()
    if not args.check and not args.root:
        parser.error("Supply --check or --root PATH")
    text = extract(args.root) if args.root else CSV.read_text(encoding="utf-8")
    if hashlib.sha256(text.encode()).hexdigest() != CSV_SHA256:
        raise ValueError("Unexpected pair data digest")
    if args.root and args.check and CSV.read_text(encoding="utf-8") != text:
        raise ValueError("Published data differ from raw scores")
    results = summarize(text)
    if not args.check:
        CSV.parent.mkdir(exist_ok=True)
        CSV.write_bytes(text.encode())
    for (setting, host), (estimates, difference) in results.items():
        print(f"\n{setting} {host}   64 pairs, {DRAWS} stratified resamples")
        print("contrast, metric, mean, 2.5%, 97.5%")
        for arm, rows in estimates.items():
            for metric, (value, lo, hi) in zip(METRICS, rows):
                print(f"{arm}, {metric}, {value:.6f}, {lo:.6f}, {hi:.6f}")
        print(
            "Exploratory mean-arm DINO minus full diversity: %.6f [%.6f, %.6f]" % tuple(difference)
        )
        points = paired_distances(text, setting, host)
        count = sum(y > x for x, y in points)
        print(f"Pairs with fixed distance above full diversity: {count}/{len(points)}")


if __name__ == "__main__":
    main()
