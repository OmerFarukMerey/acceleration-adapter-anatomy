"""Recompute the exploratory GenEval comparisons from the per-image logs.

Example: python paper/paired.py runs/pod2/study/geneval
No model is loaded. Seeds are paired within prompts. Tasks receive equal weight.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
HOSTS = ("lcm", "tcd", "pcm", "hyper4", "flash")


def decisions(root, name, prompts):
    result = np.full((len(prompts), 8), -1, dtype=np.int8)
    for line in (root / name / "results.jsonl").read_text().splitlines():
        row = json.loads(line)
        path = Path(row["filename"])
        i, seed = int(path.parents[1].name), int(path.stem)
        assert 0 <= i < len(prompts) and 0 <= seed < 8
        assert path.parents[2].name == name and result[i, seed] == -1
        assert all(row[k] == prompts[i][k] for k in ("prompt", "tag"))
        result[i, seed] = int(row["correct"])
    assert np.isin(result, [0, 1]).all()
    return result.astype(bool)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path)
    args = parser.parse_args()
    saved = json.loads((HERE.parent / "results/study/s47_geneval.json").read_text())[
        "arms"
    ]
    prompts = [
        json.loads(s) for s in (args.logs / "prompts.jsonl").read_text().splitlines()
    ]
    tags = np.array([p["tag"] for p in prompts])
    groups = [np.flatnonzero(tags == tag) for tag in np.unique(tags)]
    assert len(prompts) == 553 and len(groups) == 6
    rng = np.random.default_rng(42)
    draws = [rng.choice(g, (10_000, len(g))) for g in groups]

    def macro(x):
        return 100 * np.mean([x[g].mean() for g in groups])

    rows = []
    for host in HOSTS:
        full = decisions(args.logs, host + "_full", prompts)
        assert np.isclose(macro(full), 100 * saved[host + "_full"]["overall"])
        row = {"adapter": host}
        flips = {}
        for mode in ("const2", "b64"):
            name = host + "_" + mode
            changed = decisions(args.logs, name, prompts)
            assert np.isclose(macro(changed), 100 * saved[name]["overall"])
            losses = macro(full & ~changed)
            gains = macro(~full & changed)
            assert np.isclose(
                gains - losses, 100 * saved[name]["overall_minus_full"]["mean"]
            )
            row[mode + "_loss"] = losses
            row[mode + "_gain"] = gains
            flips[mode] = (changed != full).mean(axis=1)
        delta = flips["const2"] - flips["b64"]
        sample = 100 * np.mean([delta[d].mean(axis=1) for d in draws], axis=0)
        row["gap"] = macro(delta)
        row["lo"], row["hi"] = np.quantile(sample, [0.025, 0.975])
        rows.append(row)
    with (HERE / "geneval.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
