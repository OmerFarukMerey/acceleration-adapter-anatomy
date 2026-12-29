"""Exploratory geometric control. Fit a shared direction on three step means.

Only inner products of four fixed means per layer are needed. No generation
is evaluated using the fitted direction. The same prompts underlie all steps.
"""

import argparse
import csv
from hashlib import sha256
import io
import math
from pathlib import Path

import numpy as np

import calibration

CSV = calibration.CSV.with_name("grams.csv")
OFF_DIAGONAL = [(i, j) for i in range(4) for j in range(i)]
FIELDS = ["setting", "host", "site", *(f"g{i}{j}" for i, j in OFF_DIAGONAL)]
SHA = "e55f84944f954121cba4bd5672d01b6e8aaa9dde7b9b634cfaf0c9afa737e11e"


def extract(root):
    from safetensors.numpy import load

    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(FIELDS)
    for (setting, host), (_, expected) in calibration.SOURCES.items():
        calibration.run_id(setting)
        path = root / "s67/real" / setting / "s67/models" / (host + ".safetensors")
        payload = path.read_bytes()
        if sha256(payload).hexdigest() != expected:
            raise ValueError("Unexpected calibration snapshot")
        vectors = load(payload)
        for site in sorted({k.rsplit("/", 1)[0] for k in vectors}):
            rows = [vectors[f"{site}/{i}"][0].tolist() for i in range(4)]
            values = [
                math.fsum(a * b for a, b in zip(rows[i], rows[j], strict=True))
                for i, j in OFF_DIAGONAL
            ]
            writer.writerow((setting, host, site, *values))
    return buf.getvalue()


def retained(gram):
    """For each held-out mean, squared cosine with the other three's top axis."""
    diag = np.diag(gram)
    if (
        gram.shape != (4, 4)
        or not np.all(np.isfinite(gram))
        or np.any(diag <= 0)
        or not np.array_equal(gram, gram.T)
        or np.linalg.eigvalsh(gram)[0] < -1e-10 * diag.max()
    ):
        raise ValueError("Invalid Gram matrix")
    ratios = []
    for t in range(4):
        others = np.arange(4) != t
        w, u = np.linalg.eigh(gram[np.ix_(others, others)])
        if w[-1] - w[-2] <= 1e-10 * w[-1]:
            raise ValueError("Leading axis is not unique")
        ratios.append((gram[t, others] @ u[:, -1]) ** 2 / (diag[t] * w[-1]))
    return np.clip(ratios, 0, 1)


def summarize(text):
    original = calibration.CSV.read_text()
    calibration.summarize(original)
    by_site = {}
    for r in csv.DictReader(io.StringIO(original)):
        key = r["setting"], r["host"], r["site"]
        by_site.setdefault(key, np.zeros((4, 4)))[int(r["step"]), int(r["step"])] = float(
            r["full_sq"]
        )
    rows = csv.DictReader(io.StringIO(text))
    if rows.fieldnames != FIELDS:
        raise ValueError("Bad Gram columns")
    out = {k: [] for k in calibration.SOURCES}
    for row in rows:
        key = row["setting"], row["host"], row["site"]
        if key not in by_site:
            raise ValueError("Duplicate or unknown site")
        gram = by_site.pop(key)
        for i, j in OFF_DIAGONAL:
            gram[i, j] = gram[j, i] = float(row[f"g{i}{j}"])
        out[key[:2]].extend(retained(gram))
    if by_site or sha256(text.encode()).hexdigest() != SHA:
        raise ValueError("Incomplete or altered Gram CSV")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if not args.root and not args.check:
        parser.error("Use --check or --root PATH")
    text = extract(args.root) if args.root else CSV.read_text()
    stats = summarize(text)
    if args.check and text != CSV.read_text():
        raise ValueError("Recomputed inner products differ from archive")
    if not args.check:
        CSV.write_bytes(text.encode())
    for key, ratios in stats.items():
        print(*key, "site-steps", len(ratios), "median", np.median(ratios))


if __name__ == "__main__":
    main()
