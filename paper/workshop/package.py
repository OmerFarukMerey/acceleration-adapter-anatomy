"""Package only the anonymous manuscript and standalone analysis files."""

import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

HERE = Path(__file__).resolve().parent
OUTPUT = HERE.parents[1] / "output/pdf"
OVERLEAF = (
    "main.tex",
    "short.tex",
    "appendix.tex",
    "tables.tex",
    "references.bib",
    "icml2027.sty",
    "icml2027.bst",
    "algorithm.sty",
    "algorithmic.sty",
    "fancyhdr.sty",
    "figures/contrasts.pdf",
    "figures/projection.pdf",
    "figures/seeds.pdf",
    *(
        f"figures/{host}-{arm}.png"
        for host in ("stepx4", "turbo4")
        for arm in ("base", "full", "mean", "rank1", "rank1_mean")
    ),
)
SUPPLEMENT = (
    "SUPPLEMENT.md",
    "paired.py",
    "calibration.py",
    "directions.py",
    "data/pairs.csv",
    "data/calibration.csv",
    "data/grams.csv",
    "reports/s67/native/manifest.json",
    *(f"reports/s67/{panel}/summary.json" for panel in ("native", "matched-stepx", "donor")),
    *(
        f"reports/s67/{panel}/models/{host}.json"
        for panel in ("native", "matched-stepx")
        for host in ("stepx4", "turbo4")
    ),
    "reports/pilot/s63/contrasts.csv",
    "reports/pilot/s63/semantic_rates.csv",
    "reports/pilot/s65/estimates.csv",
    "reports/pilot/s66/estimates.csv",
    "reports/pilot/s66/paired_controls.csv",
    "reports/pilot/knockout/estimates.csv",
)
ARCHIVES = {"overleaf": OVERLEAF, "supplement": SUPPLEMENT}


def archive(files):
    """Use fixed entry metadata, ignoring local paths, permissions and mtimes."""
    buf = BytesIO()
    with ZipFile(buf, "w") as output:
        for name in files:
            if name.startswith("reports/"):
                src = HERE.parents[1] / "results/study/s63_67" / name.removeprefix("reports/")
            else:
                src = HERE / name
            if src.resolve() != src:
                raise ValueError(f"Unexpected symlink in {name}")
            data = src.read_bytes()
            # Catch common local identifiers. Still inspect the rendered PDF before submission.
            lower = data.lower()
            if any(
                tag in lower
                for tag in (
                    b"/users/",
                    b"/home/",
                    b"merey",
                    b"@gmail.com",
                    b"middle east technical university",
                    b"acceleration-adapter-anatomy",
                )
            ):
                raise ValueError(f"Possible author identifier in {name}")
            entry = ZipInfo("README.md" if name == "SUPPLEMENT.md" else name)
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            output.writestr(entry, data, compress_type=ZIP_DEFLATED)
    return buf.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--only", choices=ARCHIVES, help="Default is both archives")
    args = parser.parse_args()
    bundles = {k: archive(v) for k, v in ARCHIVES.items() if not args.only or args.only == k}
    args.out.mkdir(parents=True, exist_ok=True)
    for name, data in bundles.items():
        dest = args.out / f"{name}.zip"
        dest.write_bytes(data)
        print(sha256(data).hexdigest(), dest)


if __name__ == "__main__":
    main()
