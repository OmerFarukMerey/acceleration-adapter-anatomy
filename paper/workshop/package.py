"""Package only the anonymous manuscript and standalone analysis files."""

import argparse
import csv
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import earlier
import study_index

HERE = Path(__file__).resolve().parent
OUTPUT = HERE.parents[1] / "output/pdf"
OVERLEAF = (
    "main.tex",
    "short.tex",
    "appendix.tex",
    "tables.tex",
    "earlier.tex",
    "studies.tex",
    "references.bib",
    "icml2027.sty",
    "icml2027.bst",
    "algorithm.sty",
    "algorithmic.sty",
    "fancyhdr.sty",
    "figures/contrasts.pdf",
    "figures/projection.pdf",
    "figures/seeds.pdf",
    "figures/removal.pdf",
    *("figures/" + name for name in earlier.EXAMPLES),
    *(
        f"figures/{host}-{arm}.png"
        for host in ("stepx4", "turbo4")
        for arm in ("base", "full", "mean", "rank1", "rank1_mean")
    ),
)
SUPPLEMENT = (
    "SUPPLEMENT.md",
    "earlier.py",
    "earlier.tex",
    "data/studies.csv",
    "EVIDENCE.md",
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


def supplement_reports():
    """Only the study index's curated tables are included, never a directory tree."""
    files = {}
    for row in study_index.rows(study_index.INDEX.read_text()):
        for src in row["sources"].split(";"):
            if src.startswith("results/study/s63_67/"):
                name = "reports/" + src.removeprefix("results/study/s63_67/")
            else:
                name = "reports/earlier/" + Path(src).name
            if name in files and files[name] != src:
                raise ValueError(f"Ambiguous report {name}")
            files[name] = src
    for report in earlier.REPORTS:
        if f"reports/earlier/{report}.json" not in files:
            raise ValueError("Missing study source " + report)
    return files


def anonymous_index(name, data, mapping):
    text = data.decode()
    if name == "EVIDENCE.md":
        text = text[: text.index("[Paper]")] + text[text.index("Each entry") :]
    for target, src in mapping.items():
        text = text.replace("../../" + src, target).replace(src, target)
    if name == "data/studies.csv":
        for row in csv.DictReader(text.splitlines()):
            if not set(row["sources"].split(";")) <= mapping.keys():
                raise ValueError("Missing source in review bundle")
    return text.encode()


def archive(files):
    """Use fixed entry metadata, ignoring local paths, permissions and mtimes."""
    buf = BytesIO()
    mapped = {}
    if "data/studies.csv" in files:
        mapped = supplement_reports()
        files = (*files, *sorted(mapped.keys() - set(files)))
    with ZipFile(buf, "w") as output:
        for name in files:
            if name in mapped:
                src = HERE.parents[1] / mapped[name]
            elif name.startswith("reports/"):
                src = HERE.parents[1] / "results/study/s63_67" / name.removeprefix("reports/")
            else:
                src = HERE / name
            if src.resolve() != src:
                raise ValueError(f"Unexpected symlink in {name}")
            data = src.read_bytes()
            if name in {"data/studies.csv", "EVIDENCE.md"}:
                data = anonymous_index(name, data, mapped)
            if name.startswith("reports/earlier/"):
                data = data.replace(b"/workspace/aaa/", b"")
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
