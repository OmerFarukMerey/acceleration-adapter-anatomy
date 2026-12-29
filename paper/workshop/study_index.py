"""Build a study-by-study appendix and a linked evidence guide from one curated index."""

import argparse
import csv
import io
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
INDEX = HERE / "data/studies.csv"
PAGES = (
    (
        1,
        22,
        "From weight structure to sampling",
        "S1--S22 cover the initial weight survey, development interventions, transfer and gradient tests. Shared prompts and related checkpoints recur across studies.",
    ),
    (
        23,
        44,
        "Controls, training and generalization",
        "S23--S44 probe the effect of the sampler, objective, step count, layer and calibration procedure. These studies informed later choices on SD1.5.",
    ),
    (
        45,
        67,
        "Held-out evaluation and subsequent tests",
        "S45--S62 include the held-out evaluation, alternative metrics and diagnostic controls. S63--S67 use separate development prompts. The original joint decision rule concerns the S45 holdout.",
    ),
)
GROUPS = {
    1: "Weights, alignment and scale",
    7: "Generation and transfer",
    14: "Objectives, layers and schedules",
    23: "Behavior, metrics and training targets",
    30: "Step count and intervention location",
    38: "Caption, seed and guidance controls",
    45: "Evaluation and specificity",
    53: "Alternative explanations and replication",
    63: "Paired development experiments",
}


def rows(text):
    reader = csv.DictReader(io.StringIO(text))
    if reader.fieldnames != ["study", "topic", "finding", "sources"]:
        raise ValueError("Wrong study index schema")
    records = list(reader)
    if [r["study"] for r in records] != [str(i) for i in range(1, 68)]:
        raise ValueError("Expected each of S1 through S67 exactly once in order")
    for row in records:
        sites = row["sources"].split(";")
        if not row["topic"].strip() or not row["finding"].strip() or len(set(sites)) != len(sites):
            raise ValueError("Missing study summary or duplicate source")
        i = int(row["study"])
        # S64 reuses the scored outputs of S63 and their aggregate report directory.
        if i < 63:
            expected = f"results/study/s{i}_"
        elif i == 67:
            expected = "results/study/s63_67/s67/"
        else:
            expected = f"results/study/s63_67/pilot/s{63 if i == 64 else i}/"
        if not any(src.startswith(expected) for src in sites):
            raise ValueError(f"Missing primary source for S{i}")
        for src in sites:
            if src != "paper/geneval.csv" and not re.fullmatch(
                r"results/study/(?:[A-Za-z0-9_-]+/)*[A-Za-z0-9_-]+\.(?:csv|json)", src
            ):
                raise ValueError(f"Unknown source path {src}")
            file = ROOT / src
            if file.resolve() != file or not file.is_file() or not file.stat().st_size:
                raise ValueError(f"Missing study source {src}")
    return records


def tex(text):
    if re.search(r"[\\{}#&$_^~]", text):
        raise ValueError("Use plain text in the study index")
    return text.replace("%", r"\%").replace(" -0.", " $-$0.").replace("[-0.", "[$-$0.")


def outputs(records):
    page = []
    md = [
        "# Evidence for Studies 1–67",
        "",
        "[Paper](main.pdf) · [Reproduction](README.md) · [Editable study index](data/studies.csv)",
        "",
        "Each entry summarizes one finding or check from the recorded experiment. Several studies",
        "reuse the same prompts, weights or outputs. The studies therefore do not count as independent replications.",
        "Follow the source links for the other arms and conditions. S45 and S52 record the",
        "two readings of the held-out test. The independent-donor and rank experiments are exploratory.",
        "",
    ]
    for start, end, title, note in PAGES:
        page += [
            r"\clearpage",
            rf"\section{{Studies {start}--{end}. {title}}}",
            note + r"\par",
            r"\begingroup\small",
            r"\setlength{\parskip}{3.3pt}",
        ]
        md += [f"## Studies {start}–{end} · {title}", ""]
        for item in records[start - 1 : end]:
            i = int(item["study"])
            if i in GROUPS:
                page += [r"\smallskip\noindent\textbf{\large " + GROUPS[i] + r"}\par"]
                md += ["### " + GROUPS[i], "", "| Study | Finding | Records |", "|---|---|---|"]
            page += [
                r"\noindent\textbf{S%d. %s.} %s\par" % (i, tex(item["topic"]), tex(item["finding"]))
            ]
            links = " · ".join(
                f"[{Path(src).name}](../../{src})" for src in item["sources"].split(";")
            )
            md.append(f"| **S{i}** {item['topic']} | {item['finding']} | {links} |")
            if i == end or i + 1 in GROUPS:
                md.append("")
        page += [r"\endgroup"]
    return {"studies.tex": "\n".join(page) + "\n", "EVIDENCE.md": "\n".join(md).rstrip() + "\n"}


def generate(check):
    studies = rows(INDEX.read_text())
    for file, contents in outputs(studies).items():
        path = HERE / file
        if check:
            if path.read_text() != contents:
                raise ValueError(f"Stale {file}")
        else:
            path.write_text(contents)
    return len(studies)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    print("Studies covered:", generate(parser.parse_args().check))
