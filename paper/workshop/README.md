# Rank and Input Dependence in Four-Step Diffusion LoRAs

[Read the anonymous paper](main.pdf) · [Edit the LaTeX](main.tex) · [Submission notes](SUBMISSION.md) · [Read the full pilot report](../../docs/STUDIES_63_67_RESULTS.md)

The paper asks what is lost by restricting an adapter to its leading singular direction,
and what is lost by making its correction independent of the current activation.
The central evidence is the five-arm SD3.5 Medium comparison in Study 67. Earlier
COCO controls and Studies 63–66 test where that interpretation breaks down.
The manuscript is a **development study**, selected after looking at the results.
No workshop has been selected and no submission or acceptance is implied.

## What to open

| File | Purpose |
|---|---|
| [main.pdf](main.pdf) | Anonymous. Four pages of research, one page for disclosures and references, two pages of appendix |
| [main.tex](main.tex), [appendix.tex](appendix.tex), [references.bib](references.bib) | Editable paper and references |
| [short.tex](short.tex) | Anonymous version without the appendix, five pages overall |
| [preprint.tex](preprint.tex) | Named version for private circulation. Contains the author's identity |
| [SUBMISSION.md](SUBMISSION.md) | Title, summary, abstract, review questions and checks against the eventual workshop call |
| [SUPPLEMENT.md](SUPPLEMENT.md) | Instructions distributed with the anonymous analysis bundle |
| [Earlier paper](../README.md) | Separate IEEE course draft. Its LaTeX, results and figures are unchanged |

## Rebuild from the repository root

For just the PDF, the checked-in tables and figures are sufficient. No model
downloads, experiment runs or Python installation are needed. The first Tectonic
run may need to fetch TeX packages.

```sh
cd paper/workshop
tectonic main.tex
```

For all three PDFs and both anonymous ZIPs, use an environment with Python 3.10+,
NumPy and Matplotlib, plus Tectonic and Poppler on PATH. The project environment
already includes the Python packages. The script regenerates and checks tables
and plots, checks the PDF text and metadata for local identifiers, checks fonts,
citations and pagination, then writes the exports. It never starts a study.

```sh
source .venv/bin/activate
PYTHON="$(command -v python)" bash paper/workshop/build.sh
```

For a fully offline build with a local Tectonic bundle, pass its absolute path.
This is the command used in the development checkout. The cached TeX bundle
under `runs/` is local and excluded from Git.

```sh
PYTHON="$PWD/.venv/bin/python" bash paper/workshop/build.sh -b "$PWD/runs/workshop-icml/cached" --only-cached
```

| Generated under `output/pdf/` | Use |
|---|---|
| `workshop.pdf` | Copy of [main.pdf](main.pdf) |
| `workshop-short.pdf` | Appendix omitted. Still has four pages of research plus one for disclosures and references |
| `workshop-preprint.pdf` | Named copy. Keep separate from blind review |
| `overleaf.zip` | Anonymous, self-contained LaTeX, bibliography, styles and figures. Use `main.tex` or `short.tex` as the root file |
| `supplement.zip` | Anonymous CPU analysis with data, prompt manifest and selected aggregate reports |

The archives can also be rebuilt independently with `python paper/workshop/package.py`.
The checked-in paper uses Tectonic and Times New Roman. Under pdfLaTeX the
official style supplies Times. Pagination can vary by engine, so inspect
the final PDF after editing. The five style and bibliography support files
are unchanged from the [ICML 2027 template](https://media.icml.cc/Conferences/ICML2027/styles/icml2027.zip).
The draft notice and subject are set in `main.tex`. Update those for the selected workshop.

## Evidence checks without the private archive

Run these commands at the repository root with Python and NumPy. The data and
receipts are local. The tests add pytest. Use `render.py` without `--check` to
regenerate the plots and table rows with Matplotlib. Prose is edited separately.

```sh
python paper/workshop/paired.py --check
python paper/workshop/calibration.py --check
python paper/workshop/directions.py --check
python paper/workshop/render.py --check
python -m pytest -q tests/test_workshop.py tests/test_workshop_calibration.py
```

- [paired.py](paired.py) checks the 960 rows of [pairs.csv](data/pairs.csv)
  against the archived summaries. It recomputes 108 estimates and their
  intervals across three panels, twelve comparisons or arms and three
  metrics. This checks 324 scalar values. It also computes the exploratory
  DINOv2 comparison.
- [calibration.py](calibration.py) verifies the run identities and 4,124 site
  and step records in [calibration.csv](data/calibration.csv). Its byte counts
  cover one dense FP32 vector per site and step. These differ from the serialized
  SD1.5 storage experiment.
- [directions.py](directions.py) combines those norms with [grams.csv](data/grams.csv).
  For each layer it fits a direction to three step means and measures squared
  cosine with the fourth. It rotates the omitted step. All four means share the
  same prompts. This diagnostic has no image-generation result.
- [render.py](render.py) checks completed real pilot records, counts, model and
  run identities, manifest integrity, selected image hashes and [tables.tex](tables.tex).
  It uses the native StepX panel only once. The earlier COCO tables are separate.

## Evidence map

| Paper material | Recorded source |
|---|---|
| Motivation from the 500-caption comparison | [Study 20](../../results/study/s20_sd35_quality.json). Only its live truncation comparison is used |
| Figure 1 | [First color pair](data/examples.json), first direction and first stream in the [native manifest](../../results/study/s63_67/s67/native/manifest.json). All ten original PNGs, selected by ID after the run |
| Table 1, Figures 2–4 and Appendix A | [Native](../../results/study/s63_67/s67/native/summary.json), [matched schedule](../../results/study/s63_67/s67/matched-stepx/summary.json), [model receipts](../../results/study/s63_67/s67/native/models/), compact CSVs above |
| Table 2 and color transfer | [Paired contrasts](../../results/study/s63_67/pilot/s63/contrasts.csv), [semantic rates](../../results/study/s63_67/pilot/s63/semantic_rates.csv), [SD3.5 donor extension](../../results/study/s63_67/s67/donor/summary.json) |
| Table 3 and Appendix C | [Restorations](../../results/study/s63_67/pilot/s65/estimates.csv), [mask rule](../../results/study/s63_67/pilot/rule.json), [controls](../../results/study/s63_67/pilot/s66/paired_controls.csv), [budgets](../../results/study/s63_67/pilot/s66/estimates.csv), [knockouts](../../results/study/s63_67/pilot/knockout/estimates.csv) |
| Appendix B | [Rotation and rescue](../../results/study/s40_caption_means.json), [held-out score](../../results/study/s45_heldout.json), [exchange](../../results/study/s57_resample.json), [DINOv2](../../results/study/s59_readings.json), [original decision rules](../../results/study/s52_rules.json) |

## Verify against the original run when available

The following optional checks require the complete second run on local disk,
including the original per-image records and calibration tensors. Install the
repository dependencies, including safetensors. Change `archive` if the data
are mounted elsewhere. These commands compare without overwriting the run.

```sh
archive=runs/pod3/paired2
python paper/workshop/paired.py --root "$archive" --check
python paper/workshop/calibration.py --root "$archive" --check
python paper/workshop/directions.py --root "$archive" --check
python paper/workshop/render.py --root "$archive" --check
```

The [experiment guide](../../docs/STUDIES_63_67.md) covers regeneration on
hardware, including [transformer settings](../../docs/S67.md) and the
[recorded model snapshots](../../results/study/s63_67/machine/model_snapshots.txt).
The [earlier plan](../../docs/ANALYSIS_PLAN.md) and [prospective draft](../../docs/STUDIES_63_67_PROTOCOL.md)
retain their original status. The new analysis neither freezes the draft nor
uses the old COCO holdout for tuning.
