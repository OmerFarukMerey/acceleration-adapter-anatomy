# What Does Diffusion Acceleration Require? Evidence from Fixed and Low-Rank Approximations

[Anonymous paper](main.pdf) · [All 67 studies](EVIDENCE.md) · [LaTeX](main.tex) · [Submission notes](SUBMISSION.md)

> What does the success or failure of a fixed or low-rank approximation tell us about what diffusion acceleration actually requires?

The paper asks three questions about the same four-step sampling budget.

1. **What is sufficient for a given score?** Study 45 compares fixed corrections
   with the full release, its unadapted sampler and solvers using more evaluations.
2. **What does a particular model rely on?** Subtraction, restoration, replay and
   donor tests change the correction inside an existing solution. GenEval and
   same-seed distances show which outcomes the average can miss.
3. **What could another model learn?** Studies 35 and 50 train under constraints.
   The rank-one student in Study 35 comes much closer to the trained rank-64
   reference than truncation does. The StepX experiment in Study 67 isolates
   a failure of a particular projection and leaves the minimum rank open.

This manuscript synthesizes recorded experiments. Its framing was chosen
after seeing the data. Some studies share prompts, model outputs or analysis
choices. The original joint decision is indeterminate. The later paired
experiments remain exploratory. No workshop has been selected.

## Reading the paper

| Pages | Evidence |
|---|---|
| 1–2 | Rank and input dependence, five SD1.5 releases on 5,000 held-out captions, solver references, removal and restoration |
| 3–4 | Replay, direct training versus truncation, GenEval and same-seed distance, donor matching, transfer, StepX, storage and interpretation |
| 5–6 | AI disclosure, impact statement and references |
| 7–8 · Appendices A–B | Split and decision rules, replay and removal tables, gradient controls and 14 comparisons across SDXL, SD3, SD3.5 and FLUX |
| 9–11 · Appendices C–E | Independent donors, detector limitations, budget and knockout controls, SD3.5 images, rank comparisons and calibration geometry |
| 12–14 · Appendices F–H | A finding or check for each of S1–S67, including negative and unresolved results |

The full anonymous source is [main.tex](main.tex) with [appendix.tex](appendix.tex),
[studies.tex](studies.tex) and [references.bib](references.bib).
[short.tex](short.tex) omits all appendices, including the study index.
[preprint.tex](preprint.tex) identifies the author. The [IEEE course draft](../README.md)
is separate.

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
| `workshop-short.pdf` | Appendix omitted. Still has four pages of research plus two for disclosures and references |
| `workshop-preprint.pdf` | Named copy. Keep separate from blind review |
| `overleaf.zip` | Anonymous, self-contained LaTeX, bibliography, styles and figures. Use `main.tex` or `short.tex` as the root file |
| `supplement.zip` | Anonymous CPU analysis with the linked study guide, aggregate reports, paired data and calibration summaries |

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
python paper/workshop/earlier.py --check
python paper/workshop/study_index.py --check
python paper/workshop/paired.py --check
python paper/workshop/calibration.py --check
python paper/workshop/directions.py --check
python paper/workshop/render.py --check
python -m pytest -q tests/test_workshop.py tests/test_workshop_calibration.py
```

- [earlier.py](earlier.py) rebuilds [earlier.tex](earlier.tex) for Tables 1–6 from the saved reports and [GenEval rates](../geneval.csv). It plots
  the subtraction and restoration controls in Figure 1. The training table
  uses each experiment's rank-64 reference. The solver table reconstructs
  absolute scores before rounding and checks the recorded evaluation counts.
- [study_index.py](study_index.py) checks the sequence, primary source and
  file paths for all 67 records in [studies.csv](data/studies.csv). It produces
  both [studies.tex](studies.tex) and [EVIDENCE.md](EVIDENCE.md). Edit the CSV
  and run `python paper/workshop/study_index.py` to update both. The short
  summaries are curated by hand. The checker verifies coverage and links.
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
  It counts native StepX once, checks the earlier table rows and verifies the four
  Hyper-SD images against their originals.

## Evidence map

Each [study entry](EVIDENCE.md) links to its source reports. The two detailed
summaries cover [Studies 1–62](../../docs/STUDIES_01_62.md) and
[Studies 63–67](../../docs/STUDIES_63_67_RESULTS.md). To trace the main figures
and tables, start with the following files.

| Material | Records |
|---|---|
| Tables 1, 3 and 5 | [Weight geometry](../../results/study/s1_weights.json), [COCO holdout](../../results/study/s45_heldout.json), [decision audit](../../results/study/s52_rules.json), [GenEval](../../results/study/s47_geneval.json), [distances](../../results/study/s59_readings.json) |
| Table 2 | [Teacher matching and direct rank-one training](../../results/study/s35_same_recipe.json), [latent consistency training](../../results/study/s50_consistency_training.json) |
| Figure 1, Appendix A | [Removal and restoration](../../results/study/s40_caption_means.json), [original cat panels](../figures/), [replay](../../results/study/s26_fidelity.json), [exchange](../../results/study/s57_resample.json). The cat illustration reuses the earlier paper's example |
| Appendix B | [Training controls](../../results/study/s28_matched.json), [SDXL](../../results/study/s11_sdxl_quality.json), [SD3](../../results/study/s20_sd3t5_quality.json), [SD3.5](../../results/study/s20_sd35_quality.json), [FLUX](../../results/study/s20_flux_quality.json) |
| Tables 7–9, Appendix C | [Paired contrasts](../../results/study/s63_67/pilot/s63/contrasts.csv), [semantic rates](../../results/study/s63_67/pilot/s63/semantic_rates.csv), [restorations](../../results/study/s63_67/pilot/s65/estimates.csv), [mask rule](../../results/study/s63_67/pilot/rule.json), [controls](../../results/study/s63_67/pilot/s66/paired_controls.csv), [knockouts](../../results/study/s63_67/pilot/knockout/estimates.csv), [SD3.5 donors](../../results/study/s63_67/s67/donor/summary.json) |
| Figure 2, Appendices D–E | [Native](../../results/study/s63_67/s67/native/summary.json), [matched setting](../../results/study/s63_67/s67/matched-stepx/summary.json), [model receipts](../../results/study/s63_67/s67/native/models/) and compact CSVs. Figure 3 uses the [first color pair](data/examples.json), first direction and first stream, selected by ID after the run |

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
