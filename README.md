# Anatomy of Acceleration Adapters

**[Read the workshop draft](paper/workshop/main.pdf)** · [LaTeX and reproduction guide](paper/workshop/) · [Studies 1–62](docs/STUDIES_01_62.md) · [Studies 63–67](docs/STUDIES_63_67_RESULTS.md)

## Rank and Input Dependence in Four-Step Diffusion LoRAs

What does a four-step image generator lose when its LoRA can no longer tailor its
correction to the current image? We separate two changes that are easy to confuse.
One keeps only the leading singular component of each weight update. The other
replaces each branch output with a mean measured before generation, separately
at every layer and step.

LoRA weights stay fixed at inference. A live branch still reads its input, even at
rank one. A fixed shift can still affect different prompts differently through
the rest of the network.

| SD3.5 Medium adapter | Full PickScore | Keep one live direction | Fix the full correction | Fix the full correction vs. change the seed, DINOv2 distance |
|---|---:|---:|---:|---:|
| StepX | 24.276 | −3.086 | +0.069 | 0.131 vs. 0.107 |
| TensorArt Turbo | 23.127 | −0.076 | ≈0.000 | 0.046 vs. 0.322 |

The middle two changes are paired PickScore differences from full, computed before
rounding. The distances compare each intervention to the same full image. Lower
means closer. [Native results](results/study/s63_67/s67/native/summary.json) ·
[Pair-level data](paper/workshop/data/pairs.csv)

| | Base | Full live | Full fixed | One live | One fixed |
|---|---|---|---|---|---|
| StepX | ![StepX base](paper/workshop/figures/stepx4-base.png) | ![StepX live](paper/workshop/figures/stepx4-full.png) | ![StepX mean](paper/workshop/figures/stepx4-mean.png) | ![StepX rank one](paper/workshop/figures/stepx4-rank1.png) | ![StepX projected mean](paper/workshop/figures/stepx4-rank1_mean.png) |
| Turbo | ![Turbo base](paper/workshop/figures/turbo4-base.png) | ![Turbo live](paper/workshop/figures/turbo4-full.png) | ![Turbo mean](paper/workshop/figures/turbo4-mean.png) | ![Turbo rank one](paper/workshop/figures/turbo4-rank1.png) | ![Turbo projected mean](paper/workshop/figures/turbo4-rank1_mean.png) |

*A photo of one red bus on a country road.* The [first color pair, first direction
and first stream](paper/workshop/data/examples.json). The caption and noise are
fixed within each row. Native settings differ between releases.

**Research status, 29 December 2026.** This is an exploratory ICML workshop draft.
The 64 development pairs cover color, count, spatial relations and unrelated scenes.
The two prompts and two seeds in each pair are repeated observations. The earlier
5,000-caption COCO holdout concerns a separate SD1.5 experiment. Its original joint
test was [indeterminate](docs/STUDIES_01_62.md#how-the-main-test-is-read).
There is no locked confirmation, human evaluation or deployment speed measurement.

## What the comparisons tell us

- **StepX is sensitive to the choice of direction.** Projecting even the fixed
  correction onto the leading weight direction costs 3.163 points. A different
  direction derived from the other three steps better fits the calibration vectors.
  Its effect on image quality remains untested.
- **Preference scores can hide image changes.** Fixing the full correction moves
  images farther in DINOv2 space on average than changing the seed for 41 of
  64 StepX prompt pairs and 0 of 64 Turbo pairs.
- **The donor experiment separates two questions.** Across three SD1.5 releases,
  an independent donor costs 0.128 PickScore points relative to the recipient’s
  own correction. The difference from reciprocal exchange is +0.009 with a
  pointwise 95% interval of [−0.010, +0.029]. Feedback remains unresolved.
- **The proposed storage rule lost on fidelity.** At the 50% cap, a byte-matched
  truncated SVD was closer to the full image for all three SD1.5 adapters.
  [Storage comparisons](results/study/s63_67/pilot/s66/paired_controls.csv)

## Check the workshop numbers locally

From the repository root, use Python with NumPy. These checks need no network,
model files, GPU or private `runs/` directory.

```sh
python paper/workshop/paired.py --check
python paper/workshop/calibration.py --check
python paper/workshop/directions.py --check
python paper/workshop/render.py --check
```

For the paper build, anonymous review packages, figure regeneration and data
provenance, see the [workshop guide](paper/workshop/README.md).

## Documents

| Read | For |
|---|---|
| [Workshop manuscript](paper/workshop/main.pdf) | [Source and evidence](paper/workshop/README.md) and [submission checklist](paper/workshop/SUBMISSION.md) |
| [Studies 1–62](docs/STUDIES_01_62.md) | Original COCO results, controls, limitations and the two readings of the held-out test |
| [Studies 63–67](docs/STUDIES_63_67.md) | Independent donors, restoration, compact adapters and SD3.5, with the [draft protocol](docs/STUDIES_63_67_PROTOCOL.md). A development pilot ran on 29 December 2026: [results](docs/STUDIES_63_67_RESULTS.md). No confirmation yet |
| [Four-GPU execution on Vast.ai](docs/VAST.md) | Benchmark the machine, run a resumable pilot with parallel GenEval and review costs before further stages. |
| [`paper/main.pdf`](paper/main.pdf) | Earlier IEEE course paper. [`paper/README.md`](paper/README.md) lists its evidence |
| [`first_presentation/`](first_presentation/) | The slides of the course talk, the script and the expected questions |
| [`docs/ANALYSIS_PLAN.md`](docs/ANALYSIS_PLAN.md) | How the tests are read: data, margins and rules, with every later change dated under "Deviations" |
| [`results/study/s52_rules.json`](results/study/s52_rules.json) | Every rule of the plan with its outcome |
| [`docs/LITERATURE_REVIEW.md`](docs/LITERATURE_REVIEW.md) | Background and related work |
| [`docs/RESULTS.md`](docs/RESULTS.md) | The record of the development studies up to 6 December 2026, in the order they were made. The December run is not in it |
| [`research_ideas/`](research_ideas/) | The course proposal and the plans written before the December run |

## Development environment and earlier experiments

```bash
python3.13 -m venv .venv && .venv/bin/pip install -e '.[dev,study]'
.venv/bin/pytest                     # fast checks: no model download, no GPU
.venv/bin/python paper/render.py     # earlier IEEE paper
```

The tables in `results/study/` are enough for the IEEE paper's tables and plot. Making the
images again needs a GPU, Stable Diffusion 1.5, the public adapters and the MS-COCO 2014
validation set. Each study is one script in `scripts/study/`, with its commands at the
top of the file:

| Script | Study |
|---|---|
| `s45_heldout.py` | The held-out test and the prompts that are not photo captions |
| `s40_caption_means.py` | The stepwise means and the controls |
| `s57_resample.py` | Exchange |
| `s26_fidelity.py` | Replay |
| `s59_readings.py` | Distances between images |
| `s47_geneval.py` | GenEval |
| `s20_transformers.py` | SD3 Medium and SD3.5 Medium |
| `s52_rules.py` | The table of rules |

[`docs/EVALUATION.md`](docs/EVALUATION.md) has the commands and checks noted before the
run. [`research_ideas/gpu-plan.md`](research_ideas/gpu-plan.md) has the order of its
jobs and says where its files are kept. The repository includes selected examples,
aggregated scores and compact workshop data. Full image and score archives stay outside Git.

## Layout

```
paper/workshop/             ICML workshop manuscript, data, checks and packaging
paper/                      Earlier IEEE course paper and its reproduction scripts
first_presentation/         Slides, speaker script and expected questions of the talk
docs/ANALYSIS_PLAN.md       How the tests are read (agreed 10 December 2026)
docs/EVALUATION.md          Commands and checks noted before the December run
docs/LITERATURE_REVIEW.md   Background and related work
docs/RESULTS.md             The development studies up to 6 December
docs/STUDIES_01_62.md       Earlier experiments and held-out comparisons
research_ideas/             The course proposal and the plans written before the run
docs/STUDIES_63_67*.md      Studies 63 to 67: guide, draft protocol, development results
scripts/study/              The studies, s1 to s67 (adapters.py holds the adapter list)
results/study/              Their outputs: JSON tables, figures and image sheets
results/study/s63_67/       The development pilot of studies 63 to 67 (29 December 2026)
scripts/pilots/             The first LCM-LoRA dissection and its controls
results/pilots/             Their outputs
src/wspd/                   Shared helpers: paths, development prompts, metrics
data/prompts_pool.json      The pool the 16 development prompts are drawn from
tests/                      Fast checks that need no model download
runs/                       Caches and generated images (gitignored)
```
