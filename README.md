# Anatomy of Acceleration Adapters

**[Read the workshop draft](paper/workshop/main.pdf)** · [All 67 studies and their results](paper/workshop/EVIDENCE.md) · [LaTeX and reproduction guide](paper/workshop/) · [Studies 1–62](docs/STUDIES_01_62.md) · [Studies 63–67](docs/STUDIES_63_67_RESULTS.md)

## What Does Diffusion Acceleration Require? Evidence from Fixed and Low-Rank Approximations

> What does the success or failure of a fixed or low-rank approximation tell us about what diffusion acceleration actually requires?

A successful replacement shows one way to achieve a particular outcome with
a fixed backbone and sampling budget. A failed replacement can tell us which
part of a trained model matters. To ask whether the task itself needs that
part, we also train models under the restriction.

### Does a bad rank-one approximation mean the task needs higher rank?

[Study 35](results/study/s35_same_recipe.json) compares two ways to obtain a
rank-one adapter on SD1.5. Both use the same four-step sampler for evaluation.

| Adapter | Mean PickScore | Change from rank 64, 95% interval |
|---|---:|---:|
| Train at rank 64 | 21.175 | Reference |
| Truncate the trained adapter to rank one | 20.648 | −0.527 [−0.582, −0.473] |
| Train directly at rank one | 21.162 | −0.013 [−0.057, +0.031] |

The last model learned a solution that truncation missed. The intervals
resample 500 development captions and leave training variability open.
[Study 50](results/study/s50_consistency_training.json) asks the related
question for a fixed vector and a live branch trained with its mean removed.

Rank and input dependence are separate. A rank-one branch can read the
current activation and vary its coefficient across images. A fixed vector
cannot. The denoiser can still turn that vector into different changes for
different prompts and seeds.

### What survived on 5,000 held-out COCO captions?

We paired each prompt and random stream across four-step SD1.5 variants.
The first score column gives the full live adapter's mean PickScore. The
remaining columns show changes from full. Positive numbers favor the variant.

| Adapter | Full | Live rank one | Fixed rank one, shared across steps | Fixed full mean per step |
|---|---:|---:|---:|---:|
| LCM | 21.119 | −0.022 | +0.151 | −0.049 |
| TCD | 21.237 | −0.009 | +0.116 | −0.031 |
| PCM | 21.387 | +0.036 | +0.129 | −0.063 |
| Hyper-SD | 21.685 | −0.061 | +0.053 | −0.011 |
| Flash Diffusion | 21.419 | −0.196 | −0.392 | −0.202 |

In [Study 45](results/study/s45_heldout.json), the fixed rank-one Flash
variant scores 21.027. That is 3.167 points above its unadapted sampler and
0.392 below the full adapter. Whether it succeeds depends on the reference.

At four denoiser evaluations, all five fixed rank-one variants scored above
guided UniPC at eight evaluations. Only two scored above guided DDIM at
50 evaluations. These are descriptive comparisons of held-out means. Each
guided step counts as two evaluations. Wall-clock speed remains unmeasured.

The [original joint test](docs/STUDIES_01_62.md#how-the-main-test-is-read)
remains indeterminate because its CMMD ratio has an unstable denominator.
Four of five cleared the proposed PickScore-only margin. That result
concerns a learned preference metric on a specific dataset.

### Why does the direction matter?

| Full live | Subtract mean | Subtract equal-norm orthogonal vector | Subtract and restore from other captions |
|---|---|---|---|
| ![Full](paper/workshop/figures/cat-full.png) | ![Mean removed](paper/workshop/figures/cat-nc64o.png) | ![Orthogonal control](paper/workshop/figures/cat-nrot64c.png) | ![Independent restoration](paper/workshop/figures/cat-rescue64c.png) |

Hyper-SD with the same prompt and noise, COCO image ID 324383. Across
1,000 development captions, subtracting the stepwise mean cost 2.00–4.00
PickScore points. Restoring an independently estimated mean brought all
five releases within 0.03 points of full. In a separate replay on 200 captions,
internal means removed 90.8–96.5% of the base denoiser's squared prediction
error relative to full. Applying an average correction at the final output
slightly increased the error. [Removal](results/study/s40_caption_means.json) ·
[Replay](results/study/s26_fidelity.json)

### What did the average score miss?

- **Individual outcomes.** Fixed rank-one shifts flipped 11.3–14.1% of
  task-balanced [GenEval decisions](paper/geneval.csv). Full stepwise means
  changed fewer decisions and stayed closer to the full image in
  [DINOv2](results/study/s59_readings.json) on all five releases.
- **Training and transfer.** The [training objective](results/study/s28_matched.json)
  affected what shifts could learn. In a [planted-shift control](results/study/s61_planted.json),
  the student's extracted means reproduced its own denoiser change on replay
  much better than they recovered the teacher's planted vectors. The [study index](paper/workshop/EVIDENCE.md)
  covers SD1.5 fine-tunes, SDXL, SD3, SD3.5 and FLUX.
- **Matching corrections to the generation.** The [original exchange](results/study/s57_resample.json)
  allowed information to return through the partner. Across three SD1.5
  releases an [independent donor](results/study/s63_67/pilot/s63/contrasts.csv)
  cost 0.128 PickScore points versus full. Its difference from reciprocal
  exchange was +0.009 with a 95% interval of [−0.010, +0.029].
- **Storage.** First-step self-attention ranked first for fidelity recovery
  per byte across three releases. At the 50% cap, [truncated SVD](results/study/s63_67/pilot/s66/paired_controls.csv)
  stayed closer to full than the selected hybrid on all three.
- **Rank and input dependence.** On [SD3.5 Medium](results/study/s63_67/s67/native/summary.json),
  live rank-one truncation cost StepX 3.086 points and Turbo 0.076. Fixing
  the full correction changed PickScore by at most 0.069 points on these
  prompts. The individual images could still change substantially.

The paper covers one research program spanning **Studies 1–67**. Several
studies reuse prompts, outputs or models. Studies 63–67 used new development
pairs. There is no locked confirmation, completed human evaluation or deployment
speed benchmark.

**Study 68** ran after the manuscript and is not part of it. It is a locked confirmation
of one contrast on SD3.5 Medium: on the four-step StepX release, a fixed direction taken
from calibration means scored +2.96 [+2.78, +3.15] PickScore points above the leading
weight direction at equal length (128 scene pairs). The [results](docs/S68_RESULTS.md)
list every table and three departures from the protocol.

## Check the workshop numbers locally

From the repository root, use Python with NumPy. These checks need no network,
model files, GPU or private `runs/` directory.

```sh
python paper/workshop/earlier.py --check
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
| [Evidence for all 67 studies](paper/workshop/EVIDENCE.md) | One finding per study with links to the recorded sources, including inconclusive tests |
| [Studies 1–62](docs/STUDIES_01_62.md) | Original COCO results, controls, limitations and the two readings of the held-out test |
| [Studies 63–67](docs/STUDIES_63_67.md) | Independent donors, restoration, compact adapters and SD3.5, with the [draft protocol](docs/STUDIES_63_67_PROTOCOL.md). A development pilot ran on 29 December 2026: [results](docs/STUDIES_63_67_RESULTS.md). No confirmation yet |
| [Study 68](docs/S68.md) | Whether a fixed correction needs the weight direction, on SD3.5 Medium, with the [protocol](docs/S68_PROTOCOL.md). The locked confirmation ran on 30–31 December 2026: [results](docs/S68_RESULTS.md) |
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
docs/S68*.md                Study 68: guide, protocol, confirmation results
scripts/study/              The studies, s1 to s67 (adapters.py holds the adapter list)
scripts/study/s68/          Study 68
results/study/              Their outputs: JSON tables, figures and image sheets
results/study/s63_67/       The development pilot of studies 63 to 67 (29 December 2026)
results/study/s68/          The confirmation of study 68 (30 and 31 December 2026)
scripts/pilots/             The first LCM-LoRA dissection and its controls
results/pilots/             Their outputs
src/wspd/                   Shared helpers: paths, development prompts, metrics
data/prompts_pool.json      The pool the 16 development prompts are drawn from
tests/                      Fast checks that need no model download
runs/                       Caches and generated images (gitignored)
```
