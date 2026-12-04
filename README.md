# Anatomy of Acceleration Adapters

What do different distillation methods change inside a diffusion model, and is it the same
thing? Few-step distillation is often shipped as a low-rank weight change on a base model,
such as LCM-LoRA. This repo takes those changes apart in weight space and compares them
across methods.

It is an individual term project for Generative Models for Multimedia at METU. The
one-page course proposal is
[`research_ideas/proposal-one-page.pdf`](research_ideas/proposal-one-page.pdf), the long
version is [`research_ideas/proposal.md`](research_ideas/proposal.md), and the results so
far are in [`docs/RESULTS.md`](docs/RESULTS.md). Results last updated 30 November 2026;
the plan and the related work on 4 December 2026.

## Current direction

**Status: the studies on the laptop (15 to 24 November) and the larger runs on a rented
GPU machine (29 and 30 November) are done. The main test is at 5,000 COCO captions and
three seeds on Stable Diffusion 1.5; the function tests cover SDXL, SD3 Medium and
FLUX.1-dev; the weight comparison covers four base models and fully fine-tuned models.**

At scale, in short (4 steps without guidance, PickScore):

- **One direction per layer is enough.** Keeping only the top direction keeps 95% to 101%
  of the full adapter's gain on all five methods (5,000 captions, three seeds).
- **So is one fixed vector per layer, for four of five methods:** 96% to 101% of the gain,
  with FID equal to or lower than the full adapter's. Flash Diffusion keeps 80%, and 89%
  with a second constant in the layers that read the prompt.
- **An adapter built from the other four methods** keeps 93% to 105% of the host's gain on
  three hosts and 71% and 78% on two (1,000 captions).
- **1,112 trained strengths** on the shared direction reach 21.02; a random direction
  19.92; the public adapters 21.21 to 21.79. Longer training does not close that gap.
- **Other models.** Rank 1 and the constant hold on SDXL (500 captions) and SD3 Medium
  (100 captions), and on four fine-tunes of SD 1.5 and two of SDXL. On FLUX.1-dev the
  test has too little room to decide.

The sections below give the studies in the order they were made, at their first sizes.

The first study compares nine public acceleration adapters from five independent methods
(LCM, TCD, PCM, Hyper-SD, Flash Diffusion), with three style adapters as controls. It uses
4 steps, 16 prompts and one seed:

- **Each adapter is close to one direction per layer.** The strongest of 64 directions
  holds 93% to 98% of the energy and keeps the full adapter's prompt alignment.
- **Independent methods partly agree on that direction.** Cosine 0.29 to 0.76 between
  methods, against 0.02 for random directions and 0.02 to 0.07 for style adapters.
- **The direction acts almost like a constant.** One fixed vector added to each layer's
  output, the same for every prompt and step, keeps prompt alignment within 0.003 of the
  full adapter in four of five methods.

The later studies (19 to 21 November) add other base models, quality metrics on COCO
captions, a transfer test, a training pilot and the origin of the direction:

- **The agreement holds on other base models.** 0.14 to 0.68 on SDXL (8 methods), 0.15 to
  0.30 on SD3 Medium, 0.20 to 0.49 on FLUX.1-dev; controls at or below 0.10.
- **Rank 1 belongs to the LoRA, the direction does not.** Fully fine-tuned few-step models
  are not rank 1, but their top direction agrees with the adapters' at 0.12 to 0.38.
- **The constant also works on SDXL.** For LCM, TCD, Hyper-SD and DMD2 (100 COCO captions,
  1024 px), one fixed vector per layer stays within 0.15 PickScore points of the full
  adapter; removing the adapter costs 3.5 to 4.9.
- **A strength per layer can be trained (pilot).** Frozen base model, shared direction
  fixed, 1,112 trained numbers: PickScore 18.77 to 21.08 at 4 steps (public adapters 21.3
  to 21.9; random direction 19.70). A free vector with 1.26 million numbers reaches 20.97
  to 21.03, so the direction saves trained numbers and does not add quality.
- **An adapter built from the other methods works.** Direction and strength from the other
  four methods, one scale factor chosen on separate prompts: on 100 COCO captions it is
  within 0.1 PickScore points of the host's own adapter, or above it, for LCM-LoRA, TCD and
  Flash Diffusion, and keeps about 70% of the gain for PCM and Hyper-SD.
- **The direction can be read from the base model.** The gradient of a plain
  teacher-matching loss at the base weights agrees with the shared direction at 0.44
  (random 0.03, style adapters 0.04 to 0.06). Strengths trained on it reach PickScore
  20.95, with no existing adapter used. The gradient of LCM's own consistency loss points
  the same way (0.67 with the plain loss's gradient).

The studies of 24 November add step counts, layer types and fine-tuned models:

- **Step counts are one change at different strengths.** For Hyper-SD's 2, 4 and 8-step
  adapters, one direction per layer with one number per step count keeps 88%, 99% and 106%
  of the full adapter's PickScore gain. The 1-step adapter is a different change.
- **Where the constant fails, and why.** A constant costs nothing in convolutions,
  feed-forward layers and projections. It fails in the cross-attention layers that read
  the prompt: attention gives about 80% of its weight to the start token, whose
  coefficient one constant per layer misrepresents. With a second constant for that token
  Flash Diffusion keeps 90% of its gain (79% before) and the other four methods 100% to
  103%.
- **The reduced forms carry over to fine-tuned models.** On DreamShaper 8 and Realistic
  Vision 5.1, with nothing re-fitted, rank 1 is within 0.10 PickScore points of the full
  adapter on four methods and constants fitted on the base model keep 90% to 110% of the
  adapter's gain.

![Agreement between independent methods on four base models](results/study/s8_models.png)

![SDXL at 4 steps. Rows: LCM, TCD, Hyper-SD, DMD2. In each group of four: no adapter, full adapter, top direction only, one constant per layer](results/study/s11_sdxl.jpg)

*SDXL at 4 steps. Rows: LCM, TCD, Hyper-SD, DMD2. In each group of four: no adapter, full
adapter, top direction only, one constant per layer.*

![SD 1.5 at 4 steps. Rows: LCM, TCD, PCM, Hyper-SD, Flash as host. In each group of three: no adapter, the host's full adapter, an adapter built only from the other four methods](results/study/s13_transfer.jpg)

*SD 1.5 at 4 steps. Rows: LCM, TCD, PCM, Hyper-SD, Flash as host. In each group of three:
no adapter, the host's full adapter, an adapter built only from the other four methods.*

| Adapter | Energy in top direction | CLIP: no adapter | Top direction only | One constant per layer | Full adapter |
|---|---:|---:|---:|---:|---:|
| LCM-LoRA | 94% | 0.218 | 0.321 | 0.317 | 0.320 |
| TCD | 98% | 0.260 | 0.328 | 0.330 | 0.330 |
| PCM | 97% | 0.272 | 0.325 | 0.325 | 0.322 |
| Hyper-SD 4-step | 96% | 0.272 | 0.316 | 0.319 | 0.322 |
| Flash Diffusion | 93% | 0.218 | 0.337 | 0.313 | 0.335 |

![Pairwise agreement of top output directions between twelve adapters](results/study/s1_agreement.png)

![TCD adapter. Columns: no adapter, one constant per layer, one constant per layer and step, coefficient averaged over positions, top direction only, full adapter](results/study/s3_mechanism_tcd.png)

*TCD adapter at 4 steps. Columns: no adapter, one constant per layer, one constant per
layer and step, coefficient averaged over positions, top direction only, full adapter.*

The table above is prompt alignment on 16 prompts. On 5,000 COCO captions and three seeds
(section 7 of the results) one constant per layer costs at most 0.12 PickScore points on
four of five methods, against 2.7 to 3.3 for removing the adapter, and FID does not rise.

The runs of 29 and 30 November add, beside the numbers at scale above:

- **SD3 Medium and FLUX.1-dev in function** (section 17 of the results).
- **Two more losses.** The gradients of a distribution-matching and an adversarial loss at
  the base weights agree with the shared direction at 0.33 and 0.30, and with the plain
  and consistency gradients at 0.50 to 0.72 (section 18).
- **The shared direction at 2 and 8 steps,** three more fine-tunes of SD 1.5 and two of
  SDXL.

![SD3 Medium at 4 steps. Rows: Hyper-SD, PCM, Flash Diffusion. In each group of five: no adapter, full adapter, rank 1, one constant per layer and step, one constant per layer. Last row: the base model at 28 steps](results/study/s20_sd3.jpg)

*SD3 Medium at 4 steps. Rows: Hyper-SD, PCM, Flash Diffusion. In each group of five: no
adapter, full adapter, rank 1, one constant per layer and step, one constant per layer.
Last row: the base model at 28 steps.*

**Open:** the thresholds used to read the 5,000-caption run were proposed before the run
and are still to be confirmed with the advisor; a FLUX.1-dev test at fewer steps; training
the strengths with a full distillation loss. The current step is reading the closest
papers ([study guide](research_ideas/study-guide.md)). A decision point is set for 6
December 2026. A search on 3 and 4 December found two papers of November 2026 that make
the same kind of claim for RL post-training and for language-model LoRAs; what that asks
of this project is in the [paper plan](research_ideas/paper-plan.md) and in section 11 of
the [literature review](docs/LITERATURE_REVIEW.md).

| Read | For |
|---|---|
| [`research_ideas/proposal-one-page.pdf`](research_ideas/proposal-one-page.pdf) | The one-page course proposal |
| [`research_ideas/proposal.md`](research_ideas/proposal.md) | Questions, hypotheses with their current state, plan, timeline and risks |
| [`docs/RESULTS.md`](docs/RESULTS.md) | Every result so far, with tables, images and limits |
| [`research_ideas/plan-explained.md`](research_ideas/plan-explained.md) | The plan and findings in plain language |
| [`docs/LITERATURE_REVIEW.md`](docs/LITERATURE_REVIEW.md) | Background and related work |
| [`research_ideas/study-guide.md`](research_ideas/study-guide.md) | A route through everything that was done, then what to read, in what order, and what to look for |
| [`research_ideas/paper-plan.md`](research_ideas/paper-plan.md) | A proposed plan for a paper at ICML 2027 (3 December, revised 4 December after a search for the closest work; in Turkish): the thesis, the closest papers, the experiments still needed in order of priority, and the open decisions |

## Reproduce

Tested on an Apple M4 Pro with 24 GB, on MPS at batch size 1. The larger runs used two RTX
4090 cards for 41 hours.

```bash
python3.13 -m venv .venv && .venv/bin/pip install -e '.[dev,study]'
.venv/bin/pytest

.venv/bin/python scripts/study/s1_weights.py     # weight comparison; no image generation
.venv/bin/python scripts/study/s2_function.py    # rank-1 and swap tests
.venv/bin/python scripts/study/s3_mechanism.py   # constant-shift and guidance tests
```

These three need Stable Diffusion 1.5 and download about 2 GB of adapters on first use.
The later scripts also need other base models and the MS-COCO 2014 validation captions and
photos. The full list of scripts, in order, is at the end of
[`docs/RESULTS.md`](docs/RESULTS.md).

## Layout

```
research_ideas/              Proposals, plain-language plan, study guide and GPU plan
docs/RESULTS.md              All results so far (sections 1 to 18)
docs/LITERATURE_REVIEW.md    Background and related work
scripts/study/               The studies, s1 to s21 (adapters.py holds the adapter list)
results/study/               Their outputs: JSON tables, figures and image sheets
scripts/pilots/              The first LCM-LoRA dissection and its controls
results/pilots/              Their outputs
src/wspd/                    Shared helpers: paths, development prompts, metrics
data/prompts_pool.json       The pool the 16 development prompts are drawn from
tests/                       Fast checks that need no model download
runs/                        Caches and generated images (gitignored)
```
