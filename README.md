# Anatomy of Acceleration Adapters

What do different distillation methods change inside a diffusion model, and is it the same
thing? Few-step distillation is often shipped as a low-rank weight change on a base model,
such as LCM-LoRA. This repo takes those changes apart in weight space and compares them
across methods.

It is an individual term project for Generative Models for Multimedia at METU. The
one-page course proposal is
[`research_ideas/proposal-one-page.pdf`](research_ideas/proposal-one-page.pdf), the long
version is [`research_ideas/proposal.md`](research_ideas/proposal.md), and the results up
to 6 December are in [`docs/RESULTS.md`](docs/RESULTS.md). The development analysis was
corrected on 14 December 2026. No new images were generated for that correction. The
paper plan was written on 4 December and has status notes up to 19 December. The
related work was last extended on 10 December. The
[analysis plan](docs/ANALYSIS_PLAN.md), which fixes how the tests of the December run
are read, was agreed with the advisor on 10 December 2026 and extended on 12, 13 and 14
December; its dated deviations go up to 19 December.

**The December GPU run took place from 14 to 19 December 2026.** Its result tables are in
`results/study/`; this document and the results document do not describe them yet. The
reserved COCO captions were used in it, by study 45, as the plan sets. The
[proposed amendments](docs/ANALYSIS_PLAN.md#deviations) to the readings still need
advisor review; until then the run's results are reported under both readings. The
[evaluation commands and checks](docs/EVALUATION.md) are the notes written before the
run.

## Current direction

**Status: the studies on the laptop (15 to 24 November) and the larger runs on a rented
GPU machine (29 and 30 November) are done. The main test is at 5,000 COCO captions and
three seeds on Stable Diffusion 1.5; the function tests cover SDXL, SD3 Medium and
FLUX.1-dev; the weight comparison covers four base models and fully fine-tuned models.
The laptop tests of the paper plan ran on 5 and 6 December. They were stopped then: what
they did not reach is left for a rented GPU, at the plan's sizes. The scripts for that
run were written from 7 to 13 December (studies 43 to 62, and additions to earlier
studies). On 14 December the code was read against the analysis plan and corrected where
a rule could hold on too little. The run took place from 14 to 19 December on a rented
machine with two RTX 4090 cards, and all 51 of its jobs finished. Its result tables are
in `results/study/`; what they show is not written up yet. Status on 19 December 2026.**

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

On 5 and 6 December parts of the [paper plan](research_ideas/paper-plan.md) were run on
the laptop (sections 19 onwards of the results; 200 captions and one seed unless stated).
They are pilots for the runs at scale:

- **The constant part is needed, not only enough.** An adapter's bias is the mean of what
  it adds, one vector per layer and step. Alone on the base weights it keeps 97% to 101%
  of the PickScore gain on all five methods, Flash Diffusion included. The adapter with
  its bias subtracted keeps 0% to 12% (500 captions). A second noise seed on 200 of the
  captions gives 95% to 101% and 0% to 11%. Sign-flipped, random and
  layer-shuffled constants stay below 8%. With the means read from 64 COCO captions and
  not from the 16 development prompts, the bias alone scores the same and the adapter
  without it keeps 2% to 19% of the PickScore gain, and up to 27% in CLIP score (500
  captions). What it keeps there is not a constant that follows the caption: with the
  mean over positions taken out of every image it keeps 2% to 16% (200 captions).
- **A sixth method behaves the same.** YOSO, which played no part in designing the tests,
  is 99% one direction per layer, agrees with the five at 0.17 to 0.34, and its bias alone
  scores what its full LoRA scores.
- **Read against a margin** (the scores of the 5,000-caption run, read again): two
  constants are not below the full adapter on four methods; one constant misses a margin
  of 0.1 points on LCM-LoRA.
- **Against the base model with guidance, cost counted in network evaluations.** With the
  best of three solvers the base model is 2.1 to 2.7 points below the adapters at their
  own cost of 4 evaluations, and 0.69 to 1.29 below at twice that cost. At four times the
  cost it is level with LCM-LoRA and TCD. The 2.7 to 3.6 points of the earlier sections
  were measured against the base model without guidance.
- **Where a constant falls behind.** Read caption by caption (5,000 captions, three
  seeds), one or two constants per layer lose a little on captions that mention people:
  0.07 to 0.18 points against the other captions, on all five methods. Two constants are
  still not below the full adapter there. The bias alone shows no such gap in PickScore
  at 500 captions, and what it loses on a caption does not come back with a second seed.
- **A style LoRA is mostly its bias too; the rest is where it differs, by degree.** The
  same split on three public style LoRAs (50 captions): the bias alone keeps 70% to 108%
  of the shift the LoRA gives every image. Without its bias a style LoRA keeps 17% to
  38% and a few-step adapter 3% to 12%, both with the bias read from COCO captions. The
  gap is there with guidance and without, at 25 steps and on top of LCM-LoRA at 4. It
  is large on the pixel-art LoRA and small on the two Monet LoRAs. So few-step adapters
  come closest to being their bias; they are not the only LoRAs that mostly are.
- **The constants are a different sampler of equal score.** Read from the stored
  embeddings of the 5,000-caption run: between the three seeds of a caption, images with
  one constant per layer are 1.16 to 1.28 times as far apart as the full adapter's, and
  recall against the photos rises by 0.08 to 0.10 on four methods, at some cost in
  precision. The top direction samples as the full adapter does. So does the bias, which
  has one vector per step: 1.01 to 1.09 times the full adapter's distance (200 captions,
  two seeds).
- **The agreement between methods, against a harder reference.** Two directions that
  follow a layer's activations agree at 0.16 to 0.21, not at the 0.02 of random vectors.
  The rule set for this test failed: only LCM-LoRA, TCD and PCM are above that null's
  99th percentile in most layers. As a mean over layers all ten pairs are above it, and
  three style LoRAs are below it. The methods' biases agree with their sign (+0.22 to
  +0.79, the same sign in 87% to 99% of layers); a style LoRA's does not.
- **The bias is close to the adapter as a function, not only in its score.** Given the
  inputs the adapter saw, the bias makes 91% to 96% of the adapter's change of the
  network's output, and at least 87% at every step. One constant per layer that is the
  same at every step makes 71% to 86%, the adapter without its bias nothing. A fixed
  offset at the output itself makes nothing either: the bias is constant inside the
  network, not at its output (100 captions).
- **The bias at other step counts.** Read and run at 2 and at 8 steps, the bias of the
  top direction keeps 92% to 103% of the gain on LCM-LoRA, TCD and Hyper-SD. On
  Hyper-SD's 1-step adapter it keeps 86% (200 captions; 100 at 1 step).
- **With guidance an adapter is still its bias.** LCM-LoRA and PCM at 4 steps with
  guidance 1.5 and 2: the bias alone keeps 100% to 122% of the gain, and the bias read
  without guidance serves there too. Guidance itself costs these adapters 0.18 to 0.75
  points at twice the network evaluations (100 captions).
- **The laptop and the rented GPU give the same scores.** The same arms, captions and
  seeds on both machines differ by at most 0.003 PickScore points on 500 captions, so a
  laptop pilot and its repeat at scale can be compared.

![PickScore of the base model, the full adapter, its bias alone and the adapter without its bias, for six methods](results/study/s22_parts.png)

The sections below give the earlier studies in the order they were made, at their first
sizes.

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

**Open:** a FLUX.1-dev test at fewer steps (one RTX 4090 cannot hold FLUX.1-dev for
these tests, so the December run covers it by weights only, in study 58); training the
strengths with a full distillation loss. The thresholds used to read the 5,000-caption
run were proposed before the run and were not agreed in time; they stay "proposed, not
agreed". On 10 December 2026 the advisor agreed to an
[analysis plan](docs/ANALYSIS_PLAN.md) that fixes how the tests are read from here on:
PickScore with a 95% bootstrap interval over captions, a margin of 0.1 points that
decides (0.2 as a sensitivity reading), the two-constant form as the form tested, at
least four of five methods, and COCO captions 5,000 to 9,999 kept aside and used once, by
study 45. Its section "Added on 12 December 2026" gives the rules of the studies added
since, and how `s52_rules.py` prints the verdict; the section "Added on 13 December 2026"
gives those of three optional studies, 60 to 62. The section of 14 December lists
corrections to the code that reads the rules, made after the code was read against the
plan, and two readings that are to be settled before the held-out captions are used.

The December GPU run took place from 14 to 19 December 2026; its results are not written
up yet. Beside studies 43 to 52 it has ten new studies, the last three optional, and all
ten ran:

- **s53:** the base model with guidance under more samplers and schedules at 8 and 16
  network evaluations.
- **s54:** whether global colour, tone or sharpness explains the gain.
- **s55:** the bias against the base model's own guidance, timestep and trajectory, and
  prompt-independent corrections outside the layers.
- **s56:** the bias split into the part it shares with the other methods and the rest.
- **s57:** the adapter's branch output exchanged between the two images of a pair.
- **s58:** 29 unrelated public LoRAs of SD 1.5 as the reference for agreement, and four
  more few-step groups, weights only.
- **s59:** image-level readings: distances to the full adapter's image, brightness and
  high-frequency share.
- **s60:** two fully fine-tuned 4-step SDXL students (SDXL-Lightning, DMD2): is a full
  few-step student its mean shift too, as its LoRA twin is?
- **s61:** LoRAs distilled from teachers with a planted constant, and from one whose
  change has no mean: what the split returns when the answer is known.
- **s62:** the base model's bias on two fine-tuned checkpoints (DreamShaper 8,
  Counterfeit V2.5): does it carry over as the adapter does?

Its downloads, and the list and licences of the 29 LoRAs, had the author's yes on 14
December. The non-photo prompts are 800 of the HPS v2 benchmark; two subject LoRAs were
trained for study 24 by study 51. A search on 3 and 4 December found two papers of
November 2026 that make the same kind of claim for RL post-training and for
language-model LoRAs; what that asks of this project is in the
[paper plan](research_ideas/paper-plan.md) and in section 11 of the
[literature review](docs/LITERATURE_REVIEW.md).

| Read | For |
|---|---|
| [`research_ideas/proposal-one-page.pdf`](research_ideas/proposal-one-page.pdf) | The one-page course proposal |
| [`research_ideas/proposal.md`](research_ideas/proposal.md) | Questions, hypotheses with their current state, plan, timeline and risks |
| [`docs/RESULTS.md`](docs/RESULTS.md) | Every result up to 6 December, with tables, images and limits; the tables of the December GPU run are in `results/study/` and are not in it yet |
| [`docs/ANALYSIS_PLAN.md`](docs/ANALYSIS_PLAN.md) | How the tests of the December GPU run are read: data, margins, rules study by study (agreed 10 December 2026, extended 12 to 14 December, dated deviations up to 19 December) |
| [`research_ideas/plan-explained.md`](research_ideas/plan-explained.md) | The plan and findings in plain language |
| [`docs/LITERATURE_REVIEW.md`](docs/LITERATURE_REVIEW.md) | Background and related work |
| [`research_ideas/study-guide.md`](research_ideas/study-guide.md) | A route through everything that was done, then what to read, in what order, and what to look for |
| [`research_ideas/workshop-ideas.md`](research_ideas/workshop-ideas.md) | Side results that could be short workshop papers beside the main paper: what is in hand and what each needs (a note of 14 December) |
| [`research_ideas/paper-plan.md`](research_ideas/paper-plan.md) | A proposed plan for a paper at ICML 2027 (3 December, revised 4 December after a search for the closest work, status notes up to 19 December; in Turkish): the thesis, the closest papers, the experiments still needed in order of priority, and the open decisions |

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
docs/RESULTS.md              All results up to 6 December (sections 1 to 30)
docs/ANALYSIS_PLAN.md        How the December run's tests are read (agreed 10 December)
docs/LITERATURE_REVIEW.md    Background and related work
first_presentation/          Slides, speaker script and expected questions of the first talk
scripts/study/               The studies, s1 to s62 (adapters.py holds the adapter list)
results/study/               Their outputs: JSON tables, figures and image sheets
scripts/pilots/              The first LCM-LoRA dissection and its controls
results/pilots/              Their outputs
src/wspd/                    Shared helpers: paths, development prompts, metrics
data/prompts_pool.json       The pool the 16 development prompts are drawn from
tests/                       Fast checks that need no model download
runs/                        Caches and generated images (gitignored)
```
