# Anatomy of Acceleration Adapters

How much does a few-step LoRA need to know about the image it is helping to make?

Few-step distillation is often released as a low-rank weight change (a LoRA) on a base
diffusion model, such as LCM-LoRA. At every layer it adapts, the LoRA reads the layer's
input and adds a correction. This project replaces that correction with fixed vectors,
measured once before sampling, and measures what is kept and what changes.

It is an individual term project for Generative Models for Multimedia at METU. The paper
draft is [`paper/main.pdf`](paper/main.pdf), *How Much Input Dependence Do Four-Step
Diffusion LoRAs Need?*, and the slides of the course talk are
[`first_presentation/slides.pdf`](first_presentation/slides.pdf).

**Status on 22 December 2026.** All planned runs are done. The last one took place from
14 to 19 December 2026 on a rented machine with two RTX 4090 cards, and all 51 of its
jobs finished. Every result below is read from the tables in
[`results/study/`](results/study/), or from the file named beside it. One decision is
open: which of two readings of the main test counts. Both are reported, see
[How the main test is read](#how-the-main-test-is-read).

## What is compared

Five public 4-step LoRAs for Stable Diffusion 1.5: LCM-LoRA, TCD, PCM, Hyper-SD and Flash
Diffusion. Images are 512 × 512 pixels and are made in 4 steps without classifier-free
guidance, each method with its own sampler. Within a method every version gets the same
caption, the same starting noise and the same sampler, so every difference below is a
paired one.

Four versions of each adapter are compared. The last two no longer read the layer's
input.

| Version | Name in the tables | What a layer adds | Numbers stored (LCM-LoRA) |
|---|---|---|---:|
| Full adapter | `full` | The released LoRA's update, which depends on the layer's input | 67.3 million |
| Rank one | `rank1` | Only the top singular direction of the update. Its coefficient still depends on the input | 1.05 million |
| Static shifts | `const2` | That direction with a fixed coefficient: its mean over 16 development prompts, the 4 steps and all positions. In the key and value projections of text cross-attention the start token has its own coefficient | 0.34 million |
| Stepwise means | `b64` | The mean of the whole update over 64 calibration captions: one vector per layer and step, with the same split of the start token | 1.36 million |

The controls keep the adapter running and change its update.

| Control | Name in the tables | What is done |
|---|---|---|
| Exact subtraction | `nc64o` | The stepwise means are subtracted from the adapter's update |
| Orthogonal vectors | `rot64c`, `nrot64c` | For each mean, a random vector at a right angle to it and of the same length. It is added to the base model (`rot64c`) or subtracted from the adapter (`nrot64c`) |
| Restoration | `rescue64c` | The means are subtracted, and means read from 64 other captions are added |
| Recentred subtraction | `nc64`, `nc64c` | The mean is read again on the changed path until it settles, and that mean is subtracted |
| Exchange | `swap` | Two images are made together. At every layer and step each receives the update that was computed for the other |
| Replay | `s26_fidelity.json` | A version is given the inputs of the full adapter's own path. Read: the share of the adapter's change of the network's output that the version reproduces |

Study 40's table calls the stepwise means `b64c`.

## Data

| Captions and prompts | Use |
|---|---|
| MS-COCO 2014 validation captions, items 0 to 4,999 of a fixed shuffled order | Development, three seeds. Every version and threshold was chosen on these |
| Items 5,000 to 9,999 | Held out and used once, with one seed |
| Items 10,000 and later | Calibration. The stepwise means are read from items 10,000 to 10,063 |
| 16 prompts that are not COCO captions | The coefficients of the static shifts |
| GenEval, 553 prompts, 8 seeds | Whether the requested objects, counts, colours and positions are there |
| 800 prompts of the HPS v2 benchmark | Anime, concept art and paintings |

The score is PickScore, a learned predictor of which image people prefer for a prompt.
Intervals are 95% bootstrap intervals over captions.

## Results

### Held-out captions

5,000 held-out captions, one seed ([`s45_heldout.json`](results/study/s45_heldout.json)).
The last three columns are a version's PickScore minus the full adapter's.

| Adapter | Sampler | No adapter | Full | Rank one | Static shifts | Stepwise means |
|---|---|---:|---:|---:|---:|---:|
| LCM-LoRA | LCM | 17.860 | 21.119 | −0.022 | +0.151 [+0.130, +0.173] | −0.049 [−0.064, −0.035] |
| TCD | TCD | 18.280 | 21.237 | −0.009 | +0.116 [+0.098, +0.135] | −0.031 [−0.042, −0.021] |
| PCM | DDIM | 18.692 | 21.387 | +0.036 | +0.129 [+0.110, +0.147] | −0.063 [−0.074, −0.051] |
| Hyper-SD | DDIM | 18.692 | 21.685 | −0.061 | +0.053 [+0.034, +0.071] | −0.011 [−0.022, +0.001] |
| Flash Diffusion | LCM | 17.860 | 21.419 | −0.196 | −0.392 [−0.410, −0.373] | −0.202 [−0.215, −0.187] |

- **Static shifts score above the full adapter on four of five methods.** The rule set
  before the run counts a version as not worse when the lower end of its interval is
  above −0.1 points, on at least four of the five methods. Static shifts meet it on four.
- **Flash Diffusion is the exception.** It loses 0.392 points, as it did on the
  development captions (0.393).
- **Rank one and the stepwise means** meet the same margin on the same four methods.

As a share of the full adapter's gain over the base model with the same sampler:

| | LCM-LoRA | TCD | PCM | Hyper-SD | Flash |
|---|---:|---:|---:|---:|---:|
| Stepwise means alone | 98.5% | 98.9% | 97.7% | 99.6% | 94.3% |
| Adapter with its recentred mean subtracted | 2.0% | 7.8% | 18.8% | 15.4% | 2.2% |

### Is the measured shift what the adapter needs?

A replacement can work even if the adapter has another way of doing the same job, so the
means were also taken out of the running adapter. 1,000 development captions
([`s40_caption_means.json`](results/study/s40_caption_means.json)). Each entry is the
share of the full adapter's gain that is kept; a negative share is a score below the base
model.

| | LCM-LoRA | TCD | PCM | Hyper-SD | Flash |
|---|---:|---:|---:|---:|---:|
| Base model plus the stepwise means | 98.4% | 98.1% | 97.5% | 100.6% | 95.1% |
| Base model plus the orthogonal vectors | −1.2% | −0.7% | −1.4% | −1.2% | −1.4% |
| Adapter minus its stepwise means | 9.0% | 15.4% | 27.8% | −30.5% | −7.2% |
| Adapter minus the orthogonal vectors | 99.7% | 98.4% | 98.8% | 100.1% | 91.0% |
| Adapter minus its means, plus means from other captions | 100.4% | 99.9% | 99.3% | 101.0% | 100.0% |

Taking out the measured means removes most of the gain. Taking out vectors of the same
length in another direction does not. The two kinds of subtraction follow different
paths: Hyper-SD keeps −30.5% after exact subtraction and 15.4% after recentred
subtraction. So the shares are not an additive split of the gain.

| Full adapter | Minus its means | Minus the orthogonal vectors | Means from other captions |
|:---:|:---:|:---:|:---:|
| <img src="paper/figures/cat-full.png" width="180" alt="Full adapter: a cat lying on a white case"> | <img src="paper/figures/cat-nc64o.png" width="180" alt="Adapter minus its stepwise means: the scene is lost"> | <img src="paper/figures/cat-nrot64c.png" width="180" alt="Adapter minus the orthogonal vectors: the cat is still there"> | <img src="paper/figures/cat-rescue64c.png" width="180" alt="Means from other captions added: the cat is back"> |

*Hyper-SD, one development caption, the same noise in every column. Without its means the
adapter loses the scene. Without the orthogonal vectors, or with means from other
captions, the cat stays. The images are unedited outputs of the run.*

### Exchange and replay

- **Exchange.** When each image receives the other image's update at every layer and
  step, the five methods keep 93.8% to 98.8% of their gain (250 pairs of development
  captions, [`s57_resample.json`](results/study/s57_resample.json)). The two images of a
  pair can still influence each other, so this shows that the exchange does little harm.
  It does not show that the update is independent of the input.
- **Replay.** On the full adapter's own inputs the stepwise means reproduce 91% to 97%
  of the adapter's change of the network's output, and the static shifts 75% to 92%. A
  fixed correction added at the output itself reproduces none of it (200 captions,
  [`s26_fidelity.json`](results/study/s26_fidelity.json)). The fixed vectors work inside
  the network, not at its output.

### The same score is not the same image

| Full adapter | Rank one | Static shifts | Stepwise means |
|:---:|:---:|:---:|:---:|
| <img src="paper/figures/hyper4-full.png" width="180" alt="Hyper-SD, full adapter"> | <img src="paper/figures/hyper4-rank1.png" width="180" alt="Hyper-SD, rank one"> | <img src="paper/figures/hyper4-const2.png" width="180" alt="Hyper-SD, static shifts"> | <img src="paper/figures/hyper4-b64.png" width="180" alt="Hyper-SD, stepwise means"> |
| <img src="paper/figures/flash-full.png" width="180" alt="Flash Diffusion, full adapter"> | <img src="paper/figures/flash-rank1.png" width="180" alt="Flash Diffusion, rank one"> | <img src="paper/figures/flash-const2.png" width="180" alt="Flash Diffusion, static shifts"> | <img src="paper/figures/flash-b64.png" width="180" alt="Flash Diffusion, stepwise means"> |

*One held-out caption, the same noise within a row. Top: Hyper-SD. Bottom: Flash
Diffusion. In both rows the static shifts change the layout of the pan the most. The
images are unedited outputs of the run.*

| | LCM-LoRA | TCD | PCM | Hyper-SD | Flash |
|---|---:|---:|---:|---:|---:|
| Distance to the full adapter's image, rank one | 0.082 | 0.035 | 0.076 | 0.135 | 0.152 |
| Distance to the full adapter's image, stepwise means | 0.154 | 0.089 | 0.104 | 0.094 | 0.177 |
| Distance to the full adapter's image, static shifts | 0.287 | 0.263 | 0.238 | 0.229 | 0.282 |
| GenEval decisions that change, stepwise means | 7.8% | 7.2% | 7.2% | 8.1% | 10.6% |
| GenEval decisions that change, static shifts | 11.3% | 12.1% | 12.7% | 14.1% | 13.7% |
| GenEval score minus the full adapter's, stepwise means | −0.002 | +0.001 | +0.006 | −0.001 | −0.016 |
| GenEval score minus the full adapter's, static shifts | +0.010 | +0.007 | +0.017 | +0.012 | −0.038 |

- **Images.** The distance is the median cosine distance between the DINOv2 embeddings of
  a version's image and the full adapter's image of the same caption and noise, on the
  held-out captions ([`s59_readings.json`](results/study/s59_readings.json)). On every
  method the static shifts give the most different images, also where they score highest.
- **GenEval, the rule set before the run:** an overall score at most 0.03 below the full
  adapter's ([`s47_geneval.json`](results/study/s47_geneval.json)). The static shifts
  miss it on Flash Diffusion (−0.038 [−0.049, −0.026]). The stepwise means meet it on all
  five methods.
- **GenEval, decision by decision** (exploratory,
  [`paper/geneval.csv`](paper/geneval.csv)): the share of the 553 prompts × 8 seeds, tasks
  weighted equally, on which a version and the full adapter disagree about right or
  wrong. With static shifts 11.3% to 14.1% of the decisions change, while the overall
  score moves by at most 0.017 on four methods.

### Other scores and other prompts

- **HPS v2.1 and ImageReward** on the held-out captions, each with a margin that was set
  from the full adapters alone. Static shifts pass on four methods with ImageReward and
  on three with HPS v2.1. On Hyper-SD they gain 0.053 PickScore points and lose 0.0104
  HPS points, against a margin of 0.0065. Stepwise means pass on four methods with both.
- **Prompts that are not photo captions** (800,
  [`s45_nonphoto.json`](results/study/s45_nonphoto.json)). Static shifts meet the
  PickScore margin on four methods and stepwise means on three.

### Other models, and where the approximation breaks

- **Flash Diffusion** loses at two places. Keeping only the top direction costs 0.196
  points, and fixing its coefficient another 0.196. It adapts 128 attention projections
  at rank 128; the other four adapt 278 layers at rank 64.
- **The start token** has to be kept apart. With one coefficient for all positions the
  static form loses 0.134 points on LCM-LoRA on the held-out captions. With the start
  token's own coefficient it gains 0.151.
- **SD3.5 Medium** (500 captions,
  [`s20_sd35_quality.json`](results/study/s20_sd35_quality.json)). On the 4-step StepX
  adapter rank one keeps 18% of the gain and one fixed vector per layer 15%, so most is
  lost before any coefficient is fixed. The 4-step Turbo adapter of the same model keeps
  103% with one fixed vector per layer.
- **SD3 Medium** (300 captions, with the T5 encoder,
  [`s20_sd3split.json`](results/study/s20_sd3split.json)). Stepwise means keep 92%, 100%
  and 100% of the gain of Hyper-SD, PCM and Flash Diffusion, and recentred subtraction
  leaves 19%, 5% and 15%.

### What the results do not show

- **That every LoRA trained for few steps behaves this way.** Seven LoRAs trained in this
  project with variants of one simple distillation recipe keep 14% to 45% of their gain
  after recentred subtraction. Five of them are above the limit of 25% set before the
  run. With guidance 1.5 and 2, LCM-LoRA keeps 6% and 13% and PCM 34% and 48% (500
  captions each).
- **That this is special to few-step adapters.** After recentred subtraction the five
  adapters keep 5% to 11% of the shift in CLIP features that they give every image. A
  preference LoRA keeps 2%, three style LoRAs 13% to 16% and two subject LoRAs 20% to 33%
  (200 captions, one 4-step sampler for all).
- **That the means recover a known cause.** A LoRA distilled from a teacher with planted
  shifts gives means that reproduce 97% of its change of the network's output. Their
  cosine with the planted vectors is 0.555, below the target of 0.90.
- **How much is guidance and how much is fewer steps.** Shifts trained for guidance alone
  gain 1.382 points, for fewer steps alone 0.680, and for both together 2.214 (500
  development captions, one training seed). What share of a public adapter each explains
  is unknown.
- **An advantage at every cost.** Against the base model with guidance and the best
  solvers found on development captions, the adapters lead by 0.60 to 1.23 points at
  twice their number of network evaluations, and by −0.17 to +0.46 at four times
  (held-out captions). Time was not measured.
- **What people prefer.** PickScore, HPS v2.1 and ImageReward are learned predictors, and
  no human judgments were collected. The held-out test has one noise draw per caption.

## How the main test is read

The [analysis plan](docs/ANALYSIS_PLAN.md) was agreed with the advisor on 10 December
2026, before the run. Its main test on the held-out captions had two parts: the PickScore
margin above, and the distance of a version's image set to the full adapter's (CMMD),
which had to stay within 1.5 times the distance between two seeds of the full adapter.

On 14 December, before any held-out image was made, an amendment proposed to read
PickScore on its own: two seeds of one model have a true distance of zero, so the ratio
has no stable denominator. The held-out images were made before the advisor had discussed
the amendment, and the decision is not recorded yet. Until it is, both readings are
reported.

| Reading | Outcome for the static shifts |
|---|---|
| PickScore alone (proposed on 14 December) | Holds on four of five methods. Flash Diffusion fails |
| PickScore and image-set distance together (agreed on 10 December) | Indeterminate. The distance between two seeds was estimated at −0.0010 (LCM-LoRA) and −0.0011 (Hyper-SD), so the ratio cannot be formed |

A pass on PickScore supports a claim about that score only. It does not say that the
images are the same. [`s52_rules.json`](results/study/s52_rules.json) reads every rule of
the plan against the tables: of 60 rules, 32 hold, 16 fail and 12 are neither (reported
without a verdict, indeterminate or not read).

## Documents

| Read | For |
|---|---|
| [Studies 63–67](docs/STUDIES_63_67.md) | Independent donors, restoration, compact adapters and SD3.5. [Draft protocol](docs/STUDIES_63_67_PROTOCOL.md) and offline checks. Real experiments pending. |
| [Four-GPU execution on Vast.ai](docs/VAST.md) | Benchmark the machine, run a resumable pilot with parallel GenEval and review costs before further stages. |
| [`paper/main.pdf`](paper/main.pdf) | The paper draft. [`paper/README.md`](paper/README.md) names the table behind each of its tables and figures |
| [`first_presentation/`](first_presentation/) | The slides of the course talk, the script and the expected questions |
| [`docs/ANALYSIS_PLAN.md`](docs/ANALYSIS_PLAN.md) | How the tests are read: data, margins and rules, with every later change dated under "Deviations" |
| [`results/study/s52_rules.json`](results/study/s52_rules.json) | Every rule of the plan with its outcome |
| [`docs/LITERATURE_REVIEW.md`](docs/LITERATURE_REVIEW.md) | Background and related work |
| [`docs/RESULTS.md`](docs/RESULTS.md) | The record of the development studies up to 6 December 2026, in the order they were made. The December run is not in it |
| [`research_ideas/`](research_ideas/) | The course proposal and the plans written before the December run |

## Reproduce

```bash
python3.13 -m venv .venv && .venv/bin/pip install -e '.[dev,study]'
.venv/bin/pytest                     # fast checks: no model download, no GPU
.venv/bin/python paper/render.py     # the paper's tables and plot, from results/study/
```

The tables in `results/study/` are enough for the paper's tables and its plot. Making the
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
jobs and says where its files are kept. The generated images and the per-image scores
are not in the repository.

## Layout

```
paper/                      The paper draft: LaTeX source, PDF, figures and their scripts
first_presentation/         Slides, speaker script and expected questions of the talk
docs/ANALYSIS_PLAN.md       How the tests are read (agreed 10 December 2026)
docs/EVALUATION.md          Commands and checks noted before the December run
docs/LITERATURE_REVIEW.md   Background and related work
docs/RESULTS.md             The development studies up to 6 December
research_ideas/             The course proposal and the plans written before the run
scripts/study/              The studies, s1 to s62 (adapters.py holds the adapter list)
results/study/              Their outputs: JSON tables, figures and image sheets
scripts/pilots/             The first LCM-LoRA dissection and its controls
results/pilots/             Their outputs
src/wspd/                   Shared helpers: paths, development prompts, metrics
data/prompts_pool.json      The pool the 16 development prompts are drawn from
tests/                      Fast checks that need no model download
runs/                       Caches and generated images (gitignored)
```
