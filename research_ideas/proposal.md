# Project proposal: What do distillation methods agree on?

**Few-step ability in diffusion models as one shared, nearly constant shift per layer**

| | |
|---|---|
| Author | Ömer Faruk Merey (individual project) |
| Course | Generative Models for Multimedia, METU |
| Date | 30 November 2026 (fourth version of 24 November, brought up to date with the GPU runs of 29 and 30 November; earlier versions 11, 15 and 16 November). Two rows of the risk table and the related work were updated on 4 December after a search for the closest work. The results table and an update note carry the laptop runs that began on 5 December. The evaluation, plan of runs and timeline were brought to 13 December 2026: the analysis plan agreed on 10 December and the studies prepared for the December GPU run. On 19 December the status of that run (14 to 19 December) was entered; its results are not in this document yet |
| Status | Long version of the [one-page course proposal](proposal-one-page.pdf), which was due on 22 November 2026. Same hypotheses, with the plan, timeline and risks |

Supporting documents: the [study results](../docs/RESULTS.md) behind every number here,
a [plain-language walk-through](plan-explained.md), the
[literature review](../docs/LITERATURE_REVIEW.md) and the [study guide](study-guide.md).

## Summary

Diffusion models can be distilled to sample in 4 steps, not 50, and the result is often
shipped as a small weight change (a LoRA adapter) added to the base model. Several
distillation methods exist, built on different training objectives. We ask what they have
in common inside the model.

Studies on public adapters, run on one laptop from 15 to 24 November and on a rented GPU
machine on 29 and 30 November, give five results:

1. **Every adapter is close to one direction per layer.** One of 64 directions holds 93%
   to 98% of each adapter's energy. Keeping only that one costs at most 0.04 PickScore
   points on four of five methods and 0.20 on the fifth (5,000 COCO captions, three
   seeds).
2. **Independent methods partly agree on that direction.** Cosine 0.29 to 0.76 on Stable
   Diffusion 1.5, against 0.02 to 0.07 for random directions and style adapters. The same
   holds in weights on SDXL, SD3 Medium and FLUX.1-dev.
3. **The agreement is functional.** An adapter built only from the other four methods
   keeps 93% to 105% of the host's own gain on three of five methods and 71% and 78% on
   two (1,000 captions).
4. **The direction acts almost like a constant.** One fixed vector added to each layer's
   output, the same for every prompt and step, costs at most 0.12 PickScore points on four
   of five methods, where removing the adapter costs 2.7 to 3.3, and FID does not rise
   (5,000 captions, three seeds). The fifth, Flash Diffusion, keeps 80% of its gain: most
   of its change is in the layers that read the prompt. A second constant there, for the
   start token, brings it to 89%.
5. **The direction can be found and used without the adapters.** The gradient of a plain
   few-step loss at the base weights agrees with it at 0.44 (random 0.03), and the
   gradients of a consistency, a distribution-matching and an adversarial loss at 0.30 to
   0.40. Training 1,112 strengths on the plain loss's gradient direction raises PickScore
   from 18.69 to 20.91; public adapters score 21.2 to 21.8.

Results 1, 3 and 4 also hold when the same reduced adapters are put on fine-tuned versions
of SD 1.5, with nothing re-fitted: on three of four fine-tunes as they are, and on an anime
model with the second constant. The trained strengths of result 5 keep 79% to 94% of their
gain there.

**Scale.** Weights on four base models. Function on SD 1.5 (5,000 COCO captions, three
seeds), SDXL (500 captions), SD3 Medium (100) and FLUX.1-dev (100), on four SD 1.5
fine-tunes (500) and two SDXL fine-tunes (200). On FLUX.1-dev the test has too little room
to decide: at 8 steps the base model is 0.4 PickScore points below the adapters. Not done:
a FLUX test at fewer steps, training the strengths with a full distillation loss, and the
later items of the plan (guidance, relation to the time path). The December GPU run
takes up guidance (studies 28, 43, 44 and 55) and reads the bias against the timestep and
the sampling path (study 55); it covers FLUX.1-dev by its weights only. It took place
from 14 to 19 December 2026, and its results are not written up here yet.

## Motivation

Step distillation is the main route to fast diffusion sampling. LCM, TCD, PCM, Hyper-SD,
Flash Diffusion, SDXL-Lightning and DMD2 each train a student to do in a few steps what
the teacher does in many. Their papers compare image quality. We found none that compares
what the trained students changed.

Whether they changed the same thing matters:

- **Understanding.** If methods with different objectives converge on one change, that
  change is a property of the base model, not of the method.
- **Cost.** Distillation takes many GPU-hours. If the change is one known direction per
  layer, most of that training may be unnecessary.
- **Practice.** People already combine, shrink and re-scale these adapters by trial and
  error. A measured account would replace folklore.

## Background

- **Few-step sampling.** A diffusion model turns noise into an image in steps. With few
  steps each jump is large and a base model gives blurry, off-prompt images.
- **Distillation.** A student copy of the model is trained to match the teacher's
  many-step result in a few steps.
- **LoRA.** The student's weight change `ΔW` for a layer is stored as a product of two
  thin matrices, so its rank is at most `r` (64 for most adapters here).
- **Singular value decomposition.** `ΔW` splits into `r` independent directions, each
  with an output side `u`, an input side `v` and a strength `s`. A rank-1 change adds
  `s · u · (v · x)` to the layer's output for an input `x`.

## Research questions

**Main question.** Is few-step ability one shared change to a diffusion model, whatever
distillation method produced it; and if so, what is that change and can it be obtained
without full distillation?

1. **Universality.** Do adapters from different methods, step counts and base models put
   their effect in the same direction per layer?
2. **Mechanism.** What does that direction do, and where does it come from?
3. **Use.** Can few-step sampling be had from the shared direction with only a few
   numbers to fit, at a fraction of the training cost?

## Hypotheses

The four hypotheses of the one-page proposal. Each can fail. In earlier versions they
were called U1 to U3 (now H1 and H2), M1 (H3), and P1 and P2 (H4).

| | Hypothesis | Supported if | Status on 30 November |
|---|---|---|---|
| H1 | Each adapter's weight change is close to rank 1 in every layer | Keeping only the top direction keeps the full adapter's score on a quality metric | Held on SD 1.5 at 5,000 captions and three seeds: rank 1 keeps 95% to 101% of the full adapter's PickScore gain on all five methods. FID is unchanged on four and 2.0 points higher on Hyper-SD, which is on the limit proposed below. Also held on SDXL (500 captions, within 0.14 points), SD3 Medium (100 captions, 98% to 101%), four SD 1.5 fine-tunes (91% to 103%) and at 2 and 8 steps. On FLUX.1-dev the test has too little room. Fully fine-tuned few-step models are not rank 1 |
| H2 | Adapters from independent methods agree on that direction far more than random directions or style LoRAs do | Cosine far above both references on several base models; a direction taken from other methods works on held-out captions | Weights: held on SD 1.5, SDXL, SD3 Medium and FLUX.1-dev. Function, on 1,000 held-out captions: an adapter built from the other four methods keeps 103% and 105% of the gain on LCM-LoRA and TCD, 93% on Flash Diffusion, 78% on PCM and 71% on Hyper-SD. The same split at 2 and 8 steps and on four fine-tunes. Within one method, Hyper-SD's 2, 4 and 8-step adapters are one direction at different strengths |
| H3 | The change acts mostly as one fixed vector added to each layer's output, independent of the prompt | A fixed vector per layer keeps the full adapter's quality | Held for four of five methods on SD 1.5 at 5,000 captions and three seeds (96% to 101% of the gain, FID 0.5 to 5.8 points lower than the full adapter's). Flash Diffusion keeps 80%, and the cause is found: in the 32 layers that read the prompt, attention looks mostly at the start token, which one constant per layer misrepresents. With a second constant for that token, still the same for every prompt, Flash Diffusion keeps 89% and the other four 102% to 105%, also on captions that played no part in the design. Held on SDXL (500 captions, within 0.11 points) and SD3 Medium (90% to 103%). Constants fitted on the base model work on three of four SD 1.5 fine-tunes and two SDXL fine-tunes; the anime fine-tune needs the second constant |
| H4 | With the direction known, few-step sampling can be reached by training only a strength or a constant per layer on a frozen base model | Trained strengths approach the public adapters and beat the same budget on a random direction | Positive, with a limit. With 2,000 training captions and three seeds, 1,112 strengths move PickScore from 18.69 to 21.02; a random direction reaches 19.92, the direction from a loss gradient 20.91. More training does not help the strengths (20.99 at a tenth of the captions), and the public adapters stay 0.2 to 0.8 points higher (21.21 to 21.79). A free vector with 1.26 million numbers reaches 21.10, so the direction saves trained numbers and does not add quality. On four fine-tunes the strengths keep 79% to 94% of their gain |

**A side question: how much of the effect is built-in guidance?** Partly. The adapters'
change to the output lines up with the guidance direction at the first step (cosine 0.20
to 0.61) and less later (0.10 to 0.18). The base model with guidance at 4 steps scores 0.8
to 1.4 PickScore points below the adapters.

**What would end the main claim.** H2 falling to the control level, or H3 giving an FID
far from the full adapter's, on 5,000 captions with several seeds; style adapters showing
the same agreement in a larger control set; or the function tests failing on SD3 and
FLUX. The numeric thresholds were to be agreed with the advisor before the 5,000-caption
run.

**What happened.** The thresholds were not agreed in time. Those used were proposed on 29
November, before any score of the run was read (the tests of the December run are read
by the [analysis plan](../docs/ANALYSIS_PLAN.md) instead, agreed on 10 December):
a reduced form holds if it keeps at least 90% of the full adapter's PickScore gain and
raises FID by at most 2 points. Against them, H1 holds on four methods and is on the limit
for Hyper-SD (FID 1.96 points higher on average over three seeds), and H3 holds on four
methods and fails on Flash Diffusion (80% with one constant, 89% with two). The function
tests held on SD3 Medium and were undecided on FLUX.1-dev. The larger control set of style
adapters was not run. These thresholds stay "proposed, not agreed"; the analysis plan
does not change that, and reads only the tests from December on.

## Results so far

Full tables, images and limits are in [`docs/RESULTS.md`](../docs/RESULTS.md).

| Adapter (SD 1.5) | Method family | Energy in top direction | PickScore: no adapter / top direction / one constant per layer / full |
|---|---|---:|---|
| LCM-LoRA | Consistency | 94% | 17.85 / 21.12 / 21.01 / 21.13 |
| TCD | Trajectory consistency | 98% | 18.28 / 21.25 / 21.28 / 21.26 |
| PCM | Phased consistency, adversarial | 97% | 18.71 / 21.44 / 21.43 / 21.41 |
| Hyper-SD 4-step | Segmented consistency, adversarial, preference | 96% | 18.71 / 21.67 / 21.69 / 21.71 |
| Flash Diffusion | Distribution matching, adversarial | 93% | 17.85 / 21.26 / 20.73 / 21.45 |

4 steps without guidance, 5,000 COCO captions, mean of three seeds, each method with its
own sampler.

| Result | Scale | Section |
|---|---|---|
| Agreement between independent methods on SD 1.5: 0.29 to 0.76, mean 0.47; controls 0.02 to 0.07 | Weights, 10 pairs | 2 |
| Agreement is not inherited from a shared starting point | Weights, all pairs | 2 |
| Agreement on SDXL 0.14 to 0.68 (8 methods), SD3 Medium 0.15 to 0.30, FLUX.1-dev 0.20 to 0.49; controls at or below 0.10 | Weights | 5 |
| Fully fine-tuned few-step models are not rank 1 (top direction 4% to 14% of the energy) but share the adapters' top direction at 0.12 to 0.38 | Weights, 3 models | 6 |
| At scale on SD 1.5: rank 1 keeps 95% to 101% of the gain; one constant per layer 96% to 101% on four methods and 80% on Flash Diffusion; two constants 102% to 105% and 89%. FID with one constant is 0.5 to 5.8 points lower than the full adapter's on four methods | 5,000 captions, 3 seeds | 7 |
| On SDXL, rank 1 stays within 0.14 PickScore points of the full adapter and one constant per layer within 0.11, on four of four methods; the base model's constants work on two SDXL fine-tunes | 500 captions; 200 per fine-tune | 9 |
| The up blocks carry the acceleration: removing them loses 81% to 98% of the gain; convolutions matter most | 50 captions, 4 methods | 10 |
| An adapter built from the other four methods: above the host's own on LCM-LoRA and TCD, 93% of the gain on Flash Diffusion, 78% and 71% on PCM and Hyper-SD | 1,000 held-out captions | 11 |
| 1,112 trained strengths on the shared direction: PickScore 18.69 to 21.02; random direction 19.92; loss-gradient direction 20.91; a free vector with 1.26 million numbers 21.06 to 21.10; one strength per block 20.10 (learning rates searched) | 2,000 training captions, 3 seeds, 500 for scoring | 8 |
| The gradient of a plain few-step loss agrees with the shared direction at 0.44; strengths trained on it reach 20.95 | 200 captions | 12 |
| The gradient of LCM's consistency loss agrees with the plain loss's at 0.67 and with the shared direction at 0.40 | 400 photos | 13 |
| Hyper-SD's 2, 4 and 8-step adapters: one direction, one strength profile and one number per step count keep 88%, 99% and 106% of the gain; the 1-step adapter 60% | 100 captions | 14 |
| The other four methods' 4-step direction at 2 and 8 steps: 95% to 111% of the gain on LCM-LoRA and TCD, 58% to 81% on PCM and Hyper-SD | 500 captions | 14 |
| A constant costs nothing in convolutions, feed-forward layers and projections. Flash Diffusion's loss is in cross-attention value layers; a second constant for the start token cuts it from 0.77 to 0.35 points and removes LCM-LoRA's | 100 captions | 15 |
| On four fine-tunes of SD 1.5, with nothing re-fitted: rank 1 keeps 91% to 103% of the gain; base-model constants 91% to 108% on three of them and 68% to 93% on an anime model (83% to 100% with the second constant); base-model trained strengths keep 79% to 94% of theirs | 500 captions, 4 fine-tunes | 16 |
| On SD3 Medium the adapters add 1.9 to 4.1 PickScore points; rank 1 keeps 98% to 101% and one constant per layer 90% to 103%. On FLUX.1-dev the gain is 0.4 points at 8 steps, of which rank 1 keeps 90% and 71% and the constant 63% and 74% | 100 captions each | 17 |
| The gradients of a distribution-matching and an adversarial loss at the base weights agree with the shared direction at 0.33 and 0.30, and with the plain and consistency gradients at 0.50 to 0.72 | 400 photos | 18 |
| Read as "not worse by more than 0.1 points": two constants pass on four methods, one constant on three; Flash Diffusion fails. Against the base model with guidance at the same number of steps (twice the network evaluations) the adapters lead by 0.70 to 1.29 points | 5,000 captions, 3 seeds, read again | 19 |
| An adapter's bias alone (the mean of what it adds, per layer and step) keeps 97% to 101% of the gain on all five methods; the adapter without its bias keeps 0% to 12%, also with its mean re-measured until it settles, and 2% to 19% with the means read from 64 COCO captions (up to 27% in CLIP score), of which a constant that follows the caption holds about two points; sign-flipped, random and layer-shuffled constants stay below 8%. A bias averaged from the other four methods is 0.25 and 0.11 points above the host's own adapter on LCM-LoRA and TCD. A second noise seed on the first 200 captions gives 95% to 101% and 0% to 11% | 500 captions (the controls: 200); two seeds on 200 | 20 |
| YOSO, a sixth method not used to design the tests: 99% one direction per layer, agreement with the five 0.17 to 0.34, bias alone 96% to 100% of the gain, LoRA without its bias 1% to 3% | 200 captions | 21 |
| The base model with guidance and the best of three solvers (DDIM, DPM-Solver++, UniPC), cost counted in network evaluations: 2.1 to 2.7 points below the adapters at their cost of 4, 0.69 to 1.29 below at 8, level with LCM-LoRA and TCD at 16; only Hyper-SD is above it at 50. The bias alone keeps 86% to 106% of the lead at 8 (88% to 101% on the other 300 captions) | 200 captions; 300 more for the chosen settings | 22 |
| Read caption by caption: the top direction's losses do not come back with another seed (correlation 0.02 to 0.08); the constants' partly do (0.05 to 0.12) and are shared between methods. Captions that mention people are 0.07 to 0.18 points behind the others with one or two constants, on all five methods; two constants are still not below the full adapter there. The bias alone shows no such gap in PickScore (−0.03 [−0.07, +0.02]), and what it loses on a caption does not come back with a second seed (correlation −0.03 to +0.12) | 5,000 captions, 3 seeds, read again; the bias at 500 captions and one seed, and at 200 with two | 23 |
| The same split on three public style LoRAs (two of them in most runs): one fixed bias alone keeps 70% to 108% of the shift the LoRA gives every image (CLIP embeddings); a few-step adapter's keeps 96% to 100%. Without its bias a style LoRA keeps 17% to 38% with the bias read from COCO captions (28% and 19% at 25 guided steps, 38% and 26% without guidance, 29%, 26% and 17% on top of LCM-LoRA at 4 steps), a few-step adapter 3% to 12%; control constants −15% to +6%. With the mean over positions taken again for every image: pixel art 21% to 38%, Monet A 3% with guidance and 17% to 18% without, Monet B 8%; few-step adapters 3% to 10%; another noise seed scores −5% to +8%. By size a style LoRA is a fixed bias as much as a few-step adapter is (95% and 97% of what it adds, against 77% to 90%) | 50 captions, 3 style LoRAs, one seed; 200 and 500 captions for the few-step adapters | 24 |
| How varied the images are, from stored CLIP embeddings: between the three seeds of a caption, images with one constant per layer are 1.16 to 1.28 times as far apart as the full adapter's (two constants 1.08 to 1.14, the top direction 1.00 to 1.07); recall against the photos rises by 0.08 to 0.10 on four methods with either constant form, precision and density fall with one constant. The bias alone, which has one vector per step, is 1.01 to 1.09 times as far apart as the full adapter (two seeds) | 5,000 captions, 3 seeds, read again; the bias at 200 captions, 2 seeds | 25 |
| The agreement between methods against a null drawn from the base model's activations: two directions that follow a layer's output covariance agree at 0.16 to 0.21 on average (99th percentile 0.45 to 0.59), against 0.02 to 0.03 for random vectors. The rule written beforehand fails: only the three pairs among LCM-LoRA, TCD and PCM are above the 99th percentile in most heavy layers (77% to 94%; pairs with Hyper-SD 39% to 63%, with Flash Diffusion 14% to 36%). As a weighted mean over layers all ten pairs are above the null (4.4 to 32.6 standard deviations); three style LoRAs are below it (0.02 to 0.07). Signed cosine of the biases: +0.22 to +0.79 between methods (same sign in 87% to 99% of layers), −0.02 to +0.04 for a style LoRA against a method | Weights and base-model activations, 16 prompts; 10 method pairs, 18 pairs with style LoRAs | 26 |
| At the network's output, on the adapter's own sampling path: the bias (one vector per layer and step) explains 91% to 96% of the adapter's change of the output over the four steps and at least 87% at every step, on all five methods (rule: at least 70%); with its means from COCO captions the same, with the mean per image 93% to 98%. One constant per layer, the same at every step: 71% to 86%, and 45% to 64% at the first step; two constants 74% to 92%; the top direction 85% to 99%. A random direction: −8% to −3%. The adapter without its bias: 9% on LCM-LoRA, −8% to −58% on the other four. A fixed offset at the output itself: −2% | 100 captions, one seed, five methods; no image | 27 |
| The bias of the top direction, read and run at other step counts: at 2 steps it keeps 103% (LCM-LoRA), 98% (TCD) and 92% (Hyper-SD) of the gain (rule: at least 85% on three of four methods; PCM not run), at 8 steps 100%, 103% and 97%. On Hyper-SD's 1-step adapter 86%, 0.52 points below the full adapter (top direction 91%). The same bias averaged over the steps is 0.14 to 0.21 points above the full adapter at 8 steps on LCM-LoRA and Hyper-SD. The top direction without its bias: −8% to +4% | 200 captions, one seed (100 at 1 step); three methods | 28 |
| LCM-LoRA and PCM at 4 steps with guidance 1.5 and 2 (8 network evaluations): the bias read in that setting keeps 100%, 100%, 106% and 122% of the adapter's gain over the base model in the same setting; the bias read without guidance keeps 92% to 101% there (cosine 0.98 to 0.99 between the two). The adapter without its bias: 2% and 8% (LCM-LoRA), 20% and 26% (PCM). With guidance the adapters score 0.18 to 0.75 points below themselves without it. Against the base model's best arm at 8 evaluations: LCM-LoRA +0.48 and −0.10, PCM +0.80 and +0.42 | 100 captions, one seed, two methods; not in the paper plan | 29 |
| The same arms, captions and seeds on the laptop and on the rented machine: PickScore differs by at most 0.003 points on 500 captions (25 arms, no interval excludes zero) and by at most 0.027 on four sets of 100 captions, SDXL and two fine-tunes among them (5 of 127 intervals exclude zero). The two machines' images of a caption have CLIP embeddings with a cosine of 0.99 or more; two noise seeds give 0.76 to 0.86 | Stored scores and embeddings of 127 arms; no image | 30 |

## Method

Each item says what is done and what is open.

### A. Universality

1. **Scale on SD 1.5.** Done at 5,000 COCO captions and three seeds, with PickScore, CLIP,
   CMMD, clean-FID and KID.
2. **Other base models.** Weights done on SDXL, SD3 Medium and FLUX.1-dev. Function done
   on SDXL for four methods (500 captions), on SD3 Medium for three and on FLUX.1-dev for
   three (100 captions each). Open: a FLUX.1-dev test at fewer steps, where the base model
   fails and the adapters have something to add; style-adapter controls on SD3 and FLUX.
   The December run covers FLUX.1-dev by its weights only (study 58): one RTX 4090
   cannot hold it for these tests.
3. **Location.** Done by ablation on four methods. Open: by block depth on a transformer.
4. **Step count.** Done for Hyper-SD's 1, 2, 4 and 8-step adapters, which share a
   starting point: one direction with one number per step count covers 2, 4 and 8 steps,
   and the 1-step adapter is a different change. The direction that independent methods
   share at 4 steps also serves at 2 and 8 steps on LCM-LoRA and TCD, and to 58% to 81% on
   PCM and Hyper-SD.
5. **Full fine-tunes.** Done for DMD2, LCM DreamShaper and 2-rectified flow.

### B. Mechanism

1. **Constant shift.** Done at 5,000 captions, with one constant per layer and with one
   per layer and step; by layer type at 100 captions. Flash Diffusion's exception is traced
   to the layers that read the prompt, where two constants are needed. The two-constant
   version is repeated on fresh captions (4,900), on SDXL and on the fine-tunes. Open: why
   a constant lowers FID below the full adapter's on three methods; the two constants on
   SD3 and FLUX.
2. **Where the direction comes from.** Done for four losses: the gradient at the base
   weights of a plain teacher-matching loss, of LCM's consistency loss, and of a
   distribution-matching and an adversarial loss with their second networks in the
   starting state. Open: why the adapters agree with each other (up to 0.76) more than
   with any of these gradients (0.30 to 0.44), and why the methods trained with
   distribution-matching and adversarial terms are not closer to those gradients.
3. **Guidance.** Done: the comparison with the guidance direction, and a guided baseline
   at 4 steps. Open: an adapter trained only to remove guidance.
4. **Relation to the time path.** Open. A constant per layer and step is close to what
   MTEO trains (per-layer time embeddings). Test whether the two are the same change.

### C. Use

1. **Train strengths only.** Pilot done with 1,112 strengths (per layer and step) and
   with 278 scales (per layer), on the adapters' direction and on the gradient direction,
   with the learning rate searched. Longer training done (2,000 captions, 4 epochs, 3
   seeds): the strengths stay at 21.02, 0.2 to 0.8 below the public adapters, and one
   strength per block is too few (20.10).
2. **Train the constant.** With the longer training a free vector per layer and step
   reaches 21.06 to 21.10, which is 0.04 to 0.08 above the 1,112 strengths. Plain gradient
   descent in place of Adam does worse (20.69 in the pilot). Open: a full distillation
   loss, which is the likely way to close the gap to the public adapters.
3. **Transfer.** Done on four fine-tunes of SD 1.5 and two of SDXL: rank 1, the constants
   and the adapter built from other methods carry over, and on SD 1.5 the trained
   strengths too. An anime fine-tune needs the second constant.

### Controls used throughout

- **Random directions** of the same size, for every truncation, swap and cosine.
- **Style adapters** on the same base model, to separate "distillation" from "LoRA".
- **Same-method references**: Hyper-SD at different step counts, and two PCM versions.
- **A starting-point check** on every new pair of adapters before calling it independent.
- **Held-out captions** for anything estimated from data, with paired bootstrap intervals.
  Three seeds in the 5,000-caption run, one elsewhere. From the December run on, COCO
  captions 5,000 to 9,999 are kept aside and used once, by study 45; whatever is fitted
  or trained, and the means of the bias, come from items 10,000 and later.
- **A guided baseline** (base model with guidance at the same step count).

## Order of work

The project is done by one person. What is left, by what it needs:

| Needs | Work |
|---|---|
| Reading | The eight readings in the [study guide](study-guide.md), then a revised literature review |
| The laptop | Done on 24 November: step count (A4), constant by layer type (B1), the free vector with plain gradient descent (C2), transfer to fine-tuned SD 1.5 models (C3) |
| A GPU | Done on 29 and 30 November on a rented machine with two RTX 4090 cards, 41 hours: FID on 5,000 captions with 3 seeds (A1); function tests on SD3 and FLUX (A2); gradients of adversarial and distribution-matching losses (B2); longer training runs (C1, C2); the repeats left for the laptop (two constants on fresh captions and on fine-tunes, the shared direction at 2 and 8 steps, transfer at 1,000 captions, more fine-tunes). What was run and how is in the [GPU plan](gpu-plan.md). Left: a FLUX.1-dev test at fewer steps; a full distillation loss for C1 and C2; B3 and B4 |
| A second GPU run | Prepared from 6 to 13 December and run from 14 to 19 December 2026 on two RTX 4090 cards (51 jobs, all finished; the results are in `results/study/` and are not written up here yet): the rest of the [paper plan](paper-plan.md) as studies 43 to 62 (held-out captions, guidance, GenEval, other scores, trained LoRAs and biases, the new studies 53 to 59: more guided samplers, a colour and tone null, guidance and timestep, the shared part of the bias, an exchange of the adapter's output between images, a pool of 29 unrelated LoRAs, image-level readings; and three optional studies, 60 to 62: full few-step students against their LoRA twins, teachers with a planted constant, the bias on fine-tuned checkpoints). FLUX.1-dev is covered by weights only: one RTX 4090 cannot hold it for these tests. Each result is read by the [analysis plan](../docs/ANALYSIS_PLAN.md); the queue and its order are in the [GPU plan](gpu-plan.md) |

## Timeline

Assumes the term ends in mid-January 2027.

| Dates | Work | Output | State |
|---|---|---|---|
| 16-22 Nov | One-page course proposal; results sections 5 to 13 | Proposal; results at 100 to 500 captions | Done |
| 23 Nov - 6 Dec | Laptop tests A4, B1, C2 and C3 (done on 24 November, results sections 14 to 16); GPU runs A1, A2, B2, C1 and C2 and the repeats (done on 29 and 30 November, results sections 7 to 18); first reading pass; laptop pilots of the paper plan (5 and 6 December, sections 19 to 30) | Results at scale; reading notes; revised literature review | Done |
| 7-20 Dec | Review of the results and the thresholds with the advisor; decide on a FLUX.1-dev test at fewer steps and on a full distillation loss for the strengths; prepare the second GPU run | Narrowed claim; plan for any further GPU run | Current. The analysis plan was agreed on 10 December (extended 12 to 14 December); studies 43 to 62 ran from 14 to 19 December and their results are not written up yet; FLUX.1-dev is covered by weights only in this run. The November thresholds stay proposed, not agreed |
| 21-27 Dec | B3 (guidance) and B4 (relation to the time path), if kept | Mechanism results | |
| 28 Dec - 12 Jan | Write the term report | Report and presentation | |
| Jan - Apr | Remaining GPU work; paper draft | Submission | |

**Decision point, 6 December.** The claim is reviewed with the advisor on what exists
then, which now includes the 5,000-caption run. What that run narrows: the constant per
layer is a claim about four of five methods, with Flash Diffusion needing a second
constant and still falling short; the transfer between methods is full on three hosts and
partial on two; and trained strengths do not reach the public adapters with the simple
loss used. What the second GPU run decides, and how, was fixed on 10 December in the
analysis plan: among other things, three outcomes that count against the main track,
and the verb the paper may use for the bias.

## Resources

- **Available:** an Apple M4 Pro laptop with 24 GB. Every result up to 24 November ran on
  it, one job at a time.
- **Used:** a rented machine with two RTX 4090 cards (24 GB each) for 41 hours on 29 and
  30 November, for the work listed under "A GPU" above. Any further GPU work needs the
  same again. For the experiments added to the second run after 9 December, estimates
  from the first run's speeds (good to a factor of 1.5, scoring included) are 14.6 GPU
  hours for what must run, 7.6 for what should, 4.5 for two optional jobs (a rank ladder
  and a text-embedding shift), about 7 for three more optional studies added on 13
  December, about 4.5 for the changes to existing jobs and about 3.5 for more GenEval
  seeds. Its downloads wait for the author's yes when the machine is rented.
- **Data:** MS-COCO 2014 validation captions and photos.
- **Software:** PyTorch, diffusers, clean-fid, and the code in `scripts/study/`. All
  models and adapters are public; Flash Diffusion's licence is non-commercial.

## Risks

| Risk | Likelihood | State and response |
|---|---|---|
| Results weaken on FID at 5,000 captions and several seeds | Tested | They did not weaken: the 500-caption differences repeat at 5,000 captions and three seeds. The two exceptions were already visible: Flash Diffusion with constants, and a 2-point FID rise for Hyper-SD at rank 1 |
| Samples are small | Medium | The main test now has 5,000 captions and three seeds; the other larger runs have 500 to 1,000 captions and one seed; SD3 Medium and FLUX.1-dev have 100. Intervals are reported |
| The thresholds for the 5,000-caption run were not fixed with the advisor beforehand | Happened | The values used were written down before any score was read and are stated with the results. The advisor can still change them, and the report will then say they were set afterwards. For the December run the rules were agreed beforehand, on 10 December, in the [analysis plan](../docs/ANALYSIS_PLAN.md) |
| The constant shift is already known under another name | High since 4 December | MTEO and ReSeed were read by an automated reader and do not report it for existing adapters. A search on 3 and 4 December found two papers of November 2026 that show the same form for other kinds of fine-tuning: RL post-training of diffusion transformers ([2611.26627](https://arxiv.org/abs/2611.26627)) and language-model LoRAs ([2611.32991](https://arxiv.org/abs/2611.32991)). Neither covers step distillation, compares methods in weights, or reads the constant off without training. What is left to this project, and the tests it now needs (necessity, other kinds of LoRA, the same read-off on RL adapters), are in the [paper plan](paper-plan.md) |
| The gradient result is what LoRA theory predicts | Medium | LoRA-GA and LoRA-One say a LoRA follows its first gradient. The new part is that different distillation losses share that direction: shown for four losses, two of them with their second network in its starting state |
| Agreement comes from shared training data, not from the task | Medium | Cannot be ruled out with public adapters. The gradient at the base weights uses no adapter and agrees with the shared direction at 0.44, which overlap in the adapters' training images cannot explain; the rest of the agreement could still come from data. Record each method's training data from its paper |
| The effect is mostly built-in guidance | Medium to high | Partly, at the first step. B3. A re-reading of section 7's scores on 4 December: the base model with guidance at 4 steps already reaches 57% to 79% of the adapters' gain, and measured against it one constant keeps 83% to 102% on four methods and 30% on Flash Diffusion. A stronger guided sampler and adapters that leave guidance to the sampler have not been tested (paper plan, experiments 1.2 to 1.4) |
| Results on SD 1.5 look dated | Medium | Weights on SDXL, SD3 and FLUX; function on SDXL and SD3 Medium. On FLUX.1-dev the function test was undecided and needs a setting with fewer steps |
| "LoRA ranks can be cut" is seen as known | High | It is known, including rank-1 resizes on model hubs. The claims are agreement, mechanism and use |
| No further GPU access | Unknown | The results of 29 and 30 November already cover the GPU items of the plan. The second run (studies 43 to 62) took place from 14 to 19 December, so the paper plan's tests, the held-out captions among them, no longer wait for a machine; a repeat or an addition would need a new rental |

## Expected outcomes

- **Minimum (term report):** the results in `docs/RESULTS.md`, which now include the runs
  at scale, and related work written from papers read in full.
- **Target (conference paper):** FID at scale with seeds (done), function tests on a
  transformer model (done on SD3 Medium, undecided on FLUX.1-dev), the gradient direction
  under other losses (done), and trained strengths that close the gap to the public
  adapters (not reached: 0.2 to 0.8 points remain). Candidate venues are ICCV 2027 and
  NeurIPS 2027; neither
  has announced its deadline (dates checked on 24 November are in the
  [folder README](README.md)).

## Related work

Covered at length in the [literature review](../docs/LITERATURE_REVIEW.md). None of these
had been read in full by the author on 24 November; the reading plan is in the
[study guide](study-guide.md).

- **WaDi** ([2603.08258](https://arxiv.org/abs/2603.08258)) compares fully distilled
  checkpoints with their teachers; no adapters, no cross-method comparison.
- **MTEO** ([2603.22375](https://arxiv.org/abs/2603.22375)) trains per-layer time
  embeddings for few-step sampling on a frozen model, which a per-layer constant may
  explain.
- **ReSeed** ([2610.37110](https://arxiv.org/abs/2610.37110)) adds a constant bias per
  block to a distilled student, for diversity and not for acceleration.
- **LoRA-GA** ([2407.05000](https://arxiv.org/abs/2407.05000)) and **LoRA-One**
  ([2502.01235](https://arxiv.org/abs/2502.01235)): a LoRA follows the top directions of
  its first gradient. Language models, one task at a time.
- **The Universal Weight Subspace Hypothesis**
  ([2512.05117](https://arxiv.org/abs/2512.05117)) claims shared subspaces across style
  adapters. In our data, style adapters do not share output directions.
- **Intruder dimensions** ([2410.21228](https://arxiv.org/abs/2410.21228)): LoRA adds new
  dominant directions. Ours are new in this sense, and still agree across methods.
- **CASA** ([2605.01929](https://arxiv.org/abs/2605.01929)) studies why style adapters
  fail on step-distilled video models, from singular-value spectra.
- **BitFit** ([2106.10199](https://arxiv.org/abs/2106.10199)) and **DiffFit**
  ([2304.06648](https://arxiv.org/abs/2304.06648)) tune bias terms only, for adaptation
  to new data.

Searches on 15, 16, 19 and 21 November found no paper that compares acceleration adapters
across methods or reduces them to a per-layer constant. Rank-1 versions of such adapters
circulate on model hubs without measurement. That is a handful of searches, not proof.

A wider search on 3 and 4 December again found none for acceleration adapters. It did find
the same kind of claim for two other kinds of fine-tuning:

- **RL post-training is activation steering** ([2611.26627](https://arxiv.org/abs/2611.26627),
  19 November 2026): fitted, prompt-independent vectors recover 90% to 96% of the gain of
  RL-tuned diffusion transformers; its vectors that need no training recover 12% to 79%.
- **On Potentiality and Actuality of Foundation Models**
  ([2611.32991](https://arxiv.org/abs/2611.32991), 24 November 2026): in language models,
  the part of a LoRA's output shared by all inputs keeps 85% of its gain.

Both are in section 11 of the literature review.

## Update of 13 December

- **The evaluation is agreed.** The [analysis plan](../docs/ANALYSIS_PLAN.md) was agreed
  with the advisor on 10 December 2026: PickScore per caption against the full adapter,
  a 95% bootstrap interval over captions, a margin of 0.1 points that decides and 0.2 as
  a sensitivity reading, the two-constant form as the form tested, and a rule that holds
  on at least four of five methods. COCO captions 5,000 to 9,999 are used once, by study
  45. Its section "Added on 12 December 2026" gives the rules of the newer studies, reads
  the necessity rule on means from COCO items 10,000 to 10,063 (the stricter reading),
  adds secondary readings (the bias alone on held-out captions, on non-photo prompts and
  on GenEval with pass@k), and says how `s52_rules.py` prints the verdict. The November
  thresholds stay proposed, not agreed.
- **Decisions of 10 December.** The non-photo prompts are 800 of the HPS v2 benchmark
  (anime, concept art, paintings). Two subject LoRAs, a dog and a backpack from the
  DreamBooth dataset, are trained by study 51 for study 24. LCM-LoRA and Hyper-SD get a
  second seed on the held-out captions. FLUX.1-dev is covered by weights only.
- **New studies, run from 14 to 19 December:** 53 (more guided samplers and schedules
  at equal cost), 54 (a colour, tone and sharpness null), 55 (guidance, timestep and
  trajectory; corrections outside the layers; a shift of the text embedding), 56 (the
  part of the bias shared with the other methods), 57 (the adapter's output exchanged
  between images), 58 (29 unrelated public LoRAs as the reference for agreement; four
  more few-step groups; WaDi's statistics), 59 (image-level readings). Several earlier
  studies were extended. Their results are not written up here yet.
- **Three optional studies, run in the same run:** 60 (two fully fine-tuned 4-step SDXL
  students against their LoRA twins: is a full few-step student its mean shift too?),
  61 (LoRAs distilled from teachers with a planted constant, and from one whose change
  has no mean: the split calibrated on a known answer), 62 (the base model's bias on two
  fine-tuned checkpoints). Their rules are in the analysis plan's section "Added on 13
  December 2026", committed before the run.

## Update of 5 December

- The results table has twelve more rows (results sections 19 to 30): the main test read
  against a margin and against the base model with guidance, the bias alone and the
  adapter without it, a sixth method, the base model with guidance and better solvers at
  equal cost, the scores read caption by caption, the same split on style LoRAs, how
  varied the images of each form are, the agreement between methods against a null
  drawn from the activations, the reduced forms compared with the adapter at the
  network's output, the bias at 1, 2 and 8 steps, two adapters run with guidance, and
  a check that the laptop and the rented machine give the same scores. They come from
  the laptop runs of the [paper plan](paper-plan.md), which were stopped on 6 December;
  the rest of that plan is left for a rented GPU. Its scripts were written by 9
  December; they have no results yet.
- The hypotheses, the plan and the timeline below are those of 30 November and are not
  rewritten here. The plan for what follows is the paper plan.

## Update of 30 November

- Every status, table and plan item carries the results of the GPU runs of 29 and 30
  November (results sections 7 to 18). The hypotheses and the plan's structure are those
  of 24 November.
- "What would end the main claim" now says what the 5,000-caption run showed, and that the
  thresholds were proposed before the run and not agreed in time.

## Changes from the third version

- The hypotheses are renamed H1 to H4, to match the one-page proposal.
- Every hypothesis and plan item carries its state after sections 5 to 16 of the results.
- The origin of the direction is answered differently from the plan. The third version
  proposed to predict the constant from the base model's activations on a 50-step and a
  4-step path. That was not tried; the loss gradient at the base weights was used.
- The project is individual. The timeline is rewritten from 24 November.

## Changes from the second version

- The prerequisite and the main hypothesis of the second version were tested and held at
  small scale, so the plan moves on to explaining and using the result.
- Two questions are added: mechanism and use.
- The adapter set grew from one to nine, with three style adapters as controls.

## Relation to the original course proposal

The original proposal asked whether an LLM could find and edit the denoiser weights behind
a few-step failure. That was tested first. The LLM agents rediscovered published sampler
corrections and a blind search matched them, so the advisor's doubt was justified. This
proposal keeps the weight-space question and drops the LLM. That experiment's write-up,
code and results were removed from the repository on 24 November 2026 and remain in its
git history.
