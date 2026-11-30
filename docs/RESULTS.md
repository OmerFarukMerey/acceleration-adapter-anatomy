# Study results: what acceleration adapters have in common

Results for the [project proposal](../research_ideas/proposal.md). Everything up to 24
November ran on one laptop (Apple M4 Pro, 24 GB). The first study, of 15 and 16 November
2026, compares nine public
few-step adapters for Stable Diffusion 1.5 in weight space and in function (sections 1 to
4). Sections 5 to 13 were added from 19 to 21 November: other base models, fully fine-tuned models,
image-quality metrics on COCO captions, a small training pilot, the function test on SDXL,
an ablation by block and layer type, a transfer test on held-out captions and the direction
read from two loss gradients. Sections 14 to 16 were added on 24 November: step counts, the
constant by layer type, and fine-tuned versions of the base model.

On 29 and 30 November the larger runs were made on a rented machine with two RTX 4090
cards, 41 hours in all. They are reported where they belong: a subsection "at larger
scale" in sections 7, 8, 9, 11, 14 and 16, and two new sections, 17 (SD3 Medium and
FLUX.1-dev in function) and 18 (two more losses). Findings 19 to 25 summarise them.

## Findings

1. **Every acceleration adapter is close to one direction per layer.** The strongest of
   64 directions holds 93% to 98% of each adapter's energy. Keeping only that one keeps
   the full adapter's prompt alignment in all five methods tested.
2. **Independent methods partly agree on the direction.** The cosine between two
   methods' top output directions is 0.29 to 0.76. Random directions give 0.02 to 0.03.
3. **The agreement is specific to acceleration.** Style adapters agree with the
   acceleration adapters at 0.02 to 0.07, and with each other at 0.02 to 0.03.
4. **The agreement is not inherited.** Adapters from different methods did not start from
   the same point.
5. **A borrowed direction works once re-scaled.** The direction that the other methods
   agree on, with one global scale factor, gives the host adapter's prompt alignment on
   three of four hosts.
6. **The direction acts almost like a constant.** One fixed vector added to each layer's
   output, the same for every prompt, position and step, keeps prompt alignment within
   0.003 of the full adapter on four of five methods.
7. **It is partly built-in guidance.** The adapters' effect on the network output lines
   up with the guidance direction at the first step and less at later steps.

8. **The agreement holds on three other base models.** Independent methods agree at
   0.14 to 0.68 on SDXL (8 methods), 0.15 to 0.30 on SD3 Medium and 0.20 to 0.49 on
   FLUX.1-dev. Controls stay at or below 0.10, 0.013 and 0.023.
9. **Rank 1 is a property of the LoRA, the direction is not.** Fully fine-tuned few-step
   models spread their change over many directions (top direction 4% to 14% of the
   energy), yet their top direction agrees with the adapters' at 0.12 to 0.38, against
   0.02 to 0.04 for style adapters.
10. **Quality metrics agree with the earlier picture (500 COCO captions).** On four of
    five methods, rank 1 costs at most 0.05 PickScore points and one constant per layer at
    most 0.15, against 2.8 to 3.4 points for removing the adapter; FID and CMMD do not get
    worse. Flash Diffusion loses 0.7 points with constants; finding 17 says why.
11. **A strength per layer can be trained from scratch (pilot).** With the base model
    frozen and the shared direction fixed, 1,112 trained numbers move PickScore from 18.77
    to 21.08 in 4 steps. A random direction with the same budget reaches 19.70. A free
    vector with 1.26 million numbers reaches 20.97 to 21.03: no better, with a thousand
    times more trained numbers.

12. **Rank 1 and the constant also work on SDXL.** For LCM, TCD, Hyper-SD and DMD2 on 100
    captions, one fixed vector per layer stays within 0.15 PickScore points of the full
    adapter, against 3.5 to 4.9 for removing it.

13. **The acceleration sits in the up blocks.** Removing them loses 81% to 98% of the
    adapter's PickScore gain in all four methods tested; keeping only them loses at most
    0.32 points. Convolutions matter most among layer types.

14. **An adapter built from the other methods works on held-out captions.** Direction and
    strength come from the other four methods, with one scale factor chosen on separate
    prompts. On 100 COCO captions it is within 0.1 PickScore points of the host's own
    adapter, or above it, for LCM-LoRA, TCD and Flash Diffusion, and keeps about 70% of the
    gain for PCM and Hyper-SD. A random direction at the same strength does nothing.

15. **A plain few-step loss points along the shared direction.** At the base weights, the
    gradient of a simple teacher-matching loss agrees with the direction the five methods
    share at 0.44, against 0.03 for random directions and 0.04 to 0.06 for style adapters.
    With strengths trained on this gradient direction PickScore reaches 20.95, against
    21.08 on the adapters' direction, so the recipe of finding 11 needs no existing adapter.
    The gradient of LCM's own consistency loss points the same way (0.67 with the plain
    loss's gradient, 0.40 with the shared direction).

16. **Hyper-SD's 2, 4 and 8-step adapters are one change at different strengths.** One
    direction per layer, one profile of strengths over the layers and one number per step
    count keep 88%, 99% and 106% of the full adapter's PickScore gain. The 1-step adapter
    is a different change (60%).

17. **Convolutions take a constant at no cost; the exception is where the layer reads the
    prompt.** Flash Diffusion's loss with constants sits in the value layers of
    cross-attention. Attention gives about 80% of its weight to the start token, which is
    the same for every prompt, and that token's coefficient is 2.5 to 15 times the mean
    over all 77 tokens that the constant used. With one constant for the start token and
    one for the other tokens, still the same for every prompt, Flash Diffusion keeps 90% of
    its gain instead of 79% and the other four methods keep 100% to 103%.

18. **The reduced forms carry over to fine-tuned models.** On DreamShaper 8 and Realistic
    Vision 5.1, with nothing re-fitted: rank 1 is within 0.10 PickScore points of the full
    adapter on four methods, constants fitted on the base model keep 90% to 110% of the
    adapter's gain, and strengths trained on the base model keep 77% to 91% of theirs.

From the larger runs of 29 and 30 November:

19. **At 5,000 captions and three seeds, findings 10 and 17 hold.** Rank 1 keeps 95% to
    101% of the full adapter's PickScore gain on all five methods; FID stays within 1.7
    points on four and rises by 2.0 on Hyper-SD. One constant per layer keeps 96% to 101%
    on four methods, with FID 0.5 to 5.8 points lower than the full adapter's, and 80% on
    Flash Diffusion. Two constants keep 102% to 105% on four methods and 89% on Flash
    Diffusion, also on the 4,900 captions that played no part in designing them. Seeds
    differ by at most 0.03 PickScore points and 0.6 FID points.
20. **Longer training does not close the gap, and the free vector edges ahead.** With
    2,000 captions, 4 epochs and three seeds the 1,112 strengths reach 21.02 (20.99 at the
    pilot's size), a random direction 19.92 and the loss-gradient direction 20.91. The free
    vector with 1.26 million numbers reaches 21.10, which is 0.08 higher [0.04, 0.12]. The
    public adapters score 21.21 to 21.79. One strength per block (36 numbers) reaches 20.10.
21. **The transfer result holds at 1,000 captions and at other step counts.** The adapter
    built from the other four methods keeps 103% and 105% of the host's gain on LCM-LoRA
    and TCD, 93% on Flash Diffusion, 78% on PCM and 71% on Hyper-SD. Built from 4-step
    adapters and run at 2 and 8 steps, it keeps 95% to 111% on LCM-LoRA and TCD and 58% to
    81% on PCM and Hyper-SD.
22. **The reduced forms carry over to four fine-tunes of SD 1.5 and two of SDXL.** Rank 1
    keeps 91% to 103% of the gain on every SD 1.5 fine-tune. Constants fitted on the base
    model keep 91% to 108% on three of them and 68% to 93% on the anime model Counterfeit
    V2.5, where the second constant brings four methods back to 91% to 100%. On SDXL (500
    captions) rank 1 and the constant are within 0.14 points of the full adapter, and the
    base model's constants work on Juggernaut XL v9 and Animagine XL 3.1.
23. **Rank 1 and the constant work in function on SD3 Medium.** On 100 captions the three
    adapters add 1.9 to 4.1 PickScore points; rank 1 keeps 98% to 101% and one constant per
    layer 90% to 103%. Flash Diffusion is no exception there (98%).
24. **On FLUX.1-dev the test has too little room to decide.** At 8 steps the base model
    without an adapter is only 0.4 points below the adapters. Of that gain rank 1 keeps
    90% (Hyper-SD) and 71% (Turbo-Alpha), one constant per layer 63% and 74%.
25. **A distribution-matching loss and an adversarial loss point the same way.** Their
    gradients at the base weights agree with the shared direction at 0.33 and 0.30
    (random 0.03, style adapters 0.03 to 0.05) and with the gradients of finding 15 at
    0.50 to 0.72. The methods trained with these losses are not closer to them than
    LCM-LoRA and TCD are.

## How far to trust this

- **Sample sizes differ by section.** Sections 1 to 4 use 16 prompts and one seed, with no
  intervals. Sections 10, 12, 13 and 15 use 50 to 400 COCO captions and one seed. The
  larger runs use 5,000 captions and three seeds (section 7), 1,000 (section 11), 500
  (sections 8, 9, 14, 16), 200 (SDXL fine-tunes) and 100 (section 17). Only section 7 has
  more than one sampling seed.
- **The thresholds were not fixed with the advisor before the 5,000-caption run.** The
  proposal asked for that. The values used in section 7 were proposed on 29 November,
  before any score of the run was read, and are still to be confirmed.
- **FID is against 5,000 photos.** Section 7 at scale scores each seed against the 5,000
  real photos of its captions. Published numbers often use 30,000 images and other
  reference sets, so the FID values compare within the table. The 500-caption FID of the
  first table is biased upward and only its differences mean anything.
- **Function was tested on four base models, unevenly.** SD 1.5 (5,000 captions), SDXL
  (500), SD3 Medium (100) and FLUX.1-dev (100). The FLUX.1-dev test has little room: at 8
  steps the base model is 0.4 points below the adapters, so it decides nothing.
- **Training uses one simple loss.** The longer runs have 2,000 training captions, 4
  epochs, three orders of the training captions and 500 evaluation captions. The teacher
  is still guided 20-step sampling of the base model. Learning rates come from a short
  search on the training loss, and that search changed one conclusion of the pilot
  (section 8); the longer runs changed it again, by 0.08 points.
- **The gradient direction was taken for four losses,** two of them with definitions of
  our own. The distribution-matching and adversarial losses of section 18 need a second
  network, and each was put in its starting state. This is not those methods' training.
- **Scale factors were chosen on the test prompts.** Finding 5 picks the best of 7 or 8
  factors on the same 16 prompts, which flatters it. Section 11 repeats the test with the
  factor chosen on the development prompts and the score taken on COCO captions.
- **One test was designed after seeing its data.** The start-token split of section 15
  was thought of after the first results on the same 100 captions. Nothing was fitted on
  those captions. Section 7 at scale repeats it on 4,900 other captions, with the same
  result.
- **Fine-tunes.** Section 16 has four SD 1.5 fine-tunes that differ from the base model (a
  fifth, Openjourney v4, is nearly the base model in the layers compared) and section 9
  has two SDXL fine-tunes, each with one seed. PickScore favours some of their styles, so
  scores compare within a model.
- **Shared training data is not ruled out.** The methods are independent in starting
  point, but all were trained from the same base model, possibly on overlapping images.
- **The baseline has no guidance.** "None" is the base model at 4 steps without
  guidance, so an adapter's measured effect mixes step-skipping and built-in guidance.

## Setup

| Adapter | Source | Method family | Layers | Rank | Sampler used |
|---|---|---|---:|---:|---|
| LCM-LoRA | `latent-consistency/lcm-lora-sdv1-5` | Consistency | 278 | 64 | LCM |
| TCD | `h1t/TCD-SD15-LoRA` | Trajectory consistency | 278 | 64 | TCD |
| PCM (4-step) | `wangfuyun/PCM_Weights` | Phased consistency, adversarial | 278 | 64 | DDIM, trailing |
| PCM (LCM-like) | `wangfuyun/PCM_Weights` | Phased consistency, adversarial | 278 | 64 | weights only |
| Hyper-SD 1, 2, 4, 8-step | `ByteDance/Hyper-SD` | Segmented consistency, adversarial, preference | 278 | 64 | DDIM, trailing (4-step) |
| Flash Diffusion | `jasperai/flash-sd` | Distribution matching, adversarial | 128 | 128 | LCM |
| Style: Monet A | `neonforestmist/sd15-monet-lora` | Style (control) | 192 | 32 | weights only |
| Style: Monet B | `J-YOON/lora-monet-sd1.5` | Style (control) | 192 | 8 | weights only |
| Style: pixel art | `artificialguybr/pixelartredmond-1-5v-pixel-art-loras-for-sd-1-5` | Style (control) | 192 | 32 | weights only |

Flash Diffusion and the style adapters change attention layers only, so comparisons with
them cover those layers. Exact file names and revisions are in
`scripts/study/adapters.py`.

**Sampling.** 4 steps, no guidance, 16 prompts from the development split, one seed.

**Measures.**

- **Recovery:** 1 minus the LPIPS distance to the full adapter's same-seed image, divided
  by the distance of the base model with no adapter. 1 means identical to the full
  adapter, 0 means no better than no adapter.
- **CLIP:** similarity between the image and its prompt.
- **Agreement:** absolute cosine between two adapters' top output directions in a layer,
  averaged over shared layers and weighted by energy.

## 1. Each adapter is one direction per layer

| Adapter | Energy in top direction | Energy in decoder | Energy in time layers | Size of change |
|---|---:|---:|---:|---:|
| LCM-LoRA | 94% | 82% | 1% | 1.8 |
| TCD | 98% | 89% | 1% | 2.7 |
| PCM (4-step) | 97% | 94% | 19% | 5.6 |
| PCM (LCM-like) | 98% | 93% | 1% | 5.9 |
| Hyper-SD 1-step | 96% | 87% | 2% | 9.0 |
| Hyper-SD 2-step | 96% | 82% | 2% | 7.2 |
| Hyper-SD 4-step | 96% | 81% | 2% | 6.8 |
| Hyper-SD 8-step | 95% | 80% | 2% | 6.5 |
| Flash Diffusion | 93% | 93% | none | 7.1 |
| Style adapters (3) | 90% to 95% | 62% to 65% | none | 14 to 47 |

"Size of change" is the Frobenius norm of the whole adapter.

Function, per method, with its own sampler:

| Host adapter | CLIP: no adapter | Top direction only | All but the top direction | Random direction | Full adapter |
|---|---:|---|---|---|---:|
| LCM-LoRA | 0.218 | 0.87 / 0.321 | 0.01 / 0.217 | 0.00 / 0.219 | 0.320 |
| TCD | 0.260 | 0.93 / 0.328 | 0.03 / 0.263 | 0.00 / 0.260 | 0.330 |
| PCM | 0.272 | 0.83 / 0.325 | 0.11 / 0.286 | 0.01 / 0.272 | 0.322 |
| Hyper-SD 4-step | 0.272 | 0.62 / 0.316 | 0.10 / 0.292 | 0.00 / 0.273 | 0.322 |
| Flash Diffusion | 0.218 | 0.79 / 0.337 | 0.01 / 0.219 | 0.00 / 0.219 | 0.335 |

Cells with two numbers are recovery / CLIP.

- **The decoder holds most of the energy in every adapter,** 80% to 94%. The ablation
  below, measured by recovery, was run only on LCM-LoRA. Section 10 repeats it on four
  methods with PickScore.
- **PCM is the exception on time layers,** with 19% of its energy there.
- **Hyper-SD is the weakest case for rank 1.** Its top direction keeps prompt alignment
  but only 0.62 of the image.
- **Style adapters are also concentrated,** so concentration alone does not mark an
  adapter as an acceleration adapter. Agreement does.

For reference, the base model scores 0.336 on CLIP at 50 steps with guidance and 0.321 at
4 steps with guidance.

**Location, LCM-LoRA only** (pilot of 10 November). Recovery when one part is kept alone
and when it is removed:

| Part kept alone | Recovery | | Layer type | Energy share | Kept alone | Removed |
|---|---:|---|---|---:|---:|---:|
| Decoder (up) blocks | 0.75 | | ResNet convolutions | 40% | 0.15 | 0.39 |
| Encoder (down) blocks | 0.01 | | Feed-forward | 38% | 0.04 | 0.59 |
| Middle block | 0.00 | | Attention projections | 7% | 0.04 | 0.76 |
| | | | Self-attention | 7% | 0.02 | 0.82 |
| | | | Cross-attention | 6% | 0.02 | 0.75 |
| | | | Time-embedding projections | 1% | 0.00 | 0.94 |

No single layer type is enough alone; the decoder alone is most of it.

## 2. Independent methods agree on the direction

![Pairwise agreement of top output directions between twelve adapters](../results/study/s1_agreement.png)

| Pairs compared | Output-side agreement | Input-side agreement | Cosine of whole changes |
|---|---:|---:|---:|
| Two independent acceleration methods (10 pairs) | 0.29 to 0.76 | 0.33 to 0.69 | +0.13 to +0.48 |
| Hyper-SD at different step counts (6 pairs) | 0.85 to 0.99 | 0.93 to 1.00 | +0.80 to +0.99 |
| Acceleration against style (15 pairs) | 0.02 to 0.07 | 0.09 to 0.30 | -0.00 to +0.01 |
| Style against style (3 pairs) | 0.02 to 0.03 | 0.14 to 0.43 | -0.00 to +0.01 |
| Random directions | 0.02 to 0.03 | | 0 |
| Same pair, layers of equal shape mismatched | 0.02 to 0.04 | | |

The independent methods are LCM-LoRA, TCD, PCM, Hyper-SD 4-step and Flash Diffusion.

- **The closest pair is LCM-LoRA and TCD** (0.76), both consistency methods. **The
  furthest is Hyper-SD and Flash Diffusion** (0.29). Agreement falls as the training
  objectives differ more, and stays more than ten times the random value.
- **The sign agrees too.** In 90% to 100% of layers, two acceleration adapters push in
  the same direction and not the opposite one. For pairs involving a style adapter it is
  38% to 64%, around chance.
- **Agreement is even across the network.** For LCM-LoRA and TCD it is 0.72 to 0.78 in
  every block group and 0.72 to 0.86 in every layer type.
- **The input side is partly generic.** Style adapters agree with everything at 0.09 to
  0.43 on the input side. All adapters seem to read from similar input directions; only
  acceleration adapters write to similar output directions.
- **Two Monet adapters do not agree** (0.03), although they learned the same style.

### Not inherited from a shared starting point

LoRA training starts from a random input-side matrix, and training barely moves the weak
directions. If two adapters shared a starting matrix, their weak input directions would
span the same subspace.

| Pairs | Overlap of weak input subspaces | Value for unrelated subspaces |
|---|---:|---:|
| Different methods (all 29 pairs) | 0.069 (0.198 with Flash) | 0.069 (0.197 with Flash) |
| Hyper-SD step counts | 0.98 to 1.00 | 0.069 |
| PCM versions | 0.96 | 0.069 |

Different methods match the unrelated value to three decimals. The Hyper-SD family and
the two PCM adapters do share a starting point, so they are same-method references, not
independent evidence.

### New directions, not the base model's own

The top directions lie mostly outside the base weight's dominant directions. Their share
in the strongest tenth of the base weight's singular directions is 0.14 to 0.19 on the
output side, where an unrelated direction would give 0.10. Their largest cosine with any
single base direction is 0.15 to 0.18. They are "intruder" directions in the sense of
Shuttleworth et al., and they still agree across methods.

## 3. Borrowed directions work once re-scaled

**Swap at the host's strength.** Each host's top direction is replaced, layer by layer,
with another method's. "Consensus" is the direction the other four methods agree on.
Cells are recovery / CLIP.

| Host | No adapter | From LCM | From TCD | From PCM | From Hyper-SD | From Flash | Consensus | Own |
|---|---:|---|---|---|---|---|---|---|
| LCM-LoRA | 0.218 | | 0.37 / 0.292 | 0.11 / 0.257 | 0.09 / 0.249 | 0.01 / 0.220 | 0.35 / 0.296 | 0.87 / 0.321 |
| TCD | 0.260 | 0.40 / 0.299 | | 0.37 / 0.324 | 0.31 / 0.319 | 0.09 / 0.274 | 0.60 / 0.326 | 0.93 / 0.328 |
| PCM | 0.272 | 0.17 / 0.263 | 0.31 / 0.286 | | 0.47 / 0.310 | 0.19 / 0.306 | 0.27 / 0.279 | 0.83 / 0.325 |
| Hyper-SD 4-step | 0.272 | 0.18 / 0.261 | 0.34 / 0.304 | 0.42 / 0.323 | | 0.14 / 0.306 | 0.30 / 0.296 | 0.62 / 0.316 |
| Flash Diffusion | 0.218 | 0.15 / 0.238 | 0.16 / 0.279 | 0.17 / 0.288 | 0.10 / 0.245 | | 0.14 / 0.266 | 0.79 / 0.337 |

A straight swap transfers only part of the effect. The images show why: they move the
right way, toward sharp and on-prompt, but by the wrong amount, over-contrasted or soft.

![TCD host. Columns: no adapter, random direction, all but the top direction, top direction, consensus, from LCM, from PCM, from Hyper-SD, from Flash, full adapter](../results/study/s2_function_tcd.png)

*TCD as host. Columns: no adapter, random direction, all but the top direction, top
direction, consensus of the other methods, direction from LCM, from PCM, from Hyper-SD,
from Flash, full adapter.*

**With one global scale factor.** The consensus direction is installed at the host's
per-layer strength times one number.

| Host | Full adapter CLIP | Best CLIP with consensus | At factor | Best recovery | At factor |
|---|---:|---:|---:|---:|---:|
| LCM-LoRA | 0.320 | 0.309 | 1.4 | 0.51 | 1.4 |
| TCD | 0.330 | 0.330 | 0.5 | 0.71 | 0.85 |
| PCM | 0.322 | 0.329 | 0.25 | 0.51 | 0.25 |
| Hyper-SD 4-step | 0.322 | 0.333 | 0.25 | 0.52 | 0.35 |

A random direction gives no recovery at any factor tried. So a direction built only from
*other* methods, plus one number, restores prompt alignment on three of four hosts and
comes within 0.011 on LCM-LoRA. Recovery of 0.5 to 0.7 means the images are sharp and
on-prompt but not the host's images. The factor was chosen on the same 16 prompts.

## 4. What the direction does

### Nearly a constant per layer

A rank-1 change adds `s · u · (v · x)` to a layer's output. If the coefficient `v · x`
hardly varies, this is a constant vector. Its per-step mean explains 72% to 90% of its
mean square (87% to 90% for the four adapters that change every layer type).

The coefficient was then replaced, in steps, by something simpler. Constants were
estimated on 8 prompts. Cells are recovery / CLIP on all 16 prompts.

| Host | Top direction (rank 1) | Coefficient averaged over positions | One constant per layer and step | One constant per layer | Full adapter CLIP |
|---|---|---|---|---|---:|
| LCM-LoRA | 0.87 / 0.321 | 0.71 / 0.312 | 0.67 / 0.310 | 0.57 / 0.317 | 0.320 |
| TCD | 0.93 / 0.328 | 0.85 / 0.323 | 0.86 / 0.320 | 0.63 / 0.330 | 0.330 |
| PCM | 0.83 / 0.325 | 0.77 / 0.323 | 0.78 / 0.325 | 0.53 / 0.325 | 0.322 |
| Hyper-SD 4-step | 0.62 / 0.316 | 0.54 / 0.313 | 0.55 / 0.308 | 0.47 / 0.319 | 0.322 |
| Flash Diffusion | 0.79 / 0.337 | 0.27 / 0.283 | 0.58 / 0.317 | 0.57 / 0.313 | 0.335 |

![TCD host. Columns: no adapter, one constant per layer, one constant per layer and step, coefficient averaged over positions, top direction, full adapter](../results/study/s3_mechanism_tcd.png)

*TCD as host. Columns: no adapter, one constant per layer, one constant per layer and
step, coefficient averaged over positions, top direction, full adapter.*

- **A fixed vector per layer gives sharp, on-prompt images.** It ignores the prompt, the
  position in the image and the step. Prompt alignment is within 0.003 of the full
  adapter for four methods and 0.022 lower for Flash Diffusion.
- **It generalises across prompts.** On the 8 prompts not used to estimate the
  constants, recovery is within 0.02 of the value on all 16.
- **The step matters for closeness.** One constant per layer and step recovers 0.55 to
  0.86 of the full adapter's image; a single constant recovers 0.47 to 0.63.
- **One odd result.** For Flash Diffusion, averaging the coefficient over positions does
  worse than a constant. Section 15 traces it to the averages being computed while
  sampling: recorded from a clean run and played back, they do better than the constant.

This alone is not a way to get few-step sampling without distillation: the vectors and
constants were read out of trained adapters. Sections 8 and 12 train the strengths and take
the direction from the base model.

### Partly built-in guidance

On each adapter's own sampling path, the change it makes to the network output was
compared with the base model's guidance direction (prompted minus unprompted output).

| Host | Cosine with guidance, steps 1 to 4 | Same, with another prompt's guidance (step 1) | Share explained by guidance and rescaling, steps 1 to 4 |
|---|---|---:|---|
| LCM-LoRA | 0.43, 0.24, 0.22, 0.13 | 0.05 | 0.47, 0.37, 0.38, 0.33 |
| TCD | 0.50, 0.26, 0.11, 0.12 | 0.08 | 0.42, 0.29, 0.29, 0.34 |
| PCM | 0.61, 0.39, 0.20, 0.11 | 0.12 | 0.40, 0.20, 0.19, 0.47 |
| Hyper-SD 4-step | 0.45, 0.16, 0.18, 0.18 | 0.07 | 0.25, 0.08, 0.09, 0.16 |
| Flash Diffusion | 0.20, 0.17, 0.12, 0.10 | 0.05 | 0.61, 0.60, 0.54, 0.47 |

- **At the first step the adapters act like guidance for the right prompt.** Cosines of
  0.20 to 0.61, against 0.05 to 0.12 for another prompt's guidance.
- **Later steps are something else.** The cosine falls to 0.10 to 0.18 by the last step.
- **Guidance plus a rescaling of the prediction explains under half** of the effect for
  the four adapters that change every layer type, and about half for Flash Diffusion.

## 5. Other base models

Weights only, no image generation. Same measures as sections 1 and 2. The transformer
adapters store no LoRA alpha and are read at scale 1, which leaves directions and energy
shares unchanged.

![Agreement on four base models](../results/study/s8_models.png)

| Base model | Independent methods | Pairs | Agreement (range, mean) | Largest control |
|---|---|---:|---|---:|
| SD 1.5 | LCM, TCD, PCM, Hyper-SD, Flash | 10 | 0.29 to 0.76, 0.47 | 0.07 |
| SDXL | LCM, TCD, PCM, Hyper-SD, DMD2, Lightning, Flash, TDD | 28 | 0.14 to 0.68, 0.36 | 0.10 |
| SD3 Medium | Hyper-SD, PCM, Flash | 3 | 0.15 to 0.30, 0.25 | 0.013 |
| FLUX.1-dev | Hyper-SD, Turbo-Alpha, TDD | 3 | 0.20 to 0.49, 0.32 | 0.023 |

- **Controls.** SDXL: three style adapters (acceleration against style 0.02 to 0.10,
  style against style 0.03 to 0.05), random directions and mismatched layers of equal
  shape (0.01 to 0.05). SD3 and FLUX: random directions and mismatched layers only; no
  style adapters were included.
- **Concentration.** Top-direction energy is 0.90 to 0.98 for seven of eight SDXL methods
  (Flash 0.82), 0.84 to 0.99 on SD3, and 0.91 to 0.95 on FLUX except Turbo-Alpha at 0.37.
  SDXL style adapters: 0.82, 0.11 and 0.48.
- **Starting point.** For every independent pair the overlap of the weak input directions
  equals that of unrelated subspaces. Same-family pairs differ: Hyper-FLUX 8-step and
  16-step overlap at 0.97.
- **Same family.** Agreement is higher within a release family, for example Hyper-SDXL
  4-step against 8-step 0.995 and against 1-step 0.64, Lightning 4-step against 2-step
  0.83, TDD with and without the adversarial loss 0.89.
- **Highest and lowest SDXL pairs.** TCD and TDD 0.68; Lightning and Flash 0.14.

## 6. Fully fine-tuned few-step models

A LoRA can only make a low-rank change. Three fully fine-tuned SD 1.5-family students
were compared with their own base model on the 278 layers the adapters touch.

| Student | Method | Top-direction energy | Share of rank for 90% energy | Agreement with acceleration adapters | With style adapters |
|---|---|---:|---:|---|---|
| DMD2 (1 step) | distribution matching, adversarial | 0.071 | 0.22 | 0.16 to 0.38 | 0.02 to 0.04 |
| LCM DreamShaper v7 | consistency, DreamShaper 7 base | 0.137 | 0.19 | 0.16 to 0.34 | 0.02 to 0.04 |
| 2-Rectified Flow | reflow | 0.040 | 0.33 | 0.12 to 0.14 | 0.02 to 0.04 |

- **The full change is not rank 1.** Concentration in one direction comes from the LoRA
  form, or from what LoRA training keeps, not from few-step training as such.
- **The direction is still there.** The top direction of each full change agrees with
  the adapters' top direction well above the controls, although at most 0.7% of the full
  change's energy lies along it.
- **Students agree with each other less:** DMD2 and LCM 0.23, DMD2 and reflow 0.13,
  reflow and LCM 0.09.
- **Rectified flow is the weakest match**, which fits its different training target
  (straight paths, not consistency or distribution matching).

## 7. Image quality on COCO captions

500 captions from MS-COCO 2014 val, one seed each, 512 px, 4 steps without guidance.
PickScore is a learned human-preference score (higher is better). CMMD is the CLIP-MMD
distance to the real COCO photos, FID and KID (times 1000) are clean-fid against the same
photos (all lower is better). FID is biased upward at 500 images, so only differences
between rows mean anything. PickScore differences are against the same method's full
adapter, with paired bootstrap 95% intervals.

| Arm | CLIP | PickScore | CMMD | FID | KID |
|---|---:|---:|---:|---:|---:|
| Real COCO photos | 0.303 | 21.26 | | | |
| Base model, 25 steps, guidance 7.5 | 0.315 | 21.55 | 0.48 | 97.1 | 3.5 |
| Base model, 4 steps, guidance 7.5 | 0.308 | 20.43 | 0.87 | 110.4 | 8.5 |
| Base model, 4 steps, no adapter, DDIM | 0.249 | 18.71 | 2.39 | 190.2 | 73.5 |
| Base model, 4 steps, no adapter, LCM sampler | 0.204 | 17.85 | 3.59 | 260.6 | 145.2 |
| Base model, 4 steps, no adapter, TCD sampler | 0.236 | 18.28 | 2.83 | 208.1 | 85.2 |

| Method | Version | CLIP | PickScore | CMMD | FID | KID | PickScore minus full | Wins against full |
|---|---|---:|---:|---:|---:|---:|---|---:|
| LCM | full | 0.305 | 21.21 | 0.51 | 105.2 | 7.6 | | |
| | rank 1 | 0.305 | 21.19 | 0.51 | 105.6 | 7.6 | -0.02 [-0.05, +0.02] | 0.50 |
| | constant per layer and step | 0.301 | 21.01 | 0.50 | 105.8 | 7.7 | -0.20 [-0.26, -0.15] | 0.38 |
| | constant per layer | 0.302 | 21.06 | 0.44 | 102.0 | 4.8 | -0.15 [-0.22, -0.07] | 0.45 |
| TCD | full | 0.308 | 21.32 | 0.44 | 98.6 | 4.6 | | |
| | rank 1 | 0.308 | 21.30 | 0.44 | 99.4 | 5.0 | -0.02 [-0.05, +0.00] | 0.47 |
| | constant per layer and step | 0.306 | 21.21 | 0.42 | 99.7 | 5.3 | -0.11 [-0.15, -0.07] | 0.43 |
| | constant per layer | 0.304 | 21.28 | 0.39 | 98.1 | 2.7 | -0.04 [-0.10, +0.02] | 0.49 |
| PCM | full | 0.304 | 21.49 | 0.47 | 102.0 | 8.1 | | |
| | rank 1 | 0.306 | 21.52 | 0.46 | 99.9 | 6.6 | +0.03 [-0.01, +0.07] | 0.56 |
| | constant per layer and step | 0.303 | 21.40 | 0.46 | 100.2 | 6.9 | -0.09 [-0.13, -0.04] | 0.44 |
| | constant per layer | 0.304 | 21.47 | 0.42 | 97.4 | 4.4 | -0.01 [-0.08, +0.05] | 0.53 |
| Hyper-SD | full | 0.314 | 21.79 | 0.69 | 101.7 | 6.2 | | |
| | rank 1 | 0.311 | 21.74 | 0.66 | 102.7 | 7.5 | -0.05 [-0.09, -0.01] | 0.47 |
| | constant per layer and step | 0.307 | 21.61 | 0.66 | 104.1 | 8.4 | -0.17 [-0.22, -0.12] | 0.40 |
| | constant per layer | 0.311 | 21.74 | 0.60 | 101.5 | 6.7 | -0.05 [-0.10, +0.01] | 0.49 |
| Flash | full | 0.310 | 21.50 | 0.52 | 96.2 | 2.0 | | |
| | rank 1 | 0.310 | 21.30 | 0.48 | 96.6 | 1.7 | -0.20 [-0.24, -0.16] | 0.33 |
| | constant per layer and step | 0.302 | 20.95 | 0.53 | 97.2 | 1.7 | -0.55 [-0.60, -0.49] | 0.17 |
| | constant per layer | 0.300 | 20.79 | 0.62 | 99.8 | 2.2 | -0.71 [-0.78, -0.65] | 0.15 |

- **PickScore separates what CLIP could not.** The guided base model at 4 steps matches
  the adapters on CLIP but is 0.8 to 1.4 points lower on PickScore.
- **Rank 1 costs at most 0.05 PickScore points on four methods** (0.20 on Flash), with FID
  and CMMD unchanged.
- **One constant per layer costs 0.01 to 0.15 points on four methods.** Two of the four
  intervals include zero. The gap to the base model without an adapter is 2.8 to 3.4
  points, so the constant keeps 95% or more of the adapter's gain. Its FID, KID and CMMD
  are equal to or lower than the full adapter's on those four methods.
- **One constant for all steps is no worse than one per step.** The per-step version was
  expected to be the closer copy and it is, on LPIPS to the full adapter's image (0.20 to
  0.40 against 0.41 to 0.51), but it scores slightly lower on PickScore.
- **The constant versions give different images of similar quality.** LPIPS to the full
  adapter's image is 0.4 to 0.5, so "within 0.15 points" is a statement about quality, not
  about reproducing the same picture.
- **Flash Diffusion loses 0.55 to 0.71 points with constants.** Its adapter covers attention
  layers only, and over half of it is in the layers that read the prompt's tokens, where
  one constant is the wrong summary (section 15). Its FID stays within 4 points.
- The constants were fitted on the 16 development prompts, none of which is a COCO caption.

### At 5,000 captions and three seeds

Run on 29 and 30 November on a rented machine with two RTX 4090 cards. The same arms on
5,000 COCO captions (the 500 above are the first 500 of them) with three seeds per
caption; the arm with one constant per layer and step has one seed. Section 15's arm with
two constants in the layers that read the prompt is added. Each seed is scored on its own,
with FID and KID against the 5,000 real photos of the same captions, and the tables give
the mean over the seeds with the lowest and the highest seed. PickScore differences are
averaged over the seeds per caption, with a paired bootstrap over the captions. On the
first 100 captions the machine reproduces the laptop: over the 30 arms the mean PickScore
differs by at most 0.006.

| Arm | CLIP | PickScore | CMMD | FID | KID |
|---|---:|---:|---:|---:|---:|
| Real COCO photos | 0.303 | 21.21 | | | |
| Base model, 25 steps, guidance 7.5 | 0.313 | 21.51 | 0.52 | 23.9 | 4.8 |
| Base model, 4 steps, guidance 7.5 | 0.307 | 20.42 | 0.89 | 33.9 | 8.8 |
| Base model, 4 steps, no adapter, DDIM | 0.249 | 18.71 | 2.43 | 110.7 | 74.8 |
| Base model, 4 steps, no adapter, LCM sampler | 0.203 | 17.85 | 3.59 | 207.7 | 146.3 |
| Base model, 4 steps, no adapter, TCD sampler | 0.234 | 18.28 | 2.84 | 134.7 | 87.2 |

| Method | Version | Seeds | PickScore | FID | PickScore minus full | FID minus full | Gain kept | Wins against full |
|---|---|---:|---:|---:|---|---|---:|---:|
| LCM | full | 3 | 21.13 | 33.0 (32.7 to 33.1) | | | | |
| | rank 1 | 3 | 21.12 | 32.4 (32.2 to 32.7) | -0.01 [-0.01, +0.00] | -0.6 (-0.8 to -0.4) | 100% | 0.49 |
| | constant per layer and step | 1 | 20.92 | 33.4 | -0.21 [-0.23, -0.19] | +0.8 | 94% | 0.38 |
| | constant per layer | 3 | 21.01 | 27.2 (27.1 to 27.2) | -0.12 [-0.13, -0.10] | -5.8 (-5.9 to -5.5) | 96% | 0.47 |
| | two constants | 3 | 21.29 | 27.1 (27.0 to 27.2) | +0.17 [+0.15, +0.18] | -5.9 (-6.1 to -5.7) | 105% | 0.61 |
| TCD | full | 3 | 21.26 | 26.0 (25.9 to 26.0) | | | | |
| | rank 1 | 3 | 21.25 | 26.2 (26.0 to 26.3) | -0.02 [-0.02, -0.01] | +0.2 (+0.1 to +0.3) | 99% | 0.47 |
| | constant per layer and step | 1 | 21.20 | 26.8 | -0.07 [-0.08, -0.06] | +0.7 | 98% | 0.44 |
| | constant per layer | 3 | 21.28 | 22.1 (22.0 to 22.1) | +0.01 [-0.00, +0.02] | -3.9 (-3.9 to -3.8) | 100% | 0.53 |
| | two constants | 3 | 21.37 | 22.6 (22.5 to 22.7) | +0.11 [+0.10, +0.12] | -3.4 (-3.4 to -3.3) | 104% | 0.59 |
| PCM | full | 3 | 21.41 | 30.7 (30.5 to 30.9) | | | | |
| | rank 1 | 3 | 21.44 | 29.1 (28.7 to 29.4) | +0.03 [+0.03, +0.04] | -1.7 (-1.8 to -1.4) | 101% | 0.55 |
| | constant per layer and step | 1 | 21.35 | 29.0 | -0.07 [-0.08, -0.05] | -1.5 | 98% | 0.46 |
| | constant per layer | 3 | 21.43 | 25.1 (24.8 to 25.3) | +0.02 [+0.01, +0.03] | -5.6 (-5.7 to -5.5) | 101% | 0.54 |
| | two constants | 3 | 21.54 | 25.5 (25.2 to 25.7) | +0.13 [+0.12, +0.14] | -5.2 (-5.3 to -5.2) | 105% | 0.61 |
| Hyper-SD | full | 3 | 21.71 | 31.5 (31.4 to 31.6) | | | | |
| | rank 1 | 3 | 21.67 | 33.4 (33.3 to 33.8) | -0.04 [-0.05, -0.04] | +2.0 (+1.8 to +2.2) | 99% | 0.46 |
| | constant per layer and step | 1 | 21.56 | 34.4 | -0.16 [-0.18, -0.14] | +3.0 | 95% | 0.39 |
| | constant per layer | 3 | 21.69 | 31.0 (30.8 to 31.1) | -0.03 [-0.04, -0.01] | -0.5 (-0.7 to -0.4) | 99% | 0.49 |
| | two constants | 3 | 21.77 | 30.5 (30.5 to 30.6) | +0.05 [+0.04, +0.06] | -1.0 (-1.0 to -0.9) | 102% | 0.55 |
| Flash | full | 3 | 21.45 | 21.0 (20.9 to 21.1) | | | | |
| | rank 1 | 3 | 21.26 | 20.8 (20.7 to 20.9) | -0.20 [-0.20, -0.19] | -0.2 (-0.2 to -0.2) | 95% | 0.31 |
| | constant per layer and step | 1 | 20.88 | 21.9 | -0.57 [-0.59, -0.55] | +0.8 | 84% | 0.18 |
| | constant per layer | 3 | 20.73 | 22.0 (21.8 to 22.1) | -0.72 [-0.74, -0.71] | +1.0 (+0.8 to +1.2) | 80% | 0.16 |
| | two constants | 3 | 21.06 | 20.3 (20.3 to 20.3) | -0.39 [-0.40, -0.38] | -0.7 (-0.8 to -0.6) | 89% | 0.26 |

"Gain kept" is the share of the full adapter's PickScore gain over the base model with the
same sampler and no adapter. Over the three seeds an arm's mean PickScore moves by at most
0.03 points and its FID by at most 0.6.

**The two constants on fresh captions.** Section 15 designed the two-constant version on
the first 100 of these captions. On the other 4,900 (PickScore, three seeds):

| Method | One constant minus full | Two constants minus full | Two minus one | Gain kept: one, two |
|---|---|---|---|---|
| LCM | -0.12 [-0.13, -0.10] | +0.17 [+0.15, +0.18] | +0.29 [+0.28, +0.30] | 96%, 105% |
| TCD | +0.01 [-0.00, +0.02] | +0.11 [+0.10, +0.12] | +0.10 [+0.09, +0.11] | 100%, 104% |
| PCM | +0.02 [+0.01, +0.03] | +0.13 [+0.12, +0.14] | +0.11 [+0.10, +0.12] | 101%, 105% |
| Hyper-SD | -0.03 [-0.04, -0.01] | +0.05 [+0.04, +0.06] | +0.08 [+0.07, +0.09] | 99%, 102% |
| Flash | -0.72 [-0.74, -0.71] | -0.39 [-0.41, -0.38] | +0.33 [+0.32, +0.34] | 80%, 89% |

**Against the thresholds.** The proposal left the numeric thresholds for this run to be
agreed with the advisor before it. That did not happen in time. The values used here were
proposed on 29 November, before any score of this run was read, and are still to be
confirmed: a reduced form holds if it keeps at least 90% of the full adapter's PickScore
gain and raises FID by at most 2 points.

- **Rank 1 holds on four methods and sits on the limit for Hyper-SD.** It keeps 95% to
  101% of the gain on all five. FID moves by -1.7 to +0.2 points on four methods. On
  Hyper-SD it rises by 1.96 points on average (1.81, 1.90 and 2.16 in the three seeds).
- **One constant per layer holds on four methods and fails on Flash Diffusion.** It keeps
  96% to 101% of the gain on LCM, TCD, PCM and Hyper-SD, with FID lower than the full
  adapter's by 0.5 to 5.8 points. On Flash Diffusion it keeps 80%, with FID 1.0 higher.
- **Two constants hold on four methods and fall just short on Flash Diffusion.** 102% to
  105% of the gain on four methods, on the fresh captions too. On Flash Diffusion 89%,
  with FID 0.7 lower than the full adapter's.
- **The differences of the 500-caption table repeat.** The same signs and nearly the same
  sizes, with intervals about a fifth as wide: rank 1 costs at most 0.04 points on four
  methods and 0.20 on Flash Diffusion; one constant costs 0.12 on LCM, 0.03 on Hyper-SD
  and 0.72 on Flash Diffusion, and nothing on TCD and PCM.
- **With constants, FID is lower than with the full adapter on LCM, TCD and PCM,** by 3.9
  to 5.8 points, and CMMD and KID move the same way. TCD with constants (22.1 and 22.6) and
  Flash Diffusion in every version (20.3 to 22.0) are below the base model's 25 guided
  steps (23.9). Why the constant lowers FID was not tested.
- **One constant for all steps is again no worse than one per step,** except on Flash
  Diffusion. On LCM, TCD, PCM and Hyper-SD the per-step version scores 0.08 to 0.13 points
  lower on PickScore and 3.4 to 6.3 points higher on FID (seed 0). On Flash Diffusion it
  is 0.16 points higher on PickScore, with the same FID.
- **Limits.** One base model. FID is against 5,000 photos; published numbers often use
  30,000 images and other reference sets, so compare within the table. The constants were
  fitted on the 16 development prompts, none of which is a COCO caption.

## 8. Training only a strength per layer (pilot)

The base model is frozen. The teacher is the base model with 20 guided DDIM steps. The
student takes 4 DDIM steps without guidance and is trained to land on the teacher's state
at each next step. 200 COCO captions, 2 epochs unless stated, about 16 minutes per variant. Scored on 100
held-out captions with the seeds of section 7.

The first runs used learning rates fixed in advance. On 24 November the main variants were
trained again with the learning rate searched: of a short list in steps of 1, 3, 10, the
value with the lowest training loss after one pass over the first 100 training captions.
Every chosen value lies inside the range tried.

| What is trained | Trained numbers | Learning rate | Loss, first to last 50 | CLIP | PickScore | CMMD |
|---|---:|---|---|---:|---:|---:|
| Nothing (same sampler) | 0 | | | 0.250 | 18.77 | 2.39 |
| Strength per layer and step, shared direction | 1,112 | 0.03, fixed | 0.0058 to 0.0050 | 0.307 | 20.90 | 0.62 |
| | | 0.01, searched | 0.0063 to 0.0048 | 0.308 | 21.08 | 0.53 |
| Strength per layer and step, random direction | 1,112 | 0.03, fixed | 0.0092 to 0.0067 | 0.275 | 19.76 | 1.74 |
| | | 0.1, searched | 0.0086 to 0.0069 | 0.277 | 19.70 | 1.78 |
| Free vector per layer and step, Adam | 1,262,080 | 0.001, fixed | 0.0072 to 0.0059 | 0.295 | 20.51 | 1.14 |
| | | 0.0003, searched | 0.0068 to 0.0046 | 0.306 | 20.97 | 0.70 |
| Free vector, Adam with one scale per layer and step | 1,262,080 | 0.0001, searched | 0.0075 to 0.0045 | 0.307 | 21.03 | 0.63 |
| Free vector, plain gradient descent | 1,262,080 | 10, searched | 0.0075 to 0.0054 | 0.302 | 20.69 | 0.86 |
| Strength per layer and step, shared direction, 8 epochs | 1,112 | 0.03, fixed | 0.0058 to 0.0053 | 0.311 | 21.14 | 0.54 |
| Free vector per layer and step, Adam, 8 epochs | 1,262,080 | 0.001, fixed | 0.0072 to 0.0043 | 0.301 | 20.78 | 0.70 |
| Scale per layer on the shared rank-1 change | 278 | 0.03, fixed | 0.0064 to 0.0057 | 0.307 | 21.12 | 0.55 |
| For reference: public adapters, full | 67 million (LCM-LoRA) | | | 0.305 to 0.317 | 21.29 to 21.92 | 0.46 to 0.70 |

- **The direction carries most of the work.** With the shared direction given, about a
  thousand numbers bring 4-step sampling to 0.2 to 0.8 PickScore points below the public
  adapters. The same budget on a random direction gets 40% as far (0.93 of 2.31 points).
- **1,112 strengths match 1.26 million free numbers; they do not beat them.** With the
  learning rates searched, the strengths score 21.08 and the free vector 20.97 with Adam
  (difference +0.11 [-0.02, +0.24]) and 21.03 with one scale per layer and step (+0.05
  [-0.06, +0.16]). The fixed-rate rows (20.90 against 20.51) were first read as the
  direction beating the free vector. Most of that gap was the free vector's learning rate:
  0.001 is three times the searched value and costs it 0.46 points [0.34, 0.59]. The
  strengths gain 0.19 [0.10, 0.28] from the search, the random direction nothing.
- **The 8-epoch rows are at the fixed rates** and were not repeated with searched ones.
- **Plain gradient descent is the weakest way to train the free vector:** 20.69, which is
  0.28 below Adam [0.17, 0.39].
- **The free vector finds the shared direction only partly.** Its cosine with the
  direction the adapters share is 0.13 at the fixed rate, 0.22 at the searched rate, 0.26
  with plain gradient descent and 0.31 with one scale per layer and step, against 0.02 for
  a random direction and 0.02 to 0.03 for the style adapters' directions. It does not grow
  with training: in every run it is highest after the first epoch (0.13 falling to 0.11
  over eight epochs at the fixed rate). Section 12 compares this with the loss gradient.
- **So the shared direction is sufficient, not necessary.** A free vector that agrees
  with it at 0.2 to 0.3 reaches the same score. What the direction buys is the number of
  trained values: 1,112 in place of 1.26 million.
- **The shared direction was computed from the five public adapters.** Section 12 finds a
  usable direction without them.
- **The trained strengths resemble the adapters' own constants only loosely.** Against
  each adapter's constant projected on the shared direction: correlation 0.23 to 0.44 over
  layers and steps, same sign in 59% to 66% of cases, overall size 0.7 to 1.5 times the
  adapter's. Different strengths on the same directions reach similar scores.
- **The teacher here is guided 20-step sampling**, a simpler target than any of the
  methods' own losses.

### Longer runs: 2,000 captions, three seeds

Run on 29 and 30 November on the rented GPU machine (section 7). The same training with ten
times the captions and twice the epochs: 2,000 training captions, 4 epochs (32,000 updates
against 1,600), the learning rate falling to zero along a half cosine, and three seeds. A
seed changes the order of the training captions. The learning rate is searched as above.
The images are scored on 500 held-out captions, not 100, so the scores below are not on
the same captions as the table above.

| What is trained | Trained numbers | Learning rate, searched | Loss, first to last 50 | CLIP | PickScore, mean of three seeds (lowest to highest) | CMMD |
|---|---:|---|---|---:|---|---:|
| Nothing (same sampler) | 0 | | | 0.251 | 18.69 | 2.35 |
| Strength per layer and step, shared direction | 1,112 | 0.01 | 0.0060 to 0.0051 | 0.308 | 21.02 (21.02 to 21.02) | 0.53 |
| Strength per layer and step, loss-gradient direction | 1,112 | 0.01 | 0.0063 to 0.0055 | 0.305 | 20.91 (20.91 to 20.91) | 0.64 |
| Strength per layer and step, random direction | 1,112 | 0.1 | 0.0083 to 0.0069 | 0.284 | 19.92 (19.90 to 19.92) | 1.39 |
| Strength per block and step, shared direction | 36 | 0.03 | 0.0080 to 0.0077 | 0.295 | 20.10 (20.10 to 20.10) | 1.00 |
| Free vector per layer and step, Adam | 1,262,080 | 0.0003 | 0.0065 to 0.0039 | 0.309 | 21.10 (21.09 to 21.11) | 0.52 |
| Free vector, Adam with one scale per layer and step | 1,262,080 | 0.0001 | 0.0072 to 0.0042 | 0.309 | 21.06 (21.06 to 21.07) | 0.53 |
| For reference: public adapters, full | 67 million (LCM-LoRA) | | | 0.304 to 0.314 | 21.21 to 21.79 | 0.44 to 0.69 |

The same variants at three training sizes (seed 0, cosine decay, the same 500 evaluation
captions):

| What is trained | 200 captions, 2 epochs | 500 captions, 4 epochs | 2,000 captions, 4 epochs |
|---|---:|---:|---:|
| Strength per layer and step, shared direction | 20.99 | 21.01 | 21.02 |
| Free vector per layer and step, Adam | 20.92 | 21.05 | 21.11 |

- **More training does not close the gap to the public adapters.** With twenty times the
  updates the strengths move from 20.99 to 21.02 (+0.03 [-0.01, +0.07]). The public
  adapters are 0.19 (LCM-LoRA) to 0.77 (Hyper-SD) points higher, and every interval
  excludes zero.
- **The free vector now leads, by under 0.1 points.** It gains 0.18 points [0.13, 0.24]
  from the longer training and ends 0.08 above the strengths [0.04, 0.12]; with one scale
  per layer and step it is 0.04 above [0.00, 0.09]. The pilot's "level" was a question of
  training length: 1,112 strengths are trained out after 200 captions, 1.26 million free
  numbers are not.
- **The direction still carries most of the work.** A random direction with the same
  budget reaches 19.92, which is 53% of the strengths' gain (40% in the pilot). The
  difference is 1.10 points [1.04, 1.17].
- **The gradient direction, which uses no adapter, reaches 95% of the gain:** 20.91, which
  is 0.11 below the shared direction [0.06, 0.15].
- **One strength per block is not enough.** 36 numbers reach 20.10, 61% of the gain of one
  strength per layer, and only 0.19 above 1,112 numbers on a random direction. The
  strength has to differ between the layers of a block.
- **The order of the training captions does not matter.** Over the three seeds each
  variant's score moves by at most 0.02 points.
- **The free vector's agreement with the shared direction does not grow with training:**
  0.22 with Adam and 0.30 with one scale per layer and step after the last epoch, a little
  below their values after the first (0.23 and 0.33).
- **Limits.** One loss (matching a guided 20-step teacher), one base model, one evaluation
  seed. The three seeds change the order of the training captions only.

## 9. Rank 1 and the constant on SDXL

Sections 1 to 4 and 7 are on SD 1.5. This repeats the function test on SDXL for four
methods: 100 COCO captions, one seed each, 1024 px, 4 steps without guidance, each adapter
with the sampler its release recommends. The constants are one fixed vector per layer, the
same at every step, fitted on the 16 development prompts. Images are scored at 512 px.

![SDXL, three captions. Rows: LCM, TCD, Hyper-SD, DMD2. In each group of four: no adapter, full adapter, top direction only, one constant per layer](../results/study/s11_sdxl.jpg)

*Rows: LCM, TCD, Hyper-SD, DMD2. In each group of four: no adapter, full adapter, top
direction only, one constant per layer.*

| Method | Version | CLIP | PickScore | CMMD | PickScore minus full | Wins against full |
|---|---|---:|---:|---:|---|---:|
| Base SDXL, 4 steps, no adapter (DDIM / LCM / TCD sampler) | | 0.257 / 0.203 / 0.257 | 19.10 / 18.05 / 19.10 | 3.26 / 3.88 / 3.27 | | |
| LCM | full | 0.320 | 22.39 | 0.66 | | |
| | rank 1 | 0.320 | 22.43 | 0.62 | +0.04 [-0.04, +0.12] | 0.61 |
| | constant per layer | 0.322 | 22.44 | 0.51 | +0.05 [-0.07, +0.15] | 0.56 |
| TCD | full | 0.316 | 22.61 | 0.68 | | |
| | rank 1 | 0.317 | 22.58 | 0.67 | -0.03 [-0.12, +0.06] | 0.49 |
| | constant per layer | 0.316 | 22.62 | 0.61 | +0.01 [-0.10, +0.10] | 0.52 |
| Hyper-SD | full | 0.321 | 23.10 | 0.83 | | |
| | rank 1 | 0.318 | 22.87 | 0.72 | -0.23 [-0.32, -0.14] | 0.25 |
| | constant per layer | 0.321 | 22.98 | 0.72 | -0.12 [-0.23, -0.01] | 0.49 |
| DMD2 | full | 0.325 | 22.94 | 0.53 | | |
| | rank 1 | 0.326 | 23.10 | 0.52 | +0.16 [+0.07, +0.25] | 0.64 |
| | constant per layer | 0.329 | 23.09 | 0.51 | +0.15 [+0.04, +0.26] | 0.64 |

- **Both results carry over.** One fixed vector per layer stays within 0.15 PickScore
  points of the full adapter on all four methods, against 3.5 to 4.9 points for removing
  the adapter. On DMD2 the rank-1 and constant versions score slightly higher than the
  full adapter.
- **Hyper-SD is the only method with a measurable loss:** 0.23 for rank 1 and 0.12 for the
  constant. It also has the lowest top-direction energy of the four (0.905).
- **DMD2 was not among the SD 1.5 methods,** so this is also a sixth method for which the
  constant works.
- **FID is not reported:** 100 images are too few. PickScore of the real COCO photos on
  these captions is 21.28.
- All 788 adapter layers are used; top-direction energy is 0.97, 0.96, 0.91 and 0.97.

### At 500 captions, and on two fine-tunes of SDXL

Run on 30 November on the rented GPU machine (section 7): 500 COCO captions, one seed, and
section 15's two constants as a further version. In SDXL too the start token's coefficient
is far larger than the other tokens' (46 to 70 against 4, mean absolute value over the 140
layers that read the prompt). Without an adapter the base model scores 18.98, 18.01 and
18.98 with the DDIM, LCM and TCD samplers; the real photos score 21.26.

| Method | Version | CLIP | PickScore | CMMD | PickScore minus full | Wins against full |
|---|---|---:|---:|---:|---|---:|
| LCM | full | 0.316 | 22.20 | 0.65 | | |
| | rank 1 | 0.316 | 22.26 | 0.62 | +0.06 [+0.02, +0.09] | 0.58 |
| | constant per layer | 0.318 | 22.30 | 0.51 | +0.09 [+0.04, +0.14] | 0.58 |
| | two constants | 0.317 | 22.29 | 0.51 | +0.09 [+0.04, +0.14] | 0.56 |
| TCD | full | 0.315 | 22.46 | 0.66 | | |
| | rank 1 | 0.316 | 22.43 | 0.66 | -0.03 [-0.05, +0.00] | 0.47 |
| | constant per layer | 0.316 | 22.49 | 0.62 | +0.03 [-0.01, +0.07] | 0.56 |
| | two constants | 0.316 | 22.47 | 0.62 | +0.01 [-0.03, +0.06] | 0.55 |
| Hyper-SD | full | 0.317 | 22.97 | 0.83 | | |
| | rank 1 | 0.315 | 22.83 | 0.76 | -0.14 [-0.18, -0.10] | 0.35 |
| | constant per layer | 0.317 | 22.92 | 0.78 | -0.05 [-0.10, -0.01] | 0.45 |
| | two constants | 0.317 | 22.90 | 0.77 | -0.07 [-0.12, -0.02] | 0.43 |
| DMD2 | full | 0.318 | 22.82 | 0.57 | | |
| | rank 1 | 0.319 | 22.93 | 0.57 | +0.11 [+0.07, +0.16] | 0.60 |
| | constant per layer | 0.322 | 22.93 | 0.53 | +0.11 [+0.06, +0.16] | 0.58 |
| | two constants | 0.322 | 22.96 | 0.54 | +0.14 [+0.09, +0.19] | 0.59 |

The same arms on two fine-tunes of SDXL, 200 captions each: Juggernaut XL v9
(`RunDiffusion/Juggernaut-XL-v9`) and Animagine XL 3.1 (`cagliostrolab/animagine-xl-3.1`,
an anime model). The constants are those fitted on base SDXL; nothing is fitted on a
fine-tune. PickScore, and the difference to the full adapter on the same model.

| Method | Version | Juggernaut XL v9 | Minus full | Animagine XL 3.1 | Minus full |
|---|---|---:|---|---:|---|
| No adapter (DDIM / LCM / TCD sampler) | | 19.45 / 18.42 / 19.45 | | 18.43 / 17.89 / 18.43 | |
| LCM | full | 22.46 | | 20.92 | |
| | rank 1 | 22.50 | +0.04 [-0.01, +0.09] | 20.99 | +0.07 [+0.01, +0.12] |
| | constant per layer | 22.53 | +0.07 [-0.01, +0.14] | 21.15 | +0.23 [+0.13, +0.33] |
| | two constants | 22.54 | +0.08 [+0.00, +0.16] | 21.16 | +0.24 [+0.14, +0.34] |
| TCD | full | 22.55 | | 21.18 | |
| | rank 1 | 22.56 | +0.01 [-0.02, +0.04] | 21.19 | +0.01 [-0.03, +0.05] |
| | constant per layer | 22.65 | +0.10 [+0.04, +0.17] | 21.41 | +0.23 [+0.16, +0.30] |
| | two constants | 22.65 | +0.10 [+0.03, +0.16] | 21.42 | +0.24 [+0.17, +0.31] |
| Hyper-SD | full | 23.01 | | 21.91 | |
| | rank 1 | 22.95 | -0.06 [-0.11, -0.00] | 21.97 | +0.05 [-0.01, +0.11] |
| | constant per layer | 22.96 | -0.05 [-0.13, +0.03] | 22.14 | +0.23 [+0.14, +0.31] |
| | two constants | 22.96 | -0.05 [-0.13, +0.03] | 22.12 | +0.21 [+0.12, +0.29] |
| DMD2 | full | 22.68 | | 21.75 | |
| | rank 1 | 22.79 | +0.10 [+0.05, +0.15] | 21.93 | +0.18 [+0.12, +0.25] |
| | constant per layer | 22.52 | -0.17 [-0.26, -0.08] | 21.69 | -0.06 [-0.16, +0.03] |
| | two constants | 22.58 | -0.10 [-0.20, -0.01] | 21.69 | -0.06 [-0.15, +0.04] |

- **At 500 captions both results hold on SDXL.** Rank 1 is within 0.14 points of the full
  adapter and one constant per layer within 0.11, against 3.5 to 4.8 points for removing
  the adapter. For LCM and DMD2 both score above the full adapter.
- **Hyper-SD is still the only measurable loss:** 0.14 for rank 1 and 0.05 for the
  constant (0.23 and 0.12 at 100 captions).
- **The second constant changes nothing on SDXL.** It differs from one constant by at most
  0.03 points on the base model, although the start token's coefficient is as different
  from the others' as on SD 1.5.
- **On the two fine-tunes the constants of the base model still work.** On Juggernaut XL
  v9 every version is within 0.10 points of the full adapter except DMD2's constant (0.17
  lower). On Animagine XL 3.1 the constant scores 0.23 above the full adapter for LCM, TCD
  and Hyper-SD.
- **Animagine XL 3.1 is far from photographs:** its full adapters score 20.9 to 21.9 with
  CMMD 1.5 to 1.8, against 0.36 to 0.52 on Juggernaut XL v9.
- **Limits.** One seed. 200 captions for the fine-tunes, and how far each is from base
  SDXL was not measured.

## 10. Where the acceleration sits

Parts of each adapter were removed and 4-step images generated for 50 COCO captions (the
captions and seeds of section 7). Cells give the change in PickScore against the full
adapter with a paired bootstrap 95% interval, and in brackets the share of the adapter's
energy that was removed.

| Removed | LCM | TCD | PCM | Hyper-SD |
|---|---|---|---|---|
| Everything (no adapter) | -3.53 | -3.04 | -2.80 | -3.08 |
| Down blocks | +0.01 [-0.20, +0.21] (14%) | -0.17 [-0.31, -0.02] (8%) | -0.12 [-0.31, +0.05] (4%) | -0.25 [-0.47, -0.03] (15%) |
| Mid block | -0.06 [-0.17, +0.05] (4%) | -0.09 [-0.22, +0.04] (4%) | -0.08 [-0.21, +0.04] (2%) | -0.12 [-0.21, -0.04] (4%) |
| Up blocks | -3.45 [-3.82, -3.09] (82%) | -2.61 [-2.95, -2.28] (89%) | -2.26 [-2.55, -1.97] (94%) | -2.63 [-2.95, -2.31] (81%) |
| All but the up blocks | -0.08 [-0.28, +0.12] (18%) | -0.15 [-0.31, +0.00] (11%) | -0.19 [-0.44, +0.06] (6%) | -0.32 [-0.54, -0.12] (19%) |
| Time projections | +0.10 [+0.00, +0.21] (1%) | -0.01 [-0.05, +0.03] (1%) | -0.00 [-0.10, +0.09] (19%) | +0.09 [+0.00, +0.18] (2%) |
| Convolutions | -1.21 [-1.48, -0.94] (40%) | -0.72 [-0.98, -0.46] (34%) | -0.47 [-0.72, -0.21] (19%) | -0.38 [-0.61, -0.14] (16%) |
| Self-attention | +0.13 [-0.01, +0.28] (7%) | +0.04 [-0.07, +0.14] (3%) | +0.11 [-0.00, +0.22] (3%) | -0.00 [-0.11, +0.11] (3%) |
| Cross-attention | -0.17 [-0.40, +0.08] (6%) | -0.07 [-0.20, +0.06] (13%) | -0.21 [-0.35, -0.09] (8%) | -0.13 [-0.30, +0.04] (14%) |
| Feed-forward | -0.38 [-0.56, -0.19] (38%) | -0.15 [-0.31, +0.00] (46%) | -0.19 [-0.42, +0.05] (49%) | -0.06 [-0.29, +0.18] (61%) |
| Attention in/out projections | +0.05 [-0.10, +0.23] (7%) | +0.01 [-0.10, +0.11] (4%) | +0.06 [-0.06, +0.17] (3%) | +0.13 [-0.08, +0.32] (3%) |

- **The up blocks carry the acceleration in all four methods.** Removing them loses 81%
  to 98% of the adapter's gain. Keeping only them loses 0.08 to 0.32 points.
- **Convolutions matter most among layer types,** in every method, and more than their
  energy share suggests in LCM and TCD.
- **Feed-forward layers hold 38% to 61% of the energy and can mostly be removed** (0.06 to
  0.38 points). Energy is a poor guide to importance by layer type.
- **Self-attention, the attention projections and the time projections can be removed
  with no measurable loss,** including PCM's time projections, which hold 19% of its energy.
- The four methods agree on the location as well as on the direction.

## 11. A direction from other methods, on held-out captions

Section 3 swapped directions on the 16 development prompts and chose the scale factor on
those same prompts. Here the choice and the test are separated. The one free number is
picked on the development prompts, by PickScore, from eight values between 0.15 and 2.0.
The result is scored on 100 COCO captions (those of section 7, same seeds), 4 steps without
guidance, each host with its own sampler. Two versions per host:

- **Other methods' direction, host's strength:** the direction the other four methods agree
  on, at the host adapter's per-layer strength times the factor.
- **Leave-one-out adapter:** that direction at the other four methods' own mean strength,
  times the factor. Nothing of the host is used except its sampler.

![Three captions. Rows: LCM, TCD, PCM, Hyper-SD, Flash as host. In each group of three: no adapter, the host's full adapter, the leave-one-out adapter built from the other four methods](../results/study/s13_transfer.jpg)

*Rows: LCM, TCD, PCM, Hyper-SD, Flash as host. In each group of three: no adapter, the
host's full adapter, the leave-one-out adapter built from the other four methods.*

PickScore, and the difference to the host's full adapter with a paired bootstrap 95%
interval:

| Host (sampler) | No adapter | Full adapter | All but the top direction | Random direction | Other methods' direction, host's strength | Leave-one-out adapter | Gain kept by leave-one-out |
|---|---:|---:|---:|---:|---|---|---:|
| LCM-LoRA (LCM) | 17.87 | 21.29 | -3.40 | -3.43 | -0.11 [-0.25, +0.03] | +0.10 [-0.09, +0.29] | 103% |
| TCD (TCD) | 18.35 | 21.42 | -2.91 | -3.07 | +0.17 [+0.06, +0.27] | +0.17 [+0.06, +0.27] | 105% |
| PCM (DDIM) | 18.78 | 21.70 | -2.47 | -2.92 | -0.76 [-0.93, -0.59] | -0.78 [-0.96, -0.61] | 73% |
| Hyper-SD (DDIM) | 18.78 | 21.92 | -2.46 | -3.14 | -0.97 [-1.14, -0.79] | -1.01 [-1.18, -0.83] | 68% |
| Flash Diffusion (LCM) | 17.87 | 21.50 | -3.61 | -3.63 | -1.49 [-1.71, -1.27] | -0.09 [-0.27, +0.08] | 97% |

Factors chosen on the development prompts: 1.4, 0.7, 0.25, 0.25, 0.7 for the host's
strength and 1.4, 0.7, 0.5, 0.5, 1.0 for the leave-one-out adapter. Every curve has its
maximum inside the range tried.

- **An adapter built only from other methods matches the host's own on three of five
  hosts.** For LCM-LoRA, TCD and Flash Diffusion the leave-one-out adapter is within 0.1
  points of the full adapter or above it. The host's weights never entered.
- **On PCM and Hyper-SD it keeps about 70% of the gain:** 0.78 and 1.01 points below the
  full adapter, 2.1 points above no adapter. These are the two hosts sampled with DDIM.
- **The direction matters, the strength profile hardly.** With the host's per-layer
  strengths or the other methods' mean strengths the scores are equal on TCD, PCM and
  Hyper-SD (differences of 0.00 to 0.04, intervals include zero).
- **Flash Diffusion needs all layers.** Its own adapter covers 128 attention layers. The
  other methods' direction on those layers loses 1.49 points; the leave-one-out adapter,
  which covers all 278 layers, loses 0.09.
- **Controls.** A random direction at the same strength scores the same as no adapter, to
  0.01 points. All but the top direction keeps 1% to 22% of the gain.
- **Distance to the COCO photos stays close:** CMMD of the leave-one-out adapter is 0.47
  to 0.60, against 0.46 to 0.70 for the full adapters (up to 0.08 higher on four hosts,
  lower on Hyper-SD).
- **Limits.** 100 captions, one seed. One number per host is still tuned, on other prompts.
  Samplers are not independent of methods: except for TCD, each host's sampler is also the
  recommended one for one of the other four adapters.

### At 1,000 captions

Run on 30 November on the rented GPU machine (section 7): the same arms and the same
factors, on the first 1,000 COCO captions of the fixed order, one seed.

| Host (sampler) | No adapter | Full adapter | All but the top direction | Random direction | Other methods' direction, host's strength | Leave-one-out adapter | Gain kept by leave-one-out |
|---|---:|---:|---:|---:|---|---|---:|
| LCM-LoRA (LCM) | 17.85 | 21.20 | -3.30 | -3.35 | -0.11 [-0.16, -0.07] | +0.09 [+0.04, +0.14] | 103% |
| TCD (TCD) | 18.28 | 21.32 | -2.86 | -3.03 | +0.15 [+0.12, +0.19] | +0.15 [+0.11, +0.18] | 105% |
| PCM (DDIM) | 18.70 | 21.48 | -2.34 | -2.77 | -0.59 [-0.64, -0.53] | -0.62 [-0.67, -0.56] | 78% |
| Hyper-SD (DDIM) | 18.70 | 21.77 | -2.33 | -3.07 | -0.86 [-0.92, -0.81] | -0.88 [-0.93, -0.82] | 71% |
| Flash Diffusion (LCM) | 17.85 | 21.49 | -3.60 | -3.65 | -1.53 [-1.60, -1.47] | -0.25 [-0.30, -0.20] | 93% |

- **The picture of 100 captions holds, with intervals about a third as wide.** For LCM-LoRA and
  TCD the leave-one-out adapter scores above the host's own (+0.09 and +0.15, intervals
  exclude zero). For PCM and Hyper-SD it keeps 78% and 71% of the gain.
- **Flash Diffusion now shows a small loss:** 0.25 points [0.20, 0.30], 93% of the gain.
  At 100 captions it was 0.09 with an interval that included zero. The loss is about the
  size of Flash Diffusion's own rank-1 loss (0.19 on these captions).
- **Controls and strength profile as before.** A random direction scores the same as no
  adapter, to 0.01 points; all but the top direction keeps 1% to 24% of the gain. With the
  host's strengths or the other methods' mean strengths the scores are equal on TCD, PCM
  and Hyper-SD (differences of 0.00 to 0.03).
- **CMMD** of the leave-one-out adapter is 0.46 to 0.60, against 0.45 to 0.70 for the full
  adapters.
- **Limits.** One seed. One number per host is still tuned, on other prompts.

## 12. The direction without any adapter

Section 8 took the direction from the public adapters. Here it comes from the base model
alone. For the training loss of section 8 (4 DDIM steps without guidance, each matched to
the 20-step guided teacher), the gradient with respect to every layer's weight was averaged
over the 200 training captions at the base weights. No training step is taken. The top
singular direction of the negative gradient is the best rank-1 first-order change to that
layer. It is compared with the adapters as in section 2.

| Gradient direction against | Output-side agreement | Input-side agreement | Layers where the change goes down the gradient |
|---|---:|---:|---:|
| The direction the five methods share | 0.44 | 0.60 | 95% |
| LCM-LoRA | 0.44 | 0.61 | 95% |
| TCD | 0.43 | 0.46 | 96% |
| PCM (4-step, LCM-like) | 0.33, 0.35 | 0.37, 0.40 | 92%, 93% |
| Flash Diffusion | 0.30 | 0.30 | 88% |
| Hyper-SD 1, 2, 4, 8-step | 0.29, 0.28, 0.26, 0.24 | 0.35 to 0.39 | 85% to 86% |
| Fully fine-tuned: DMD2, LCM, 2-rectified flow | 0.19, 0.18, 0.11 | 0.33, 0.37, 0.12 | 76%, 79%, 59% |
| Style adapters (3) | 0.04 to 0.06 | 0.11 to 0.21 | 36% to 52% |
| Random directions | 0.03 | | 50% |
| Same pairs, layers of equal shape mismatched | 0.02 to 0.03 | | |

- **A plain few-step loss points along the shared direction.** Its gradient agrees with the
  direction the five methods share at 0.44 (0.45 in the median layer), against 0.03 for
  random directions and 0.04 to 0.06 for style adapters. Against single adapters it is 0.24
  to 0.44, where two independent methods agree with each other at 0.29 to 0.76: the gradient
  behaves like one more method, somewhat further away. Nothing from any adapter went into it.
- **The sign is right.** In 85% to 96% of layers the adapters moved down this gradient and
  not up it. For style adapters it is 36% to 52%, around chance.
- **It is closest to the consistency methods** (LCM-LoRA 0.44, TCD 0.43) **and furthest from
  Hyper-SD** (0.24 to 0.29), whose training adds adversarial and human-preference losses.
  The loss used here, matching a guided teacher, is closest in kind to consistency training.
- **The gradient is itself concentrated.** Its top direction holds 67% of its energy in the
  median layer (83% at the first step).
- **Summing the steps helps.** One step's gradient agrees with the shared direction at 0.27,
  0.38, 0.37 and 0.27 (steps 1 to 4); the sum reaches 0.44. Neighbouring steps' gradients
  agree at 0.43 to 0.69, the first and last at 0.18.
- **It holds across the network:** 0.36 in the down blocks, 0.41 in the mid block, 0.47 in
  the up blocks, and 0.39 to 0.50 for every layer type.
- **It does not depend on which captions are used.** The directions from the even-numbered
  and from the odd-numbered captions agree at 0.92 (0.96 in the median layer), and each half
  agrees with the shared direction at 0.44. More captions would not raise that number.

**Training on it.** Section 8's strengths were trained again with this direction in place of
the adapters' one: same captions and epochs, same 100 held-out captions, first at section
8's fixed learning rates and then with the learning rate searched as in section 8.

| What is trained | Trained numbers | Adapters used | PickScore, fixed rate | CLIP, PickScore, CMMD with the rate searched |
|---|---:|---|---:|---|
| Nothing (same sampler) | 0 | none | 18.77 | |
| Strength per layer and step, random direction | 1,112 | none | 19.76 | 0.277, 19.70, 1.78 |
| Free vector per layer and step, Adam | 1,262,080 | none | 20.51 | 0.306, 20.97, 0.70 |
| **Strength per layer and step, gradient direction** | 1,112 | none | 20.75 | 0.304, 20.95, 0.79 |
| Strength per layer and step, shared direction | 1,112 | five | 20.90 | 0.308, 21.08, 0.53 |
| **Scale per layer on the gradient's rank-1 change** | 278 | none | 20.62 | |
| Scale per layer on the shared rank-1 change | 278 | five | 21.12 | |

- **The gradient direction gives 94% of the shared direction's gain** (2.18 of 2.31
  PickScore points, rates searched; 93% at the fixed rates). It is 0.13 below the shared
  direction [0.01, 0.25] and 1.26 above a random direction [1.09, 1.43].
- **It is level with the free vector,** which has a thousand times more trained numbers:
  20.95 against 20.97 (-0.02 [-0.12, +0.09]). At the fixed rates it was 0.24 above; that
  gap was the free vector's learning rate (section 8).
- **So the recipe needs no existing adapter:** one gradient pass over 200 captions (11
  minutes on the laptop) for the direction, then 1,112 trained numbers.
- **The adapters' direction is still better.** CMMD is 0.79 against 0.53, and the rank-1
  version loses 0.5 points to the shared one (20.62 against 21.12, fixed rates). The
  gradient at the base weights is a first step toward the direction the methods end on,
  not the same thing.
- **Limits.** One loss, one teacher, 200 captions, one seed. The gradient and the strengths
  use the same 200 captions; the scores are on 100 other captions.

**Why the free vector of section 8 does not end on it.** The gradient for a vector added
to each layer's output was taken in the same way. The free vector was then trained with
three update rules: Adam, which divides every coordinate by its own running scale; Adam
with one scale per layer and step, so that an update keeps the direction of the gradient;
and plain gradient descent.

| Vector per layer | Agreement with the shared direction | Cosine with the loss gradient of its own step, steps 1 to 4 |
|---|---:|---|
| Loss gradient, summed over steps | 0.56 (median layer 0.43) | |
| Loss gradient, steps 1 to 4 | 0.19, 0.37, 0.50, 0.53 | |
| Sign of the loss gradient, steps 1 to 4 | 0.22, 0.28, 0.25, 0.17 | |
| Random vector | 0.02 to 0.04 | |
| Trained, Adam, learning rate 0.001, after 1 and 8 epochs | 0.13, 0.11 | 0.21 to 0.27 after 2 epochs |
| Trained, Adam, searched rate, after 1 and 2 epochs | 0.25, 0.22 | 0.39, 0.40, 0.40, 0.32 |
| Trained, plain gradient descent, after 1 and 2 epochs | 0.27, 0.26 | 0.44, 0.43, 0.54, 0.43 |
| Trained, Adam with one scale per layer and step, after 1 and 2 epochs | 0.33, 0.31 | 0.70, 0.67, 0.64, 0.56 |

- **The loss does point a free vector toward the shared direction** (0.56), and that
  gradient is nearly the weight gradient's output direction (cosine 0.97 in the median layer).
- **Part of the gap is the update rule.** Adam's first update keeps only the sign of each
  coordinate, which alone gives 0.17 to 0.28. With one scale per layer and step the trained
  vector stays closer to the first gradient (0.56 to 0.70 against 0.32 to 0.40) and to the
  shared direction (0.31 against 0.22).
- **Part was the learning rate:** 0.13 at 0.001, 0.22 at the searched 0.0003.
- **Plain gradient descent does not close the gap.** It ends at 0.26, and at 0.43 to 0.54
  with the first gradient: the gradient turns as the vector moves, so even an update that
  follows it exactly leaves the first direction.
- **No update rule keeps the vector on the shared direction.** The highest value is 0.33,
  after the first epoch, and every run falls from there. The loss points along the shared
  direction at the base weights; a free vector trained on it settles elsewhere and scores
  the same (section 8).

## 13. The same test with a method's own loss

Section 12 used a plain loss. Here the loss is latent consistency distillation as in the
diffusers LCM-LoRA training script, with its default settings: a guided teacher takes one
DDIM solver step (50 solver steps, guidance scale drawn from 5 to 15), and the student must
predict the same clean latent from both ends. At the base weights the adapter is zero, so
student, teacher and target are all the base model and no trained adapter is involved. The
gradient is averaged over 400 COCO photos with their captions (used for no score), each with
one random timestep.

| Consistency-loss gradient against | Output-side agreement | Input-side agreement | Layers where the change goes down the gradient |
|---|---:|---:|---:|
| The plain loss's gradient (section 12) | 0.67 | 0.87 | 99% |
| The direction the five methods share | 0.40 | 0.59 | 96% |
| LCM-LoRA | 0.40 | 0.61 | 95% |
| TCD | 0.38 | 0.45 | 97% |
| PCM (4-step, LCM-like) | 0.27, 0.30 | 0.34, 0.40 | 95%, 94% |
| Flash Diffusion | 0.22 | 0.30 | 82% |
| Hyper-SD 1, 2, 4, 8-step | 0.24, 0.24, 0.22, 0.19 | 0.33 to 0.38 | 82% to 85% |
| Style adapters (3) | 0.04 to 0.05 | 0.09 to 0.20 | 38% to 67% |
| Random directions | 0.03 | | 50% |

- **Two different losses point the same way.** The consistency loss's gradient agrees with
  the plain loss's at 0.67 (0.71 in the median layer). Its own two halves, from even and odd
  images, agree at 0.69, so 0.67 is about as high as 400 images can show. The two losses
  share little else: one noises real photos to random timesteps and takes one solver step,
  the other follows a 20-step teacher from pure noise at four fixed timesteps.
- **Both agree with the adapters at about 0.4** (0.40 and 0.44 with the shared direction),
  and they order the methods alike: LCM-LoRA and TCD closest, Hyper-SD furthest.
- **LCM-LoRA is no closer to its own loss's gradient** (0.40) than to the plain loss's
  (0.44), and both are well below its agreement with TCD (0.76). The adapters share more
  with each other than with either first gradient. The first gradient explains part of the
  shared direction, not all of it.

**The released adapters do not sit at a lower value of this loss.** With an adapter
installed in student and target, as in training, the loss on 200 of the images is 3.6
(LCM-LoRA), 3.8 (TCD), 4.2 (Flash), 9.5 (PCM) and 25 (Hyper-SD) times the base model's. For
the style adapters it is 0.85 to 1.13 times. Along the line from the base model to LCM-LoRA
(100 images, loss times 1000):

| Fraction of LCM-LoRA installed | 0 | 0.02 | 0.05 | 0.1 | 0.2 | 0.5 | 1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Target moves with the student (as in training) | 3.53 | 3.59 | 3.69 | 3.85 | 4.18 | 5.64 | 14.98 |
| Target fixed at the base model | 3.53 | 3.29 | 2.97 | 2.60 | 2.54 | 11.47 | 86.05 |

- **Against a fixed target, a small step along LCM-LoRA lowers the loss,** by 28% at a
  fifth of the adapter. That is the case the gradient describes, and it confirms that the
  adapter's direction is a descent direction of this loss. The full adapter is several
  times past that point.
- **With the target moving, the loss rises from the first step.** This loss compares the
  model with itself at a neighbouring timestep. Our reading: the base model's blurry
  predictions at neighbouring timesteps already resemble each other, so the value of the
  loss does not measure how good a few-step model is. Its gradient direction is what carries
  over to the adapters.
- **Limits.** One method's loss, with the script's defaults, which may differ from the
  settings behind the released LCM-LoRA. 400 images, one timestep each. The adversarial and
  distribution-matching losses of the other methods are taken up in section 18.

## 14. One direction for several step counts

Hyper-SD releases adapters for 1, 2, 4 and 8 steps. They come from one method and one
starting point and their top directions agree at 0.85 to 0.99 (section 2), so they are not
independent evidence. The question here is narrower: are the four the same change at
different strengths? One direction per layer was built from all four (the top direction of
the sum of their unit rank-1 changes), and each adapter was reduced to its strength along
it: one number per layer and step count.

**Weights.**

| Hyper-SD adapter for | 1 step | 2 steps | 4 steps | 8 steps |
|---|---:|---:|---:|---:|
| Energy in its own top direction | 96% | 96% | 96% | 95% |
| Energy along the shared direction | 77% | 93% | 93% | 90% |
| Energy along the direction of the other three | 65% | 91% | 91% | 86% |
| Size of its strengths, relative to 4 steps | 1.19 | 1.05 | 1.00 | 0.93 |
| Correlation of its strengths over layers with those for 4 steps | 0.98 | 1.00 | | 0.99 |

- **The strengths are one profile over layers times one number per step count.** That
  product holds 99.3% of the energy of the table of strengths (278 layers by 4 step
  counts). The numbers are 1.19, 1.05, 1.00 and 0.92: fewer steps, a larger change of the
  same shape. The sign agrees in every layer.
- **The 1-step adapter stands apart in direction:** 77% of its energy lies along the
  shared direction, against 90% to 93% for the others.

**Images.** 100 COCO captions (those of section 7, same seeds), no guidance, each step
count with the sampler its release names (TCD for 1 step, DDIM for the others). PickScore,
with the share of the full adapter's gain over the base model in brackets.

![Two captions. Rows: 1, 2, 4 and 8 steps. In each group of seven: no adapter, full adapter, its own top direction, the shared direction at its own strengths, the shared direction with one profile times one number, the shared direction at another step count's strengths, a random direction](../results/study/s16_steps.jpg)

*Rows: 1, 2, 4 and 8 steps. In each group of seven: no adapter, full adapter, its own top
direction, the shared direction at its own strengths, the shared direction with one profile
times one number, the shared direction at another step count's strengths (those for 8
steps in rows 1 and 2, for 1 step in rows 3 and 4), a random direction.*

| Version | 1 step | 2 steps | 4 steps | 8 steps |
|---|---:|---:|---:|---:|
| No adapter | 17.78 | 17.98 | 18.78 | 19.44 |
| Full adapter | 21.44 | 21.65 | 21.92 | 21.92 |
| Its own top direction | 21.11 (91%) | 21.38 (93%) | 21.85 (98%) | 21.86 (97%) |
| Shared direction, its own strengths | 19.96 (60%) | 21.22 (88%) | 21.90 (99%) | 22.06 (106%) |
| Shared direction, one profile times one number | 19.80 (55%) | 21.20 (88%) | 21.90 (99%) | 22.06 (106%) |
| Direction of the other three step counts | 19.55 (48%) | 21.20 (88%) | 21.90 (99%) | 22.05 (105%) |
| Shared direction, strengths of another step count | 19.22 to 19.77 | 21.09 to 21.22 | 21.76 to 21.91 | 22.00 to 22.05 |
| Random direction | 17.78 (0%) | 17.97 (0%) | 18.79 (0%) | 19.45 (0%) |

- **For 2, 4 and 8 steps, one direction and one number per step count are enough.** The
  shared direction keeps 88%, 99% and 106% of the full adapter's gain. Against the
  adapter's own top direction that is -0.15 [-0.24, -0.06] at 2 steps, +0.06 [-0.03, +0.14]
  at 4 and +0.21 [+0.11, +0.30] at 8. Replacing each adapter's strengths by the one-profile
  fit changes nothing measurable (0.01 to 0.02, intervals include zero).
- **Even the number hardly matters.** With the strengths of another step count the score
  moves by at most 0.14 points at 2, 4 and 8 steps. The four sets of strengths differ in
  size by up to 28% (1.19 against 0.93), and the model tolerates that.
- **The 1-step adapter is a different change.** Its own top direction keeps 91% of its
  gain, the shared direction 60% and the direction of the other three 48%. It is also the
  only one sampled with TCD.
- **Control.** A random direction at the adapter's strength scores the same as no adapter.
- **Limits.** One method, one base model, 100 captions, one seed. The four adapters share a
  starting point, so this shows that Hyper-SD's 2, 4 and 8-step adapters are one change,
  not that step count never changes the direction. Whether the direction that independent
  methods share (section 11) also serves at 2 and 8 steps is tested below.

### The direction of other methods at 2 and 8 steps

Run on 30 November on the rented GPU machine (section 7): 500 COCO captions, one seed.
Section 11's leave-one-out adapter is built from the other four methods' 4-step adapters
and run at 2 and at 8 steps on four hosts. LCM-LoRA and TCD use one adapter at every step
count. For PCM and Hyper-SD the full adapter is the release for that step count. Flash
Diffusion is released for 4 steps only, so it is one of the other methods and never the
host. The scale factor is chosen on the development prompts at that step count; the factor
section 11 chose at 4 steps is a second version. PickScore minus the full adapter with a
95% interval, and the share of the full adapter's gain in brackets.

| Host | Steps | No adapter | Full adapter | Its own top direction | Leave-one-out adapter, factor chosen at this step count | Leave-one-out adapter, the 4-step factor | Random direction |
|---|---:|---:|---:|---|---|---|---:|
| LCM-LoRA | 2 | 17.83 | 20.57 | -0.03 [-0.06, -0.00] (99%) | +0.09 [+0.02, +0.15] (103%) | -0.06 [-0.15, +0.02] (98%) | 17.83 (0%) |
| LCM-LoRA | 8 | 17.86 | 21.25 | +0.04 [-0.01, +0.08] (101%) | +0.25 [+0.18, +0.32] (107%) | +0.29 [+0.22, +0.37] (109%) | 17.86 (0%) |
| TCD | 2 | 17.91 | 20.77 | -0.04 [-0.06, -0.02] (99%) | -0.15 [-0.20, -0.10] (95%) | -0.15 [-0.20, -0.10] (95%) | 17.92 (0%) |
| TCD | 8 | 18.68 | 21.38 | +0.02 [-0.01, +0.05] (101%) | +0.30 [+0.25, +0.35] (111%) | +0.30 [+0.25, +0.35] (111%) | 18.68 (0%) |
| PCM | 2 | 18.01 | 21.15 | -0.01 [-0.03, +0.01] (100%) | -0.61 [-0.68, -0.54] (81%) | -1.24 [-1.32, -1.16] (61%) | 18.01 (0%) |
| PCM | 8 | 19.30 | 21.48 | -0.02 [-0.06, +0.02] (99%) | -0.74 [-0.82, -0.66] (66%) | -0.43 [-0.50, -0.36] (80%) | 19.30 (0%) |
| Hyper-SD | 2 | 18.01 | 21.59 | -0.30 [-0.34, -0.26] (92%) | -1.01 [-1.09, -0.94] (72%) | -1.67 [-1.75, -1.58] (53%) | 18.01 (0%) |
| Hyper-SD | 8 | 19.30 | 21.76 | +0.00 [-0.04, +0.04] (100%) | -1.03 [-1.12, -0.95] (58%) | -0.74 [-0.81, -0.67] (70%) | 19.30 (0%) |

Factors chosen at 2 and at 8 steps: 1.0 and 1.0 for LCM-LoRA (1.4 at 4 steps), 0.7 and 0.7
for TCD (0.7), 0.7 and 0.35 for PCM (0.5), 0.7 and 0.35 for Hyper-SD (0.5). Every curve
has its maximum inside the range tried.

- **For LCM-LoRA and TCD the other methods' 4-step direction also serves at 2 and 8
  steps.** The leave-one-out adapter keeps 95% to 111% of the host's gain. At 8 steps it
  scores above the host's own adapter, by 0.25 and 0.30 points.
- **For PCM and Hyper-SD it keeps 58% to 81%,** as at 4 steps (78% and 71%). These are
  again the two hosts sampled with DDIM, and here their full adapter is a separate release
  for each step count.
- **The factor chosen on 16 prompts is not reliable for these two hosts.** At 8 steps the
  factor from 4 steps scores higher than the one chosen at 8 steps (80% and 70% against 66%
  and 58%). At 2 steps it is the other way round (61% and 53% against 81% and 72%).
- **Rank 1 holds at both step counts:** 99% to 101% in seven of the eight cells. Hyper-SD
  at 2 steps keeps 92% (0.30 points lost), as in the table above.
- **Control.** A random direction at the leave-one-out adapter's strength scores the same
  as no adapter.
- **Limits.** One seed. One number per host and step count is tuned, on other prompts. The
  direction always comes from 4-step adapters.

## 15. Which layers take a constant, and why Flash Diffusion did not

Section 7 put a constant in every layer at once. Four methods lost at most 0.15 PickScore
points and Flash Diffusion 0.7. Here the constant goes into one group of layers at a time,
with the top direction kept in the others. 100 COCO captions (those of section 7, same
seeds); the constants are section 7's. Differences are against the same adapter's top
direction, which is what the constant simplifies, with paired bootstrap 95% intervals.

**Where each adapter's change is.** Share of the adapter's energy in the weights and, after
the slash, in what it adds to the layer outputs (16 development prompts, top direction
running).

| Layer group | LCM-LoRA | TCD | PCM | Hyper-SD | Flash Diffusion |
|---|---:|---:|---:|---:|---:|
| Convolutions | 42% / 90% | 34% / 77% | 19% / 60% | 16% / 61% | none |
| Feed-forward | 39% / 6% | 46% / 13% | 49% / 29% | 62% / 26% | none |
| Time and block projections | 8% / 2% | 4% / 2% | 22% / 2% | 5% / 2% | none |
| Cross-attention keys and values | 4% / 1% | 7% / 5% | 4% / 6% | 5% / 5% | 55% / 64% |
| Other attention projections | 7% / 1% | 9% / 3% | 7% / 3% | 12% / 6% | 45% / 36% |

- **Four methods act mostly through convolutions:** 60% to 90% of what they add to the
  outputs. Flash Diffusion changes attention only, and over half of it is in the key and
  value layers of cross-attention.
- **Those 32 layers are the only ones that read the prompt.** Their input is the prompt's
  77 token embeddings, not image features.

**Four methods: the constant in one group.** PickScore minus the top direction.

| Constant in | LCM-LoRA | TCD | PCM | Hyper-SD |
|---|---|---|---|---|
| Convolutions | +0.12 [+0.03, +0.22] | +0.10 [+0.01, +0.19] | +0.13 [+0.02, +0.24] | +0.14 [+0.05, +0.24] |
| Feed-forward | +0.09 [+0.02, +0.16] | +0.01 [-0.06, +0.08] | +0.06 [-0.03, +0.14] | +0.07 [-0.02, +0.16] |
| Time and block projections | +0.10 [+0.01, +0.19] | +0.03 [-0.04, +0.10] | +0.06 [+0.00, +0.12] | +0.10 [+0.01, +0.18] |
| Attention, all eight projections | -0.22 [-0.33, -0.11] | -0.05 [-0.13, +0.02] | -0.02 [-0.08, +0.04] | -0.02 [-0.10, +0.07] |
| Every layer | -0.22 [-0.38, -0.06] | -0.05 [-0.18, +0.09] | -0.12 [-0.27, +0.03] | +0.08 [-0.04, +0.21] |

- **Convolutions, feed-forward layers and projections take a constant at no cost.** In
  convolutions the constant scores 0.10 to 0.14 points above the top direction on all four
  methods.
- **LCM-LoRA's loss is in attention:** -0.22 with constants there only, the same as with
  constants everywhere. The other three lose nothing measurable in attention.

**Flash Diffusion: the constant in one projection type.**

![Three captions. Columns: no adapter, full adapter, top direction, constant in every layer, constant in the value layers only, two constants in the value layers only, two constants in every layer that reads the prompt, coefficient averaged over positions while sampling, the same averages played back](../results/study/s17_flash.jpg)

*Flash Diffusion, three captions. Columns: no adapter, full adapter, top direction, constant
in every layer, constant in the value layers only, two constants in the value layers only,
two constants in every layer that reads the prompt, coefficient averaged over positions
while sampling, the same averages played back.*

| Constant in | PickScore | Minus the top direction | LPIPS to the full adapter |
|---|---:|---|---:|
| Nowhere (top direction) | 21.36 | | 0.24 |
| Query layers | 21.36 | -0.00 [-0.05, +0.04] | 0.25 |
| Output layers | 21.32 | -0.04 [-0.12, +0.03] | 0.32 |
| Key layers | 21.28 | -0.08 [-0.15, -0.02] | 0.28 |
| Value layers | 20.19 | -1.18 [-1.34, -1.02] | 0.67 |
| Every layer | 20.73 | -0.63 [-0.76, -0.51] | 0.49 |
| Every layer but the keys | 20.91 | -0.45 [-0.59, -0.32] | 0.47 |
| Coefficient averaged over positions, while sampling | 19.88 | -1.49 [-1.65, -1.32] | 0.67 |
| The same averages, recorded and played back | 20.91 | -0.46 [-0.60, -0.32] | 0.42 |

- **The loss is in the value layers.** Query and output layers take a constant at no cost.
  The value layers alone cost 1.18 points, more than constants everywhere (0.63), so the
  groups do not simply add up.
- **Key layers explain little.** A constant added to every key changes nothing, because
  softmax ignores a shift common to all keys. That arm gives the same images as removing
  the key layers' change, and costs 0.08.
- **The odd result of section 4 is feedback.** Averaging the coefficient over positions
  while sampling loses 1.49 points. The same averages, recorded from a run with the top
  direction and played back, lose 0.46, less than the constant. Computed while sampling,
  the averages come from a run that has already drifted, and the error feeds itself.

**Why the value layers.** In a cross-attention value layer the coefficient is one number
per token of the prompt. Its size was measured per kind of token, and so was the weight
attention gives each kind.

| Adapter | Start token | Words | End token and padding | Plain mean over the 77 tokens | Attention weight on the start token |
|---|---:|---:|---:|---:|---:|
| LCM-LoRA | 27.3 | 0.5 | 1.7 | 1.8 | 82% |
| TCD | 10.0 | 2.5 | 3.3 | 3.3 | 80% |
| PCM | 9.9 | 2.4 | 3.2 | 3.2 | 81% |
| Hyper-SD | 12.2 | 1.9 | 2.9 | 2.9 | 76% |
| Flash Diffusion | 8.7 | 2.8 | 3.6 | 3.5 | 78% |

Columns 2 to 5: mean absolute coefficient over the 16 cross-attention value layers,
weighted by energy, on 100 COCO captions. A caption has 13.7 tokens on average with start
and end, so about 63 of the 77 are padding. Last column: share of cross-attention weight on
the start token, averaged over the 16 layers, their heads, image positions and steps, on
the 16 development prompts with the top direction running. The words get 9% to 12%.

- **The start token is the same for every prompt.** CLIP's text encoder reads left to
  right, so its first output never depends on the words after it. The coefficient at that
  token varies by less than 0.00001 across captions.
- **Attention reads mostly that token:** 76% to 82% of its weight.
- **One constant per layer is the wrong summary here.** It is the plain mean over 77
  tokens, most of them padding. The start token's coefficient is 2.5 (Flash Diffusion) to
  15 (LCM-LoRA) times that mean, and in 5 of Flash Diffusion's 16 value layers it has the
  opposite sign.
- **It hurts Flash Diffusion most because that is where its change is:** 25% of its weight
  energy is in these value layers, against 1% to 5% for the other four.

**Two constants where the layer reads the prompt.** In the 32 key and value layers of
cross-attention the single constant was replaced by two: one for the start token and one
for the other 76 tokens. Both come from the development prompts and are the same for every
prompt. All other layers keep one constant. PickScore differences are against the full
adapter.

| Method | One constant per layer | Two constants in those 32 layers | Share of the full adapter's gain: one, two |
|---|---|---|---|
| LCM-LoRA | -0.23 [-0.41, -0.05] | +0.10 [-0.07, +0.28] | 93%, 103% |
| TCD | -0.08 [-0.22, +0.05] | +0.08 [-0.05, +0.20] | 97%, 102% |
| PCM | -0.17 [-0.32, -0.02] | -0.01 [-0.16, +0.14] | 94%, 100% |
| Hyper-SD | +0.01 [-0.12, +0.14] | +0.09 [-0.05, +0.22] | 100%, 103% |
| Flash Diffusion | -0.77 [-0.92, -0.62] | -0.35 [-0.48, -0.23] | 79%, 90% |

- **In Flash Diffusion's value layers the loss disappears:** from 1.18 points to 0.04
  [-0.12, +0.05] against the top direction, with the other layers unchanged.
- **With every layer constant, Flash Diffusion's loss falls by more than half.** 0.35
  points against the full adapter, of which 0.13 is the cost of rank 1 itself. What is
  left against the top direction, 0.22, is close to the sum of the single groups (keys
  0.08, outputs 0.04, values 0.04).
- **The other four methods now keep 100% to 103% of the full adapter's gain.** LCM-LoRA's
  loss is gone (+0.32 [+0.21, +0.44] against one constant).
- **The shift is still independent of the prompt.** It needs 32 numbers more than section
  7's version: a second constant in each of the 32 layers.
- **Limits.** 100 captions, one seed, and the numbers differ a little from section 7's at
  500 captions. The split was thought of after the first results on these captions, so it
  had to be repeated on fresh ones; section 7 at scale does that, with the same result.
  Why the base model's attention puts most of its weight on the start token was not looked
  at.

## 16. On fine-tuned versions of the base model

Public adapters are trained on the base model and then used on community fine-tunes of it.
The reduced forms of the earlier sections were applied to two fine-tunes in the same way.
Nothing was fitted or trained on a fine-tune: the directions, constants, scale factors and
trained strengths all come from the base model.

| Fine-tune | Source | Change of the UNet weights, relative to the base weights | The same, in units of LCM-LoRA's change |
|---|---|---:|---:|
| DreamShaper 8 | `Lykon/dreamshaper-8` | 0.215 | 136 |
| Realistic Vision 5.1 | `SG161222/Realistic_Vision_V5.1_noVAE` | 0.168 | 107 |

The change is taken over the 278 layers the adapters change. Both fine-tunes are over a
hundred times further from the base model than an adapter moves it. Each is run with its
own UNet, VAE and text encoder.

100 COCO captions (those of section 7, same seeds), 4 steps without guidance unless stated,
each method with its own sampler. PickScore; in brackets the share of the full adapter's
gain over the same model without an adapter.

| Reference | Base model | DreamShaper 8 | Realistic Vision 5.1 |
|---|---:|---:|---:|
| 25 steps, guidance 7.5 | 21.68 | 22.47 | 22.60 |
| 4 steps, guidance 7.5 | 20.49 | 20.70 | 20.52 |
| 4 steps, no adapter, LCM sampler | 17.87 | 19.23 | 18.90 |
| 4 steps, no adapter, TCD sampler | 18.35 | 20.12 | 19.89 |
| 4 steps, no adapter, DDIM | 18.78 | 20.30 | 20.06 |

| Method | Version | Base model | DreamShaper 8 | Minus full | Realistic Vision 5.1 | Minus full |
|---|---|---:|---:|---|---:|---|
| LCM | full | 21.29 | 22.22 | | 22.28 | |
| | rank 1 | 21.29 (100%) | 22.27 (102%) | +0.05 [-0.02, +0.12] | 22.27 (100%) | -0.02 [-0.11, +0.07] |
| | constant per layer | 21.07 (93%) | 22.50 (110%) | +0.28 [+0.18, +0.39] | 22.40 (103%) | +0.12 [-0.02, +0.25] |
| | from the other four methods | 21.39 (103%) | 22.53 (111%) | +0.32 [+0.17, +0.46] | 22.51 (107%) | +0.23 [+0.08, +0.38] |
| TCD | full | 21.42 | 22.45 | | 22.41 | |
| | rank 1 | 21.38 (99%) | 22.47 (101%) | +0.01 [-0.04, +0.06] | 22.37 (99%) | -0.04 [-0.09, +0.02] |
| | constant per layer | 21.34 (97%) | 22.62 (107%) | +0.17 [+0.07, +0.27] | 22.50 (104%) | +0.09 [-0.02, +0.21] |
| | from the other four methods | 21.59 (105%) | 22.47 (101%) | +0.02 [-0.06, +0.10] | 22.43 (101%) | +0.02 [-0.07, +0.11] |
| PCM | full | 21.70 | 22.49 | | 22.49 | |
| | rank 1 | 21.65 (98%) | 22.60 (105%) | +0.10 [+0.03, +0.18] | 22.47 (99%) | -0.02 [-0.10, +0.06] |
| | constant per layer | 21.53 (94%) | 22.49 (100%) | -0.00 [-0.13, +0.12] | 22.50 (101%) | +0.01 [-0.09, +0.12] |
| | from the other four methods | 20.92 (73%) | 22.10 (82%) | -0.40 [-0.53, -0.26] | 22.00 (80%) | -0.49 [-0.61, -0.37] |
| Hyper-SD | full | 21.92 | 22.60 | | 22.63 | |
| | rank 1 | 21.85 (98%) | 22.54 (97%) | -0.06 [-0.15, +0.03] | 22.57 (98%) | -0.06 [-0.16, +0.04] |
| | constant per layer | 21.93 (100%) | 22.49 (95%) | -0.11 [-0.23, +0.00] | 22.42 (92%) | -0.20 [-0.33, -0.08] |
| | from the other four methods | 20.91 (68%) | 22.19 (82%) | -0.41 [-0.53, -0.30] | 22.07 (78%) | -0.56 [-0.70, -0.42] |
| Flash | full | 21.50 | 22.31 | | 22.42 | |
| | rank 1 | 21.36 (96%) | 22.16 (95%) | -0.15 [-0.23, -0.07] | 22.16 (93%) | -0.26 [-0.34, -0.17] |
| | constant per layer | 20.73 (79%) | 22.04 (91%) | -0.27 [-0.39, -0.16] | 22.08 (90%) | -0.34 [-0.45, -0.23] |
| | from the other four methods | 21.40 (97%) | 22.36 (101%) | +0.04 [-0.08, +0.16] | 22.31 (97%) | -0.10 [-0.25, +0.04] |

"Constant per layer" is section 7's single constant, fitted on the base model. "From the
other four methods" is section 11's adapter, with the scale factor chosen on the base
model.

![DreamShaper 8, two captions. Rows 1 to 3: LCM-LoRA, TCD, Hyper-SD, each with no adapter, full adapter, rank 1, constant per layer, adapter from the other four methods. Row 4: 25 guided steps, 4 guided steps, 4 steps without an adapter, trained strengths on the shared direction, trained strengths on the gradient direction](../results/study/s18_finetune_ds8.jpg)

*DreamShaper 8, two captions. Rows 1 to 3: LCM-LoRA, TCD and Hyper-SD, each with no
adapter, full adapter, rank 1, constant per layer, adapter from the other four methods.
Row 4: 25 guided steps, 4 guided steps, 4 steps without an adapter, strengths trained on
the shared direction, strengths trained on the gradient direction.*

![Realistic Vision 5.1, same layout](../results/study/s18_finetune_rv51.jpg)

*Realistic Vision 5.1, same layout.*

**Strengths trained on the base model** (sections 8 and 12; the runs at the fixed learning
rate), with the gain over the same model at 4 DDIM steps without an adapter.

| Direction of the trained strengths | Base model | DreamShaper 8 | Realistic Vision 5.1 |
|---|---:|---:|---:|
| Shared by the five methods | 20.90 (+2.11) | 21.99 (+1.69) | 21.97 (+1.91) |
| Loss gradient at the base weights | 20.75 (+1.97) | 21.81 (+1.52) | 21.85 (+1.79) |

- **The full adapters work on the fine-tunes, as in practice.** They score 22.2 to 22.6,
  level with each fine-tune's own 25 guided steps.
- **Rank 1 carries over.** Within 0.10 points of the full adapter on four methods on both
  fine-tunes. Flash Diffusion loses 0.15 and 0.26, against 0.13 on the base model.
- **Constants fitted on the base model carry over.** They keep 90% to 110% of the full
  adapter's gain. The constants were measured from the base model's activations and the
  fine-tune's are never consulted. Flash Diffusion loses less than on the base model (0.27
  and 0.34 against 0.77).
- **The adapter built from the other four methods carries over.** As on the base model it
  matches or beats the host's own for LCM-LoRA, TCD and Flash Diffusion. For PCM and
  Hyper-SD it keeps 78% to 82% of the gain (73% and 68% on the base model).
- **Trained strengths keep most of their gain.** 80% and 90% of the gain on the base model
  for the shared direction, 77% and 91% for the gradient direction, which involves no
  public adapter. They end at 21.8 to 22.0, below every full adapter on the same model
  (22.2 to 22.6).
- **The baseline is higher on the fine-tunes.** Without an adapter they score 1.0 to 1.8
  points above the base model at 4 steps, so some gains are smaller in points while the
  shares hold.
- **CMMD stays in the same range.** Against COCO photos, constants give 0.42 to 0.59 and
  the full adapters 0.43 to 0.60 on Realistic Vision 5.1; 0.68 to 1.03 and 0.74 to 1.10 on
  DreamShaper 8, whose style is further from photographs. Without an adapter it is 1.9 to
  2.7.
- **Limits.** Two fine-tunes of one base model, 100 captions, one seed. PickScore favours
  both fine-tunes' styles, so scores compare within a model, not across models. The two
  constants of section 15 were not tried here; they are in the larger run below.

### At 500 captions, and three more fine-tunes

Run on 30 November on the rented GPU machine (section 7). The same test on 500 captions,
with section 15's two constants as a further version and three more fine-tunes. The
base-model column is the same run on the base model. Nothing was fitted or trained on a
fine-tune.

| Fine-tune | Source | Change of the UNet weights, relative to the base weights | The same, in units of LCM-LoRA's change |
|---|---|---:|---:|
| DreamShaper 8 | `Lykon/dreamshaper-8` | 0.215 | 136 |
| Realistic Vision 5.1 | `SG161222/Realistic_Vision_V5.1_noVAE` | 0.168 | 107 |
| epiCRealism | `emilianJR/epiCRealism` | 0.193 | 123 |
| Counterfeit V2.5 (anime) | `gsdf/Counterfeit-V2.5` | 0.272 | 173 |
| Openjourney v4 | `prompthero/openjourney-v4` | 0.002 | 1 |

Openjourney v4's UNet differs from the base model by 0.2% in these layers, about as much
as one LCM-LoRA. Its column is close to a repeat of the base model and is not counted as a
separate fine-tune below.

| Reference (PickScore) | Base model | DreamShaper 8 | Realistic Vision 5.1 | epiCRealism | Counterfeit V2.5 | Openjourney v4 |
|---|---:|---:|---:|---:|---:|---:|
| 25 steps, guidance 7.5 | 21.55 | 22.33 | 22.44 | 22.49 | 21.13 | 21.66 |
| 4 steps, guidance 7.5 | 20.43 | 20.58 | 20.50 | 20.53 | 20.10 | 20.65 |
| 4 steps, no adapter, LCM sampler | 17.85 | 19.02 | 18.87 | 19.25 | 17.84 | 18.12 |
| 4 steps, no adapter, TCD sampler | 18.28 | 19.90 | 19.67 | 20.06 | 18.18 | 18.77 |
| 4 steps, no adapter, DDIM | 18.71 | 20.10 | 19.88 | 20.32 | 18.40 | 19.10 |

PickScore minus the full adapter on the same model, with the share of the full adapter's
gain in brackets. A star marks a difference whose 95% interval excludes zero; the intervals
are 0.04 to 0.15 points wide.

| Method | Version | Base model | DreamShaper 8 | Realistic Vision 5.1 | epiCRealism | Counterfeit V2.5 | Openjourney v4 |
|---|---|---|---|---|---|---|---|
| LCM | full (PickScore) | 21.21 | 22.13 | 22.10 | 22.15 | 20.72 | 21.38 |
| | rank 1 | -0.02 (99%) | +0.04 (101%)* | +0.00 (100%) | +0.02 (101%) | +0.03 (101%) | -0.02 (99%) |
| | constant per layer | -0.15 (96%)* | +0.24 (108%)* | +0.18 (105%)* | +0.11 (104%)* | -0.32 (89%)* | +0.07 (102%)* |
| | two constants | +0.10 (103%)* | +0.27 (109%)* | +0.27 (108%)* | +0.17 (106%)* | +0.01 (100%) | +0.20 (106%)* |
| | from the other four methods | +0.10 (103%)* | +0.19 (106%)* | +0.23 (107%)* | +0.19 (107%)* | +0.20 (107%)* | -0.12 (96%)* |
| TCD | full (PickScore) | 21.32 | 22.31 | 22.31 | 22.28 | 20.88 | 21.46 |
| | rank 1 | -0.02 (99%) | +0.00 (100%) | -0.03 (99%)* | -0.00 (100%) | -0.00 (100%) | -0.00 (100%) |
| | constant per layer | -0.04 (99%) | +0.12 (105%)* | +0.09 (103%)* | +0.07 (103%)* | -0.18 (93%)* | +0.10 (104%)* |
| | two constants | +0.05 (102%) | +0.12 (105%)* | +0.11 (104%)* | +0.08 (104%)* | -0.04 (98%) | +0.13 (105%)* |
| | from the other four methods | +0.14 (105%)* | +0.04 (102%)* | -0.01 (100%) | +0.03 (101%) | +0.00 (100%) | +0.15 (106%)* |
| PCM | full (PickScore) | 21.49 | 22.30 | 22.36 | 22.38 | 20.89 | 21.56 |
| | rank 1 | +0.03 (101%) | +0.06 (103%)* | +0.00 (100%) | +0.02 (101%) | +0.05 (102%)* | +0.07 (103%)* |
| | constant per layer | -0.01 (100%) | +0.02 (101%) | -0.01 (100%) | -0.02 (99%) | -0.22 (91%)* | +0.15 (106%)* |
| | two constants | +0.10 (104%)* | +0.06 (103%)* | +0.03 (101%) | -0.00 (100%) | -0.05 (98%) | +0.19 (108%)* |
| | from the other four methods | -0.65 (77%)* | -0.36 (83%)* | -0.50 (80%)* | -0.32 (84%)* | -0.60 (76%)* | -0.44 (82%)* |
| Hyper-SD | full (PickScore) | 21.79 | 22.41 | 22.49 | 22.50 | 20.99 | 21.67 |
| | rank 1 | -0.04 (99%)* | -0.02 (99%) | -0.05 (98%)* | -0.04 (98%)* | -0.16 (94%)* | -0.10 (96%)* |
| | constant per layer | -0.04 (99%) | -0.09 (96%)* | -0.16 (94%)* | -0.17 (92%)* | -0.27 (90%)* | -0.00 (100%) |
| | two constants | +0.04 (101%) | -0.15 (94%)* | -0.21 (92%)* | -0.23 (90%)* | -0.24 (91%)* | -0.01 (100%) |
| | from the other four methods | -0.92 (70%)* | -0.42 (82%)* | -0.57 (78%)* | -0.40 (82%)* | -0.65 (75%)* | -0.50 (80%)* |
| Flash | full (PickScore) | 21.50 | 22.19 | 22.24 | 22.23 | 20.58 | 21.64 |
| | rank 1 | -0.20 (95%)* | -0.14 (96%)* | -0.23 (93%)* | -0.18 (94%)* | -0.25 (91%)* | -0.17 (95%)* |
| | constant per layer | -0.71 (81%)* | -0.21 (93%)* | -0.29 (91%)* | -0.20 (93%)* | -0.88 (68%)* | -0.46 (87%)* |
| | two constants | -0.37 (90%)* | -0.15 (95%)* | -0.21 (94%)* | -0.16 (95%)* | -0.46 (83%)* | -0.27 (92%)* |
| | from the other four methods | -0.21 (94%)* | +0.02 (101%) | -0.09 (97%)* | -0.02 (99%) | +0.19 (107%)* | -0.31 (91%)* |

![Counterfeit V2.5, two captions, same layout as the two sheets above](../results/study/s18_finetune_cf25.jpg)

*Counterfeit V2.5, same layout as the two sheets above. The two sheets above were made
again from this run.*

Strengths trained on the base model (the pilot runs at the fixed learning rate), with the
gain over the same model at 4 DDIM steps without an adapter:

| Direction of the trained strengths | Base model | DreamShaper 8 | Realistic Vision 5.1 | epiCRealism | Counterfeit V2.5 | Openjourney v4 |
|---|---:|---:|---:|---:|---:|---:|
| Shared by the five methods | 20.78 (+2.07) | 21.77 (+1.67) | 21.80 (+1.92) | 22.02 (+1.71) | 20.25 (+1.85) | 20.97 (+1.87) |
| Loss gradient at the base weights | 20.65 (+1.93) | 21.63 (+1.53) | 21.69 (+1.81) | 21.88 (+1.57) | 20.19 (+1.79) | 20.93 (+1.83) |

- **Rank 1 carries over to every fine-tune.** It keeps 91% to 103% of the full adapter's
  gain in all 25 cells. The lowest cells are Flash Diffusion (91% to 96%), as on the base
  model, and Hyper-SD on Counterfeit V2.5 (94%).
- **Constants fitted on the base model carry over to three of the four.** On DreamShaper
  8, Realistic Vision 5.1 and epiCRealism one constant per layer keeps 91% to 108% and two
  constants 90% to 109%. For LCM-LoRA and TCD the constants score above the full adapter
  there.
- **The anime model is the hard case.** On Counterfeit V2.5 one constant loses 0.18 to 0.32
  points on four methods (89% to 93%) and 0.88 on Flash Diffusion (68%). The second
  constant recovers most of it: 98% to 100% on LCM-LoRA, TCD and PCM, 91% on Hyper-SD and
  83% on Flash Diffusion.
- **The second constant helps Flash Diffusion on every model,** by 0.04 to 0.42 points.
  Hyper-SD does not gain from it: on DreamShaper 8, Realistic Vision 5.1 and epiCRealism
  it is 0.05 to 0.06 lower with two constants than with one.
- **The adapter built from the other four methods behaves as on the base model.** It
  matches or beats the host's own for LCM-LoRA, TCD and Flash Diffusion (97% to 107% on the
  four fine-tunes) and keeps 75% to 84% for PCM and Hyper-SD.
- **Trained strengths keep 81% to 93% of their base-model gain** on the four fine-tunes
  with the shared direction, and 79% to 94% with the gradient direction.
- **CMMD against COCO photos:** with the full adapters 0.42 to 0.60 on Realistic Vision
  5.1, 0.45 to 0.55 on epiCRealism, 0.77 to 1.11 on DreamShaper 8 and 2.45 to 2.90 on
  Counterfeit V2.5, whose drawings are far from photographs. One constant per layer gives
  0.41 to 0.54, 0.43 to 0.53, 0.72 to 1.10 and 2.65 to 3.06.
- **Limits.** One seed. Four fine-tunes that differ from the base model, one of them an
  anime model. PickScore compares within a model, not across models.

## 17. Rank 1 and the constant on SD3 Medium and FLUX.1-dev

Section 5 compared the adapters of these two transformer models in weights only. Here they
are run (30 November, rented GPU machine): 100 COCO captions, one seed, 1024 px, scored at
512 px. Each adapter runs with the steps, guidance, LoRA scale and sampler of its release.
"No adapter" is the base model with the same settings, and the reference is the base model
at 28 steps. The constants are the mean coefficient of the top direction over positions
and the 16 development prompts, as in section 4, one per layer or one per layer and step.

| Model | Adapter | LoRA scale | Steps | Guidance | Sampler |
|---|---|---:|---:|---:|---|
| SD3 Medium | Hyper-SD | 0.125 | 4 | 3.0 | Euler, shift 3 |
| | PCM | 1 | 4 | 1.2 | Euler on PCM's four time points, shift 3 |
| | Flash Diffusion | 0.125 | 4 | 0 | Re-noising after every step |
| FLUX.1-dev | Hyper-SD | 0.125 | 8 | 3.5 | Euler |
| | Turbo-Alpha | 1 | 8 | 3.5 | Euler |
| | TDD | 0.125 | 8 | 2.0 | Euler, 256 prompt tokens |

The top direction per layer holds 85% to 99% of the energy for five of the six adapters
and 37% for Turbo-Alpha. SD3 Medium runs in float32 without its T5 text encoder, as Flash Diffusion's release does
(base reference: 28 steps, guidance 7.0). FLUX.1-dev runs in bfloat16 with its transformer
spread over two GPUs (base reference: 28 steps, guidance 3.5).

![SD3 Medium, two captions. Rows: Hyper-SD, PCM, Flash Diffusion, each with no adapter, full adapter, rank 1, one constant per layer and step, one constant per layer. Last row: the base model at 28 steps](../results/study/s20_sd3.jpg)

*SD3 Medium, two captions. Rows: Hyper-SD, PCM, Flash Diffusion. In each group of five: no
adapter, full adapter, rank 1, one constant per layer and step, one constant per layer.
Last row: the base model at 28 steps.*

**SD3 Medium.** The base model at 28 steps scores 22.80 (CLIP 0.324, CMMD 0.52).

| Adapter | Version | CLIP | PickScore | CMMD | PickScore minus full | Gain kept | Wins against full | LPIPS to the full adapter's image |
|---|---|---:|---:|---:|---|---:|---:|---:|
| Hyper-SD, 4 steps | no adapter | 0.309 | 20.62 | 1.49 | -1.88 [-2.12, -1.65] | | 0.04 | 0.67 |
| | full | 0.322 | 22.50 | 0.49 | | | | |
| | rank 1 | 0.324 | 22.45 | 0.48 | -0.05 [-0.13, +0.04] | 98% | 0.44 | 0.32 |
| | constant per layer and step | 0.323 | 22.42 | 0.44 | -0.09 [-0.21, +0.02] | 95% | 0.47 | 0.35 |
| | constant per layer | 0.322 | 22.31 | 0.46 | -0.20 [-0.30, -0.09] | 90% | 0.38 | 0.43 |
| PCM, 4 steps | no adapter | 0.290 | 20.00 | 2.04 | -2.50 [-2.76, -2.25] | | 0.00 | 0.74 |
| | full | 0.319 | 22.50 | 0.58 | | | | |
| | rank 1 | 0.319 | 22.52 | 0.61 | +0.02 [-0.02, +0.07] | 101% | 0.46 | 0.07 |
| | constant per layer and step | 0.319 | 22.56 | 0.61 | +0.06 [+0.01, +0.12] | 103% | 0.61 | 0.09 |
| | constant per layer | 0.319 | 22.57 | 0.46 | +0.07 [-0.01, +0.16] | 103% | 0.57 | 0.38 |
| Flash Diffusion, 4 steps | no adapter | 0.234 | 18.56 | 3.03 | -4.12 [-4.41, -3.84] | | 0.00 | 0.83 |
| | full | 0.322 | 22.68 | 0.62 | | | | |
| | rank 1 | 0.322 | 22.64 | 0.63 | -0.03 [-0.08, +0.01] | 99% | 0.39 | 0.06 |
| | constant per layer and step | 0.323 | 22.64 | 0.54 | -0.03 [-0.09, +0.02] | 99% | 0.45 | 0.10 |
| | constant per layer | 0.324 | 22.58 | 0.35 | -0.10 [-0.22, +0.01] | 98% | 0.39 | 0.32 |

- **Both reduced forms work on SD3 Medium.** The adapters add 1.9 to 4.1 PickScore points
  over the base model with the same settings. Rank 1 keeps 98% to 101% of that and no
  interval excludes zero. One constant per layer keeps 90% to 103%.
- **Hyper-SD is the one measurable loss with a single constant:** 0.20 points [0.09, 0.30].
  With one constant per step it is 0.09, and the interval includes zero.
- **Flash Diffusion is not an exception here.** With one constant per layer it keeps 98%
  of its gain, against 80% on SD 1.5.
- **For PCM and Flash Diffusion, rank 1 gives nearly the full adapter's image** (LPIPS 0.07
  and 0.06). The constant per layer gives a different image of the same quality (0.32 to
  0.43), as on SD 1.5.
- **CMMD does not get worse:** the constant per layer gives 0.35 to 0.46, the full
  adapters 0.49 to 0.62.

![FLUX.1-dev, two captions. Rows: Hyper-SD, Turbo-Alpha, TDD, each with no adapter, full adapter, rank 1, one constant per layer and step, one constant per layer. Last row: the base model at 28 steps](../results/study/s20_flux.jpg)

*FLUX.1-dev, same layout. Rows: Hyper-SD, Turbo-Alpha, TDD.*

**FLUX.1-dev.** The base model at 28 steps scores 23.29 (CLIP 0.314, CMMD 0.73).

| Adapter | Version | CLIP | PickScore | CMMD | PickScore minus full | Gain kept | Wins against full | LPIPS to the full adapter's image |
|---|---|---:|---:|---:|---|---:|---:|---:|
| Hyper-SD, 8 steps | no adapter | 0.319 | 22.95 | 0.56 | -0.45 [-0.60, -0.30] | | 0.26 | 0.53 |
| | full | 0.314 | 23.40 | 0.75 | | | | |
| | rank 1 | 0.315 | 23.35 | 0.74 | -0.05 [-0.08, -0.01] | 90% | 0.49 | 0.13 |
| | constant per layer and step | 0.315 | 23.33 | 0.73 | -0.07 [-0.14, -0.01] | 84% | 0.38 | 0.22 |
| | constant per layer | 0.316 | 23.23 | 0.73 | -0.17 [-0.25, -0.09] | 63% | 0.30 | 0.31 |
| Turbo-Alpha, 8 steps | no adapter | 0.319 | 22.95 | 0.56 | -0.41 [-0.54, -0.28] | | 0.22 | 0.47 |
| | full | 0.313 | 23.36 | 0.73 | | | | |
| | rank 1 | 0.317 | 23.24 | 0.67 | -0.12 [-0.21, -0.03] | 71% | 0.40 | 0.34 |
| | constant per layer and step | 0.317 | 23.27 | 0.65 | -0.09 [-0.19, +0.00] | 78% | 0.42 | 0.33 |
| | constant per layer | 0.316 | 23.26 | 0.68 | -0.11 [-0.20, -0.01] | 74% | 0.39 | 0.34 |
| TDD, 8 steps | no adapter | 0.319 | 22.92 | 0.56 | -0.08 [-0.22, +0.05] | | 0.44 | 0.52 |
| | full | 0.313 | 23.00 | 0.71 | | | | |
| | rank 1 | 0.314 | 22.97 | 0.69 | -0.03 [-0.10, +0.03] | | 0.52 | 0.11 |
| | constant per layer and step | 0.314 | 22.91 | 0.65 | -0.09 [-0.18, +0.01] | | 0.34 | 0.20 |
| | constant per layer | 0.314 | 22.96 | 0.65 | -0.04 [-0.14, +0.06] | | 0.51 | 0.29 |

- **On FLUX.1-dev this test has little room.** At 8 steps the base model without an
  adapter already scores 22.95, which is 0.34 below its own 28 steps. Hyper-SD and
  Turbo-Alpha add 0.45 and 0.41 points. TDD adds 0.08 and the interval includes zero, so
  its rows test nothing and no share is given for them.
- **Rank 1 keeps most of the small gain for Hyper-SD (90%) and less for Turbo-Alpha
  (71%).** Turbo-Alpha is the adapter whose top direction holds 37% of the energy, so a
  loss was expected.
- **One constant per layer keeps 63% (Hyper-SD) and 74% (Turbo-Alpha).** In points the
  losses are 0.17 and 0.11, about the size of Hyper-SD's loss on SD3 Medium (0.20). Against
  a gain of 0.4 points they are a large share.
- **By CMMD the base model without an adapter is closest to the COCO photos** (0.56,
  against 0.71 to 0.75 with an adapter and 0.73 at 28 steps). The image sheet shows why
  the room is small: the 8-step images without an adapter are already sharp.
- **So FLUX.1-dev neither confirms nor contradicts the SD3 result.** A test at fewer steps,
  where the base model fails, would be needed.
- **Limits of this section.** 100 captions, one seed, no FID. SD3 Medium without T5. The
  two constants of section 15 were not tried on either model. Settings follow each
  release; no setting was tuned.

## 18. The direction in a distribution-matching and an adversarial loss

Sections 12 and 13 took the gradient at the base weights for a plain teacher-matching loss
and for LCM's consistency loss. DMD2, Flash Diffusion, Hyper-SD and PCM add two other kinds
of term, and each needs a second network. Here each second network is put in the simplest
state it has at the start of training. These definitions are our choices.

- **Student.** The base model as a one-step denoiser: the latent of a COCO photo is noised
  to one of the timesteps 999, 749, 499, 249 and the student predicts the clean latent. The
  prediction is noised again to a random timestep before either loss sees it, as in DMD2.
- **Distribution matching,** in DMD2's form. A "real" model (the base model with guidance
  7.5) and a "fake" model of the student's outputs both predict the clean latent, and their
  difference is the gradient on the student's output. Training starts the fake model as a
  copy of the base model, and the gradient is taken there. The difference is then the base
  model's own guidance term.
- **Adversarial.** The discriminator is a small head on the bottleneck features of the
  frozen base UNet, the design DMD2, SDXL-Lightning and Flash Diffusion share. A head is
  trained to tell photo latents from the student's predictions on half of the images, and
  the student's gradient is taken on the other half; then the halves swap. The head stops
  at the pass where its loss on a fifth of its training images, kept aside, is lowest.

400 COCO photos with their captions, used for no score. The top direction per layer of each
gradient is compared as in section 12.

| Gradient against | Distribution matching: output side | Input side | Layers going down the gradient | Adversarial: output side | Input side | Layers going down the gradient |
|---|---:|---:|---:|---:|---:|---:|
| The direction the five methods share | 0.33 | 0.59 | 96% | 0.30 | 0.59 | 93% |
| LCM-LoRA | 0.33 | 0.61 | 93% | 0.31 | 0.61 | 92% |
| TCD | 0.31 | 0.45 | 96% | 0.29 | 0.45 | 94% |
| PCM (4-step, LCM-like) | 0.23, 0.24 | 0.34, 0.41 | 92%, 93% | 0.20, 0.26 | 0.34, 0.40 | 92%, 91% |
| Flash Diffusion | 0.18 | 0.30 | 83% | 0.20 | 0.30 | 80% |
| Hyper-SD 1, 2, 4, 8-step | 0.21, 0.21, 0.19, 0.17 | 0.31 to 0.37 | 79% to 84% | 0.18, 0.17, 0.15, 0.13 | 0.31 to 0.37 | 81% to 85% |
| Fully fine-tuned: DMD2, LCM, 2-Rectified Flow | 0.14, 0.13, 0.09 | 0.33, 0.37, 0.12 | 68%, 69%, 56% | 0.17, 0.14, 0.08 | 0.33, 0.37, 0.12 | 75%, 72%, 49% |
| Style adapters (3) | 0.03 to 0.05 | 0.09 to 0.19 | 44% to 66% | 0.03 to 0.04 | 0.10 to 0.20 | 38% to 44% |
| Random directions | 0.03 | | | 0.03 | | |
| The plain loss's gradient (section 12) | 0.61 | 0.86 | 97% | 0.50 | 0.88 | 93% |
| The consistency loss's gradient (section 13) | 0.72 | 0.92 | 99% | 0.59 | 0.93 | 95% |
| The other of these two gradients | 0.52 | 0.93 | 96% | 0.52 | 0.93 | 96% |
| Its own two halves (even against odd images) | 0.57 | 0.89 | | 0.66 | 0.92 | |

- **Both gradients agree with the shared direction at about 0.3** (0.33 and 0.30), against
  0.03 for random directions and 0.03 to 0.05 for the style adapters. The plain loss gave
  0.44 and the consistency loss 0.40. In 96% and 93% of the layers the shared direction
  goes down these gradients.
- **Four losses point much the same way.** The four gradients agree with each other at 0.50
  to 0.72. The two halves of the images agree at 0.57 and 0.66 for these two losses, so
  the agreement between losses is about as high as 400 images can show.
- **A loss does not pick out the methods that use it.** Flash Diffusion is trained with
  distribution-matching and adversarial terms, yet it agrees with these two gradients at
  0.18 and 0.20. LCM-LoRA and TCD, which use neither term, agree at 0.29 to 0.33. Among the
  fully fine-tuned models, DMD2, trained with both terms, is no closer (0.14 and 0.17) than
  the LCM model (0.13 and 0.14). The order of the methods is the one sections 12 and 13
  found: LCM-LoRA and TCD closest, Hyper-SD furthest.
- **Where they agree.** With the shared direction the agreement is highest in the up
  blocks (0.36 and 0.34) and lowest in the down blocks (0.21 and 0.19); by layer type it is
  lowest in cross-attention (0.23 and 0.17).
- **The discriminator is weak at low noise.** The two heads are right on 72% of the images
  they were not trained on: 82% to 87% at timestep 999 and 52% to 54% at 249. The
  adversarial gradient therefore comes mostly from the noisier timesteps.
- **Limits.** All four gradients pass through the same network at the same weights, which
  by itself gives them something in common; the comparison that carries the result is
  with the adapters and the controls. The second networks are in their starting state, not
  as they are later in training. The distribution-matching gradient at the start is the
  guidance term, so it also restates section 4's link to guidance. 400 images, one base
  model.

## What this means for the proposal

| Earlier hypothesis (second version) | Result at this scale |
|---|---|
| Other adapters are also near rank 1 | Held for all five methods on prompt alignment |
| Output directions agree across methods | Held: 0.29 to 0.76 against 0.02 to 0.07 for controls |
| The agreement is functional | Held on three of five hosts and partly on two, with one scale factor chosen on other prompts (section 11) |
| Location agrees across adapters | Held on energy (decoder 80% to 94%) and by ablation on four methods (section 10) |
| A shared direction is usable | Held on prompt alignment for three of four hosts, with one scale; on PickScore for held-out captions in section 11 |

New at this stage, and not in any earlier version: the constant-per-layer result and the
guidance comparison. The third version of the proposal was built around them.

| Hypothesis in the one-page proposal and the fourth version | Status after sections 5 to 16 (24 November) |
|---|---|
| H1: one direction per layer | Held for the LoRAs on four base models; not for fully fine-tuned few-step models. Rank 1 also holds when the adapter is used on two fine-tunes of SD 1.5 (section 16) |
| H2: independent methods agree | Held on four base models and against full fine-tunes. In function, an adapter built from the other four methods matches the host's own on three of five methods and keeps about 70% of the gain on two; the same on two fine-tunes (about 80% on those two). Within one method, Hyper-SD's 2, 4 and 8-step adapters are one direction at different strengths (section 14) |
| H3: a fixed vector per layer | Held for four of five methods on SD 1.5 (500 captions) and four of four on SDXL (100 captions). The exception is explained: with a second constant for the start token in the 32 layers that read the prompt, Flash Diffusion keeps 90% of its gain instead of 79% and the other four 100% to 103% (section 15, 100 captions). Constants fitted on the base model also work on two fine-tunes (section 16) |
| H4: train only the strength | Pilot positive. 1,112 strengths reach 21.08, level with a free vector of 1.26 million numbers (20.97 to 21.03) and 1.4 above a random direction. The direction can be read from a loss gradient at the base weights instead of from adapters (20.95). Strengths trained on the base model keep 77% to 91% of their gain on two fine-tunes |

After the larger runs of 29 and 30 November. "Holds" for H1 and H3 at 5,000 captions is
read against the thresholds proposed before the run (at least 90% of the PickScore gain
kept, FID at most 2 points higher), which the advisor has still to confirm.

| Hypothesis | Status after the larger runs |
|---|---|
| H1: one direction per layer | In function at 5,000 captions and three seeds: rank 1 keeps 95% to 101% of the gain on all five SD 1.5 methods. FID is unchanged on four and 2.0 points higher on Hyper-SD, which is on the limit. It also holds on SDXL at 500 captions (within 0.14 points), on SD3 Medium (98% to 101%), on four SD 1.5 fine-tunes (91% to 103%) and at 2 and 8 steps. On FLUX.1-dev the test has too little room: 90% and 71% of a 0.4-point gain |
| H2: independent methods agree | In function at 1,000 captions: the adapter built from the other four methods keeps 103%, 105% and 93% of the gain on LCM-LoRA, TCD and Flash Diffusion, and 78% and 71% on PCM and Hyper-SD. The same split at 2 and 8 steps and on four fine-tunes. So it holds fully on three of five hosts and to about three quarters on two |
| H3: a fixed vector per layer | One constant per layer holds on four of five SD 1.5 methods at 5,000 captions (96% to 101%, FID equal or lower) and fails on Flash Diffusion (80%). With the second constant: 102% to 105% on four and 89% on Flash Diffusion, just under the threshold, on fresh captions too. It holds on SDXL (within 0.11 points), on SD3 Medium (90% to 103%), and with the base model's constants on three of four SD 1.5 fine-tunes and two SDXL fine-tunes. The anime fine-tune needs the second constant |
| H4: train only the strength | Positive, with a limit. At 2,000 captions and three seeds the strengths reach 21.02, against 19.92 on a random direction and 20.91 on the loss-gradient direction. More training does not help them (20.99 at a tenth of the captions), and the gap to the public adapters stays at 0.2 to 0.8 points. A free vector is now 0.08 higher, so the direction saves trained numbers and does not add quality. One strength per block is too few |
| The direction and the losses (section 18) | The gradients of four few-step losses at the base weights agree with each other at 0.50 to 0.72 and with the shared direction at 0.30 to 0.44. The direction is not tied to one kind of loss |

## Reproduce

Sections 1 to 16 at their first sizes, on the laptop:

```bash
.venv/bin/python scripts/study/s1_weights.py         # sections 1 and 2; no image generation
.venv/bin/python scripts/study/fig_agreement.py      # the agreement figure
.venv/bin/python scripts/study/s5_lineage.py         # starting-point check
.venv/bin/python scripts/study/s4_base_alignment.py  # relation to the base weights
.venv/bin/python scripts/study/s2_function.py        # section 1 function table and swaps
.venv/bin/python scripts/study/s6_strength.py        # scale factors
.venv/bin/python scripts/study/s3_mechanism.py       # section 4
.venv/bin/python scripts/study/s8_other_models.py    # section 5; adapters only, about 11 GB
.venv/bin/python scripts/study/fig_models.py         # the four-model figure
.venv/bin/python scripts/study/s9_full_models.py     # section 6; about 14 GB of checkpoints
.venv/bin/python scripts/study/s7_quality.py 500 50 --skip '*_const2'  # section 7 images; needs COCO val2014 captions and photos
.venv/bin/python scripts/study/s10_train_shift.py    # section 8
.venv/bin/python scripts/study/s7_score.py                      # scores section 7
.venv/bin/python scripts/study/s7_score.py --no-fid --trained   # scores section 8
.venv/bin/python scripts/study/s11_sdxl.py 100 25    # section 9 images; SDXL base, about 7 GB
.venv/bin/python scripts/study/s7_score.py --sdxl    # scores section 9
.venv/bin/python scripts/study/s12_ablation.py 50    # section 10 images
.venv/bin/python scripts/study/s7_score.py --no-fid --ablation  # scores section 10
.venv/bin/python scripts/study/s13_transfer.py 100 50           # section 11 images
.venv/bin/python scripts/study/s7_score.py --no-fid --transfer  # scores section 11
.venv/bin/python scripts/study/s14_gradient.py                  # section 12; no image generation
.venv/bin/python scripts/study/s10_train_shift.py gradient gradrank1  # section 12 training; score with --trained
.venv/bin/python scripts/study/s15_loss_gradient.py 400 200     # section 13; needs the COCO photos
.venv/bin/python scripts/study/s10_train_shift.py strength_lr random_lr gradient_lr bias_adam bias_row bias_sgd  # sections 8 and 12 with searched learning rates
.venv/bin/python scripts/study/s16_steps.py 100 50              # section 14 images
.venv/bin/python scripts/study/s7_score.py --no-fid --steps     # scores section 14
.venv/bin/python scripts/study/s17_layer_types.py measure       # section 15: how the coefficient varies
.venv/bin/python scripts/study/s17_layer_types.py 100           # section 15 images
.venv/bin/python scripts/study/s7_score.py --no-fid --kinds     # scores section 15
.venv/bin/python scripts/study/s17_layer_types.py table         # section 15 tables
.venv/bin/python scripts/study/s17_layer_types.py tokens 100    # section 15: coefficient per token; text encoder only
.venv/bin/python scripts/study/s17_layer_types.py attention     # section 15: attention weight per token
.venv/bin/python scripts/study/s18_finetunes.py ds8 100 50      # section 16 images; rv51 likewise; about 3 GB per fine-tune
.venv/bin/python scripts/study/s7_score.py --no-fid --ft_ds8    # scores section 16; --ft_rv51 likewise
.venv/bin/python scripts/study/s18_finetunes.py distance ds8    # how far the fine-tune is from the base; rv51 likewise
.venv/bin/python scripts/study/s18_finetunes.py table           # section 16 table
.venv/bin/python scripts/study/fig_sheets.py                    # image sheets of sections 14 to 17
```

The larger runs of 29 and 30 November, on a machine with two CUDA GPUs. With `--share`
(or `WSP_SHARE=1` for the scripts other than `s7_quality.py`) several copies of one
command divide the work between them; three copies per 24 GB card for SD 1.5, two for
SDXL. [`research_ideas/gpu-plan.md`](../research_ideas/gpu-plan.md) has the order, the
settings and the measured times.

```bash
python scripts/study/s7_quality.py 5000 50 --seed 0 --share      # section 7 at scale; seeds 1 and 2 with --skip '*_const_step'
python scripts/study/s7_score.py --seed 0                        # one table per seed, with FID and KID
python scripts/study/s7_seeds.py                                 # mean over the seeds, and the fresh-caption table
S10_TRAIN=2000 S10_EPOCHS=4 S10_EVAL=500 S10_DECAY=cosine S10_SEED=0 \
  python scripts/study/s10_train_shift.py strength_lr            # section 8, longer runs; likewise random_lr gradient_lr strength_block bias_adam bias_row, seeds 0 to 2
python scripts/study/s7_score.py --no-fid --long                 # scores them
python scripts/study/s11_sdxl.py 500 25                          # section 9 at 500 captions
python scripts/study/s11_sdxl.py 200 25 jug9                     # an SDXL fine-tune; anim31 likewise
python scripts/study/s7_score.py --no-fid --sdxl                 # --sdxlft_jug9 and --sdxlft_anim31 for the fine-tunes
python scripts/study/s13_transfer.py 1000 50                     # section 11 at 1,000 captions; score with --transfer
python scripts/study/s19_steps_transfer.py 0                     # section 14: choose the factors at 2 and 8 steps
python scripts/study/s19_steps_transfer.py 500 50                # its images
python scripts/study/s7_score.py --no-fid --steptransfer
python scripts/study/s19_steps_transfer.py table
python scripts/study/s18_finetunes.py base 500 50                # section 16 at 500 captions; ds8 rv51 epic oj4 cf25 likewise
python scripts/study/s7_score.py --no-fid --ft_base              # likewise per model, then s18_finetunes.py table
python scripts/study/s20_transformers.py sd3 0                   # section 17: fit the constants; needs access to the gated model
python scripts/study/s20_transformers.py sd3 100 50              # its images; flux likewise, on two GPUs
python scripts/study/s7_score.py --no-fid --sd3                  # --flux likewise
python scripts/study/s21_other_losses.py 400                     # section 18; needs the COCO photos
```

The first run downloads about 2 GB of adapters from Hugging Face. Install with
`pip install -e '.[dev,study]'`; the `study` extra adds clean-fid for FID and KID. On the
laptop above, the image-generating scripts of sections 1 to 4 take about two hours in
total. From the run logs, section 9 takes about 2.6 hours, section 10 about 0.8, section
11 about 1.3 including the search on the development prompts, section 8 about 16 minutes per
variant (more with the learning-rate search) and section 12's gradient 11 minutes. Section
14 takes about 1.5 hours, section 15 about 1.3 and section 16 about 1.4 per fine-tune.
On the two RTX 4090 cards the larger runs took 41 hours: 16.6 hours for the images of
section 7 at scale and 5 to 7 hours to score each seed beside them, 10.5 hours for the 22
training runs, 9 hours for sections 9, 11, 14 and 16, 3.6 hours for section 17 and 7
minutes for section 18's adversarial part. Outputs are in `results/study/`.
