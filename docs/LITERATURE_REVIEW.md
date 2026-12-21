# Literature review

**What do distillation methods agree on?** Background and related work for the
[project proposal](../research_ideas/proposal.md). Written 15 November 2026. The papers
were last looked at on 24 November 2026; the columns that quote this project's
[results](RESULTS.md) were brought up to section 18 on 30 November 2026. A further search
on 3 and 4 December 2026 added section 11 and changed one row of section 10. One method
(YOSO) was added to section 5 on 5 December 2026, and a sentence on this project's own
solver baseline to section 11; one on its split of style LoRAs and one on its reading
of diversity followed on 6 December, and a second reference in one row of section 10.
Section 12, from a search of 10 December 2026, places the work that the studies of the
December run answer to, with a new mark, [E], for how it is known. That run took place
from 14 to 19 December 2026; its results are in the [README](../README.md) and the paper
draft ([`paper/`](../paper/)), and this review is not set against them yet.

The project asks whether few-step "acceleration" adapters trained with different
distillation methods make the same change to a diffusion model, what that change is, and
whether it can be had without full distillation. This review covers
the work that question rests on, the work closest to it, and what is still open. A
plain-language introduction to the same ideas is in
[plan-explained.md](../research_ideas/plan-explained.md); the reading order, with a
question for each paper, is in the [study guide](../research_ideas/study-guide.md).

## How far to trust this review

No paper here had been read in full by the author on 24 November 2026, and this review
has not yet been revised against the author's own reading. Each citation carries a mark
for how it is known:

| Mark | Meaning |
|---|---|
| **[A]** | Read in full or in large part by an automated reader on 15 November 2026 |
| **[R]** | Read in full or in main text by an automated reader on 19 November 2026 |
| **[S]** | Confirmed by a web search (abstract, summary or snippet) on 10-15 November 2026 |
| **[M]** | Description written from memory and unverified |
| **[D]** | Read in full or in part by an automated reader on 3 or 4 December 2026 |
| **[C]** | Known from the model card and the arXiv listing, read by an automated reader on 5 December 2026; the paper was not read |
| **[E]** | Checked on its arXiv page (title, authors, date, abstract) by an automated reader on 10 to 12 December 2026; not read in full |

Every arXiv number in this review, whatever its mark, was checked against the arXiv
listing on 24 November 2026 and opens the paper named. Citations without a mark (LoRA-GA
and LoRA-One) are known from a web search on 21 November. The arXiv numbers of section 11
were checked against the arXiv listing on 4 December 2026 and open the papers named. The
figures quoted there from 2611.26627 and 2611.32991 were also checked against the text of
those two papers; the other descriptions and figures marked [D] come from the automated
reader alone. The papers of section 12 are known at the level of [E]: what is said of them
goes no further than their abstracts, and the sentence on why each matters is this
project's reading. One is known a little better: of WaDi's journal version
([2612.12549](https://arxiv.org/abs/2612.12549)) an automated reader also read appendix
B-B, the definitions of its weight statistics, on 12 December 2026.

Open each paper before citing it. Claims about what a paper does **not** do are the least
reliable kind and matter most for positioning, so check those first.

## 1. Why few steps is hard

A diffusion model generates an image by removing noise in many small steps (DDPM,
[2006.11239](https://arxiv.org/abs/2006.11239) [M]). DDIM
([2010.02502](https://arxiv.org/abs/2010.02502) [M]) showed the same trained model can be
sampled deterministically with fewer steps, by treating sampling as solving an ordinary
differential equation. Stable Diffusion runs this process in a compressed latent space
([2112.10752](https://arxiv.org/abs/2112.10752) [M]).

Two facts make few steps hard:

- **Each step is a straight-line approximation of a curved path.** With 4 steps the
  approximation error is large, and an unmodified model gives blurry, off-prompt images.
  This is the "no adapter" row in our pilots (CLIP 0.218 against 0.320 with the adapter).
- **Guidance doubles the cost.** Classifier-free guidance
  ([2207.12598](https://arxiv.org/abs/2207.12598) [M]) runs the network twice per step and
  extrapolates between the two outputs. Text-to-image models depend on it for prompt
  alignment.

The second fact matters for this project. Most acceleration adapters are trained to
include the effect of guidance, so they are run without it. An adapter's weight change
therefore mixes two things: skipping steps, and built-in guidance. Section 3 returns to
this.

## 2. Faster sampling without retraining

One line of work keeps the weights and changes the sampler.

- **Better solvers.** DPM-Solver ([2206.00927](https://arxiv.org/abs/2206.00927) [M]) and
  its successors use higher-order updates and reach good quality at 10 to 20 steps. Below
  that they degrade.
- **Corrections for accumulated error.** Epsilon Scaling
  ([2308.15321](https://arxiv.org/abs/2308.15321) [S]) scales the predicted noise down
  slightly; the Time-Shift Sampler ([2305.15583](https://arxiv.org/abs/2305.15583) [S])
  feeds the network a shifted timestep. Both address "exposure bias": at sampling time the
  network sees inputs that differ from its training inputs.
- **Network feature re-weighting.** FreeU ([2309.11497](https://arxiv.org/abs/2309.11497)
  [M]) rescales the UNet's backbone and skip features at inference. It is useful here as
  evidence that the decoder half of the UNet controls detail and denoising strength.

**Relation to this project.** The project began with an experiment, since removed from
the repository, in which LLM agents edited the weights of a small model. They converged on
edits that reproduce the second group above, and the same correction applied in the
sampler gave nearly identical images. That result is why the project moved from
sampler-like edits to distillation, which changes what the network computes and reaches 1
to 4 steps.

## 3. Step distillation

Distillation trains a student network to do in a few steps what the teacher does in many.
The methods differ in what the student is asked to match.

| Family | Idea | Methods |
|---|---|---|
| Progressive | Each student step matches two teacher steps; repeat to halve again | Progressive distillation, [2202.00512](https://arxiv.org/abs/2202.00512) [M] |
| Consistency (trajectory) | Any point on a sampling path must map to the same final image | Consistency models, [2303.01469](https://arxiv.org/abs/2303.01469) [M]; LCM, [2310.04378](https://arxiv.org/abs/2310.04378) [M]; TCD, [2402.19159](https://arxiv.org/abs/2402.19159) [M]; PCM, [2405.18407](https://arxiv.org/abs/2405.18407) [M] |
| Distribution matching | The set of student images must match the set of teacher images; no per-path target | DMD, [2311.18828](https://arxiv.org/abs/2311.18828) [M]; DMD2, [2405.14867](https://arxiv.org/abs/2405.14867) [M] |
| Adversarial | A discriminator judges student outputs | ADD / SDXL-Turbo, [2311.17042](https://arxiv.org/abs/2311.17042) [M]; SDXL-Lightning, [2402.13929](https://arxiv.org/abs/2402.13929) [M] |
| Hybrid | Several of the losses above in one method | Hyper-SD (consistency on path segments, adversarial, human preference), [2404.13686](https://arxiv.org/abs/2404.13686) [M]; Flash Diffusion (teacher matching, adversarial, distribution matching), [2406.02347](https://arxiv.org/abs/2406.02347) [M]; TDD (consistency with chosen target timesteps), [2409.01347](https://arxiv.org/abs/2409.01347) [M] |
| Flow straightening | Make the sampling path straight, so few steps suffice | Rectified flow, [2209.03003](https://arxiv.org/abs/2209.03003) [M]; InstaFlow, [2309.06380](https://arxiv.org/abs/2309.06380) [M]; PeRFlow, [2405.07510](https://arxiv.org/abs/2405.07510) [S] |

Three points from this literature shape the project:

- **The objectives are different in kind.** Consistency methods supervise each sampling
  path. Distribution-matching and adversarial methods supervise only the output
  distribution. There is no prior reason to expect the same weight change from both. That
  is what makes agreement, if found, a finding.
- **The papers compare images, not weights.** Each reports FID, CLIP score or a
  preference score against earlier methods. A search found none that compares what the
  trained students changed [S].
- **Guidance is usually distilled in.** LCM trains the student to reproduce the guided
  teacher, and most later methods do the same. Guidance distillation was first studied
  separately (Meng et al., [2210.03142](https://arxiv.org/abs/2210.03142) [M]). Two recent
  papers argue that few-step evaluation is confounded by this: Guidance Matters
  ([2602.22570](https://arxiv.org/abs/2602.22570) [S]) and AGD
  ([2503.07274](https://arxiv.org/abs/2503.07274) [S]). Our "no adapter" baseline has
  this confound. Section 7 of the results adds a guided baseline at 4 steps: it matches
  the adapters on CLIP score and is 0.8 to 1.4 PickScore points below them.

## 4. LoRA and the low-rank structure of fine-tuning

**LoRA** (Hu et al., [2106.09685](https://arxiv.org/abs/2106.09685) [M]) freezes a
pretrained weight matrix `W` and learns its change as a product of two thin matrices,
`ΔW = B·A`, of rank at most `r`. It was motivated by an earlier finding that fine-tuning
succeeds inside a very low-dimensional subspace of the weights (Aghajanyan et al.,
[2012.13255](https://arxiv.org/abs/2012.13255) [M]).

Section 7 of the LoRA paper is the direct ancestor of our analysis [M]. It takes the
singular value decomposition of trained adapters and reports that the top singular
directions are shared between adapters of different rank and between random seeds, while
the remaining directions are not. Our results have the same shape, more extreme: in all
five methods one direction per layer carries the adapter, and the other 63 add little.

Later work adds four cautions:

- **Dominant LoRA directions may be artifacts of LoRA.** Shuttleworth et al.
  ([2410.21228](https://arxiv.org/abs/2410.21228) [S]) show that LoRA introduces
  high-ranking singular directions that are nearly orthogonal to those of the pretrained
  weights, and that full fine-tuning does not. They call these "intruder dimensions". Our
  rank-1 direction may be one. If so, "methods agree" could mean "LoRA training produces
  similar intruders", not "distillation has one solution". Comparing against a
  non-acceleration LoRA tests this.
- **The two sides of a LoRA behave differently.** A 2026 preprint
  ([2606.23740](https://arxiv.org/abs/2606.23740) [S]) reports that across random seeds
  the output-side directions agree almost perfectly (0.99) and the input-side directions
  do not (0.07). Our first study compares both sides. Across independent acceleration
  methods both agree (output 0.29 to 0.76, input 0.33 to 0.69). Across style adapters
  only the input side shows any agreement (0.14 to 0.43), so the output side is the one
  that separates acceleration from other tasks.
- **Truncating a LoRA is known.** Compress then Serve
  ([2407.00066](https://arxiv.org/abs/2407.00066) [S]) compresses adapters by per-adapter
  SVD and by a shared basis. Step-distillation LoRAs for the Wan video models are
  published at ranks from 4 to 256 [S]. The project cannot claim rank reduction as a
  contribution; it uses rank 1 as a tool.
- **A LoRA is expected to follow its first gradient.** LoRA-GA
  ([2407.05000](https://arxiv.org/abs/2407.05000), NeurIPS 2024) initialises the adapter
  from the singular vectors of the full gradient at the pretrained weights. LoRA-One
  ([2502.01235](https://arxiv.org/abs/2502.01235), ICML 2025) proves, for a linear model,
  that LoRA's factors align with the top singular subspace of the one-step full gradient.
  Both are known here from a web search on 21 November 2026 (abstract level). They are about
  language models and one task at a time. For this project they turn section 12 of the
  results into an explanation: if every method's loss has a similar top gradient direction
  at the base weights, their adapters should agree. We measured this for a plain loss
  (0.44 with the shared direction) and for LCM's consistency loss (0.40); the two gradients
  agree with each other at 0.67. The adapters agree with each other more than with either
  gradient (up to 0.76), so the first gradient is part of the explanation, not all of it.

## 5. Acceleration as an adapter

**LCM-LoRA** ([2311.05556](https://arxiv.org/abs/2311.05556) [M]) showed that consistency
distillation can be trained as a LoRA instead of a full model. The authors call the
result an "acceleration vector", and show it can be added to fine-tuned versions of the
same base model and combined with style LoRAs. Section 16 of the results repeats that
transfer with reduced forms of five adapters: the top direction, a constant per layer and
strengths trained on the base model all carry over to two fine-tunes. The vocabulary comes
from **task arithmetic** (Ilharco et al., [2212.04089](https://arxiv.org/abs/2212.04089) [M]), where
weight differences are treated as vectors that can be added, negated and scaled.

Most later methods also release LoRA versions. For Stable Diffusion 1.5 the study uses
nine: LCM-LoRA, TCD, two PCM versions, Hyper-SD at 1, 2, 4 and 8 steps, and Flash
Diffusion. A DMD2 LoRA exists for SDXL only, where eight methods have public adapters;
SD3 Medium and FLUX.1-dev have three each (section 5 of the results). PeRFlow releases
its result as delta weights that transfer across pipelines [S].

A sixth LoRA for Stable Diffusion 1.5 was added on 5 December 2026: **YOSO** (Luo et al.,
[2403.12931](https://arxiv.org/abs/2403.12931) [C]), which by its title trains a one-step
model as a self-cooperative diffusion GAN. Its LoRA has LCM-LoRA's shape (rank 64, the same
278 layers) and its model card recommends 2 steps with a guidance scale of 1.5. It was not
among the adapters the tests were designed on, so section 21 of the results uses it as a
method held back: it is 99% one direction per layer, agrees with the five at 0.17 to 0.34,
and its bias alone scores what the full LoRA scores.

This is what makes the project possible on a laptop. The few-step ability of each method
exists as a small public file for the same base model, so methods can be compared in
weight space without any training.

## 6. What is known about the weights of distilled models

This is the closest prior work.

**WaDi** (Wang et al., CVPR 2026, [2603.08258](https://arxiv.org/abs/2603.08258) [A]) is
the nearest paper. It compares fully distilled checkpoints with their teachers (DMD2
against SD 1.5, and a distilled PixArt-α) and decomposes the weight change into norm and
direction. Direction changes by about 2.2% and norm by about 0.1%, a ratio near 22. It
also reports that keeping 30% of the rank of the change recovers 93% of the effect, and
proposes a rotation-based adapter (LoRaD) for one-step distillation that works best at
rank 256.

| | WaDi | This project |
|---|---|---|
| Object studied | Full distilled checkpoints | Published LoRA adapters |
| Methods compared | One per base model | Five on one base model |
| Breakdown by block or layer type | No | Yes |
| Rank result | 30% of rank for 93% | 1 of 64 directions keeps the adapter's PickScore to within 0.04 points on four methods and 0.20 on the fifth (5,000 captions, three seeds) |
| What it trains | A rotation-based adapter, best at rank 256 | 1,112 strengths on a fixed direction, which end 0.2 to 0.8 PickScore points below the public adapters |

The rank results looked contradictory, and section 6 of the results explains most of the
difference: it is full fine-tuning against LoRA. A fully fine-tuned DMD2 student, WaDi's
own object, is not rank 1 in our measurement either. It needs 22% of the rank for 90% of
the energy, in the same range as WaDi's figure, although the two are measured differently.
Concentration in one direction belongs to the LoRAs.
The direction itself does not: the full fine-tunes share it at 0.12 to 0.38.

**MTEO** ([2603.22375](https://arxiv.org/abs/2603.22375) [A]) gets few-step sampling by
training only per-step, per-layer time embeddings on a frozen backbone. It contains no
adapter analysis. It sits in tension with our pilot, where the time-embedding projections
hold 1% of LCM-LoRA's energy and recover nothing alone. Section 10 of the results agrees:
in four methods the time projections can be removed with no measurable loss. Both can be
true: the time path may be a sufficient route that LoRA distillation does not take.

Our results suggest a closer link. In four of five methods, the adapter's main direction
can be replaced by a fixed vector added to each layer's output. The fifth, Flash
Diffusion, needs a second vector for the start token in the layers that read the prompt
(section 15 of the results). A vector per layer and
step gives images closer to the full adapter's, though not a higher PickScore. A learned
time embedding per layer is one way to supply exactly that: a step-dependent constant.
Whether MTEO's embeddings and our constants are the same change is an open question in
the proposal.

**B-LoRA** (Frenkel et al., ECCV 2024, [2403.14572](https://arxiv.org/abs/2403.14572)
[S]) is the precedent for block-level analysis. It finds that two specific SDXL blocks
are enough to capture style and content separately. It studies personalisation, not
acceleration.

**DART** ([2609.20051](https://arxiv.org/abs/2609.20051) [S]) studies singular values and
subspace rotation when style LoRAs are reused on step-distilled video models. Known from
a snippet only; the overlap looks partial.

**Gandikota and Bau** ([2503.10637](https://arxiv.org/abs/2503.10637) [S]) is related
interpretability work on distilled diffusion models. Known from a search result only;
read it for what distillation changes in model behaviour.

A targeted search found no paper that ablates which layers matter inside a few-step
distillation LoRA [S]. That is a small number of searches, not proof.

### Changes that do not depend on the input

The first study found that the adapters act almost like a constant added to each layer.
Three lines of work are close to that and must be read before claiming it:

- **Bias-only tuning.** BitFit (Ben Zaken et al., [2106.10199](https://arxiv.org/abs/2106.10199)
  [M]) fine-tunes only bias terms in language models. DiffFit (Xie et al.,
  [2304.06648](https://arxiv.org/abs/2304.06648) [M]) extends it to diffusion
  transformers with added scale factors. Both are for adapting to new data, not for
  few-step sampling; a search found neither applied to step distillation [S].
- **Rank-one adapters.** 1LoRA (Quercia et al., WACV 2026 [S]) proposes a rank-one
  adapter and reports it competitive with LoRA. Known from a supplement snippet only.
- **Exposure-bias corrections** (section 2) shift or rescale the network's prediction by
  amounts that depend only on the step. Our constants live inside the network, per layer,
  but the idea is related.

Read in full on 19 November 2026, with what each leaves open:

- **MTEO** ([2603.22375](https://arxiv.org/abs/2603.22375) [R]) keeps the backbone frozen
  and learns a time embedding per step and per layer for few-step sampling (SD 1.5 FID
  14.93 and 12.92 at 3 and 4 steps, against 36.04 and 24.02 for DDIM). It is the closest
  work to our training pilot. It does not analyse existing adapters and gives no shared
  direction.
- **ReSeed** ([2610.37110](https://arxiv.org/abs/2610.37110), 27 October 2026 [R]) adds a
  constant bias per block to an already distilled student to restore diversity. The
  constant is an add-on for diversity, not the acceleration itself.
- **WaDi** ([2603.08258](https://arxiv.org/abs/2603.08258) [R], main text) compares DMD2
  students with their teachers and finds the change low-rank ("30% of the rank recovers
  93%"). The lowest rank tried is 64, and no two distillation methods are compared.
- **Community rank-1 resizes.** Rank-1 versions of LCM, Turbo and Lightning adapters have
  circulated on model hubs since December 2023, without measurement. So "rank 1 is enough"
  is known in practice; what is new is measuring it across methods and what the one
  direction is.
- **The intruder-dimensions paper** ([2410.21228](https://arxiv.org/abs/2410.21228) [R]),
  the Universal Weight Subspace Hypothesis ([2512.05117](https://arxiv.org/abs/2512.05117)
  [R]) and DART ([2609.20051](https://arxiv.org/abs/2609.20051) [R]) do not cover few-step
  adapters.

**CASA** (Wang et al., ICML 2026, [2605.01929](https://arxiv.org/abs/2605.01929) [S])
studies why style adapters fail on step-distilled video models. It reports that
distillation and LoRA both leave the singular values of the weights nearly unchanged and
act by rotating singular subspaces. That fits WaDi's finding and ours (new directions,
small in norm). It does not compare distillation methods with each other.

## 7. Do separately trained networks find the same solution?

The main question is an instance of an older one.

- **Shared LoRA subspaces.** EigenLoRAx (Kaushik et al., CVPR 2025,
  [2502.04700](https://arxiv.org/abs/2502.04700) [S]) runs a principal-component analysis
  across many LoRAs for one base model, finds a small shared subspace, and trains new
  tasks as coefficients in it. The Universal Weight Subspace Hypothesis
  ([2512.05117](https://arxiv.org/abs/2512.05117) [A]) extends this to a general claim
  that networks trained on different tasks converge to a shared low-rank subspace. Its
  diffusion evidence is about 300 SDXL style LoRAs, 16 components, evaluated with CLIP
  score, with no acceleration adapters and no random-subspace control. "Share"
  ([2602.06043](https://arxiv.org/abs/2602.06043) [S]) applies the idea to continual
  learning.
- **What our data says.** The three style adapters in the first study do not share
  output directions with each other (0.02 to 0.03, the random value), including two
  trained on the same painter. That is three adapters against the paper's hundreds, and
  top directions against its 16-component subspaces, so it does not contradict the paper;
  it does show that the strong agreement among acceleration adapters is not something
  every LoRA on this model has.
- **Consequence for this project.** "Adapters share a subspace" is already claimed in
  general. Our claim has to be narrower and better controlled: adapters that differ by
  *distillation objective*, compared against random directions and against a style LoRA,
  with a functional test. If acceleration adapters agree with each other no more than
  with a style LoRA, the shared structure belongs to the base model or to LoRA, not to
  distillation.
- **Representation similarity.** SVCCA ([1706.05806](https://arxiv.org/abs/1706.05806)
  [M]) and CKA ([1905.00414](https://arxiv.org/abs/1905.00414) [M]) compare what networks
  compute, and document how similarity scores mislead without baselines. The Platonic
  Representation Hypothesis ([2405.07987](https://arxiv.org/abs/2405.07987) [M]) argues
  that different models converge on similar representations.
- **Permutation symmetry.** Git Re-Basin ([2209.04836](https://arxiv.org/abs/2209.04836)
  [M]) shows that independently trained networks often differ only by a reordering of
  hidden units. This does not apply directly here, which is an advantage of the setting:
  all adapters are deltas on the *same* frozen base model, so their coordinates are
  already aligned and can be compared directly.

## 8. Tools for comparing weight changes

- **Singular value decomposition.** By the Eckart-Young theorem, keeping the top `k`
  singular directions is the best rank-`k` approximation of a matrix. This justifies
  truncation as the way to ask "how many directions matter".
- **Cosine between top directions.** Valid when each adapter is close to rank 1. Singular
  vectors have arbitrary sign, so the absolute value is used.
- **Principal angles between subspaces.** The general tool when more than one direction
  matters. The LoRA paper's subspace-similarity score is a normalised version [M]. This
  is the fallback if other adapters are not near rank 1.
- **Baselines.** In high dimensions two random unit vectors have a cosine near zero, with
  a spread of about one over the square root of the dimension. Every agreement number
  needs this reference, and a same-method reference (Hyper-SD at different step counts)
  for the upper end. Section 14 of the results looks at that reference itself: the 2, 4
  and 8-step adapters are one direction at different strengths.
- **Functional tests.** Similar weights do not guarantee similar behaviour, and
  dissimilar weights do not rule it out. Swapping, projecting and averaging directions,
  then generating images, is the check.

## 9. Evaluation

| Metric | What it measures | Limit | Source |
|---|---|---|---|
| LPIPS | Perceptual distance between two images | Needs a reference image; measures closeness, not quality | [1801.03924](https://arxiv.org/abs/1801.03924) [M] |
| CLIP score | Agreement between image and prompt | Insensitive to detail and artifacts | [2103.00020](https://arxiv.org/abs/2103.00020) [M] |
| FID | Distance between sets of generated and real images | Depends on resizing; noisy below tens of thousands of images | [1706.08500](https://arxiv.org/abs/1706.08500) [M] |
| clean-FID | FID with the resizing problems fixed | Same sample-size limits | [2104.11222](https://arxiv.org/abs/2104.11222) [M] |
| CMMD | Alternative to FID using CLIP features | Newer, fewer published comparisons | [2401.09603](https://arxiv.org/abs/2401.09603) [M] |
| HPSv2, ImageReward, PickScore | Predicted human preference | Learned from specific user populations | [2306.09341](https://arxiv.org/abs/2306.09341), [2304.05977](https://arxiv.org/abs/2304.05977), [2305.01569](https://arxiv.org/abs/2305.01569) [M] |

The first study uses LPIPS distance to the full adapter's image and CLIP score. That
shows a truncated adapter behaves like the full one. It does not show the images are
good. The later sections add PickScore, CMMD, clean-FID and KID on 100 to 500 COCO
captions, and the run of 29 and 30 November on 5,000 captions with three seeds. Its FID is
against the 5,000 real photos of the same captions, so it compares within our tables and
only loosely with published 30,000-image numbers.

## 10. The gap

Putting the sections together, with what the first study adds:

| Question | Status in the literature | This project (see `docs/RESULTS.md`) |
|---|---|---|
| Can few-step ability be stored as a low-rank adapter? | Yes: LCM-LoRA and successors | |
| Can LoRAs be truncated? | Yes: known in research and in community practice | Down to rank 1, in five methods: 95% to 101% of the PickScore gain kept at 5,000 captions and three seeds, also on SDXL and SD3 Medium; community rank-1 resizes exist without measurement |
| How do distilled weights differ from the teacher's? | WaDi, for full checkpoints, one method per model | New directions, not the base model's dominant ones; full fine-tunes are not rank 1 but share the adapters' top direction (0.12 to 0.38) |
| Which blocks and layer types carry acceleration? | No paper found | Decoder holds 80% to 94% of energy in nine adapters; removing the up blocks loses 81% to 98% of the gain in four methods, and convolutions matter most |
| Do many LoRAs share a subspace? | Claimed for style LoRAs, without a random control | Style adapters: no shared output direction |
| **Do adapters from different distillation methods share directions?** | **No paper found** | **Yes, partly: 0.29 to 0.76 against 0.02 random and 0.16 to 0.21 for directions that follow the activations (results, section 26); also on SDXL, SD3 Medium and FLUX.1-dev** |
| **Is the agreement specific to distillation, and functional?** | **No paper found** | **Specific: yes. Functional: an adapter built from the other four methods, with one scale chosen on other prompts, keeps 93% to 105% of the host's gain on three of five methods and 71% and 78% on two (1,000 captions); the same split at 2 and 8 steps** |
| **What does the shared direction do?** | **No paper found for few-step adapters; MTEO, ReSeed and bias tuning are adjacent. The same form is shown for RL post-training and for language-model LoRAs (section 11)** | **Close to a constant per layer on four of five methods: 96% to 101% of the gain at 5,000 captions and three seeds, with FID equal or lower; also on SDXL and SD3 Medium. Flash Diffusion keeps 80%, and 89% with a second constant for the start token where a layer reads the prompt. Partly guidance. A strength per layer on the direction can be trained; a free vector with a thousand times more numbers ends 0.08 points higher** |
| **Where does the shared direction come from?** | **LoRA-GA and LoRA-One: a LoRA follows the top directions of its first gradient (language models, one task)** | **The gradients at the base weights of four losses (plain few-step, LCM's consistency, distribution matching, adversarial) agree with it at 0.30 to 0.44 and with each other at 0.50 to 0.72; strengths trained on the gradient direction work with no adapter** |

The project's contribution is the last four rows. The larger tests of 29 and 30 November
left them standing, with the limits given in the cells.

Results from this review that could undercut it, and the control for each:

1. Agreement that is generic to LoRAs on this base model (sections 4 and 7): the
   style-adapter control. Passed in the first study.
2. Agreement inherited from a shared starting point: the weak-direction check. Passed for
   all pairs of different methods.
3. A rank-1 structure that is an artifact of LoRA training (section 4): comparison with
   fully distilled checkpoints, as in WaDi. Done for three students: concentration in one
   direction is specific to the LoRAs, the direction itself is not.
4. An effect that is mostly built-in guidance (section 3): partly true at the first step.
   At 5,000 captions the base model with guidance at 4 steps scores 20.42 PickScore and
   33.9 FID, against 21.13 to 21.71 and 21.0 to 33.0 for the adapters. That guided base
   uses a plain DDIM sampler and twice the network evaluations; stronger samplers and a
   comparison at matched guidance have not been run (section 11).
5. A constant-shift result that is already known (sections 6 and 11): MTEO and ReSeed
   were read in full, and neither reports it for existing adapters. Two papers of November
   2026 report the same form for RL post-training and for language-model LoRAs, so the
   form is no longer new; for few-step adapters no paper was found.
6. Agreement that comes from shared training data: cannot be settled with public adapters.
7. A gradient result that LoRA theory already predicts (section 4): the new part would be
   that different distillation losses share the top gradient direction. Shown for a plain
   loss and for LCM's consistency loss (section 13 of the results), and for a
   distribution-matching and an adversarial loss with their second networks in the starting
   state (section 18).

## 11. Added on 4 December 2026: the closest work, found after the results

A search on 3 and 4 December 2026 (nine automated readers, about 250 queries) looked for
work that overlaps the results at scale. It found no paper that compares distillation
adapters from different methods in weight space, none that reduces few-step adapters to a
bias, and no bias-only training with a consistency or distribution-matching loss. That is
absence in a search, not proof. It did find the work below, which changes how the results
have to be placed. What it asks of the project is in the
[paper plan](../research_ideas/paper-plan.md).

**The same form of claim, for other kinds of fine-tuning.**

- **RL post-training** ([2611.26627](https://arxiv.org/abs/2611.26627), 19 November 2026
  [D]). Fixed, prompt-independent vectors added to block outputs and fitted to match the
  RL-tuned model's output recover 90.0% to 96.3% of the reward gain on six image models,
  at up to 17 H100 GPU-hours per model. Its training-free vectors, the mean difference of
  block outputs, recover 12.2% to 79.0%, and the RL LoRA cut to rank 1 keeps 43.1% and
  62.8%. It states "no claim of necessity", gives an attention identity for how a shared
  shift becomes prompt-specific, and backs its shares with paired bootstrap intervals,
  scorers outside the reward and a rater study. It does not cover step distillation and
  does not compare weights.
- **Language-model LoRAs** ([2611.32991](https://arxiv.org/abs/2611.32991), 24 November
  2026 [D]). Keeping only the part of a LoRA's output that is shared by all inputs keeps
  85% of its gain over 18 models; removing that part still keeps 61%; one trained constant
  vector per layer matches a rank-8 LoRA (0.746 against 0.745 mean accuracy). For a LoRA
  with random weights the change of each input already has a cosine of 0.84 (tasks) and
  0.66 (behaviours) with that LoRA's own shared part, against 0.91 and 0.84 for trained
  ones, so a large shared part is not by itself a sign of what was learned. "An adapter is
  mostly a constant" is therefore now a general claim. What is left to this project is
  the object (step distillation), the agreement between independent methods, a constant
  read off the adapter without training, and the gradient account. This project's own
  split of three style LoRAs for SD 1.5 gives numbers of that kind: the bias alone keeps
  70% to 108% of the shift the LoRA gives every image, and the LoRA without it keeps 17%
  to 38% with the bias read from COCO captions. For the five few-step adapters the
  second number is 3% to 12%. The gap is there with guidance, without it and on top of
  LCM-LoRA at 4 steps, so the few-step adapters differ from these LoRAs by degree
  ([results](RESULTS.md), section 24; 50 captions for the style LoRAs).
- **Earlier.** [2507.08218](https://arxiv.org/abs/2507.08218) [D] says a LoRA "essentially
  adds a constant steering vector" for one language-model task;
  [2603.00425](https://arxiv.org/abs/2603.00425) [D] turns weight updates into activation
  shifts to first order.
- **Which counts as prior work.** ICML 2027 treats work made public less than two months
  before the full-paper deadline as concurrent (read on icml.cc, 4 December 2026). With
  the deadline on 22 January 2027, 2611.26627 is prior work by three days and 2611.32991
  is concurrent.

**Diversity of distilled models.** ReSeed (section 6), ReDiverse
([2611.18550](https://arxiv.org/abs/2611.18550), 13 November 2026 [D]), Gandikota and Bau
([2503.10637](https://arxiv.org/abs/2503.10637) [D]) and DP-DMD
([2602.03139](https://arxiv.org/abs/2602.03139) [D]) all place the loss of diversity at
the first, high-noise step. TWIST ([2611.33895](https://arxiv.org/abs/2611.33895), 25
November 2026 [D]) and Naeem et al. ([2002.09797](https://arxiv.org/abs/2002.09797) [D])
show that recall-type scores can rise while fidelity falls. The measure these papers use
is the distance between images of one prompt over 8 to 10 seeds in DINO features. This
project has that distance over three seeds in CLIP features, from embeddings stored by the
5,000-caption run: the five adapters are not closer together between seeds than the base
model at 25 steps with guidance (0.91 to 1.13 times its distance), but their recall
against the photos is lower, 0.13 to 0.24 against 0.27 ([results](RESULTS.md), section
25).

**Guidance.** Decoupled DMD ([2511.22677](https://arxiv.org/abs/2511.22677), 27 November
2025 [D]) splits the distribution-matching gradient into a guidance term and a matching
term and calls the first the engine of few-step conversion. Guidance Matters (section 3;
26 February 2026) compares methods at a matched effective guidance scale. As far as their
training scripts and papers say, all five SD 1.5 adapters used here were distilled from a
guided teacher (the settings of TCD's SD 1.5 adapter and of Hyper-SD are not fully
documented); they are run without guidance. Public pairs of one
method with and without built-in guidance exist (PCM's "normalcfg" and "smallcfg"
adapters, Hyper-SD's "CFG" adapters; both on the model hub on 4 December) and have not
been compared in weights.

**Samplers.** S-Finish ([2612.05142](https://arxiv.org/abs/2612.05142), 3 December 2026
[D]) reports guided DPM-Solver++ on SD 1.5 at PickScore 20.46 with 4 steps and 21.14 with
8, that is 8 and 16 network evaluations, and describes a distilled student's contribution
as a learned shift. Learned solvers with 4 to 20 numbers (PAS,
[2411.06503](https://arxiv.org/abs/2411.06503); LD3,
[2405.15506](https://arxiv.org/abs/2405.15506); S4S,
[2502.17423](https://arxiv.org/abs/2502.17423); DyWeight,
[2603.11607](https://arxiv.org/abs/2603.11607) [D]) improve guided few-step FID. No
training-free result without guidance at 4 evaluations was found. This project's own run
of the base model with guidance (DDIM, DPM-Solver++ and UniPC at library settings;
[results](RESULTS.md), section 22) gives 20.56 at 8 evaluations and 21.33 at 16 on 200
COCO captions, near the values S-Finish reports on its own prompts; none of the learned
solvers was run. Glance
([2512.02899](https://arxiv.org/abs/2512.02899), 2 December 2025 [D]) trains acceleration
LoRAs from a single sample.

**Why a LoRA would write a bias.** The split of a gradient into (mean error) times (mean
input) plus a covariance term is written out for diffusion transformers in
[2605.06169](https://arxiv.org/abs/2605.06169) [D] and for classifiers by Papyan
([2008.11865](https://arxiv.org/abs/2008.11865) [D]). The spike that a non-zero mean
puts into activation statistics is in 2512.04299 (section 4) and in MAC
([2506.08464](https://arxiv.org/abs/2506.08464) [D]). LoRA-One assumes centred inputs,
which removes exactly this term. No paper was found that states the mechanism for LoRA,
or that tests it by centring a LoRA's input or by giving the LoRA a bias.

## 12. Added on 10 December 2026: what the December studies answer to

A search on 10 December 2026 (six automated readers, about 200 queries) looked for the
work that the studies of the December run answer to. Those studies and the rules they are
read by are in the [analysis plan](ANALYSIS_PLAN.md). The run took place from 14 to 19
December 2026, after this section was written. Its results are in the
[README](../README.md) and the paper draft ([`paper/`](../paper/)), and nothing below is
set against them. Every paper here is marked [E] and dated by
its first arXiv version. Like the search of section 11, this one found no paper that
compares few-step adapters of different methods in weight space, reduces one to a constant
per layer, or trains a bias alone with a distillation loss. That is absence in a search,
not proof. Under the ICML 2027 rule of section 11, work first made public after 22
November 2026 is concurrent.

**A fine-tune as a constant shift.** Section 11's two papers are not alone.

- **One Offset, Many Models** ([2611.39674](https://arxiv.org/abs/2611.39674), 29 November
  2026 [E]) splits each weight update of 31 released fine-tunes of small decision models
  into a constant offset and a remainder, and finds that a shared offset alone yields much
  of the gain. It is study 22's split, on another object; concurrent, but the nearest
  design a reviewer will know. Its abstract, read again on 14 December, also gives the
  other half: without its offset a release keeps a median 94% of its gain, so the offset
  is "sufficient, not necessary". The pilots here point the other way for few-step
  adapters, which keep 2% to 19% without their bias. The objects, the measures and the
  way of removing differ, so the two numbers are not one comparison; study 40's two
  removals and study 24's families are what would make it one.
- **Bias-only adaptation** ([2505.18706](https://arxiv.org/abs/2505.18706), 24 May 2025
  [E]): one steering vector per layer, trained with reinforcement learning, matches fully
  RL-tuned reasoning models. With Small Vectors, Big Effects
  ([2509.06608](https://arxiv.org/abs/2509.06608), 8 September 2025 [E]) and label-free
  steering ([2609.18587](https://arxiv.org/abs/2609.18587), 16 September 2026 [E]) it
  makes a trained vector per layer a known form, so the trained vectors of studies 10, 28
  and 50 are not new as a form; the bias read off public adapters is.
- **Trained edits of representations.** RED
  ([2402.15179](https://arxiv.org/abs/2402.15179), 23 February 2024 [E]), LoFiT
  ([2406.01563](https://arxiv.org/abs/2406.01563), 3 June 2024 [E]) and ReFT
  ([2404.03592](https://arxiv.org/abs/2404.03592), 4 April 2024 [E]) train scales, offsets
  or low-rank edits of hidden states in language models and stay competitive with LoRA.
  ReFT's edit depends on the input: it is the step above a constant.
- **What a bias can and cannot do.** Prefix-tuning theory
  ([2310.19698](https://arxiv.org/abs/2310.19698), 30 October 2023 [E]) shows that
  prefixes can only bias an attention layer's output in a fixed direction, a known
  restricted class that elicits what the base model can already do. Learned biases on
  random weights ([2407.00957](https://arxiv.org/abs/2407.00957), 1 July 2024 [E]) can
  approximate any continuous function, so a trained bias that reaches an adapter's score
  says little by itself; the claim has to rest on the bias read off the adapter.
- **A fine-tune read as a mean difference.** Narrow fine-tuning leaves readable traces
  ([2510.13900](https://arxiv.org/abs/2510.13900), 14 October 2025 [E]): mean activation
  differences reveal what a model was fine-tuned on, a standard model-diffing tool. A
  reviewer can read a constant as the generic sign of an objective that is the same for
  every sample. In the other direction, Base Models Know How to Reason
  ([2510.07364](https://arxiv.org/abs/2510.07364), 8 October 2025 [E]) finds that RL
  re-orchestrates what the base model has while supervised fine-tuning installs new
  mechanisms, a prior against "distillation is a shift" that the paper has to answer.
  Study 61 calibrates the read-off on teachers with a planted constant and on one whose
  change has no mean.
- **Distilling a shifted teacher.** Subliminal learning
  ([2606.00995](https://arxiv.org/abs/2606.00995), 31 May 2026 [E]): a student trained on
  the outputs of a steered teacher learns the steering vector, and needs an adaptive
  optimiser to do so. If a guided teacher differs from the unguided student by a nearly
  constant shift, it predicts a bias; it bears on study 50 and on the gradient account,
  and study 61 distils a teacher with a planted constant on purpose.
- **The names of the controls.** Optimal ablation
  ([2409.09951](https://arxiv.org/abs/2409.09951), 16 September 2024 [E]) compares ways of
  replacing a component's output. In its terms the bias read off is a mean ablation of the
  LoRA branch, a trained constant an optimal one, and study 57's exchange of the branch
  output between two images what interpretability work calls a resample ablation.
- **Diffusion models.** SHIFT ([2604.09213](https://arxiv.org/abs/2604.09213), 10 April
  2026 [E]) steers diffusion transformers with vectors learned from contrasting prompts,
  and Calibri ([2603.24800](https://arxiv.org/abs/2603.24800), 25 March 2026 [E]) tunes
  one scale per block, about 100 numbers, and needs fewer steps: with MTEO, the low end of
  "few trained numbers". StudentProbe ([2612.10628](https://arxiv.org/abs/2612.10628), 7
  December 2026 [E], concurrent) finds that attention and features survive in distilled
  video students. A probe of 23 teacher and distilled models
  ([2607.03256](https://arxiv.org/abs/2607.03256), 3 July 2026 [E]) compares few-step
  students by their responses to perturbations, by behaviour and, by its abstract, not by
  weights.

**Shared LoRA directions that are generic.** Study 58 reads the five methods' agreement
against 29 unrelated public LoRAs of SD 1.5, a larger reference than the three style LoRAs
of section 7, for the reason these papers give.

- **Crowded in B-Space** ([2604.16826](https://arxiv.org/abs/2604.16826), 18 April 2026
  [E]): independently trained LoRAs over-share directions of their output side. Shared
  output directions across unrelated LoRAs on one base are thus reported as generic, at
  least in language models.
- **LoRASpace** ([2610.27444](https://arxiv.org/abs/2610.27444), 20 October 2026 [E]): a
  pool of LoRAs needs far fewer directions than its summed ranks. With EigenLoRAx and the
  Universal Weight Subspace Hypothesis (section 7), a third claim that LoRA pools overlap.
- **Backbone-specific LoRA geometry** ([2611.27201](https://arxiv.org/abs/2611.27201), 20
  November 2026 [E]): LoRA update directions are signatures of the backbone they were
  trained on, with a bound on their correlation (CLIP models). Agreement between runs on
  one base is expected; what is left to the gradient account is that the losses differ.
- **Which side does the work.** Asymmetry in low-rank adapters
  ([2402.16842](https://arxiv.org/abs/2402.16842), 26 February 2024 [E]) finds that the
  output side does most of the work and a random, frozen input side nearly as well;
  compare the output and input sides of section 4.
- **The same direction from different fine-tunes.** Emergent misalignment
  ([2506.11618](https://arxiv.org/abs/2506.11618), 13 June 2025 [E]): different fine-tunes
  for one behaviour share a direction, shown by moving an intervention from one to the
  other. It is the precedent for agreement between methods tested in function.
- **Rank 1 and the first gradient.** When Is Rank-1 Enough?
  ([2602.01522](https://arxiv.org/abs/2602.01522), 2 February 2026 [E]) ties the trouble
  of rank-1 LoRAs in multimodal language models to the gap between image and text
  features, and starts the LoRA along that gap: the nearest published statement of section
  11's "why a LoRA would write a bias". On Task Vectors and Gradients
  ([2508.16082](https://arxiv.org/abs/2508.16082), 22 August 2025 [E]) shows that a
  one-epoch task vector is a scaled negative gradient and that the first epoch dominates,
  so LoRA-GA's and LoRA-One's point holds for full fine-tuning in vision as well.
  LoRA-Squeeze ([2602.10993](https://arxiv.org/abs/2602.10993), 11 February 2026 [E])
  finds that a LoRA trained at a high rank and then cut often beats one trained at the low
  rank: a rank-1 cut that works does not mean rank 1 can be trained, which study 35's
  rank-1 and rank-256 LoRAs test for one recipe.

**WaDi's journal version** ([2612.12549](https://arxiv.org/abs/2612.12549), 8 December
2026 [E]; appendix B-B read on 12 December). By its abstract, distillation changes the
direction of the weights far more than their norm, and the rotation adapter is now part of
variational score distillation for one-step and few-step generators; the sentence of
section 6 that calls it one-step describes the CVPR version. Appendix B-B writes a weight
matrix as unit columns times their norms: the norm change is the mean relative change of
the column norms, the direction change the mean distance between the unit columns. Study
58 computes both for the five adapters with these definitions and calls the result
"direction, not norm" if their ratio is 5 or more on all five. How the paper averages over
layers is not spelled out there; study 58 takes a plain mean. It is concurrent under the
ICML rule. Study 60 reads the mean shift of two fully fine-tuned few-step students, the
kind of change this paper describes.

**Guidance as a mean shift.** Study 55 asks whether the bias is the base model's own
guidance, a moved timestep or a correction that could sit outside the layers; these papers
are why.

- **The mechanisms of guidance** ([2505.19210](https://arxiv.org/abs/2505.19210), 25 May
  2025 [E]): in a linear model, classifier-free guidance is a mean-shift term plus
  contrastive principal components, and the picture holds for nonlinear models at most
  noise levels. A reviewer will say the bias is that mean shift distilled into the
  weights; study 55 (b) measures the share of the bias along the base model's
  caption-averaged guidance vector.
- **Shift, then concentration.** Mode collapse under guidance
  ([2611.33719](https://arxiv.org/abs/2611.33719), 25 November 2026 [E], concurrent)
  derives a shift and a concentration effect in a Gaussian mixture, and stage-wise
  dynamics ([2509.22007](https://arxiv.org/abs/2509.22007), 26 September 2025 [E]) an
  early shift of direction before modes separate. Both put guidance's shift where a
  constant could stand in for it, and tie it to the loss of diversity of section 11.
- **Guidance moved elsewhere.** DICE ([2502.03726](https://arxiv.org/abs/2502.03726), 6
  February 2025 [E]) and TeEFusion ([2507.18192](https://arxiv.org/abs/2507.18192), 24
  July 2025 [E]) distil guidance into the text embeddings, which is why study 55 trains a
  constant shift of the text embedding; a refined start noise replaces guidance in A Noise
  is Worth Diffusion Guidance ([2412.03895](https://arxiv.org/abs/2412.03895), 5 December
  2024 [E]), which is why study 55 moves the start latent.
- **Guidance as a small module.** Plug-and-Play Diffusion Distillation
  ([2406.01954](https://arxiv.org/abs/2406.01954), 4 June 2024 [E]), SpeedUpNet
  ([2312.08887](https://arxiv.org/abs/2312.08887), 13 December 2023 [E]), LongLive-Plug
  ([2609.38154](https://arxiv.org/abs/2609.38154), 29 September 2026 [E]) and Decompose
  the Distillation ([2611.05755](https://arxiv.org/abs/2611.05755), 3 November 2026 [E])
  store guidance, or guidance and few steps, as plug-in modules that read the input. None
  of their abstracts claims a constant. LongLive-Plug plugs its modules into 54
  downstream models without retraining; study 62 asks whether the bias read on the base
  model carries over to two fine-tunes as the adapter does.
  [2611.27288](https://arxiv.org/abs/2611.27288) (20 November 2026 [E]) keeps the base
  model's guidance contrast as a prior during RL fine-tuning; study 55 (c) reads the bias
  against that contrast, caption by caption.
- **Tone, brightness and frequency.** Common noise schedules are flawed
  ([2305.08891](https://arxiv.org/abs/2305.08891), 15 May 2023 [E]): they keep Stable
  Diffusion's images at medium brightness; its rescaled guidance is one of study 53's
  arms. One More Step ([2311.15744](https://arxiv.org/abs/2311.15744), 27 November 2023
  [E]) and the signal-leak bias ([2309.15842](https://arxiv.org/abs/2309.15842), 27
  September 2023 [E]) correct brightness and style with prompt-independent changes at the
  start. The oversaturation of high guidance
  ([2410.02416](https://arxiv.org/abs/2410.02416), 3 October 2024 [E]) and guidance by
  frequency band ([2506.19713](https://arxiv.org/abs/2506.19713), 24 June 2025 [E]) split
  guidance into parts with different effects on the image. HiPA
  ([2311.18158](https://arxiv.org/abs/2311.18158), 30 November 2023 [E]) gets one-step
  generation from adaptors that strengthen high-frequency detail. Together they say a
  constant could be a brightness, colour or detail fix; study 54 (the colour and spectrum
  null) and study 59 (brightness and high-frequency share) test that.

**Corrections on the sampler side.** Study 53 gives the base model with guidance more
samplers and schedules at 8 and 16 network evaluations, all without training.

- **Schedules.** Align Your Steps ([2404.14507](https://arxiv.org/abs/2404.14507), 22
  April 2024 [E]) optimises the timesteps per model and solver; study 53 uses its SD 1.5
  list. Guidance in a limited interval ([2404.07724](https://arxiv.org/abs/2404.07724), 11
  April 2024 [E]) helps only in the middle of the noise range; it is another of study
  53's arms.
- **A few learned numbers.** Bespoke solvers
  ([2310.19075](https://arxiv.org/abs/2310.19075), 29 October 2023 [E]; about 80 numbers),
  their non-stationary form ([2403.01329](https://arxiv.org/abs/2403.01329), 2 March 2024
  [E]; under 200) and D-ODE ([2309.16421](https://arxiv.org/abs/2309.16421), 28 September
  2023 [E]; one) add to PAS, LD3 and S4S of section 11: a handful of numbers shared by all
  inputs recovers part of the few-step loss. DPM-Solver-v3
  ([2310.13268](https://arxiv.org/abs/2310.13268), 20 October 2023 [E]) takes its
  coefficients from statistics of the model, the training-free analogue of a constant read
  off; ConsistencySolver ([2512.13592](https://arxiv.org/abs/2512.13592), 15 December 2025
  [E]) learns a solver policy for previews.
- **A moved timestep.** The timestep tuner
  ([2310.09469](https://arxiv.org/abs/2310.09469), 14 October 2023 [E]) gives the network
  a better timestep at each step; study 55 compares the bias with the network's response
  to a lowered timestep.
- **Why a shared correction could work.** Sampling paths have a regular, shared shape
  ([2405.11326](https://arxiv.org/abs/2405.11326), 18 May 2024 [E]; extended in
  [2506.10177](https://arxiv.org/abs/2506.10177), 11 June 2025 [E]), and AMED
  ([2312.00094](https://arxiv.org/abs/2312.00094), 30 November 2023 [E]) learns their mean
  direction. Against that, instance-aware discretisation
  ([2603.17671](https://arxiv.org/abs/2603.17671), 18 March 2026 [E]) makes the schedule
  depend on the input instead.
- **Exposure bias in 2026.** PEEK ([2611.05407](https://arxiv.org/abs/2611.05407), 20
  October 2026 [E]) and the SNR-t bias ([2604.16044](https://arxiv.org/abs/2604.16044), 17
  April 2026 [E]) are the successors of section 2's corrections.
- **Corrections at the input.** Faithful previews
  ([2609.34406](https://arxiv.org/abs/2609.34406), 28 September 2026 [E]) learns
  corrections of the start noise and of each update on SD 1.5, SDXL and FLUX.1-dev.
  A reviewer may ask whether a constant per layer is one of several places for a small
  correction; study 55 (a) tries the places outside the layers.

**Evaluation: pass@k, newer benchmarks and preference scores.**

- **Coverage.** Distribution coverage ([2609.38853](https://arxiv.org/abs/2609.38853), 30
  September 2026 [E]) uses pass@k to show that distribution-matching distillation narrows
  what a few-step model covers while consistency objectives keep the teacher's coverage.
  One image per caption is where distilled models look best, so study 47 reads GenEval's
  pass@k at k = 8 beside its score.
- **Benchmarks drift.** GenEval 2 ([2512.16853](https://arxiv.org/abs/2512.16853), 18
  December 2025 [E]) argues that GenEval has drifted from human judgement and saturated.
  Study 47 uses the original GenEval; its margin of 0.03 is read on that benchmark.
- **Other preference scores.** HPSv3 ([2508.03789](https://arxiv.org/abs/2508.03789), 5
  August 2025 [E]) is newer than the HPS v2.1 of study 46 and is not prepared. A study of
  nine reward models ([2606.03216](https://arxiv.org/abs/2606.03216), 2 June 2026 [E])
  finds biases in them, so no single preference score is safe; that is the reason for the
  brightness and detail readings of studies 54 and 59.
- **Features no caption model shaped.** Exposing flaws of evaluation metrics
  ([2306.04675](https://arxiv.org/abs/2306.04675), 7 June 2023 [E]) finds that FID misses
  the quality of diffusion models and proposes DINOv2's embedding instead; study 46 stores
  DINOv2 embeddings and study 59 reads distances in them.
- **Closeness is not quality.** Better ODE solving does not imply better samples
  ([2411.08954](https://arxiv.org/abs/2411.08954), 13 November 2024 [E]). Study 59
  therefore reports how far a reduced form's image is from the full adapter's, against the
  distance between two seeds, apart from its score.
- **A survey.** Understanding diffusion acceleration
  ([2611.34056](https://arxiv.org/abs/2611.34056), 25 November 2026 [E]) puts
  distillation, consistency training and samplers in one notation, which helps place
  section 3's table.

## What to read first

The [study guide](../research_ideas/study-guide.md) has the order with a question for
each paper. In short:

1. LoRA, section 7; then LCM's loss and LCM-LoRA.
2. WaDi in full. It decides the positioning.
3. The intruder-dimensions paper.
4. LoRA-GA and LoRA-One, for the gradient result. Known from abstracts only, so this is
   the claim most at risk.
5. MTEO, BitFit and DiffFit, for the constant-shift result.
6. TCD, PCM, Hyper-SD and Flash Diffusion, for how each adapter was trained and on what
   data.
7. From section 12: One Offset, Many Models (2611.39674), the same split of a fine-tune
   into a constant and a remainder on another object; the mechanisms of guidance
   (2505.19210), for the objection that the bias is guidance's mean shift; and appendix
   B-B of WaDi's journal version (2612.12549), whose definitions study 58 uses.
