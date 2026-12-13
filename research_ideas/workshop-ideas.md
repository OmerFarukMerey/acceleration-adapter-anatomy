# Workshop paper ideas

Dated 14 December 2026. A note, not a plan: nothing here is decided.

The main line stays one paper for the ICML 2027 main track
([paper plan](paper-plan.md)). That paper has room for three claims and one deciding table
for each. The studies answer more questions than that, and some of the side results are a
short paper of their own. This note lists them, so that they are not lost in an appendix:
what is in hand, what the December run adds, what would make each worth sending, and how
far it overlaps the main paper. The numbers are those of
[`docs/RESULTS.md`](../docs/RESULTS.md); the December studies have no result yet.

## What the calendar allows

- **The main track comes first.** ICML 2027: abstract 14 January, paper 22 January,
  decisions 3 May, workshops 5 and 6 August (read on the official pages on 3 and 4
  December). The workshop calls of ICML 2027 had not been looked for when this was
  written; the calls of other venues in 2027 have not been checked either.
- **A workshop paper must not cost the main paper its claim.** A short paper that states
  the main claim, made public before 22 January or while the main paper is under review,
  can be read as prior work or as a second submission of the same work. So a workshop
  paper here is one of two things: a side result that the main paper only cites or keeps
  in its appendix, or the main paper itself, cut down, if the analysis plan's three
  outcomes send it to a workshop.
- **Check each call:** whether the workshop has proceedings, whether it takes work that is
  under review at a conference, the page limit, and whether a later conference paper may
  build on it.
- **When to choose.** After the December run is read by the rule reader: at most two, and
  only where the main paper does not need the result as its own.

## The ideas

| # | Idea | In hand | Needs | Overlap with the main paper |
|---|---|---|---|---|
| 1 | Sufficient is not necessary: one split, opposite answers | Pilots; a published contrast | Studies 24, 40, 58 at scale | Medium: it extends claim 3 |
| 2 | Two ways to take a mean out | Pilots of both removals | Study 40's new arm, study 61 | Low: a method note |
| 3 | Against what is agreement high? | A failed rule, with numbers | Study 58's pool of 29 LoRAs | Low: the main paper cites it |
| 4 | Where one constant fails: the start token | Results at scale | Study 34 on Flash Diffusion | Low |
| 5 | The first gradient of few-step losses | Four losses, one direction | Studies 31 and 49 | Medium: the paper's mechanism |
| 6 | Guidance or fewer steps, in full | A pilot | Studies 28, 44 and 55 | High if the reading is "mixed" |
| 7 | Fixing the reading before the run | The plan and its corrections | Nothing new | None: another audience |
| 8 | One change for several step counts | Hyper-SD at 2, 4 and 8 steps | Study 25 | Low |
| 9 | A constant is a different sampler | Stored embeddings at scale | Study 59 | Low, and weak in novelty |

### 1. Sufficient is not necessary: one split, opposite answers

**Question.** When a fine-tune is split into its mean and the rest, the mean alone often
gives most of the gain. Is the mean also needed? The answer differs by kind of fine-tune.

**In hand.** One Offset, Many Models ([2611.39674](https://arxiv.org/abs/2611.39674), 29
November 2026) makes the same split on 31 fine-tuned decision models. By its abstract the
offset alone gives a large gain, and without its offset a release keeps a median 94% of
its gain: "sufficient, not necessary". The pilots here point the other way for few-step
adapters: without its bias an adapter keeps 2% to 19% of its gain (500 captions). Three
style LoRAs sit in between, at 17% to 38% (50 captions).

**Needs.** The same measure on every family, which the pilots do not have: a share of a
PickScore gain and a share of a consistent shift in CLIP's embedding are not one
quantity. Study 24 at scale with subject and preference LoRAs, study 58's 29 unrelated
LoRAs, and the reward-trained LoRA of the SD3.5 Medium test give the families.

**Worth sending if** the families order themselves on one measure, with few-step adapters
at one end. **Overlap:** this is the main paper's third claim told in full. If the main
paper keeps one table by family, the workshop paper is the long version, sent later.

### 2. Two ways to take a mean out

**Question.** "Remove the mean" has two readings inside a sampler that feeds on its own
output: take out the mean measured with the adapter running, or measure it again on the
path that the removal creates. Do they agree?

**In hand.** They are different vectors: in study 40's pilot the two means differ by 43%
to 66% of the bias's size. With the development prompts' means, the fixed removal keeps
6%, 7%, 12%, −42% and −8% of the gain (200 captions); the −42% of Hyper-SD is damage, not
a remainder. Study 26 reads both at fixed inputs.

**Needs.** Study 40's arm `nc64o` (the bias-alone vector itself taken out) at scale, and
study 61, where the answer is planted and both removals can be checked against it.

**Worth sending if** the planted teachers show which removal recovers the truth. It is a
method note for work on mean ablation and activation steering. **Overlap:** low; the main
paper uses one removal and cites the note for the other.

### 3. Against what is agreement high?

**Question.** Two LoRAs agree at 0.3 to 0.8 in their strongest direction. Random vectors
agree at 0.02. Is that the right comparison?

**In hand.** A rule that failed, with its numbers (results, section 26). Two directions
that follow a layer's activations already agree at 0.16 to 0.21. Against that null only
LCM-LoRA, TCD and PCM are above the 99th percentile in most layers; as a mean over layers
all ten pairs are above it, and three style LoRAs are below it. The signed cosine of the
biases separates better: +0.22 to +0.79 between methods, around zero for style LoRAs.

**Needs.** Study 58: 29 unrelated public LoRAs, chosen by a fixed rule, as the reference
that the null stands in for.

**Worth sending if** the pool and the activation null agree on which pairs are above
chance. A short paper on how to compare weight changes: a negative result, a harder null
and an empirical reference. **Overlap:** low; the main paper states its first claim
against these references and cites the detail.

### 4. Where one constant fails: the start token

**Question.** One constant per layer works in convolutions, feed-forward layers and
projections. Why does it fail in the layers that read the prompt, and why mostly for
Flash Diffusion?

**In hand.** Attention gives about 80% of its weight to the start token, whose share one
constant misrepresents (results, section 15). A second constant for that token lifts
Flash Diffusion from 80% to 89% of its gain at 5,000 captions and the other four methods
to 102% to 105%. At fixed inputs two constants explain 92% of Flash Diffusion's change of
the output and still lose 0.39 PickScore points, while they explain 74% for PCM and
lose nothing.

**Needs.** Study 34 (a fitted constant for Flash Diffusion) and the same comparison on
the same captions.

**Worth sending if** it says which small part of the change costs Flash Diffusion its
score. **Overlap:** low; the main paper reports Flash Diffusion as the exception.

### 5. The first gradient of few-step losses

**Question.** Why would separate methods write related changes? One account: at the base
weights the first gradient of any few-step loss already points that way.

**In hand.** The gradients of four losses (plain teacher matching, LCM's consistency
loss, a distribution-matching and an adversarial loss) agree with each other at 0.50 to
0.72 and with the shared direction at 0.30 to 0.44, against 0.03 for random directions.
Strengths trained on the gradient's direction reach a PickScore of 20.95 with no public
adapter used (results, sections 12, 13 and 18).

**Needs.** Study 31 (how much of the first gradient is its mean term) and study 49
(losses that have nothing to do with few steps, as controls).

**Worth sending if** the control losses stay low. **Overlap:** medium: the main paper
holds this as one proposition and one figure, marked as a hypothesis.

### 6. Guidance or fewer steps, in full

**Question.** How much of the bias is distilled classifier-free guidance, and how much is
the skipping of steps? And how can a shift that does not see the prompt stand in for
guidance, which does?

**In hand.** At the first step the adapters change the prediction as guidance for the
right prompt would (cosine 0.20 to 0.61), and by the last step no longer (results,
section 4). With guidance left on, LCM-LoRA and PCM are still their bias.

**Needs.** Study 28's four cells, study 44's adapters that leave guidance outside, and
study 55's readings of the bias against the base model's own guidance.

**Worth sending if** the main paper's reading is "small" or "mostly": the full
decomposition is then a paper beside it. **Overlap:** high if the reading is "mixed",
since the ratio then goes into the main paper's abstract; and if guidance explains most
of the gain, this is the main paper.

### 7. Fixing the reading before the run

**Question.** What does it take to fix how an image-generation study is read before it
runs, and what goes wrong?

**In hand.** The thresholds of November that were proposed too late; an analysis plan
with captions kept aside and used once; a script that reads every rule; and the list of
what a reading of the code against the plan found: a set-distance estimator that can be
negative, a ratio to a seed distance near zero, two references for one share, rules that
held on a table that was not whole, and pairs of captions resampled as if independent.

**Needs.** Nothing new; the run adds how often the fixed rules held.

**Worth sending if** a workshop on evaluation or reproducibility asks for practice
reports. **Overlap:** none; it reaches other readers.

### 8. One change for several step counts

**Question.** Are the adapters for 2, 4 and 8 steps different changes, or one change at
different strengths?

**In hand.** For Hyper-SD, one direction per layer with one number per step count keeps
88%, 99% and 106% of the gain at 2, 4 and 8 steps; the 1-step adapter is a different
change (results, section 14). The bias read at 2 and at 8 steps keeps 92% to 103%.

**Needs.** Study 25 at scale, with PCM's releases for 2 and 8 steps.

**Worth sending if** it holds on more than one method. **Overlap:** low.

### 9. A constant is a different sampler

**Question.** The reduced forms keep the score. Do they keep the images?

**In hand.** One constant per layer gives more varied images than its adapter: between
seeds 1.16 to 1.28 times as far apart, with recall higher by 0.08 to 0.10 and some
precision lost; the bias with one vector per step samples as the adapter does (results,
section 25).

**Needs.** Study 59's image-level distances.

**Worth sending if** nothing better is at hand: ReSeed
([2610.37110](https://arxiv.org/abs/2610.37110)) already restores diversity with a bias
at the first step, which is why the paper plan dropped diversity as a contribution.

## If the main paper goes to a workshop

The analysis plan names three outcomes that count against the main track. If two of them
come out together, the main paper is cut to a workshop paper and sent on to a later
conference. Ideas 2, 3 and 7 do not depend on those outcomes and stand either way.
