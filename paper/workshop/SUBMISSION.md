# Workshop submission notes

**Status on 30 December 2026** · Working draft for an ICML 2027 workshop.
No venue has been selected. Nothing has been submitted.

## Venue and format

The paper fits workshops on diffusion models, interpretability and empirical
model analysis. Its central question is **What does the success or failure of a fixed or low-rank approximation tell us about what diffusion acceleration actually requires?**
The results distinguish an attainable score from a property of a particular
trained solution. Efficiency claims concern evaluation counts or serialized
storage. Deployment latency and throughput remain unmeasured.

The [ICML 2027 workshop call](https://icml.cc/Conferences/2027/CallForWorkshops)
lists February 26 for workshop notifications and **April 30, 2027 AoE as a
suggested contribution date**. The selected workshop sets its submission rules
and deadline. The conference call for workshop organizers is a different process.

This draft uses the [ICML 2027 style](https://media.icml.cc/Conferences/ICML2027/styles/icml2027.zip)
and includes the AI and impact statements described in the
[conference author instructions](https://icml.cc/Conferences/2027/AuthorInstructions).
The full draft has four research pages, two pages of disclosures and references
and eight appendix pages. The short version has six pages in total and omits
the study index. Four research pages is a working assumption. Check whether
the workshop permits appendices or counts references before selecting a version.

## Submission fields

**Title**

What Does Diffusion Acceleration Require? Evidence from Fixed and Low-Rank Approximations

**One-sentence summary**

Truncating a trained diffusion adapter to rank one cost 0.527 PickScore
points, yet training at rank one left a gap of just 0.013, illustrating
why a failed approximation alone cannot establish the rank a task requires.

**Keywords**

Diffusion models, low-rank adaptation, few-step generation, activation
interventions, model compression, text-to-image evaluation

**Abstract**

Does a poor rank-one approximation mean that four-step diffusion
needs higher rank? We compare editing a trained adapter with
training under the same constraint. On 500 development captions,
truncating a rank-64 adapter cost 0.527 PickScore points.
Training directly at rank one left a gap of 0.013. We also test
whether each correction must depend on the current generation.
On 5,000 held-out COCO captions, fixed rank-one shifts for five
Stable Diffusion 1.5 adapters all scored higher in four denoiser
evaluations than guided UniPC did in eight. Four improved mean
PickScore over their full adapters. Yet fixed shifts changed 11.3–14.1% of task-balanced
GenEval decisions. An approximation can establish what suffices
for one outcome. Its failure alone cannot establish a minimum
rank for acceleration.

## Questions to expect in review

| Question | What the paper can defend |
|---|---|
| What exactly does “requires” mean? | Specify the backbone, evaluation budget, metric and reference. A construction that reaches the target establishes sufficiency in that setting. A failed edit tests one construction. |
| Why is the training control pivotal? | In S35 the same 278 layers were trained at ranks 64 and one on the same 1,936 prompts, with a separate learning-rate search. Against rank 64, truncation scored −0.527 and direct rank-one training −0.013. The latter interval includes zero. This is an achievable result for a fitted model, with training variability still open. |
| Does a fixed branch accelerate diffusion? | The five four-evaluation variants outscored the guided eight-evaluation reference on average, while two scored above the 50-evaluation reference. These are descriptive PickScore comparisons. The backbone remains input-dependent. No wall-clock speed claim follows. |
| Are there 67 independent experiments? | The identifiers cover a sequence of experiments, controls and audits. Several share outputs or prompts. S45 uses a 5,000-caption holdout. S63–67 use separate development pairs. |
| Did fixed shifts pass the original test? | The joint PickScore and CMMD decision remains indeterminate. Four of five releases cleared the proposed PickScore-only margin. Neither the margin nor proxy improvement establishes perceptual equivalence. |
| Could any constant shift work? | On SD1.5, subtracting a stepwise mean hurt more than subtracting a matched orthogonal vector. Restoring independently estimated means reversed most of that loss. The planted-shift control limits claims about recovering a training mechanism. |
| Do similar averages imply similar generations? | On TCD, a net GenEval gain of 0.70 percentage points hid 12.08% paired disagreement. DINOv2 also moved. Human judgments remain untested. |
| Does breaking the return path settle feedback? | Independent minus reciprocal exchange is +0.009 with a 95% interval of [−0.010, +0.029]. This leaves the difference unresolved. |
| Does StepX require high rank? | The leading singular direction of the released update performs poorly even with fixed coefficients. StepX combines an initialization and a trained update. Other directions and the separate components need image-level evaluation. |
| Could different schedules explain the transformer comparison? | Each estimate compares arms within a checkpoint. Turbo's live rank change at StepX's size and schedule is −0.033 [−0.072, +0.005]. Training and site coverage still differ. |
| Does the hybrid improve deployment? | All three development releases lost same-seed fidelity relative to truncated SVD at comparable bytes. No held-out transfer or speed benchmark is available. |

## Before uploading

- [ ] Record the chosen workshop, official call, submission URL, deadline and timezone.
      Check anonymity, page accounting, supplementary material, prior publication,
      dual submission, archival status and author attendance rules.
- [ ] Read [the evidence for all 67 studies](EVIDENCE.md), verify claims
      and citations with the author, and check that the AI disclosure covers all
      substantive tool use. Confirm affiliation and authorship separately.
- [ ] Check distribution terms for model-generated examples, template files and
      supplementary data. Replace the draft footer with the required workshop notice.
- [ ] Rebuild via [the guide](README.md), inspect every page, and verify the selected
      PDF's metadata. Use the anonymous manuscript for blind review and attach
      `supplement.zip` only if allowed. Keep the named preprint, repository URL,
      machine records and this checklist out of a blind submission.
- [ ] Save the exact files and submission receipt once actually submitted. Keep
      future outcomes separate from the current development report.

## If there is time for one more experiment

Repeat the **training versus truncation** comparison on StepX. Hold training
examples, teacher, optimizer search budget and inference settings fixed. Report
variation over independent training seeds. Keep the released initialization
separate from the trained update and state which component is constrained.

A smaller alternative would test the choice of projection without retraining. Fit one
unit vector per layer from its four calibration means and store four scalar
projections onto it. Compare this fixed approximation with the fixed weight
direction at the same precision and bytes, using the dense stepwise mean and
full live adapter as references. Freeze directions, metrics, cases and analysis
before seeing new outcomes. Report both PickScore and DINOv2 distance to full.
A large image loss despite strong vector alignment would weaken the idea that
this geometric diagnostic is sufficient. This experiment has not been run.

For a follow-up without new generation, complete a blinded human review of
the recorded images. Sample cases before viewing, include unsuccessful
generations, separate prompt accuracy from same-seed identity, and report
disagreement with automated labels. The exported SD1.5 audit sheets are
unrated and do not cover the SD3.5 comparison.
