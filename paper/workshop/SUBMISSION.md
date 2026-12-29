# Workshop submission notes

**Status on 29 December 2026** · Working draft for an ICML 2027 workshop.
No venue has been selected. Nothing has been submitted.

## Venue and format

Look first for a workshop on interpreting generative models, diffusion models or
empirical model analysis. The strongest question for that audience is why one
particular rank-one approximation fails even though a fixed shift works well
on an average preference metric. For an efficiency workshop the negative
storage result matters, and there is no deployment speed benchmark.

The [ICML 2027 workshop call](https://icml.cc/Conferences/2027/CallForWorkshops)
lists February 26 for workshop notifications and **April 30, 2027 AoE as a
suggested contribution date**. The selected workshop sets its submission rules
and deadline. The conference call for workshop organizers is a different process.

This draft uses the [ICML 2027 style](https://media.icml.cc/Conferences/ICML2027/styles/icml2027.zip)
and includes the AI and impact statements described in the
[conference author instructions](https://icml.cc/Conferences/2027/AuthorInstructions).
Four pages of main content is a working target. If the workshop counts references
or disclosures within four pages, even the five-page short PDF needs revision.

## Submission fields

**Title**  
Rank and Input Dependence in Four-Step Diffusion LoRAs

**One-sentence summary**  
On StepX, keeping only the leading singular component costs 3.086 PickScore
points while replacing the full correction with a stepwise mean changes the
score by +0.069, even though the same-seed image often changes substantially.

**Keywords**  
Diffusion models, low-rank adaptation, few-step generation, activation
interventions, model compression, text-to-image evaluation

**Abstract**

A compressed diffusion adapter can lose useful output directions or lose the
ability to tailor its correction to each generation. We separate these changes
in two four-step Stable Diffusion 3.5 Medium LoRAs by varying rank and
replacing live corrections with stepwise means. Across 64 development prompt
pairs, keeping only the leading singular component of each update
cost StepX 3.086 PickScore points, while fixing the full correction changed its
score by +0.069 points. For Turbo the corresponding changes were −0.076
and less than 0.001 in magnitude. The leading weight direction retained a
median 26.9% of the squared mean correction for StepX and 99.8% for Turbo.
Despite the small score change, fixing StepX moved the image farther in
DINOv2 space on average than changing the random seed.

## Questions to expect in review

| Question | What the paper can defend |
|---|---|
| Does StepX need high rank? | Its leading weight singular direction performs poorly even for a fixed mean. Other rank-one directions remain plausible. Fitting on the other three step means retains a median 94.64% of squared norm at the omitted step. Image quality with that direction is unmeasured. |
| Could this just be different schedules? | We compare arms within each checkpoint. At StepX’s size and schedule, Turbo’s live rank change is −0.033 [−0.072, +0.005]. Training data, objective and adapted sites remain confounded. |
| Does fixing preserve the images? | The StepX paired DINOv2 distance exceeds the two-seed reference by 0.024 [0.007, 0.041] on average. The result depends on low native diversity and two streams. Perceived identity remains untested. |
| Why include earlier experiments? | Study 20 motivated the comparison. The separate COCO controls establish that direction matters in the older setting. The earlier joint distribution test was indeterminate. The original holdout does not validate the new hypotheses. |
| Does breaking the return path settle feedback? | The pooled exchange difference is small and the interval includes zero. Both exchange designs differ from full. A particular feedback mechanism is unresolved. |
| Is the hybrid a deployable improvement? | It loses same-seed fidelity to truncated SVD at comparable bytes on all three development releases. Some budgets yield duplicate masks. Speed and held-out transfer remain open. |
| How independent are the results? | There are 64 prompt pairs. Both directions and both streams stay inside the pair. Matched StepX is a repeat. The analysis is exploratory and intervals are pointwise. |

## Before uploading

- [ ] Record the chosen workshop, official call, submission URL, deadline and timezone.
      Check anonymity, page accounting, supplementary material, prior publication,
      dual submission, archival status and author attendance rules.
- [ ] Read [the full results](../../docs/STUDIES_63_67_RESULTS.md), verify claims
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

Test whether the **choice of direction** explains the StepX failure. Fit one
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
unrated and do not cover the central SD3.5 comparison.
