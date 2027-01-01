# Advisor review notes

**Weight-Space Truncation Can Miss Effective Directions in Diffusion Acceleration LoRAs**

Use the [named proof](../../output/pdf/rankone-private.pdf) for private discussion. The scientific argument occupies pages 1–4. Appendix A reports the full follow-up and its execution history. Appendices D and E give the pilot and calibration geometry. Sections F–H index the earlier analyses, many of which share observations.

## Question and contribution

Does a poor rank-one truncation establish that a four-step diffusion adapter needs more than one direction per site? For the combined StepX release, the leading weight direction misses a useful part of the average correction. The key comparison holds length fixed at every site and step and removes access to current activations in both arms. It tests whether a better fit to calibration means helps on new generations. Separate live and mean-restoration controls help interpret the loss.

## Five results to discuss

All figures below concern native StepX. PickScore predicts preference. The [locked summary](../../results/study/s68/results/summary.json) records the sole primary result under `results.main.primary`. Other intervals are exploratory, pointwise 95%. The [ledger](claims.csv) links estimates to inputs and code.

1. **Direction at matched length.** The calibration axis (AN) beat the weight axis (WN) by **+2.9644 [2.7795, 3.1510]** PickScore points. After averaging both prompts and both streams per scene, all 128 pair differences were positive. That count is post hoc.
2. **Length alone.** Restoring the weight projection's length (WN minus WF) changed PickScore by **−0.0582 [−0.0888, −0.0288]**. The tested length correction did not rescue truncation.
3. **Omitted mean.** Adding it to the live weight projection (R minus WL) gained **+2.8562 [2.6794, 3.0352]**. This diagnostic stores an extra offset. Changing the live axis alone (AL minus WL) gained **+2.8777 [2.7028, 3.0532]**.
4. **Prompt accuracy.** AN had **340/448** detector hits versus **111/448** for WN, a gain of **51.12 [45.31, 56.92]** percentage points. Against full LoRA it lost 51 and gained 36, a net **−3.35 [−8.48, 1.56]** points.
5. **Remaining cost.** AN trailed full by **−0.1257 [−0.2019, −0.0516]** in PickScore. Their same-seed DINOv2 distance averaged **0.214**, compared with **0.197** between full generations at different seeds. This is a feature-space comparison.

## Closest precedents

- **Meral et al.** already test fitted steering, magnitude and orthogonal controls, norm-matched random vectors and truncation of reward-tuned LoRAs. The narrower contribution is testing two informed axes at matched lengths throughout a released accelerator.
- **WaDi** learns weight rotations during distillation. We replace branch outputs after training.
- **ReDiverse** perturbs activations to restore diversity across seeds. We replace existing corrections with fixed tables or projected live operators.
- **XSP** uses activation-aware factorization and bias compensation. R uses the established compensation principle with the discarded stepwise mean. Neither the linear algebra nor compensation is a novelty claim.

See the [source notes](SOURCES.md) for passages and publication status.

## Limits and outstanding checks

Turbo's exploratory AN minus WN was +0.0133 [−0.0074, 0.0334]. Its training, resolution and schedule differ. The StepX initialization and residual cannot be separated from these records. The estimates condition on one calibration of 32 prompts and an authored scene inventory. No human ratings, minimum-rank determination, equivalence claim, speedup or independent training-seed replication follows.

The [execution audit](AUDIT68.md) documents delegated gates, the full rerun after a processor fault and diagnostics outside the ledger. This is a local commitment without public registration. No third execution adjudicates the 60 differing Turbo images. The author still needs to verify the disclosure and interpretation personally. No specific workshop has been selected. Check its scope, anonymity, image permissions and page accounting before submission.

## Questions for Prof. Temizel

1. Is the matched-length comparison distinct enough from Meral et al. for a workshop contribution?
2. Does the paper separate a poor output direction from a claim about the minimum learnable rank clearly enough?
3. Does the S35 training example sharpen the inference, or does it distract from the released-adapter result?
4. Would a workshop on generative-model evaluation or efficient adaptation be a better audience?
