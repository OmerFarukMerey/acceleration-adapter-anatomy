# Study 68 · Which output direction matters in a four-step accelerator?

**Prospective draft, S68-v1.** This document records proposed decisions for author review. A valid, separately created review lock is required before confirmation generation. Code, synthetic checks, historical diagnostics and real QA are distinct from a locked or completed experiment. This study leaves the S63–67 plan, its reserved cases and the descriptive status of S67 unchanged.

## Question and scope

For the combined StepX release, does the choice of one fixed output axis per adapted site change prompt-conditioned preference when we restore the original stepwise mean length? The sole primary estimand is **AN minus WN in PickScore v1 on native StepX**, averaged over the new scene mixture. We predict a positive difference. A two-sided 95% interval entirely below zero contradicts that prediction. One entirely above zero supports it in this setting. An interval touching or spanning zero leaves it unresolved. Always publish the estimate and interval. No equivalence, non-inferiority or minimum important effect threshold is specified.

Native Turbo is a secondary specificity check. If the budget requires a smaller design, commit to StepX alone **before** freezing, retaining all ten arms and all scenes. Optional matched Turbo requires native Turbo and repeats only Turbo at StepX resolution and schedule. Any StepX component panel needs separate authorization, validation and allowance. No training or natural-caption extension is in scope.

## Cases and isolation

Use the [S68 inventory](../scripts/study/s68/s68_scenes.csv) and canonical `s68-scenes-v1` manifest. Each confirmation pair has a distinct setting, two labeled English prompts and two noise streams. Both directions share those streams, as do all arms and panels. The stream identifiers match across resolutions even though latent shapes differ. New pairs have distinct streams. A scene pair contributes four observations per arm and remains one statistical unit. The two prompts differ in color, count or relative position, or describe unrelated scenes for the stress stratum. There is no donor trajectory in S68.

| Stratum | Pairs | Cases per arm | Images per ten-arm panel |
|---|---:|---:|---:|
| Color | 64 | 256 | 2,560 |
| Count | 32 | 128 | 1,280 |
| Spatial | 16 | 64 | 640 |
| Unrelated | 16 | 64 | 640 |
| Total | 128 | 512 | 5,120 |

The two native panels give 10,240 scored images. Each ten-arm panel requires 20,480 evaluation denoiser calls at batch one, 4,480 detector-eligible images and 12,800 detector queries. Matched Turbo adds another ten-arm panel. The six-arm exploratory panel adds 3,072 images. Calibration, warm-up and parity are separate. QA and synthetic each use their own four additional pairs, one per stratum. No QA, synthetic, S67 pilot or calibration outcome enters a confirmation table.

Validate exact manifest regeneration, unique labeled scene families, orders including reversed pairs, tokenizer lengths and disjoint stream ranges. The [screening receipt](../scripts/study/s68/s68_history.json) binds code, inventory, manifests and historical source hashes. Check the full S64 inventories including reserved confirmation, S57 examples, S63/S67 pilots, S67 calibration, earlier development and holdout pools, COCO val2014 including tuning and evaluation captions, GenEval, nonphoto and archived subject prompts. The full local replay checks the pinned historical files against that receipt. Never use historical holdout scores for selection.

Mask attributes and directions, normalize noun variants and compare unordered content words. Flag Jaccard at least 2/3 or at least four shared terms covering 80% of the shorter signature. Lexical checks can miss paraphrases. Author review must inspect semantics, label correctness and remaining scene-family dependence before lock. Resolve conflicts by expanding the inventory and repeating screening before any confirmation output. Reusing a template with superficial edits does not create an independent scene. The planned intervals assume independent scene pairs within task and are conditional on this authored inventory, release and calibration.

## Blinded precision rationale

The resource cap doubles the S67 pilot's 64 pairs at fixed task proportions. For an analogous historical contrast with pair-level sample variance $s_h^2$ in task $h$ and pilot count $n_h$, approximate the 128-pair 95% half-width by $1.96\sqrt{\sum_h (n_h/64)^2 s_h^2/(2n_h)}$. These are **post-hoc planning quantities from S67**, in PickScore points.

| Historical contrast | Native StepX | Native Turbo |
|---|---:|---:|
| WF − M | 0.1312 | 0.0264 |
| WL − F | 0.1408 | 0.0312 |
| M − F | 0.0601 | 0.0290 |

The [archive diagnostic](../results/study/s68_archive/diagnostic.json) checks all 64 pair signs per comparison and reports calibration geometry. For the common axis, with top eigenpair $(\lambda,q)$ of the four-by-four Gram matrix, retained squared length at step $t$ is $\lambda q_t^2$. Inspect the median site-step energy fraction, ratio of summed retained to total energy, largest site's total energy share and both summaries excluding that site. The other-three-step fit changes its axis for each omitted step and is diagnostic only. Geometry cannot establish downstream effectiveness. AN and WN have no pilot variance estimate. This fixed cap is not a power guarantee. Do not inspect confirmation outcomes to resize, stop early for apparent success or choose a contrast.

## Operators and calibration

Use the pinned S67 SD3.5 Medium base and native [StepX](../results/study/s63_67/s67/native/models/stepx4.json) and [Turbo](../results/study/s63_67/s67/native/models/turbo4.json) receipts. Match the [optional Turbo receipt](../results/study/s63_67/s67/matched-stepx/models/turbo4.json) separately. StepX uses 512², sigmas 1, 0.75, 0.5, 0.25 and effective times 1000, 900, 750, 500. Native Turbo uses 1024² and its scheduler default, with effective times approximately 1000, 857.692, 602.151, 8.929. Four steps at guidance 1 on the selected Turbo file are a research assumption. Use external scale 1, FP16 text encoders, FP32 denoising and decoding, TF32 disabled, one CPU latent generator per case, deterministic Euler steps and separate reserved scheduler seeds. Score RGB images at 512² with Lanczos resizing.

At each site let $D$ be the effective converted and scaled output-by-input update including alpha/rank. Let $x$ be the current input on this arm's trajectory. For each of four steps compute $\mu_t$ by averaging $Dx$ over positions and then over the **same 32 ordered S67 calibration prompts and streams** on full live trajectories. Reuse only verified original tensors with matching provenance, otherwise recalibrate. Scalar lengths and Gram matrices cannot supply these vectors. Verify the weight projection of the mean against the mean projected on those same states within $10^{-6}+10^{-4}\|\mu_t\|_2$. No alternative refits on its own evaluation path.

Let $u$ be the leading left singular vector of $D$ using thin QR factors and a small core SVD. Set $P=uu^\top$. Form the uncentered $C=[\mu_1,\ldots,\mu_4]$, diagonalize $C^\top C$ in FP64 and set $v=Cq/\|Cq\|_2$, $Q=vv^\top$. Check against direct SVD on small fixtures. Both axes are site-specific and shared across all four steps. For unit axis $a$, define $N_t(a)=\|\mu_t\|_2\,\mathrm{sign}(a^\top\mu_t)a$.

| Key | Correction added at this site | Role |
|---|---|---|
| B | $0$ | Same four-step base |
| F | $Dx$ | Full released operator |
| M | $\mu_t$ | Full fixed mean |
| WL | $PDx$ | Weight axis, live |
| WF | $P\mu_t$ | Weight axis, fixed |
| AL | $QDx$ | Calibration axis, live |
| AF | $Q\mu_t$ | Calibration axis, fixed |
| WN | $N_t(u)$ | Weight axis, length restored |
| AN | $N_t(v)$ | Calibration axis, length restored |
| R | $PDx+(I-P)\mu_t$ | Restore the omitted mean around live WL |

Live projections evaluate $a(a^\top D)x$ through thin factors. Fixed corrections never use recipient activations. Fixed weights can produce varying branch outputs, and a constant shift can have input-dependent downstream effects. R equals $\mu_t+P(Dx-\mu_t)$. It preserves the retained live function at any given input, while subsequent inputs may change. R requires extra mean storage. WF, AF, WN and AN each store one contiguous FP32 direction and four signed FP32 scalars per site. Compare payloads of $4\sum_i(d_i+4)$ bytes and report serialized sizes separately. AF is a static table. No deployment speed conclusion follows.

Orient each axis with its first largest-magnitude coordinate positive. Record absolute and relative leading gaps. Reject an invalid weight axis or a relative leading singular gap at most $10^{-6}$ and a positive Gram spectrum with relative leading eigengap at most $10^{-12}$. An all-zero Gram matrix uses a zero sentinel, including AL. Compute dots in FP64. Exactly zero means stay zero. For a nonzero mean with exactly zero dot, record an undefined projection and leave its correction zero. Qualify any equal-length interpretation accordingly. Flag $0<|a^\top\mu_t|\le10^{-12}\|\mu_t\|_2$ while retaining the computed sign. Never divide by a tiny projection to repair length, clip or tune signs. Check every nondegenerate reconstructed FP32 length at relative tolerance $2\times10^{-6}$ with zero absolute slack. Report counts, squared energy and shares affected by each flag, and percentiles 0, 1, 5, 25, 50, 75, 95, 99 and 100 of projected/original length and its hypothetical inverse where defined.

## Pre-lock provenance and parity gates

Before QA, check that the pinned SD3 pipeline and PEFT integration import together and the installed detector can resolve its configuration, ordered classes and color weights offline. Verify the actual cached PickScore and DINO model files, including shard coverage. LAION supplies the processor only.

Use only authorized local files. Record package versions, snapshot revisions and file hashes, adapter and base identities, module names, shapes and orientation, active adapter, dtype, effective scaling, preprocessing, timesteps and coverage. Compare the experimental F path on the first and last disjoint QA cases against the unmodified Diffusers pipeline with its own PEFT adapter loader and native decoding. The reference shares S67 prompt embeddings and initial random stream. Passive observers check official layer outputs. Do not install a second active correction alongside the official update. Recheck parity on the first QA case on each generation restart.

Require the pinned active sites (391 StepX, 320 Turbo) once each per step. Account for identically zero extra targets. Check PEFT alpha/rank against effective scaling at relative tolerance $10^{-7}$. Compare branch and layer outputs on the same activations with L2 error at most $10^{-6}+10^{-4}\|\mathrm{reference}\|_2$. Only for the WL and AL algebraic identity, compare the compressed live output against the explicit projection $p$ with L2 tolerance $10^{-6}+10^{-4}\|p\|_2+10^{-6}\|Dx\|_2$ to allow FP32 cancellation. Require each denoiser prediction and post-step latent relative L2 error at most 0.03, and final native RGB mean absolute error at most 2 on the 0–255 scale against stock PIL output. These bounds check implementation agreement. They have no perceptual interpretation. Nonfinite values, schedule drift, unsupported mappings or failed parity block that evaluation. Document any justified change on QA before locking.

Compare the effective operator from S67's converted factors with the independently loaded PEFT factors at every active site. Use the same absolute and relative layer bounds on Frobenius error, including when the QA activations barely excite the update. Require the effective scale to stay fixed throughout the reference trajectory.

**Generation audit.** Seal the parity evidence before each generation invocation writes images. Use both disjoint QA checks during QA and the first QA case at each confirmation start or restart. Each invocation binds the host, phase, case grid, starting index, QA reference, previous receipt hash and verified numerical results. Each image records the invocation, batch within that invocation and SHA-256 of its receipt. If a batch is interrupted, retain its committed images and start a new batch under a fresh check at the first uncommitted image. The same-stream F image can have a different receipt. Scoring binds both identities. Analysis and report generation must verify every referenced receipt, the uninterrupted ordering of committed records, the model and calibration metadata, the layer checks and the original numerical thresholds before using any outcomes. Missing or inconsistent evidence stops processing. Keep the receipts and their hashes with the results.

### StepX composition

The [release description](https://huggingface.co/ShimaRinC/StepX-OPD-SD3.5) motivates checking a rank-160 initialization and a fresh rank-32 update. The primary experiment uses only the combined root once. If available, map the independent `additive_init` file using its PEFT configuration (expected rank 160, alpha 64). Verify module sets and orientations. Compute $D_\mathrm{learn}=D_\mathrm{root}-D_\mathrm{init}$ using signed concatenated thin factors, without assuming a slice of the root. Report per-site numerical rank counting singular values above $10^{-8}+10^{-5}\sigma_1$, and energy and fraction beyond rank 32.

Recomposition with a truncated residual can reveal errors but cannot independently establish the mapping. A component panel requires provenance review of separately supplied rank-32 training factors, their own alpha/rank and distinct hashes. Require effective residual rank at most 32 at every site, independent sum versus root Frobenius error at most $10^{-6}+10^{-4}\|D_\mathrm{root}\|_F$, and held-out official QA layer agreement under the same tolerances. Distinct files alone cannot establish independence. Missing or unverified components restrict inference to the combined release.

If qualified and locked separately in the design, keep initialization live exactly once in the base of each exploratory arm. B is initialization alone. F, M, WL, WF and AF add the indicated learned correction. Recompute learned means on full composed trajectories. The independent panel has no primary endpoint.

## Outcomes and statistical contract

Use the S67 scorer pins and paired preprocessing. Report absolute scores and first-minus-second differences separately by panel and task, plus the declared mixture.

- PickScore v1 is the scaled cosine logit for the actual prompt and image. Higher favors the first arm.
- DINOv2 cosine distance compares each image with F at the same prompt and stream. Higher means farther. Record F between-stream distance as a scale reference and subtract it within pair for a descriptive comparison. Compute each arm's between-stream diversity separately, once per prompt. Greater diversity does not imply higher quality.
- GenEval-style target success uses the prompt label on color, count and spatial tasks. Report target, alternative (the `donor` label), other, ambiguous and missing counts and fractions. Ambiguous and missing detections are misses. Incomplete scoring is a processing failure. Preserve failures of F and count all four transitions for each ordered comparison, from second arm to first, including success→failure and failure→success. Rates divide by **all** eligible paired images (448 per arm overall). There is no semantic score for unrelated cases. F serves as a fidelity reference only.

The tugboat scene uses the word `keyboard`. GenEval looks up the spatial reference by exact class name in its [ordered object vocabulary](https://github.com/djghosh13/geneval/blob/af4902f24d3ca90ebbb446dd9891a59e0f82725f/evaluation/object_names.txt). Use `computer keyboard` only in that detector predicate. Keep the original prompts, task labels, reference object, manifest, stream IDs and denominator unchanged.

Average matched case differences over two directions and two streams inside each pair. Give equal weight to the 128 pairs, fixing task weights at 4:2:1:1 in table order and 4:2:1 for semantic success. Sort scene IDs. With NumPy `default_rng(68001)`, draw 10,000 multinomial bootstrap count vectors per stratum in table order, each resampling its original number of pairs with equal probabilities. Apply the same vectors across arms, releases, directions, streams and metrics. Report observed means, bootstrap sample standard errors and 2.5th and 97.5th percentile endpoints. No image-level resampling or pooling releases.

Always report WF − M as the mandatory replication, WL − F, M − F, WF − WL, F − B, every intervention versus F and the interaction $(\mathrm{WF}-\mathrm{M})-(\mathrm{WL}-\mathrm{F})$. Examine AF − WF for axis choice with natural shrinkage, WN − WF and AN − AF for length repair, R − WL for omitted mean restoration, R − M for retained live variation and AL − WL for live axis choice. For a proposed preference improvement, negative differences run against it. Fidelity improvements instead predict negative distances **relative to the comparator**. These contrasts need not represent additive shares or identify unique mechanisms.

**Prespecified exploratory contrast AN − M.** In each ten-arm panel, compare the fixed calibration direction with length restored where defined (AN) against the full stepwise fixed mean (M). This estimates what changes when a single direction per site replaces the four unrestricted means. Report paired differences in PickScore, DINOv2 distance to F, within-prompt diversity and eligible target success, including M → AN hit transitions. Use the same 10,000 aligned stratified scene-pair draws and pointwise 95% intervals. Only native StepX AN − WN in PickScore is primary.

All results except the single primary test are exploratory, with pointwise intervals and no familywise claims. Do not promote a task, panel or metric after inspection. Report adverse results. No gain ratios, CMMD equivalence arguments, inherited 0.10 margin, human-equivalence claims or cross-release causal inference. Different resolutions, schedules, operators and training histories confound release comparisons. Matching two settings cannot resolve all such differences.

### Optional blinded audit

After complete scoring, sample 16 color, 8 count, 4 spatial and 4 unrelated native StepX pairs without replacement with NumPy seed 68002. Draw one direction and stream per selected pair. Randomize order and balanced AN/WN sides privately, retain the key outside the packet and ratings, and reuse the assignment on retries. Ask separately about each image's prompt correctness (yes/no/unsure), overall preference (A/B/tie), then similarity (A/B/tie) after opening the F reference. Report counts and fractions per reviewer overall and by task including ties and unsure. Suppress results for incomplete sheets. No simulated votes, rater pooling, external distribution or confirmatory human test.

## Review, execution and amendments

Draft revision of 2026-12-30, before real S68 QA or confirmation. The review of `95df66c` added AN − M to distinguish the cost of representing M with one length-restored axis, corrected the detector vocabulary mapping and added the operator and generation checks above. The [offline receipt](../results/study/s68_archive/status.json) records the original and revised fingerprints. No change to the arms, evaluation inventory, calibration data, sampling plan or primary endpoint. This revision has no author approval or freeze.

1. Run offline checks and the archive diagnostic. Verify historical screening, labels, model access, environment and design. Choose scope without viewing evaluation outcomes.
2. Under an explicit QA allowance on the intended GPU, measure generation, scoring and detector throughput on disjoint QA. Inspect warm-up, peak memory, load time, disk forecast, calibration diagnostics, hashes and parity. Forecast each phase using measured 90th-percentile rates, setup and 20% reserve. Require explicit positive GPU-hour caps and a separate component allowance. Check remaining allowance before blocks. Interrupted work and retries consume budget. A local process cannot cap a provider bill.
3. The author reviews the proposed lock binding this protocol, code and dependencies, prompts and stream map, screening receipt, settings, model and scorer identities, preprocessing, calibration and tables, QA proofs, statistics, selected panels and budgets. Only explicit author approval may freeze it. Keep a dated amendment record of old and new identities, rationale and data access before each revision. No amendments have been approved in this draft.
4. Run confirmation only under the matching lock. Resume only identical work. Reject changed inputs, duplicate or unexpected observations, stale artifacts and synthetic records. For a missing image, score or verdict, show coverage for every planned arm and suppress estimates for that analysis until complete. Repair processing failures by rerunning the identical case. No imputation, exclusions based on outcomes, selective reporting or replacement prompts.
5. Preserve the frozen analysis and disclose any departures. A substantive redesign after viewing outcomes requires a new prospective version and fresh evaluation scenes.

## Separate future learnability study

S68 concerns inference on released weights. A learnability claim would require separately budgeted S35 replication. Pair at least three independent training seeds across direct ranks 1 and 64, with identical captions, noise, teacher states, optimizer budget and fixed endpoint. Use equally sized learning-rate searches and a separate tuning split. Preserve S35's calibration-only 64 captions (COCO positions 10,000–10,063) outside training, tuning and testing and its per-step, per-layer coefficient means and own-path remainder calibration. On fresh reserved captions compare trained 64, its truncated 1, directly trained 1 and its own frozen means. Report direct-1 minus truncated-1 and frozen-1 minus live-1 for each seed, the across-seed range and paired caption uncertainty conditional on training. Only training seeds replicate learning. S50 stays exploratory pending a separate fair-search replication. Neither study launches under S68.

