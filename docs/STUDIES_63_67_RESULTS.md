# Studies 63–67 · Development results of 29 December 2026

The [workshop manuscript](../paper/workshop/main.pdf) integrates these results with
[Studies 1–62](STUDIES_01_62.md). The [evidence guide](../paper/workshop/EVIDENCE.md)
links each study to its source records. This page retains the full development
record, including negative controls and the [SD3.5 experiment](S67.md).

**Status** — Development pilot only. Reported intervals are pointwise 95% bootstrap
intervals. There is no confirmation run, reviewed lock, amendment file or human rating.
The workshop focus was chosen after inspecting the pilot. The
[draft protocol](STUDIES_63_67_PROTOCOL.md) says how a confirmation would be read, and
[the study guide](STUDIES_63_67.md) says how each stage is run.

The protocol file is left exactly as it was during the run. Its hash is part of the run
identity (`866156a0…`), so editing it would detach this pilot from a later confirmation.
Its sentences "no observed outcomes" and "no empirical result" describe the draft
when it was written.

## What was run

One rented machine with four RTX 4090 24 GB cards ran every stage through
[`scripts/vast.sh`](../scripts/vast.sh) on 29 December 2026.

| Item | Value |
|---|---|
| Code | commit `0198137`, code digest `f3838ad3…` |
| Design | 64 pairs (32 colour, 16 count, 8 spatial, 8 unrelated), 2 directions, 2 streams |
| SD 1.5 adapters | LCM-LoRA, Hyper-SD (four-step), Flash |
| SD3.5 Medium adapters | StepX, Turbo (four-step) |
| Sampling | FP32 denoiser, four steps, no external classifier-free guidance, SD 1.5 at 512 × 512 |
| Scores | PickScore v1, DINOv2-large distance to the paired `full` image, GenEval predicates |
| Intervals | 10,000 task-stratified bootstrap draws over whole pairs, seed 63064 (67064 for S67) |
| Software | Python 3.12.3, torch 2.15.0, diffusers 0.43.0, transformers 5.27.1 |

| Stage | New score records | New detector labels | Metered USD |
|---|---:|---:|---:|
| S63–S64 pilot, 7 arms | 5,376 | 4,704 | 0.63 |
| S65, 12 single-cell restorations | 9,216 | 8,064 | 0.88 |
| S66, 15 arms at three budgets | 11,520 | 10,080 | 1.11 |
| Knockout | 768 | 672 | 0.10 |
| S67 native, 5 arms on 2 checkpoints | 2,560 | 2,240 | 0.72 |
| S67 donor extension, 8 pairs | 64 | 56 | 0.14 |
| S67 matched setting | 2,560 | 2,240 | 0.43 |
| Total | 32,064 | 28,056 | 4.01 including preflight |

The second run submitted 80,160 detector queries. A single image can require several
queries. Unrelated scenes have no detector label. The S67 donor extension scored only
the recipients of `both` and reused 64 native `full` references, including 56 labels.
This gives [128 analysis rows and 112 labels](../results/study/s63_67/s67/donor/complete.json).
The auxiliary donors provide no observations.

Repeated settings and masks produced duplicate images. Across the 32,064 score
records the image receipts contain 23,360 distinct PNG SHA-256 hashes. In particular,
all 1,280 StepX images in the matched setting repeat native StepX. The inferential unit
remains the prompt pair. Within each pair we average over streams and directions,
and over adapters for pooled estimates.

Every stage finished with complete coverage and no failed record. TCD and PCM belong to
the confirmation design and were not run. The S66 deployment benchmark (load time and
speed of an exported artifact) was not run either.

## Record of the run

There were two launch attempts. All estimates below use the second run.

1. **First run**, commit `e3173de` (code digest `80a7878a…`). S63–S64 and S65 finished.
   S66 stopped at its first step, and so did S67.
2. **S66, reload check.** An exported artifact, loaded back from disk, did not reproduce
   the in-memory hybrid within the bound of [the artifact guide](S66_COMPACT.md)
   (relative L2 at most 0.00001 per step, image difference at most 0.05 of 255). For
   LCM-LoRA the errors reached 0.0042 and 0.151. The stored values were bit-identical.
   The cause was memory layout: the engine holds each linear down factor as the
   transposed view that `adapters.factorize` returns, the loader built a row-major
   tensor, CUDA matrix multiplication rounds differently for the two, and four sampling
   steps amplify the difference. Commit `0198137` makes the loader keep the engine's
   layout. With it the reload errors are exactly zero for all three adapters, on six
   masks tested separately and in all 36 reload checks of the second run. The bound,
   the analysis and the file format did not change.
3. **S67, model files.** The loader requires every file of the pinned SD3.5 Medium
   commit in the local cache, and only the pipeline components had been fetched. The
   remaining files were added. No code changed.
4. **Second run**, commit `0198137`, in a fresh root, because the code digest is part of
   every run's identity. All seven stages finished.

The second run repeats S63–S64 and S65 of the first one, which gives a check on
reproducibility:

- The original run account reports 14,592 byte-identical PNGs across these two stages.
  The available first-run archive is partial. All 13,202 locally comparable image
  receipts agree by SHA-256 (3,986 in S63 and 9,216 in S65).
- The aggregate PickScore and DINOv2 estimates match across both stages, as do S63
  diversity estimates.
- GenEval changed one of 4,704 eligible S63 labels and two of 8,064 eligible S65
  labels. Detector rates can move even for repeated inputs.

## S63–S64 · Corrections taken from another generation

The LoRA weights stay fixed during inference. The live branch computes a correction
from its current input. Replacing that correction with a constant can still have an
input-dependent effect downstream. Each arm controls the correction added to the
recipient's own base-layer output at each adapted site and step. `prompt_only`,
`noise_only` and `both` take it from an independent donor that differs from the
recipient in prompt, in noise or in both. Noise includes the initial latent and every
stochastic scheduler draw. `reciprocal` exchanges corrections in both directions with
the same starting partner as `both`. The independent donor always receives its own live
correction. Scores are pooled over the three adapters, 64 pairs. Diversity is the mean
DINOv2 cosine distance between images from the two streams of each prompt.

| Arm | PickScore | DINOv2 distance to `full` | Diversity |
|---|---|---|---|
| `base` | 19.022 [18.889, 19.154] | 0.892 | 0.634 |
| `full` | 22.382 [22.166, 22.599] | 0.000 | 0.510 |
| `mean` | 22.246 [22.021, 22.476] | 0.223 | 0.520 |
| `reciprocal` | 22.245 [22.016, 22.472] | 0.222 | 0.529 |
| `prompt_only` | 22.299 [22.080, 22.519] | 0.169 | 0.526 |
| `noise_only` | 22.268 [22.048, 22.493] | 0.216 | 0.534 |
| `both` | 22.254 [22.024, 22.479] | 0.225 | 0.528 |

| Contrast (PickScore) | Pooled | LCM-LoRA | Hyper-SD | Flash |
|---|---|---|---|---|
| `base − full` | −3.360 [−3.595, −3.122] | −3.111 [−3.397, −2.818] | −3.403 [−3.625, −3.180] | −3.564 [−3.822, −3.302] |
| `mean − full` | −0.136 [−0.183, −0.089] | −0.078 [−0.143, −0.013] | −0.027 [−0.102, +0.049] | −0.302 [−0.381, −0.224] |
| `reciprocal − full` | −0.137 [−0.181, −0.094] | −0.070 [−0.144, +0.003] | −0.059 [−0.126, +0.007] | −0.282 [−0.360, −0.207] |
| `prompt_only − full` | −0.083 [−0.120, −0.046] | −0.072 [−0.133, −0.009] | −0.036 [−0.094, +0.017] | −0.140 [−0.199, −0.084] |
| `noise_only − full` | −0.113 [−0.154, −0.075] | −0.054 [−0.132, +0.019] | −0.004 [−0.066, +0.055] | −0.281 [−0.352, −0.208] |
| `both − full` | −0.128 [−0.176, −0.081] | −0.059 [−0.138, +0.016] | −0.038 [−0.110, +0.033] | −0.288 [−0.368, −0.208] |
| `both − reciprocal` | +0.009 [−0.010, +0.029] | +0.011 [−0.021, +0.045] | +0.021 [−0.006, +0.046] | −0.006 [−0.032, +0.022] |
| interaction | +0.068 [+0.024, +0.113] | +0.068 [−0.007, +0.145] | +0.002 [−0.066, +0.074] | +0.134 [+0.060, +0.208] |

The interaction is `both − prompt_only − noise_only + full`. It measures departure
from additivity on the PickScore scale. It cannot allocate causal shares to the prompt
and noise.

The pilot also provides planning estimates for the three contrasts in the draft
confirmation protocol.

| Contrast | Estimate | Pilot p | Holm |
|---|---|---:|---:|
| `both − reciprocal`, PickScore | +0.0087 [−0.0102, +0.0286] | 0.3815 | 0.7629 |
| `both − full`, PickScore | −0.1281 [−0.1764, −0.0812] | 0.0001 | 0.0003 |
| Donor colour minus foil colour, `prompt_only − full` | −0.0052 [−0.0156, +0.0052] | 0.4366 | 0.7629 |

These p-values are diagnostic. The protocol allows a formal claim only from a locked
confirmation.

### Reading the pilot

- A correction from a generation with another prompt and other noise (`both`) scores
  0.128 below the recipient's own correction and 3.23 above no correction. The fixed
  stepwise mean scores 0.136 below `full`.
- Breaking the return path changes pooled PickScore by +0.009 [−0.010, +0.029].
  The sign is unresolved. This comparison establishes neither equivalence nor a
  mechanism for feedback.
- Flash carries most of the pooled loss. For LCM-LoRA and Hyper-SD the interval of
  `both − full` spans zero.
- The images do change. The DINOv2 distance to the `full` image is 0.17 to 0.23 for
  every exchanged arm, against 0.89 for `base`.

Colour pairs, pooled, 384 images per arm. Each image falls in exactly one of target,
donor, missing, ambiguous and other. No image was ambiguous, and foil hits are counted
inside other.

| Arm | Target colour | Donor colour | Foil colour | Object missing | Other |
|---|---:|---:|---:|---:|---:|
| `base` | 0.042 | 0.008 | 0.005 | 0.867 | 0.083 |
| `full` | 0.625 | 0.005 | 0.005 | 0.224 | 0.146 |
| `mean` | 0.583 | 0.008 | 0.010 | 0.240 | 0.169 |
| `reciprocal` | 0.604 | 0.005 | 0.010 | 0.232 | 0.159 |
| `prompt_only` | 0.607 | 0.000 | 0.005 | 0.232 | 0.161 |
| `noise_only` | 0.604 | 0.005 | 0.008 | 0.221 | 0.169 |
| `both` | 0.607 | 0.003 | 0.008 | 0.229 | 0.161 |

The detector finds the donor's colour in at most 0.8% of images in each arm and the
foil in at most 1.0%. The donor-minus-foil change for `prompt_only` gives no clear
evidence of directed transfer. Donor hits are rare even under `full` (2/384), and
missing detections limit sensitivity. Count pairs reach the target in 0.380 of
`full` images and 0.333 to 0.354 of the exchanged arms (192 images per arm). Spatial
pairs have at most 2 target hits in 96 images per arm. Under `full` the detector
reports one target hit and 77 missing detections, leaving little room to detect a loss.

For planning, the protocol uses a sensitivity of 0.10 PickScore points and 0.05 in
the colour difference. The pilot interval half-widths are 0.048 (`both − full`),
0.019 (`both − reciprocal`) and 0.010 (colour). The normal approximation gives
balanced designs of 48, 8 and 8 pairs respectively for 80% power at two-sided
0.05/3. This assumes unchanged variance and is especially fragile for rare colour
hits. The default confirmation has 256 pairs, more streams and two more adapters.
The planning sensitivities do not define equivalence margins.

Files: [`report.json`](../results/study/s63_67/pilot/s63/report.json),
[`contrasts.csv`](../results/study/s63_67/pilot/s63/contrasts.csv),
[`semantic_rates.csv`](../results/study/s63_67/pilot/s63/semantic_rates.csv), example
sheets for [LCM-LoRA](../results/study/s63_67/pilot/s63/examples-lcm.png),
[Hyper-SD](../results/study/s63_67/pilot/s63/examples-hyper4.png) and
[Flash](../results/study/s63_67/pilot/s63/examples-flash.png).

## S65 · Restoring one group at one step

Starting from the stepwise mean, one module group is made live at one step. The table
gives PickScore minus the `mean` arm.

| Adapter | Group | Step 1 | Step 2 | Step 3 | Step 4 |
|---|---|---:|---:|---:|---:|
| LCM-LoRA | Self-attention | −0.002 | +0.016 | +0.016 | +0.010 |
| LCM-LoRA | Text keys and values | +0.009 | +0.000 | +0.002 | +0.001 |
| LCM-LoRA | Remaining modules | +0.019 | +0.039 | +0.071 | +0.053 |
| Hyper-SD | Self-attention | +0.029 | +0.031 | +0.022 | +0.015 |
| Hyper-SD | Text keys and values | +0.001 | +0.005 | +0.003 | +0.000 |
| Hyper-SD | Remaining modules | −0.068 | +0.011 | +0.052 | +0.024 |
| Flash | Self-attention | +0.119 | +0.130 | +0.078 | +0.052 |
| Flash | Text keys and values | +0.003 | +0.009 | +0.005 | −0.000 |
| Flash | Remaining modules | −0.002 | −0.004 | +0.007 | +0.007 |

S66 uses recovery, defined as the DINOv2 distance of the `mean` image from `full`
minus that of the restored image from `full`.

| Adapter | Group | Step 1 | Step 2 | Step 3 | Step 4 |
|---|---|---:|---:|---:|---:|
| LCM-LoRA | Self-attention | +0.017 | +0.008 | +0.003 | +0.001 |
| LCM-LoRA | Text keys and values | +0.003 | +0.000 | +0.000 | +0.000 |
| LCM-LoRA | Remaining modules | +0.095 | +0.027 | +0.014 | +0.007 |
| Hyper-SD | Self-attention | +0.012 | +0.003 | +0.001 | +0.001 |
| Hyper-SD | Text keys and values | +0.001 | +0.000 | +0.000 | +0.000 |
| Hyper-SD | Remaining modules | +0.076 | +0.007 | +0.006 | +0.003 |
| Flash | Self-attention | +0.082 | +0.034 | +0.014 | +0.005 |
| Flash | Text keys and values | +0.003 | +0.002 | +0.000 | +0.000 |
| Flash | Remaining modules | +0.009 | +0.002 | +0.002 | +0.001 |

| Adapter | `full − mean`, PickScore | `mean`, DINOv2 distance to `full` | Rank correlation of the predictor |
|---|---|---:|---:|
| LCM-LoRA | +0.078 [+0.013, +0.143] | 0.240 | −0.146 |
| Hyper-SD | +0.027 [−0.049, +0.102] | 0.166 | −0.619 |
| Flash | +0.302 [+0.224, +0.381] | 0.264 | −0.176 |

- No single cell closes the DINOv2 gap. The largest recovery is 0.095 of a distance of
  0.240 (LCM-LoRA, remaining modules at step 1).
- In Flash the largest PickScore and DINOv2 recoveries come from self-attention.
  In LCM-LoRA and Hyper-SD the remaining modules at step 1 give the largest DINOv2
  recovery. Restoration shows what a cell adds in this fixed background. Its removal
  from a live model may have a different effect.
- Per additional stored byte, first-step self-attention ranks first on all three
  adapters. The calibration-only predictor (residual energy per byte) ranks it
  12th, 12th and 8th respectively. Its rank correlations across the 12 cells are
  negative on all three adapters, weakening the proposed predictor.

Files: [`summary.json`](../results/study/s63_67/pilot/s65/summary.json),
[`estimates.csv`](../results/study/s63_67/pilot/s65/estimates.csv),
[`heatmap.png`](../results/study/s63_67/pilot/s65/heatmap.png).

## S66 · Compact artifacts under a byte budget

The rule of the protocol picks, for each adapter and budget, the mask that maximises the
summed development recovery under the byte cap. The utilities are the S65 recoveries
averaged over the three adapters. Mask selection and evaluation use the same pairs.

| Group | Step 1 | Step 2 | Step 3 | Step 4 |
|---|---:|---:|---:|---:|
| Self-attention | 0.0367 | 0.0148 | 0.0059 | 0.0025 |
| Text keys and values | 0.0021 | 0.0007 | 0.0003 | 0.0002 |
| Remaining modules | 0.0603 | 0.0122 | 0.0071 | 0.0037 |

`svd` uses truncated live updates with ranks chosen to approximate the chosen
artifact's size. Its files are 312 to 2,360 bytes smaller than the corresponding
hybrids. Sizes here use decimal MB and include routing metadata, stored means and
each required live weight tensor once, even if several steps use it.

| Adapter | Budget (cap) | Arm | Live cells | Size MB | PickScore minus `full` | DINOv2 distance to `full` |
|---|---|---|---|---:|---|---:|
| LCM-LoRA | – | `full` | all | 269.0 | – | 0.000 |
| LCM-LoRA | – | `mean` | none | 5.5 | −0.078 [−0.143, −0.013] | 0.240 |
| LCM-LoRA | 25%, 50%, 75% (67.3, 134.5, 201.8 MB) | chosen | self-attention + text K/V | 42.1 | −0.037 [−0.093, +0.019] | 0.213 |
| LCM-LoRA | same | `svd` | all, rank 10 to 11 | 42.1 | −0.019 [−0.040, +0.001] | 0.045 |
| Hyper-SD | – | `full` | all | 269.0 | – | 0.000 |
| Hyper-SD | – | `mean` | none | 5.5 | −0.027 [−0.102, +0.049] | 0.166 |
| Hyper-SD | 25%, 50%, 75% (67.3, 134.5, 201.8 MB) | chosen | self-attention + text K/V | 42.1 | +0.054 [−0.017, +0.125] | 0.150 |
| Hyper-SD | same | `svd` | all, rank 10 to 11 | 42.1 | −0.018 [−0.045, +0.010] | 0.037 |
| Flash | – | `full` | all | 102.1 | – | 0.000 |
| Flash | – | `mean` | none | 2.0 | −0.302 [−0.381, −0.224] | 0.264 |
| Flash | 25% (25.5 MB) | chosen | none, the mean itself | 2.0 | −0.302 [−0.381, −0.224] | 0.264 |
| Flash | 25% | `svd` | all, rank 2 to 4 | 2.0 | −0.045 [−0.090, +0.003] | 0.125 |
| Flash | 50% (51.0 MB) | chosen | remaining modules | 27.2 | −0.297 [−0.377, −0.219] | 0.253 |
| Flash | 50% | `svd` | all, rank 34 to 35 | 27.2 | −0.000 [−0.008, +0.007] | 0.006 |
| Flash | 75% (76.5 MB) | chosen | text K/V + remaining modules | 51.7 | −0.276 [−0.355, −0.200] | 0.245 |
| Flash | 75% | `svd` | all, rank 64 to 66 | 51.7 | +0.000 [−0.004, +0.004] | 0.002 |

Chosen artifact minus control, paired. A positive DINOv2 difference means the chosen
artifact is farther from the `full` image.

| Adapter | Budget | Control | PickScore | DINOv2 distance | Recipient accuracy |
|---|---|---|---|---|---|
| LCM-LoRA | all three | `svd` | −0.018 [−0.072, +0.037] | +0.168 [+0.145, +0.191] | +0.004 [−0.036, +0.045] |
| LCM-LoRA | all three | mean of 3 random masks | +0.004 [+0.001, +0.008] | −0.001 [−0.001, −0.000] | +0.003 [−0.004, +0.012] |
| Hyper-SD | all three | `svd` | +0.072 [+0.001, +0.144] | +0.113 [+0.094, +0.133] | +0.009 [−0.040, +0.062] |
| Hyper-SD | 25% | mean of 3 random masks | +0.006 [+0.001, +0.011] | +0.000 [−0.001, +0.001] | +0.012 [−0.006, +0.031] |
| Flash | 25% | `svd` | −0.257 [−0.335, −0.181] | +0.139 [+0.122, +0.156] | −0.067 [−0.121, −0.013] |
| Flash | 25% | random masks | identical to chosen | identical | identical |
| Flash | 50% | `svd` | −0.296 [−0.378, −0.216] | +0.247 [+0.222, +0.272] | −0.013 [−0.058, +0.031] |
| Flash | 50% | mean of 3 random masks | −0.000 [−0.029, +0.029] | −0.009 [−0.014, −0.005] | +0.019 [−0.021, +0.061] |
| Flash | 75% | `svd` | −0.276 [−0.355, −0.201] | +0.244 [+0.220, +0.266] | −0.013 [−0.058, +0.031] |
| Flash | 75% | mean of 3 random masks | +0.006 [+0.000, +0.011] | −0.002 [−0.004, −0.001] | +0.000 [−0.010, +0.010] |

For LCM-LoRA and Hyper-SD the images at 50% and 75% are byte-identical to those at
25%, because the masks are the same. The Hyper-SD random-mask row is given at 25%: at
50% its accuracy estimate is +0.013 [−0.004, +0.031], because the detector labelled one
identical image differently.

Three things in these tables need a decision before any confirmation of S66. They are
observations on development data, and the protocol asks for exactly these to be reported.

1. **The three budgets are one artifact for LCM-LoRA and Hyper-SD.** Every mask with a
   live cell of the remaining modules is at least 232.4 MB, above the 75% cap of
   201.8 MB. The only masks that fit keep that group fixed, so 25%, 50% and 75% all
   select the same 42.1 MB file (16% of the full adapter). The three random masks are
   that same mask with one cell removed (masks 247, 239 and 127 against 255), so the
   random control is nearly the chosen artifact.
2. **The Flash masks omit self-attention at every budget.** At 25% no live
   cell fits and the selection collapses to the mean, as do all three random masks. At
   50% the rule takes the remaining modules, and at 75% it adds text keys and values.
   Self-attention alone needs 52.3 MB, above the 50% cap, and at 75% the rule prefers
   the other two groups because their pooled utility is higher (0.087 against 0.060).
   That utility comes from LCM-LoRA and Hyper-SD. In Flash the remaining modules
   recover 0.009 at step 1 and self-attention 0.082. The chosen Flash artifacts stay
   0.28 to 0.30 PickScore below `full`, where the mean already is.
3. **The hybrid trails rank truncation on fidelity at similar sizes.** The chosen artifact is
   farther from the `full` image than `svd` for every adapter and budget (DINOv2
   difference +0.11 to +0.25). The LCM-LoRA PickScore difference is unresolved.
   The hybrid scores 0.072 higher for Hyper-SD, and `svd` scores 0.26 to 0.30 higher for Flash.
   The protocol reads a failure to improve on these controls as weakening the routing
   argument.

Files: [`summary.json`](../results/study/s63_67/pilot/s66/summary.json),
[`paired_controls.csv`](../results/study/s63_67/pilot/s66/paired_controls.csv),
[`storage.png`](../results/study/s63_67/pilot/s66/storage.png), the rule in
[`rule.json`](../results/study/s63_67/pilot/rule.json) and each adapter's size inventory
under [`routing/`](../results/study/s63_67/pilot/s66/routing/).

## Knockout · The chosen cells fixed, the others live

The complement of the mask chosen at the 50% budget.

| Adapter | Cells fixed at the mean | Size MB | PickScore minus `full` | DINOv2 distance to `full` |
|---|---|---:|---|---:|
| LCM-LoRA | self-attention + text K/V | 232.4 | +0.016 [−0.014, +0.046] | 0.067 |
| Hyper-SD | self-attention + text K/V | 232.4 | −0.033 [−0.071, +0.003] | 0.061 |
| Flash | remaining modules | 76.9 | +0.007 [−0.023, +0.038] | 0.084 |

All three PickScore intervals span zero. This weakens the case that the selected cells
must remain live to preserve average preference scores. It leaves small effects
unresolved. For Flash the complement (self-attention and text keys and values live,
76.9 MB) exceeds the 75% cap of 76.5 MB by 0.4 MB.

File: [`summary.json`](../results/study/s63_67/pilot/knockout/summary.json).

## S67 · SD3.5 Medium, rank by live conditioning

For each checkpoint we compare five arms on 64 pairs. `full` uses all released
directions live, `mean` fixes their correction to its stepwise mean, `rank1` keeps
the leading direction per layer live, `rank1_mean` fixes that projected correction,
and `base` omits the adapter. Both means use the same 32 separate calibration examples
and the same full live trajectories. The [runner](S67.md) checks that projecting
the mean agrees with averaging projected corrections.

The native configurations use StepX at 512 px and Turbo at 1024 px with different
schedules. Outputs are saved at 512 px. Four unguided steps for the Turbo file are
a configuration assumption. Its model card states no setting for that file.

| Checkpoint | `base` | `full` | `mean` | `rank1` | `rank1_mean` |
|---|---:|---:|---:|---:|---:|
| StepX, PickScore | 20.407 | 24.276 | 24.344 | 21.189 | 21.181 |
| Turbo, PickScore | 20.002 | 23.127 | 23.127 | 23.051 | 23.101 |
| StepX, DINOv2 distance to `full` | 0.755 | 0.000 | 0.131 | 0.675 | 0.664 |
| Turbo, DINOv2 distance to `full` | 0.723 | 0.000 | 0.046 | 0.052 | 0.071 |
| StepX, target colour | 0.227 | 0.961 | 0.906 | 0.430 | 0.500 |
| Turbo, target colour | 0.234 | 0.852 | 0.836 | 0.828 | 0.836 |

| Contrast (PickScore) | StepX | Turbo |
|---|---|---|
| `full − base` | +3.869 [+3.661, +4.072] | +3.125 [+2.914, +3.340] |
| Freezing at full rank, `mean − full` | +0.069 [−0.016, +0.149] | −0.000 [−0.040, +0.040] |
| Rank loss, `rank1 − full` | −3.086 [−3.276, −2.894] | −0.076 [−0.120, −0.035] |
| Rank loss when fixed, `rank1_mean − mean` | −3.163 [−3.343, −2.986] | −0.025 [−0.062, +0.011] |
| Freezing at rank one, `rank1_mean − rank1` | −0.008 [−0.079, +0.059] | +0.050 [+0.019, +0.082] |
| `rank1_mean − full` | −3.094 [−3.275, −2.907] | −0.025 [−0.077, +0.027] |
| Difference of differences | −0.076 [−0.167, +0.011] | +0.050 [+0.012, +0.088] |

The difference of differences is `(rank1_mean − rank1) − (mean − full)`.

- For both checkpoints the intervals for freezing all directions include zero. This
  leaves the sign unresolved. The same-seed images still change. For context, the
  mean DINOv2 distance between two `full` seeds for the same prompt is 0.107 for
  StepX and 0.322 for Turbo, compared with 0.131 and 0.046 for `mean` versus `full`.
- Restricting the live update to one direction per layer lowers the StepX PickScore
  by 3.086 points and Turbo by 0.076. The detector's target colour rate falls from
  0.961 to 0.430 for StepX and from 0.852 to 0.828 for Turbo.
- StepX loses about three points under rank restriction even when both alternatives
  are fixed. This weakens an explanation of that loss through a need for live input
  alone. Neither intervention identifies the training choices responsible.

The matched setting is a sensitivity check. Turbo runs at StepX's size and schedule.
StepX repeats the original setting, so only Turbo adds a new comparison.

| Turbo, matched setting | `base` | `full` | `mean` | `rank1` | `rank1_mean` |
|---|---:|---:|---:|---:|---:|
| PickScore | 20.407 | 23.672 | 23.717 | 23.639 | 23.671 |
| DINOv2 distance to `full` | 0.694 | 0.000 | 0.040 | 0.049 | 0.067 |
| Target colour | 0.227 | 0.891 | 0.883 | 0.898 | 0.898 |

Here `mean − full` is +0.045 [+0.001, +0.092] and `rank1 − full` is
−0.033 [−0.072, +0.005]. The rank loss estimate remains small relative to StepX,
but its interval now spans zero.

The donor extension uses eight pairs and 32 recipients per checkpoint. An independent
generation with a different prompt and random stream supplies the correction.

| Checkpoint | `full` | `both` | `both − full`, PickScore | DINOv2 distance to `full` |
|---|---:|---:|---|---:|
| StepX | 24.768 | 24.788 | +0.020 [−0.015, +0.059] | 0.074 |
| Turbo | 23.702 | 23.630 | −0.072 [−0.143, −0.013] | 0.030 |

The donor subset includes four colour pairs, two count pairs and just one pair each
for spatial and unrelated scenes. Resampling cannot estimate between-pair variation
in those last two strata. Treat both intervals as exploratory.

Files: [`native`](../results/study/s63_67/s67/native/summary.json),
[`matched-stepx`](../results/study/s63_67/s67/matched-stepx/summary.json),
[`donor`](../results/study/s63_67/s67/donor/summary.json).

## Limits of the evidence

- They are a development pilot. Intervals are pointwise, the family of three primary
  contrasts has no locked confirmation, and per-adapter and per-task numbers were never
  meant to carry a claim.
- No human has rated any image. The blind samples of 100 images per SD 1.5 stage are
  exported and unrated. PickScore and the GenEval predicates are proxies.
- The detector is not reproducible to the last image (see the record of the run).
- Similar preference scores can accompany changes in image content. Pooled over
  the SD 1.5 adapters, the mean DINOv2 distances for exchanged and fixed arms range
  from 0.17 to 0.23 relative to the paired `full` images.
- Three SD 1.5 adapters and two SD3.5 adapters, chosen by hand, at four steps, without
  guidance. TCD and PCM have not been run in this design.
- S66 measured bytes and scores only. Load time and speed were not measured.

## Open before a confirmation

- The review of this pilot, a dated amendment file and the lock are still to be made.
  The loader change of commit `0198137` and the three S66 observations above belong in
  that amendment file.
- The blind ratings.
- The decision whether S66 is confirmed as specified, given that the 50% budget selects
  a 42.1 MB artifact for the SD 1.5 adapters with 278 sites and that its rule transfers
  poorly to Flash.

## Measured timings and cost

The forecast in [the study guide](STUDIES_63_67.md) and [the launcher guide](VAST.md)
uses assumed seconds per image. The launcher measured these on the four cards, taking
the slowest warmed measurement with a 20% allowance:

| Quantity | Assumed | Measured |
|---|---:|---:|
| SD 1.5, one image, four steps | 3 s | 0.313 s |
| SD 1.5, paired batch | 5 s | 0.504 s |
| SD 1.5 PickScore and DINOv2, per image | 0.35 s | 0.039 s |
| SD 1.5 GenEval, per predicate | 0.35 s | 0.386 s |
| SD3.5 Medium, one image, native settings | 12 s | 3.158 s |
| SD3.5 Medium, one image, matched setting | 12 s | 0.779 s |
| SD3.5 Medium, paired batch | 22 s | 6.214 s |

The launcher's meter counts the whole machine at the listed $1.28 per hour while it
supervises work. The second run took 3 h 8 min and $4.01, the first $1.51. The
provider's bill also covers setup, downloads, diagnosis and idle time, and is not
recorded here.

## Files

The [results directory](../results/study/s63_67/) contains the following files.

| Folder | Content |
|---|---|
| `pilot/` | The manifest of the 768 cases and the selected rule |
| `pilot/s63/`, `s65/`, `s66/`, `knockout/` | Reports, tables, figures, the run identity (`run.json`) and the receipts that bind an analysis to its records (`complete.json`, `binding.json`) |
| `pilot/s66/routing/` | Per adapter: the layer map, the size of every arm, the reload checks |
| `s67/` | The three SD3.5 reports with their run identities |
| `machine/` | Measured rates, the meter, package lists of both environments, model revisions, input checksums |

The full second-run archive (17 GB, 99,679 files) includes generated images,
individual scores, detector labels and exported artifacts. It stays outside version
control with an MD5 inventory. The [workshop data](../paper/workshop/data/) contain
the S67 pair summaries, calibration measurements and checksums for the ten selected
[example images](../paper/workshop/figures/).
