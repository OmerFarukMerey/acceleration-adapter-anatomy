# Study 68 · Confirmation results of 30–31 December 2026

[Protocol](S68_PROTOCOL.md) · [Guide and commands](S68.md) ·
[Generated report](../results/study/s68/results/report.md) ·
[Summary with every estimate](../results/study/s68/results/summary.json) ·
[Recorded files](../results/study/s68/)

**Status** — The confirmation under lock `398a88b6…` is complete: all 10,240 planned
images are generated and scored, with no score error, detector error or pending label.
The study has one primary endpoint. Every other number on this page is exploratory,
with pointwise 95% intervals and no familywise claim. There are no human ratings. Three
departures from the protocol are recorded [below](#departures-from-the-protocol): a
hardware fault that made a first execution invalid, the way the two approval gates were
passed, and diagnostic checks that ran outside the metered stages.

The protocol file is left exactly as it was during the run. Its hash (`8d309d82…`) is
part of the lock, so editing it would detach these results from their design. Its
sentences "this revision has no author approval or freeze" and "no amendments have been
approved in this draft" describe the draft when it was written.

## Primary result

The question was whether the choice of one fixed output direction per adapted site
changes prompt-conditioned preference once the length of the stepwise mean is restored.
The protocol predicted a positive difference for the calibration axis (AN) over the
leading weight axis (WN) on native StepX.

| Panel | Contrast | Pairs | PickScore difference | 95% interval | Standard error |
|---|---|---:|---:|---:|---:|
| Native StepX | AN − WN | 128 | +2.9644 | [+2.7795, +3.1510] | 0.0946 |

The interval lies entirely above zero. By the rule fixed before the run, this supports
the prediction in this setting: the combined StepX release, SD3.5 Medium, four steps at
512 × 512, the 128 authored scene pairs and the 32 calibration prompts of Study 67.

## What was run

| Item | Value |
|---|---|
| Code | commit `7de2570`, dependency digest `f3838ad3…`, protocol hash `8d309d82…` |
| Design | digest `38e087e9…`, manifest `b02b7785…`, QA plan `e268d0a1…` |
| Lock | candidate `5e2b4694…`, lock `398a88b6…`, author Ömer Faruk Merey |
| Scope | Two native panels, chosen before QA: StepX and Turbo. No matched Turbo, no component panel |
| Cases | 128 scene pairs (64 colour, 32 count, 16 spatial, 16 unrelated), 2 directions, 2 streams |
| Images | 512 cases × 10 arms per panel, 10,240 in total |
| Base and adapters | SD3.5 Medium (`176701ef…`), StepX four-step (391 sites), Turbo four-step (320 sites) |
| Sampling | Four steps, guidance 1, FP32 denoiser and decoder, StepX at 512², Turbo at 1024² |
| Calibration | The stepwise means of Study 67 (32 prompts), reused after a hash check |
| Scores | PickScore v1, DINOv2 distance to the same-stream F image, GenEval predicates |
| Intervals | 10,000 task-stratified bootstrap draws over whole pairs, seed 68001 |
| Software | Python 3.12.3, torch 2.15.0, diffusers 0.43.0, transformers 5.27.1, peft 0.22.0 |
| Machine | One RTX 4090 24 GB, two EPYC 7B13, Ubuntu 24.04 |

Each arm adds a different correction at every adapted site. `D` is the released update,
`x` the live input, `μ_t` the calibration mean of `Dx` at step `t`, `P` the projector on
the leading left singular vector of `D`, and `Q` the projector on the leading direction
of the four means.

| Arm | Correction | Uses the live input |
|---|---|---|
| B | none (the four-step base) | — |
| F | `Dx`, the full released update | yes |
| M | `μ_t`, the full fixed mean | no |
| WL | `PDx`, weight axis | yes |
| WF | `Pμ_t`, weight axis | no |
| AL | `QDx`, calibration axis | yes |
| AF | `Qμ_t`, calibration axis | no |
| WN | weight axis with the length of `μ_t` restored | no |
| AN | calibration axis with the length of `μ_t` restored | no |
| R | `PDx + (I − P)μ_t`, the live weight axis plus the omitted mean | yes |

WF, AF, WN and AN each store one direction and four signed scalars per site. The
exported tables are 5,049,648 bytes for StepX and 4,590,392 bytes for Turbo.

## Native StepX

128 pairs, 512 images per arm, 448 detector-eligible images per arm. PickScore and
target hits favour higher values. Diversity is the DINOv2 distance between the two
streams of the same prompt; the F images differ by 0.1968 [0.1783, 0.2170].

| Arm | Correction | PickScore | DINOv2 distance to F | Diversity | Target hits |
|---|---|---:|---:|---:|---:|
| B | none (the four-step base) | 19.2328 [19.0773, 19.3860] | 0.7211 [0.7021, 0.7395] | 0.6071 [0.5880, 0.6261] | 56/448 |
| F | full released update | 22.8051 [22.6290, 22.9911] | 0.0000 [0.0000, 0.0000] | 0.1968 [0.1783, 0.2170] | 355/448 |
| M | full fixed mean | 22.6348 [22.4557, 22.8215] | 0.1938 [0.1774, 0.2112] | 0.2066 [0.1879, 0.2265] | 351/448 |
| WL | weight axis, live | 19.7900 [19.6183, 19.9642] | 0.6448 [0.6224, 0.6671] | 0.5297 [0.5082, 0.5513] | 117/448 |
| WF | weight axis, fixed | 19.7732 [19.6048, 19.9422] | 0.6365 [0.6138, 0.6590] | 0.5348 [0.5115, 0.5577] | 111/448 |
| AL | calibration axis, live | 22.6678 [22.4935, 22.8475] | 0.2212 [0.2036, 0.2395] | 0.2119 [0.1948, 0.2296] | 355/448 |
| AF | calibration axis, fixed | 22.6541 [22.4774, 22.8384] | 0.2169 [0.1985, 0.2359] | 0.2078 [0.1907, 0.2257] | 345/448 |
| WN | weight axis, length restored | 19.7150 [19.5431, 19.8873] | 0.6440 [0.6210, 0.6666] | 0.5352 [0.5124, 0.5577] | 111/448 |
| AN | calibration axis, length restored | 22.6794 [22.5015, 22.8645] | 0.2144 [0.1963, 0.2331] | 0.2017 [0.1852, 0.2187] | 340/448 |
| R | live weight axis plus the omitted mean | 22.6463 [22.4676, 22.8318] | 0.1741 [0.1585, 0.1909] | 0.2076 [0.1877, 0.2285] | 340/448 |

| Contrast | Question | PickScore | DINOv2 distance to F | Target success |
|---|---|---:|---:|---:|
| AN − WN | Axis choice, length restored | +2.9644 [+2.7795, +3.1510] | -0.4296 [-0.4526, -0.4067] | +0.5112 [+0.4531, +0.5692] |
| AF − WF | Axis choice, natural length | +2.8810 [+2.7061, +3.0567] | -0.4196 [-0.4416, -0.3976] | +0.5223 [+0.4688, +0.5759] |
| AL − WL | Axis choice, live | +2.8777 [+2.7028, +3.0532] | -0.4236 [-0.4454, -0.4020] | +0.5312 [+0.4732, +0.5871] |
| WF − M | Weight axis against the full mean | -2.8616 [-3.0359, -2.6906] | +0.4427 [+0.4215, +0.4641] | -0.5357 [-0.5893, -0.4821] |
| AN − M | One calibration axis against the full mean | +0.0446 [+0.0008, +0.0887] | +0.0206 [+0.0133, +0.0282] | -0.0246 [-0.0558, +0.0067] |
| WL − F | Live weight axis against the full update | -3.0151 [-3.1960, -2.8339] | +0.6448 [+0.6224, +0.6671] | -0.5312 [-0.5893, -0.4732] |
| M − F | Fixed mean against the full update | -0.1703 [-0.2402, -0.1039] | +0.1938 [+0.1774, +0.2112] | -0.0089 [-0.0513, +0.0335] |
| AN − F | Restored calibration axis against the full update | -0.1257 [-0.2019, -0.0516] | +0.2144 [+0.1963, +0.2331] | -0.0335 [-0.0848, +0.0156] |
| WN − WF | Length repair on the weight axis | -0.0582 [-0.0888, -0.0288] | +0.0075 [+0.0025, +0.0126] | +0.0000 [-0.0268, +0.0268] |
| AN − AF | Length repair on the calibration axis | +0.0253 [+0.0100, +0.0415] | -0.0025 [-0.0054, +0.0002] | -0.0112 [-0.0357, +0.0134] |
| R − WL | Restoring the omitted mean | +2.8562 [+2.6794, +3.0352] | -0.4707 [-0.4930, -0.4481] | +0.4978 [+0.4420, +0.5536] |
| R − M | Retained live variation | +0.0115 [-0.0204, +0.0436] | -0.0197 [-0.0254, -0.0140] | -0.0246 [-0.0558, +0.0067] |
| F − B | Full update against the base | +3.5723 [+3.3907, +3.7578] | -0.7211 [-0.7395, -0.7021] | +0.6674 [+0.6138, +0.7188] |
| interaction | (WF − M) − (WL − F) | +0.1534 [+0.0834, +0.2261] | -0.2020 [-0.2190, -0.1855] | -0.0045 [-0.0536, +0.0424] |

What the table shows, as exploratory description:

- **The three weight-axis arms stay near the base.** WL, WF and WN score 19.72 to 19.79,
  against 19.23 for B and 22.81 for F. Restoring the length on that axis does not help
  (WN − WF −0.0582 [−0.0888, −0.0288]).
- **The three calibration-axis arms stay near the full update.** AL, AF and AN score
  22.65 to 22.68. The contrast with the weight axis is about the same whether the
  correction is live, fixed or length-restored (+2.88, +2.88, +2.96).
- **One direction per site against the full mean.** AN − M is +0.0446 [+0.0008, +0.0887]
  in PickScore, with a DINOv2 distance to F that is 0.0206 larger and 11 fewer target
  hits of 448. The interval has no equivalence reading.
- **WF − M replicates the Study 67 pilot's sign**: −2.8616 [−3.0359, −2.6906].
- **Adding the omitted mean back to the live weight axis** (R) returns to the level of
  the full mean: R − M +0.0115 [−0.0204, +0.0436].

## Native Turbo

Same cases and streams at 1024 × 1024. The F images of the two streams differ by
0.3605 [0.3369, 0.3841].

| Arm | Correction | PickScore | DINOv2 distance to F | Diversity | Target hits |
|---|---|---:|---:|---:|---:|
| B | none (the four-step base) | 19.0166 [18.8586, 19.1773] | 0.6777 [0.6590, 0.6955] | 0.5682 [0.5491, 0.5872] | 48/448 |
| F | full released update | 21.3227 [21.1456, 21.5066] | 0.0000 [0.0000, 0.0000] | 0.3605 [0.3369, 0.3841] | 275/448 |
| M | full fixed mean | 21.3453 [21.1660, 21.5283] | 0.0621 [0.0555, 0.0689] | 0.3636 [0.3395, 0.3877] | 268/448 |
| WL | weight axis, live | 21.3086 [21.1316, 21.4922] | 0.0539 [0.0480, 0.0602] | 0.3634 [0.3394, 0.3878] | 277/448 |
| WF | weight axis, fixed | 21.3485 [21.1701, 21.5330] | 0.0879 [0.0795, 0.0965] | 0.3686 [0.3446, 0.3926] | 279/448 |
| AL | calibration axis, live | 21.3428 [21.1659, 21.5265] | 0.0892 [0.0802, 0.0987] | 0.3646 [0.3411, 0.3887] | 269/448 |
| AF | calibration axis, fixed | 21.3730 [21.1970, 21.5537] | 0.1144 [0.1039, 0.1256] | 0.3679 [0.3439, 0.3921] | 271/448 |
| WN | weight axis, length restored | 21.3599 [21.1831, 21.5434] | 0.0884 [0.0799, 0.0969] | 0.3692 [0.3454, 0.3930] | 276/448 |
| AN | calibration axis, length restored | 21.3733 [21.1977, 21.5537] | 0.1143 [0.1038, 0.1256] | 0.3677 [0.3437, 0.3920] | 271/448 |
| R | live weight axis plus the omitted mean | 21.3088 [21.1310, 21.4940] | 0.0210 [0.0180, 0.0241] | 0.3593 [0.3352, 0.3832] | 274/448 |

| Contrast | Question | PickScore | DINOv2 distance to F | Target success |
|---|---|---:|---:|---:|
| AN − WN | Axis choice, length restored | +0.0133 [-0.0074, +0.0334] | +0.0259 [+0.0218, +0.0305] | -0.0112 [-0.0424, +0.0179] |
| AF − WF | Axis choice, natural length | +0.0245 [+0.0025, +0.0458] | +0.0265 [+0.0222, +0.0312] | -0.0179 [-0.0491, +0.0134] |
| AL − WL | Axis choice, live | +0.0342 [+0.0124, +0.0568] | +0.0353 [+0.0305, +0.0404] | -0.0179 [-0.0491, +0.0112] |
| WF − M | Weight axis against the full mean | +0.0032 [-0.0165, +0.0224] | +0.0258 [+0.0219, +0.0298] | +0.0246 [-0.0022, +0.0513] |
| AN − M | One calibration axis against the full mean | +0.0279 [+0.0019, +0.0539] | +0.0522 [+0.0456, +0.0592] | +0.0067 [-0.0312, +0.0469] |
| WL − F | Live weight axis against the full update | -0.0141 [-0.0365, +0.0078] | +0.0539 [+0.0480, +0.0602] | +0.0045 [-0.0246, +0.0335] |
| M − F | Fixed mean against the full update | +0.0226 [-0.0027, +0.0486] | +0.0621 [+0.0555, +0.0689] | -0.0156 [-0.0446, +0.0134] |
| AN − F | Restored calibration axis against the full update | +0.0506 [+0.0162, +0.0840] | +0.1143 [+0.1038, +0.1256] | -0.0089 [-0.0491, +0.0335] |
| WN − WF | Length repair on the weight axis | +0.0115 [+0.0066, +0.0164] | +0.0004 [-0.0005, +0.0014] | -0.0067 [-0.0246, +0.0112] |
| AN − AF | Length repair on the calibration axis | +0.0003 [-0.0035, +0.0041] | -0.0001 [-0.0007, +0.0006] | +0.0000 [-0.0134, +0.0134] |
| R − WL | Restoring the omitted mean | +0.0002 [-0.0184, +0.0186] | -0.0330 [-0.0372, -0.0290] | -0.0067 [-0.0312, +0.0179] |
| R − M | Retained live variation | -0.0366 [-0.0577, -0.0155] | -0.0412 [-0.0461, -0.0364] | +0.0134 [-0.0134, +0.0402] |
| F − B | Full update against the base | +2.3061 [+2.1505, +2.4587] | -0.6777 [-0.6955, -0.6590] | +0.5067 [+0.4531, +0.5603] |
| interaction | (WF − M) − (WL − F) | +0.0173 [-0.0052, +0.0406] | -0.0281 [-0.0335, -0.0229] | +0.0201 [-0.0179, +0.0580] |

On Turbo the nine corrected arms score between 21.31 and 21.37, and the two axes are
not separated in PickScore (AN − WN +0.0133 [−0.0074, +0.0334]). The calibration-axis
arms sit slightly farther from F in DINOv2 distance than the weight-axis arms. The two
panels differ in resolution, schedule, operator and training history, so the difference
between StepX and Turbo has no causal reading here.

## By task

PickScore differences. Only the StepX row "all" in the AN − WN column is the primary
endpoint.

| Task | Pairs | StepX AN − WN | Turbo AN − WN | StepX AN − M | Turbo AN − M |
|---|---:|---:|---:|---:|---:|
| colour | 64 | +3.0681 [+2.8225, +3.3118] | -0.0088 [-0.0403, +0.0215] | +0.0840 [+0.0181, +0.1482] | +0.0209 [-0.0198, +0.0632] |
| count | 32 | +2.8429 [+2.4607, +3.2154] | +0.0350 [-0.0043, +0.0736] | -0.0471 [-0.1374, +0.0423] | +0.0290 [-0.0154, +0.0744] |
| spatial | 16 | +2.7319 [+2.1505, +3.3311] | +0.0272 [-0.0273, +0.0802] | +0.1051 [-0.0262, +0.2314] | +0.0527 [+0.0006, +0.1000] |
| unrelated | 16 | +3.0256 [+2.4951, +3.5800] | +0.0443 [-0.0053, +0.0982] | +0.0097 [-0.0791, +0.0942] | +0.0290 [-0.0350, +0.0980] |
| all | 128 | +2.9644 [+2.7795, +3.1510] | +0.0133 [-0.0074, +0.0334] | +0.0446 [+0.0008, +0.0887] | +0.0279 [+0.0019, +0.0539] |

## Detector outcomes

Target hits on the 448 eligible images per arm (colour, count and spatial). Missing and
ambiguous detections count as misses. A change is counted on the same case.

| Panel | From → to | Lost a target hit | Gained a target hit | Images |
|---|---|---:|---:|---:|
| StepX | WN → AN | 10 | 239 | 448 |
| StepX | M → AN | 36 | 25 | 448 |
| StepX | M → WF | 245 | 5 | 448 |
| StepX | F → M | 40 | 36 | 448 |
| StepX | F → AN | 51 | 36 | 448 |
| Turbo | WN → AN | 23 | 18 | 448 |
| Turbo | M → AN | 27 | 30 | 448 |
| Turbo | M → WF | 15 | 26 | 448 |
| Turbo | F → M | 28 | 21 | 448 |
| Turbo | F → AN | 38 | 34 | 448 |

The detector is not perfectly repeatable. In the two executions described below it gave
the same verdict on all 4,480 eligible StepX images and a different verdict on
3 of 4,480 eligible Turbo images, two of them on byte-identical images. The other
640 records per release are unrelated scenes with no detector decision.

## Calibration geometry

The [QA geometry files](../results/study/s68/qa/) list every site and step.

| Panel | Site-steps | Undefined or near-zero projections | Median length kept, calibration axis | Median length kept, weight axis |
|---|---:|---:|---:|---:|
| StepX | 1,564 | 0 | 0.9854 | 0.5186 |
| Turbo | 1,280 | 0 | 0.9997 | 0.9992 |

"Length kept" is the projected length of `μ_t` on the axis divided by its full length,
before any repair. No direction was undefined, so the equal-length reading of WN and AN
holds at every site and step.

## Record of the run

All times are UTC on 30 December 2026.

| Time | Event |
|---|---|
| — | A first rented machine failed a memory test and crashed twice at preflight. It produced only `design.json` and was given up |
| 10:45 | Preflight on the second machine, no issues. QA forecast 0.88 GPU hours under a cap of 1 |
| 10:46–10:59 | QA on disjoint cases: 320 images, 0.2047 GPU hours |
| 11:02 | Review: confirmation forecast 7.04 GPU hours under a cap of 14, 6.95 GB |
| 11:03 | Freeze, lock `398a88b6…` |
| 11:03–17:05 | First execution. Generation and scoring ended without error, the analysis stopped |
| 17:05–17:50 | Diagnosis of a faulty processor core |
| 17:50–23:52 | Second execution under the same lock, kept off that core. All four steps ended without error |

QA compared the hooked F path with the unmodified Diffusers pipeline and its own PEFT
loader on two cases per panel. All four passed.

| Panel | Sites | Largest latent error (relative L2) | Largest prediction error | Largest image error (0–255) |
|---|---:|---:|---:|---:|
| StepX | 391 | 5.3e-06 | 6.9e-06 | 0.00022 |
| Turbo | 320 | 2.5e-06 | 3.1e-06 | 0.00016 |

The protocol's bounds are 0.03 for the two relative errors and 2 for the image error.
The independent StepX component files were not available (`component_status` is
`unavailable`), so every StepX statement concerns the combined release.

## Departures from the protocol

### 1. A faulty processor core and a second execution

The first execution generated and scored all 10,240 images. Its analysis then stopped
at a consistency check: one Turbo F image had a recorded DINOv2 distance to itself of
6.5e-04 where the value must be zero. No estimate had been computed or seen at that
point.

**Cause.** A deterministic computation pinned in turn to each of the 255 processors
available to the container gave one result on 253 of them and wrong results on
processors 6 and 134, in a 45-second and in a 300-second run. The two are the two
threads of one physical core. The [test logs](../results/study/s68/incident/) are kept.

**Repair.** The confirmation was run again from the start under the same lock, code and
design, with every process restricted to the other 253 processors. This is the
protocol's rule for a processing failure: rerun the identical case, with no imputation
and no exclusion. The first execution's outputs were moved aside and kept. The ledger
was not reset: the first execution used 5.9496 GPU hours, the second 5.9171, together
11.8667 of the 14 allowed.

**What differed between the two executions.**

| Panel | Images byte-identical | Score rows identical | Eligible detector verdicts identical |
|---|---:|---:|---:|
| StepX | 5,120 of 5,120 | 5,120 of 5,120 | 4,480 of 4,480 |
| Turbo | 5,060 of 5,120 | 4,901 of 5,120 | 4,477 of 4,480 |

- **The primary panel was not affected.** Every StepX image, score and verdict is
  identical in the two executions, so the primary estimate is the same in both.
- **Turbo.** 60 images in 28 cases differ, all in pairs 63 to 126. The median largest
  pixel difference is 1 of 255, the largest 94, and the largest mean absolute difference
  0.57. 219 score rows differ in at least one stored value, 163 of them in PickScore,
  by at most 0.153 points.
- **Scoring replays.** On the retained Turbo images, a [further pass](../results/study/s68/incident/rescore_compare_turbo4_c.json)
  matched the stored embeddings exactly, with zero PickScore and DINOv2 distance
  differences on all 640 batches of eight. On the first execution's images, two
  passes produced identical discrepancy records. Both matched all 640 StepX
  batches. For Turbo, [pass A](../results/study/s68/incident/rescore_compare_turbo4_a.json)
  and [pass B](../results/study/s68/incident/rescore_compare_turbo4_b.json)
  each differed from the stored values in **14 of 640 batches**. The earlier
  count of 13 covered batches with a changed embedding or PickScore. At offset
  `j=3352` only DINOv2 distances differed. These counts use every nonzero
  difference in the JSON files, including those omitted by the console thresholds.

**What this does not show.** For the 60 Turbo images that differ, the evidence that the
second execution is the correct one is that it ran only on processors that passed the
test. No third generation was made to settle it. The fault was found by a check in the
analysis, not by a test before the run: the machine check made before the study had
covered 16 of the 255 processors.

### 2. How the two gates were passed

The protocol asks the author to review the QA plan and to inspect the candidate before
the freeze. Before QA started, the author fixed the scope and both caps and gave a
standing instruction: pass both gates in the author's name if every QA check passes and
the forecast is within the cap, and stop otherwise. Both conditions held, and the gates
were passed on that instruction. The author did not read `candidate.json` before the
lock was created. The lock therefore records a prior commitment to the design and the
caps, not a personal inspection of the QA proofs.

### 3. Checks run outside the ledger

The scoring passes named under departure 1 and the comparison of the two executions
were read-only diagnostics. They used the GPU for some minutes each and were not
debited from the study's ledger, which covers the protocol's stages only. They wrote
nothing into the run tree.

## Limits of the evidence

- **One release pair on one base model.** The primary statement concerns the combined
  StepX release on SD3.5 Medium at four steps. It says nothing about the trained
  component inside that release, other adapters or other step counts.
- **Automatic scores only.** PickScore, DINOv2 distance and GenEval predicates. The
  optional blinded audit has not been run.
- **Authored scenes.** The 128 pairs are a fixed inventory. The intervals treat pairs as
  independent within task and are conditional on this inventory and this calibration.
- **Calibration from 32 prompts.** The calibration axis is estimated on the Study 67
  prompts and streams. It is one axis per site shared by all four steps.
- **No equivalence claim.** AN − M and the Turbo contrasts have intervals near zero.
  No margin was fixed in advance, so none of them is read as "no difference".
- **StepX and Turbo are not comparable causally.** They differ in resolution, schedule,
  operator and training history.
- **A hardware incident on the secondary panel.** See departure 1.

## Measured timings

| Stage | StepX | Turbo |
|---|---:|---:|
| Generation, GPU hours for 5,120 images | 0.8264 | 2.8931 |
| PickScore and DINOv2, GPU hours | 0.0472 | 0.0461 |
| Detector, GPU hours | 1.0395 | 1.0230 |

These are the second execution's ledger entries. With loading and the start-up parity
check it took 5.9171 GPU hours and 6 h 02 min of wall time. QA had measured 0.53 s per
StepX image, 2.01 s per Turbo image, 0.033 s per scored image and 0.24 to 0.27 s per
detector query.

## Files

The [results directory](../results/study/s68/) mirrors the small files of the run tree,
so the relative paths inside the report and the summary resolve there.

| Path | Content |
|---|---|
| `results/` | The generated report, the summary with every estimate, and the 10,240 case records (`records.jsonl.gz`, SHA-256 of the unpacked file `6cded406…` as bound in the summary) |
| `design.json`, `qa-plan.json`, `preflight.json` | The design with all cases, the reviewed QA plan and the preflight record |
| `candidate.json`, `lock.json` | The candidate with the measured forecast, and the lock |
| `qa/` | Parity, geometry, measured rates and labels of the QA cases, and the QA ledger |
| `confirmation/` | The ledger of both executions, the start-up parity receipts, profiles and detector labels |
| `machine/` | Hardware summary, package lists of both environments, MD5 inventories of both executions |
| `incident/` | Per-processor test logs, the scoring passes, and the comparisons of the two executions |

The images, individual score files and detector outputs of both executions stay outside
version control (4.7 GB and 4.6 GB), each with an MD5 inventory.
