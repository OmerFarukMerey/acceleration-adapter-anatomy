# Evidence for Studies 1–67

[Paper](main.pdf) · [Reproduction](README.md) · [Editable study index](data/studies.csv)

Each entry summarizes one finding or check from the recorded experiment. Several studies
reuse the same prompts, weights or outputs. The studies therefore do not count as independent replications.
Follow the source links for the other arms and conditions. S45 and S52 record the
two readings of the held-out test. The independent-donor and rank experiments are exploratory.

## Studies 1–22 · From weight structure to sampling

### Weights, alignment and scale

| Study | Finding | Records |
|---|---|---|
| **S1** Weight concentration | Across five SD1.5 releases, one singular component per layer retained 92.9% to 97.6% of the squared update norm. | [s1_weights.json](../../results/study/s1_weights.json) |
| **S2** Rank-one generation | On 16 prompts, mean CLIP similarity changed by less than 0.006 under rank-one truncation for all five SD1.5 releases. | [s2_function.json](../../results/study/s2_function.json) |
| **S3** Guidance and constants | Alignment with guidance weakened from first to last step in all five adapters, and uniform shifts cost Flash 0.022 in CLIP similarity. | [s3_mechanism.json](../../results/study/s3_mechanism.json) |
| **S4** Base weight alignment | The base weights' leading 10% output subspace captured 14% to 19% of the squared norm of adapters' leading output directions. | [s4_base_alignment.json](../../results/study/s4_base_alignment.json) |
| **S5** Shared initialization | After omitting eight leading directions, input subspace overlap was 0.069 for LCM and TCD versus 0.982 for one- and two-step Hyper-SD. | [s5_lineage.json](../../results/study/s5_lineage.json) |
| **S6** Rescaling directions | Scaling directions borrowed from other methods by 0.25 raised PCM's development CLIP similarity from 0.279 at unit scale to 0.329. | [s6_strength.json](../../results/study/s6_strength.json) |

### Generation and transfer

| Study | Finding | Records |
|---|---|---|
| **S7** COCO development | On 5,000 COCO captions with three seeds, fixed shifts with a start-token split beat full PickScore on four releases but cost Flash 0.393. | [s7_scale.json](../../results/study/s7_scale.json) |
| **S8** Backbone survey | Across methods, leading output directions had weighted absolute cosines of 0.14 to 0.68 on SDXL, 0.15 to 0.30 on SD3 and 0.20 to 0.49 on FLUX. | [s8_summary.json](../../results/study/s8_summary.json) · [s8_other_models.json](../../results/study/s8_other_models.json) |
| **S9** Full model updates | For three fully fine-tuned SD1.5 students, one component per layer captured only 4% to 14% of the squared update norm. | [s9_full_models.json](../../results/study/s9_full_models.json) |
| **S10** Learned shifts | Training 1,112 strengths gave mean PickScore 21.02 on shared directions and 19.92 on random directions, versus 21.10 for free vectors. | [s10_long_quality.json](../../results/study/s10_long_quality.json) · [s10_train.json](../../results/study/s10_train.json) |
| **S11** SDXL generation | Across five SDXL adapters on 1,000 captions, rank one and single-group shifts each differed from full by under 0.14 PickScore points. | [s11_sdxl_quality.json](../../results/study/s11_sdxl_quality.json) · [s11_sdxl_anim31_quality.json](../../results/study/s11_sdxl_anim31_quality.json) · [s11_sdxl_jug9_quality.json](../../results/study/s11_sdxl_jug9_quality.json) |
| **S12** Block ablation | On 50 captions, dropping up-block updates cost 2.26 to 3.45 PickScore points across four adapters, versus at most 0.33 when keeping only them. | [s12_ablation_quality.json](../../results/study/s12_ablation_quality.json) · [s12_removed_energy.json](../../results/study/s12_removed_energy.json) |
| **S13** Cross-method transfer | On 1,000 captions, replacing each adapter with one derived from the other four gained 0.09 PickScore for LCM and cost 0.88 for Hyper-SD. | [s13_transfer_quality.json](../../results/study/s13_transfer_quality.json) · [s13_transfer.json](../../results/study/s13_transfer.json) |

### Objectives, layers and schedules

| Study | Finding | Records |
|---|---|---|
| **S14** Teacher matching | Teacher-matching gradients at base weights gave leading directions with weighted absolute cosine 0.443 to shared directions versus 0.026 random. | [s14_gradient.json](../../results/study/s14_gradient.json) |
| **S15** Consistency loss | Leading output directions of the consistency gradient had weighted absolute cosine 0.672 with teacher matching and 0.395 with shared directions. | [s15_loss_gradient.json](../../results/study/s15_loss_gradient.json) |
| **S16** Hyper-SD step counts | Sharing a layer strength profile across step counts cost Hyper-SD 1.64 PickScore points at one step and 0.02 at four. | [s16_steps_quality.json](../../results/study/s16_steps_quality.json) · [s16_steps.json](../../results/study/s16_steps.json) |
| **S17** Text token controls | For Flash, separating the start token in text keys and values gained 0.341 PickScore over uniform shifts, versus 0.002 for token one. | [s17_token_controls.json](../../results/study/s17_token_controls.json) · [s17_layer_types_quality.json](../../results/study/s17_layer_types_quality.json) · [s17_layer_types.json](../../results/study/s17_layer_types.json) |
| **S18** Fine-tuned backbones | On five SD1.5 fine-tunes, rank one stayed within 0.04 PickScore of full LCM but cost Flash 0.14 to 0.25. | [s18_finetunes.json](../../results/study/s18_finetunes.json) |
| **S19** Step transfer | Using other methods' four-step directions with retuned scales cost Hyper-SD 1.01 and 1.03 PickScore points at two and eight steps. | [s19_steps_transfer_quality.json](../../results/study/s19_steps_transfer_quality.json) · [s19_steps_transfer.json](../../results/study/s19_steps_transfer.json) |
| **S20** Transformer generation | Rank one cost four-step StepX 2.921 and Turbo 0.017 PickScore points on SD3.5, versus under 0.15 for SD3 with T5 and eight-step FLUX. | [s20_sd35_quality.json](../../results/study/s20_sd35_quality.json) · [s20_sd3t5_quality.json](../../results/study/s20_sd3t5_quality.json) · [s20_flux_quality.json](../../results/study/s20_flux_quality.json) · [s20_sd3split.json](../../results/study/s20_sd3split.json) · [s20_sd3split_quality.json](../../results/study/s20_sd3split_quality.json) |
| **S21** Other objectives | Distribution-matching and adversarial gradients at base weights had weighted absolute cosines of 0.327 and 0.302 with shared directions. | [s21_other_losses.json](../../results/study/s21_other_losses.json) |
| **S22** Mean and remainder | On 1,000 captions, stepwise means stayed within 0.13 PickScore of full on five releases, while subtracting recentered means cost 2.59 to 3.60. | [s22_necessity.json](../../results/study/s22_necessity.json) · [s22_necessity500_quality.json](../../results/study/s22_necessity500_quality.json) |

## Studies 23–44 · Controls, training and generalization

### Behavior, metrics and training targets

| Study | Finding | Records |
|---|---|---|
| **S23** Solver baselines | On 800 development captions after solver selection, four-call SD1.5 adapters beat eight-call guided UniPC by 0.63 to 1.19 PickScore points. | [s23_solvers.json](../../results/study/s23_solvers.json) |
| **S24** Other LoRA types | Recentered adapters retained 5% to 11% of the consistent CLIP shift for acceleration, 13% to 16% for style and 20% to 33% for subjects. | [s24_matched.json](../../results/study/s24_matched.json) · [s24_specificity.json](../../results/study/s24_specificity.json) · [s24_spread.json](../../results/study/s24_spread.json) |
| **S25** Step counts | At two steps, Hyper-SD lost 0.297 PickScore points at rank one but only 0.018 with full stepwise means. | [s25_step_counts.json](../../results/study/s25_step_counts.json) |
| **S26** Denoiser replay | On full trajectories for 200 captions, COCO stepwise means explained 90.8% to 96.5% of the squared denoiser change across five adapters. | [s26_fidelity.json](../../results/study/s26_fidelity.json) |
| **S27** Activation nulls | The share of high-energy layers exceeding the covariance null's 99th percentile for direction alignment ranged from 14% to 94% across pairs. | [s27_nulls.json](../../results/study/s27_nulls.json) |
| **S28** Training targets | On matched inputs, shifts trained for guidance, step reduction or both gained 1.382, 0.680 and 2.214 PickScore points, respectively. | [s28_matched.json](../../results/study/s28_matched.json) · [s28_factorial.json](../../results/study/s28_factorial.json) |
| **S29** Development margins | Across 5,000 development captions and three seeds, all adapters except Flash cleared the 0.10 PickScore margin with static token-group shifts. | [s29_margins.json](../../results/study/s29_margins.json) |

### Step count and intervention location

| Study | Finding | Records |
|---|---|---|
| **S30** Longer sampling | Adding four-step static shifts to 25 guided steps reduced PickScore by 0.864 for LCM and 0.642 for Hyper-SD. | [s30_many_steps.json](../../results/study/s30_many_steps.json) |
| **S31** Initial gradients | Grouped mean terms explained 43% to 45% of squared latent consistency gradients versus 12% to 13% for ordinary denoising. | [s31_mean_term.json](../../results/study/s31_mean_term.json) |
| **S32** Shift magnitude | At half strength, stepwise means scored 0.87 to 2.27 PickScore points below full across five SD1.5 adapters on 200 captions. | [s32_dose.json](../../results/study/s32_dose.json) |
| **S33** SDXL controls | Across five SDXL adapters, stepwise means changed PickScore by -0.050 to +0.061. Lightning's recentering fit failed to converge. | [s33_sdxl_necessity.json](../../results/study/s33_sdxl_necessity.json) |
| **S34** Fitted shifts | Fitting shifts to Flash's denoiser outputs narrowed the observed PickScore gap from 0.120 to 0.036 on 500 captions. | [s34_fitted.json](../../results/study/s34_fitted.json) |
| **S35** Matched training | Truncating rank 64 to rank one cost 0.527 PickScore points. Direct training at ranks one and 256 left gaps of 0.013 and 0.024. | [s35_same_recipe.json](../../results/study/s35_same_recipe.json) · [s35_same_recipe_quality.json](../../results/study/s35_same_recipe_quality.json) |
| **S36** YOSO | Stepwise means scored 0.105 PickScore points below YOSO at two guided steps and 0.193 below at four unguided steps. | [s36_yoso.json](../../results/study/s36_yoso.json) |
| **S37** Block outputs | On 500 captions, replacing Flash with 38 block shifts per step cost 1.928 PickScore points versus 0.120 for layer shifts. | [s37_block_shift.json](../../results/study/s37_block_shift.json) |

### Caption, seed and guidance controls

| Study | Finding | Records |
|---|---|---|
| **S38** Caption sensitivity | For Flash's static shifts, the worst 5% of captions on two seeds lost 0.583 PickScore points on the third versus 0.383 elsewhere. | [s38_by_caption.json](../../results/study/s38_by_caption.json) |
| **S39** Weak guidance | At guidance scale 2, recalibrated stepwise means scored 0.190 PickScore points above LCM and 0.286 above PCM on 500 captions. | [s39_with_guidance.json](../../results/study/s39_with_guidance.json) |
| **S40** Direction controls | Orthogonal shifts lost 2.74 to 3.52 PickScore points versus means, while restoring means from other captions scored within 0.03 of full. | [s40_caption_means.json](../../results/study/s40_caption_means.json) |
| **S41** Seed diversity | Across five adapters, static token-group shifts increased mean squared CLIP distance between seeds by 0.028 to 0.046 over full. | [s41_diversity.json](../../results/study/s41_diversity.json) |
| **S42** Device comparison | For 25 SD1.5 conditions on 500 captions, mean PickScore differed by less than 0.003 between an M4 Pro and RTX 4090. | [s42_devices.json](../../results/study/s42_devices.json) |
| **S43** Guidance variants | Across three pairs differing in guidance, leading directions had weighted absolute cosine 0.40 to 0.69 versus 0.02 to 0.03 with layers shuffled. | [s43_guidance_weights.json](../../results/study/s43_guidance_weights.json) |
| **S44** External guidance | With external guidance, separate means per pass scored 0.020 below four-step PCM and 0.030 below eight-step Hyper-SD in PickScore. | [s44_guidance_outside.json](../../results/study/s44_guidance_outside.json) |

## Studies 45–67 · Held-out evaluation and subsequent tests

### Evaluation and specificity

| Study | Finding | Records |
|---|---|---|
| **S45** Held-out captions | On 5,000 COCO captions, static shifts cleared the PickScore margin for four of five SD1.5 releases, with the original joint test indeterminate. | [s45_heldout.json](../../results/study/s45_heldout.json) · [s45_nonphoto.json](../../results/study/s45_nonphoto.json) · [s52_rules.json](../../results/study/s52_rules.json) |
| **S46** Other scorers | On held-out COCO, static Hyper-SD gained 0.053 PickScore points but lost 0.0104 HPS points and 0.0648 ImageReward points. | [s46_more_scores_heldout.json](../../results/study/s46_more_scores_heldout.json) · [s45_heldout.json](../../results/study/s45_heldout.json) |
| **S47** GenEval | Static shifts lowered GenEval by 0.038 for SD1.5 Flash, 0.015 for SDXL Lightning and 0.003 for SDXL DMD2. | [s47_geneval.json](../../results/study/s47_geneval.json) · [s47_sdxlgeneval.json](../../results/study/s47_sdxlgeneval.json) · [geneval.csv](../../paper/geneval.csv) |
| **S48** Preference controls | SPO and Diffusion-DPO had weighted absolute cosines of 0.080 and 0.091 with the shared SD1.5 acceleration direction. | [s48_weight_map.json](../../results/study/s48_weight_map.json) |
| **S49** Gradient controls | Plain denoising and an unguided teacher both exceeded the proposed 0.15 alignment ceiling, at 0.157 and 0.239. | [s49_control_gradients.json](../../results/study/s49_control_gradients.json) |
| **S50** Consistency training | One learned vector per layer scored 0.023 PickScore points below a rank-64 LoRA. Truncating that LoRA to rank one cost 0.765. | [s50_consistency_training.json](../../results/study/s50_consistency_training.json) |
| **S51** Matched LoRA controls | With 278 layers and rank 64, leading components held 67% of pixel-art, 55% of backpack and 53% of dog update energy. | [s51_style_lora.json](../../results/study/s51_style_lora.json) · [s51_backpack_lora.json](../../results/study/s51_backpack_lora.json) · [s51_dog_lora.json](../../results/study/s51_dog_lora.json) |
| **S52** Decision audit | Of 60 analysis rules, 32 held and 16 failed, with 12 other outcomes including unresolved comparisons and descriptive reports. | [s52_rules.json](../../results/study/s52_rules.json) |

### Alternative explanations and replication

| Study | Finding | Records |
|---|---|---|
| **S53** Sampler search | At eight evaluations on 800 captions, DPM with interpolated Align Your Steps timesteps scored 20.556 on PickScore versus 20.557 for guided UniPC. | [s53_base_samplers.json](../../results/study/s53_base_samplers.json) |
| **S54** Image tone controls | Matching tone and sharpness to adapter outputs reduced base PickScore by 0.115 to 0.549 points across five SD1.5 releases. | [s54_tone_null.json](../../results/study/s54_tone_null.json) |
| **S55** Guidance and timing | Time and guidance controls recovered at most 8% of adapter gains, while a trained text shift trailed learned layer shifts by 0.54 points. | [s55_guidance_time.json](../../results/study/s55_guidance_time.json) |
| **S56** Shared shift geometry | Projecting each shift onto the span of other adapters' shifts retained 70% to 96% of PickScore gains across four SD1.5 releases. | [s56_bias_geometry.json](../../results/study/s56_bias_geometry.json) |
| **S57** Reciprocal exchange | Across 250 caption pairs, reciprocal exchange cost 0.038 to 0.226 PickScore points and left a return path open. | [s57_resample.json](../../results/study/s57_resample.json) |
| **S58** Public LoRA controls | Median output-direction alignment among SD1.5 accelerators was 0.353, above the 95th percentile of unrelated LoRA pairs at 0.054. | [s58_lora_pool.json](../../results/study/s58_lora_pool.json) |
| **S59** Paired image distance | On held-out COCO, stepwise means moved images by a mean of 0.125 to 0.211 in DINOv2 cosine distance from their full SD1.5 counterparts. | [s59_readings.json](../../results/study/s59_readings.json) |
| **S60** Full SDXL students | After removing mean shifts, the DMD2 UNet retained 39% of its PickScore gain, while the Lightning fit failed to converge. | [s60_full_students.json](../../results/study/s60_full_students.json) · [s60_full_students_quality.json](../../results/study/s60_full_students_quality.json) |
| **S61** Planted shifts | Student means had cosines of 0.555 and 0.017 with the two planted shifts, failing the 0.90 recovery criterion. | [s61_planted.json](../../results/study/s61_planted.json) |
| **S62** Checkpoint transfer | SD1.5 means met the transfer rule for all five adapters on both DreamShaper 8 and Counterfeit V2.5, each tested on 500 captions. | [s62_bias_transfer.json](../../results/study/s62_bias_transfer.json) |

### Paired development experiments

| Study | Finding | Records |
|---|---|---|
| **S63** Independent donors | Over 64 pairs and three SD1.5 releases, independent donors scored 0.128 below full and 0.009 above reciprocal exchange in PickScore. | [contrasts.csv](../../results/study/s63_67/pilot/s63/contrasts.csv) |
| **S64** Color transfer | Across 32 color pairs, changing only the donor prompt shifted donor-minus-foil hit rates by -0.005 relative to full, with interval [-0.016, 0.005]. | [contrasts.csv](../../results/study/s63_67/pilot/s63/contrasts.csv) · [semantic_rates.csv](../../results/study/s63_67/pilot/s63/semantic_rates.csv) |
| **S65** Layer restoration | First-step self-attention ranked first for fidelity recovery per byte on all three releases, but calibration energy ranked it eighth or worse. | [estimates.csv](../../results/study/s63_67/pilot/s65/estimates.csv) |
| **S66** Hybrid storage | At the 50% storage cap, hybrids were 0.113 to 0.247 farther from full than similarly sized truncated SVD models in DINOv2 distance. | [paired_controls.csv](../../results/study/s63_67/pilot/s66/paired_controls.csv) · [estimates.csv](../../results/study/s63_67/pilot/s66/estimates.csv) · [estimates.csv](../../results/study/s63_67/pilot/knockout/estimates.csv) |
| **S67** Rank and freezing | Live rank-one truncation cost StepX 3.086 and Turbo 0.076 PickScore points, whereas freezing full corrections changed scores by at most 0.069. | [summary.json](../../results/study/s63_67/s67/native/summary.json) · [summary.json](../../results/study/s63_67/s67/matched-stepx/summary.json) · [summary.json](../../results/study/s63_67/s67/donor/summary.json) |
