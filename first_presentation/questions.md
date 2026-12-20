# What do four-step diffusion LoRAs learn?

**Instructor Q&A · Generative Models for Multimedia · Ömer Faruk Merey**

For a short question period, rehearse questions 1–6 first. Give the first sentence, then use the evidence if the instructor asks for more. The [score table](#quick-reference-for-follow-up-questions) gives the numbers behind slide 9.

## The questions I expect first

**1. What problem did you solve?**

A diffusion model normally refines an image over many steps. Different groups trained adapters that make four steps work. I asked how much of each adapter’s contribution has to change with the input. On Stable Diffusion 1.5, vectors held fixed across prompts and steps passed my PickScore test for four of five adapters. Flash Diffusion lost 0.392 points. [Held-out results](../results/study/s45_heldout.json)

**2. What did you contribute beyond running public models?**

I replaced the updates inside each model, removed their average effect, and even exchanged updates between unrelated prompts. That let me test which parts matter for the score. The exchange kept 94–99% of the gain on 500 development captions, without estimating any average. [Exchange experiment](../results/study/s57_resample.json)

**3. Did your main experiment pass?**

The proposed PickScore test passed. The original joint test is **indeterminate**. It also required the distance between image sets to be within 1.5 times the distance between two seeds of the full adapter. Both reference estimates were negative, so neither gave a usable scale. [Decision record](../results/study/s52_rules.json)

**4. Did you change the rule after seeing the result?**

I recorded the proposed change before opening the held-out captions, after seeing development results. I ran the test before discussing that change with my advisor. I report both readings because the original agreement included image-set distance and the amendment still awaits review. [Dated decisions](../docs/ANALYSIS_PLAN.md#deviations)

**5. Why did Flash Diffusion fail?**

About half of Flash’s 0.392-point loss appeared when I cut each layer to rank one. Fixing the coefficient cost another 0.196 points. The stepwise version kept all ranks and narrowed the total loss to 0.202. Flash updates 128 layers at rank 128, while the other four update 278 at rank 64. I haven’t isolated the reason for the difference. [Scores](../results/study/s45_heldout.json) · [Layer counts](../results/study/s52_rules.json)

**6. Does a similar score mean the images are the same?**

No. I compared each image to the full adapter’s image from the same noise. For Hyper-SD, the static version gained 0.053 PickScore points, yet its median DINOv2 image distance was 62% of the distance produced by changing the seed. The stepwise version was much closer at 25%. [Image distances](../results/study/s59_readings.json)

## How the experiment works

**7. What is a LoRA, and what did you replace?**

A LoRA adds a low-rank weight update, ΔW = BA. At a layer with input x, the full adapter adds ΔW x to the output. I kept the base model frozen and changed what that branch contributes. [Implementation](../scripts/study/s7_quality.py)

| Version | What I run at inference |
|---|---|
| Full | I keep the whole learned update. Its output depends on x. |
| Rank one | I keep the strongest singular direction in each layer. Its strength still depends on x. |
| Static (`const2`) | I average the rank-one output and reuse one vector per layer across all four steps. In text cross-attention keys and values, I use separate vectors for the start token and the other 76 positions. |
| Stepwise (`b64`) | I replace the branch with its average output across calibration examples and positions, separately for each layer, step and relevant token group. I include all ranks. |
| Recentered (`nc64`) | I keep the full branch and subtract its average, re-estimating that average on the altered sampling path during calibration. |

**8. Why can a fixed vector produce different images for different prompts?**

The frozen model still sees the text and noise. In a text attention layer, for example, each image location assigns a different weight to the start token. Even a fixed shift to that token’s value can therefore affect different locations differently. [Start-token controls](../results/study/s17_token_controls.json)

**9. Have you proved the bias is necessary?**

I found strong dependence under a specific intervention. After recentering, only 2–19% of the gain remained. Removing a shift changes later activations, so I re-estimated the mean until it moved by less than 1%. Subtracting the original vector just once left −31% to 28% on development data. The interventions answer different questions. [Calibration and controls](../results/study/s40_caption_means.json) · [Held-out removal](../results/study/s45_heldout.json)

**10. Could any large vector do this?**

The direction matters. Subtracting an equally long, perpendicular vector left 91–100% of the gain, while subtracting the measured mean left −31% to 28%. A negative share means the edited model scored below the bare base model. Adding back an independent estimate restored 99–101% on 1,000 development captions. [Removal and recovery](../results/study/s40_caption_means.json)

**11. How do you know the method identifies the true mechanism?**

I tested that directly by training students from teachers with known shifts. The recovered directions had cosines of 0.55 and 0.02 with the planted ones, below my 0.90 target. One student also learned its teacher poorly. I can describe what a replacement achieves, but I can’t reliably reconstruct how training produced it. [Planted shifts](../results/study/s61_planted.json)

## Data, benchmarks and metrics

**12. How did you keep development and testing separate?**

I used a fixed order of COCO 2014 validation images, one caption per image. I developed the tests on the first 5,000 captions with three seeds and reserved the next 5,000 for one paired test seed. I estimated static vectors on 16 separate prompts and stepwise means on 64 COCO items starting at index 10,000. [Data split](../docs/ANALYSIS_PLAN.md#the-data) · [Development comparison](../results/study/s29_margins.json)

**13. Why PickScore, and what does “within 0.1” mean?**

PickScore predicts preference for a prompt and image. I used the same caption and noise on both sides, then resampled captions 10,000 times. The lower end of the 95% interval had to exceed −0.1 on at least four methods. I chose 0.1 because two public adapters differed by about 0.13 in development. [Main test](../docs/ANALYSIS_PLAN.md#the-main-test) · [Bootstrap](../src/wspd/metrics.py)

**14. Would other metrics give the same answer?**

Only partly. The static version passed on three methods with HPS v2.1 and four with ImageReward after Holm correction. Hyper-SD improved on PickScore but fell outside the HPS margin. Flash’s FID against photos improved from 21.28 to 20.83 even as PickScore fell. I have no human preference study. [Preference tests](../results/study/s45_heldout.json) · [FID](../results/study/s45_heldout_quality.json)

**15. Why can the image-set distance be negative?**

The population distance is nonnegative. The original CMMD estimate drops self-comparisons within each image set but keeps matching captions across sets. Around zero that estimate can go negative. I also reported an estimate that drops matched pairs throughout. Two samples of the same distribution still have zero population distance, so the ratio remains unstable. [Estimators](../scripts/study/s7_score.py)

**16. What if the prompt asks for a painting or a precise count?**

On 800 anime, concept-art and painting prompts, the static version passed PickScore on four methods and the stepwise version on three. GenEval checks objects, counts, colors and positions. On 553 prompts with eight matched seeds, Flash’s static version lost 0.038 overall, beyond the 0.03 cutoff. I limit the main claim to average scores on photo captions. [Non-photo prompts](../results/study/s45_nonphoto.json) · [GenEval](../results/study/s47_geneval.json)

**17. How much faster is the replacement?**

I didn’t benchmark latency. At four denoiser evaluations the best selected base sampler scored 19.01 and the full adapters scored 21.12–21.68. At eight evaluations the best selected base scored 20.52. The static LCM-LoRA replacement stores about 340,000 values versus 67.3 million for the LoRA. Storage and evaluation counts alone can’t predict runtime. [Sampler comparisons](../results/study/s45_heldout.json) · [Sizes](../results/study/s52_rules.json)

## Related work, limits and next steps

**18. How does this differ from the closest work?**

[Meral et al.](https://arxiv.org/abs/2611.26627) fitted shifts to reward-tuned image models. [Dang and Ngo](https://arxiv.org/abs/2611.39674) found that language models could keep much of their gain after removing offsets. I extracted the shifts from five public acceleration LoRAs and tested replacement, controlled removal and exchange. Here, subtracting the measured mean cost most of the gain. The papers use different domains and metrics, so I wouldn’t compare their percentages directly. [Literature review](../docs/LITERATURE_REVIEW.md)

**19. Do the adapters all learn the same thing?**

I found shared structure. Keeping one direction per layer captured 93–98% of the update energy in nine SD 1.5 adapters. Across six accelerators including YOSO, the median absolute cosine between top output directions was 0.353. The 95th percentile among 28 usable control LoRAs was 0.054. My stricter layer-by-layer test failed. [Weights](../results/study/s1_weights.json) · [Control pool](../results/study/s58_lora_pool.json) · [Activation controls](../results/study/s27_nulls.json)

**20. Is the effect unique to acceleration?**

No. I compared several LoRA families at four unguided DDIM steps on ordinary captions. After removing the mean, the accelerators retained 5–11% of their consistent CLIP embedding shift. A preference LoRA retained only 2%. That counterexample rules out a clean separation by family. [Matched comparison](../results/study/s24_matched.json)

**21. Is the adapter simply reproducing classifier-free guidance?**

My evidence is mixed. Guidance usually combines two predictions per step, one with the prompt and one without. In a controlled training experiment, learning guidance alone gained 1.38 PickScore points, learning fewer steps alone gained 0.68, and learning both gained 2.21. I can’t assign each public adapter’s gain to those two causes. [Matched training experiment](../results/study/s28_matched.json)

**22. Could you train the vectors directly?**

I did. With a consistency loss, my trained static bias finished 0.023 points below my trained LoRA, inside that experiment’s 0.15 margin. Both trailed public LCM-LoRA. In a separate teacher-matching experiment, the LoRA beat the free vector by 0.31 points. The training objective matters. [Consistency training](../results/study/s50_consistency_training.json) · [Teacher matching](../results/study/s35_same_recipe.json)

**23. How far does this generalize?**

On SDXL, four of five static replacements passed the 0.1 margin. Lightning missed it. On SD3.5 Medium, one constant per layer retained only 15% of the gain for four-step StepX-OPD. I’d keep the main conclusion tied to the five SD 1.5 adapters and treat other models as separate tests. [SDXL](../results/study/s11_sdxl_quality.json) · [SD3.5](../results/study/s20_sd35_quality.json)

**24. What is finished, and what would you do next?**

All 51 jobs in the December run finished. I’d next run a blinded human comparison on fresh prompts, including Flash and Hyper-SD where the scores expose problems. I’d ask separately about visual preference and prompt accuracy, then repeat across noise seeds. [Run record](../docs/ANALYSIS_PLAN.md#deviations) · [Results by study](../results/study/)

## Follow-ups on the figures

**25. On slide 6, why take the start token separately when estimating the shifts?**

The start token has a special role in text attention, and I tested whether its position mattered. For Flash, separating the start token in both keys and values gained 0.34 PickScore points over separating the next position instead. That comparison used 500 development captions and two seeds. It helped without closing the full gap. [Token controls](../results/study/s17_token_controls.json)

**26. On slide 9, could one seed have been lucky?**

The five thousand captions each have their own noise draw. Matching that draw controls noise within a comparison. On the earlier five thousand captions with three seeds, the same four releases passed, and Flash lost 0.393 instead of 0.392. I still have limited information about seed sensitivity for any one held-out caption. [Development](../results/study/s29_margins.json) · [Held out](../results/study/s45_heldout.json)

**27. Why would I ever choose rank one if static shifts score higher?**

Rank one still responds to the input and can better reproduce a particular image. For TCD, the median DINOv2 distance from the full image was 0.035 for rank one and 0.263 for static shifts. Both cleared the PickScore margin. Which one I would use depends on whether I care more about average preference or matching images. [Image fidelity](../results/study/s59_readings.json) · [Scores](../results/study/s45_heldout.json)

**28. On slide 12, did the bus really receive the food prompt?**

Only the LoRA outputs crossed between the two images. The bus kept its own prompt and noise. Because the exchange happened repeatedly, an update could affect the other path and later feed back. I can say the score was robust to that exchange. I can’t say that each image evolved independently. [Swap procedure](../scripts/study/s57_resample.py)

**29. How did you set the other preference margins on slide 13?**

For each scorer, I took one sixth of the gap between the highest and lowest full-adapter means. The score scales differ, so each has its own margin. I used Holm correction across HPS and ImageReward within each method. This correction does not cover every exploratory comparison in the project. [Analysis plan](../docs/ANALYSIS_PLAN.md#other-scores)

**30. Did you pick only the nicest images for the slides?**

I chose examples from the saved outputs to illustrate particular differences. They are paired by prompt and initial noise. I rely on the aggregate scores for the conclusions. For example, slide 10 shows one prompt, while its two distances are medians over all 5,000 held-out captions. [Paired examples](assets/december/) · [Distance tables](../results/study/s59_readings.json)

## Future work

**31. How would you run the human comparison on slide 15?**

I’d generate pairs with the full adapter and the static replacement using fresh prompts and the same starting noise within each pair. I’d hide the method names, randomize which image appears on the left and allow ties. I’d ask separately about visual preference and prompt accuracy. Hyper-SD would be especially interesting because [PickScore and HPS disagreed](../results/study/s45_heldout.json).

**32. Why keep the full LoRA update in Flash’s value projections?**

In an earlier test on 100 captions, replacing only the value updates with constants cost 1.18 PickScore points relative to rank one. I’d reverse the test and keep full updates only in those projections, with fixed shifts elsewhere. I’d compare that version with both the full adapter and the fully static version. The layers interact, so the earlier loss doesn’t tell me how much I’ll recover. [Layer tests](../docs/RESULTS.md#15-which-layers-take-a-constant-and-why-flash-diffusion-did-not)

**33. How would you tell whether reducing StepX to rank one caused the loss?**

StepX already kept only about 15% of the gain when I averaged the top direction separately at each step. I’d repeat that comparison using all directions, with the same calibration examples, test prompts and seeds. A large improvement would show that rank reduction mattered. If both averages scored poorly, I’d compare each with its input-dependent counterpart to see how much averaging costs. [Original StepX results](../results/study/s20_sd35_quality.json)

## Quick reference for follow-up questions

[Study 45](../results/study/s45_heldout.json) · SD 1.5 · 5,000 held-out COCO captions · four unguided steps · one paired seed

| Adapter | Full PickScore | Static minus full [95% interval] | Stepwise minus full | Stepwise gain kept | Recentered gain left |
|---|---:|---:|---:|---:|---:|
| LCM-LoRA | 21.119 | +0.151 [+0.130, +0.173] | −0.049 | 98.5% | 2.0% |
| TCD | 21.237 | +0.116 [+0.098, +0.135] | −0.031 | 98.9% | 7.8% |
| PCM | 21.387 | +0.129 [+0.110, +0.147] | −0.063 | 97.7% | 18.8% |
| Hyper-SD | 21.685 | +0.053 [+0.034, +0.071] | −0.011 | 99.6% | 15.4% |
| Flash Diffusion | 21.419 | **−0.392 [−0.410, −0.373]** | −0.202 | 94.3% | 2.2% |

**How I calculate a share.** I divide the score gain over the unmodified base model by the full adapter’s gain over that same base, using each adapter’s own sampler. With a common four-step DDIM reference, the stepwise shares span 92.6–99.6% and the recentered shares span −31.6% to 18.8%. Negative means below the chosen base. The two interventions run separately, so their shares needn’t add to 100%.
