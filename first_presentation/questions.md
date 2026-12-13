# Questions the audience may ask, with answers

Short answers for the questions period after the talk. Each one gives the number to
quote and where it comes from. "Results, section N" is `docs/RESULTS.md`; "the plan" is
`docs/ANALYSIS_PLAN.md`. A table of key numbers is at the end.

## The method

**1. What exactly is "the bias"? How do you compute it?**
For each layer the adapter adds ΔW·x to the output. We average the layer's input x over
the image positions and over a set of captions, separately for each of the four steps,
and take ΔW·E[x]. That gives one vector per layer and per step, the same for every
prompt. In the stricter reading the means come from 64 COCO captions (items 10,000 to
10,063) that are never used for scoring. In the cross-attention layers that read the
text, the start token gets its own mean.

**2. What is the difference between "the bias" and "one constant per layer"?**
The bias has one vector per layer for each of the four steps. One constant per layer is
a single vector per layer used at every step. The second is the stronger reduction and
holds on four of five methods (slide 6). The bias holds on all five, Flash Diffusion
included (slide 7).

**3. Why PickScore and not FID?**
PickScore scores each image, so every form can be compared with the full adapter caption
by caption, with paired bootstrap intervals. It also separates what CLIP could not: the
base model with guidance at 4 steps matches the adapters on CLIP but is 0.8 to 1.4
points lower on PickScore (results, section 7). We do report FID, KID and CMMD at 5,000
captions. The December run adds HPS v2.1, ImageReward and GenEval, with Holm's
correction for the secondary scores.

**4. What does "share of the gain" mean?**
(score of the form − score without an adapter) / (score of the full adapter − score
without an adapter), on the same captions and noise. 100% means as good as the adapter;
0% means no better than the base model at 4 steps.

**5. How certain are these numbers?**
At 5,000 captions and three seeds the 95% intervals are about ±0.01 to ±0.02 PickScore
points, against a gain of about 3 points. The laptop and the rented GPU give the same
scores to within 0.003 points (results, section 30). The next run decides with a margin
of 0.1 points, which is smaller than the 0.13 between two published methods, LCM-LoRA
and TCD.

**6. Which captions did you use to choose things, and which to test?**
Captions 0 to 4,999 are for evaluation, 5,000 to 9,999 are held out and used once by
the main test of the December run, and everything that is fitted, trained or averaged
uses items from 10,000 on.

## What the results mean

**7. If an adapter is just a bias, why train a LoRA at all? Can you train the bias
directly?**
Not as well yet. With the base model frozen, 1,112 strengths trained along the shared
direction reach a PickScore of 21.02, and a freely trained vector per layer and step
(1.26 million numbers) 20.97 to 21.03, against 21.21 to 21.79 for the public adapters.
Longer training does not close the gap (results, section 8). The LoRA may be the easier thing
to train, even if the result acts as a bias. The December run trains a bias with LCM's
own consistency loss and compares it with a LoRA trained the same way (study 50).

**8. Why can one fixed vector work, when the image depends on the prompt?**
The frozen base model still reads the prompt through its own cross-attention. The
adapter mostly adds the same correction to every image. Why it ends up that way is still
a hypothesis: the first gradient of a plain teacher-matching loss at the base weights
already agrees with the shared direction at 0.44 (0.03 for random directions), and LCM's
own consistency loss points the same way (0.67). A LoRA's training tends to follow its
first gradient.

**9. Is the bias just distilled classifier-free guidance?**
That is the main open question. At the first step the adapters change the prediction
much as guidance for the right prompt would (cosine 0.20 to 0.61, against 0.05 to 0.12
for another prompt's guidance), but by the last step that falls to 0.10 to 0.18, and
guidance plus a rescaling explains under half of the effect (results, section 4). With
guidance turned on, LCM-LoRA and PCM are still their bias (100% to 122% of the gain). The December run trains separate biases for guidance and for
fewer steps (study 28) and compares the bias with the base model's own guidance (study
55). "Mostly guidance" is one of the three outcomes that count against the main track.

**10. Do the constants give the same images as the adapter?**
No, and we do not claim that. They give images of equal score from a slightly different
sampler: between seeds, images with one constant per layer are 1.16 to 1.28 times as far
apart as the adapter's, and recall against real photos rises by 0.08 to 0.10. The bias
with one vector per step samples like the adapter (1.01 to 1.09 times).

**11. Why is Flash Diffusion different?**
The constant fails in the cross-attention layers that read the prompt. There, attention
puts about 80% of its weight on the start token, whose share one constant per layer
misrepresents. A second constant for those layers raises Flash Diffusion from 80% to 89%
of its gain. Rank 1 keeps 95%, and the bias per step keeps 95%.

**12. Is this specific to few-step adapters, or are all LoRAs biases?**
Partly general. On three style LoRAs the bias alone gives 70% to 108% of the style. But
without its bias a style LoRA still keeps 17% to 38% of its effect, where a few-step
adapter keeps 3% to 12%. The style LoRAs' directions do not agree with the methods'
(0.02 to 0.07). So it is a difference of degree. The December run adds 29 unrelated
public LoRAs as a reference, plus preference and subject LoRAs.

**13. Could your split find a "bias" in anything?**
The controls say no: the bias with its sign flipped, a random vector of the same size,
and constants shuffled between layers all stay below 8% of the gain. Fully fine-tuned
few-step models are not rank 1 either. The December run also calibrates the split on a
known answer: LoRAs distilled from teachers with a planted bias, and from one whose
change has no mean (study 61).

**14. Does it work at other step counts?**
Yes. Read and run at 2 and at 8 steps, the bias of the top direction keeps 92% to 103%
of the gain (LCM-LoRA, TCD, Hyper-SD). Hyper-SD's 1-step adapter is the hardest case:
86%.

## Generality and related work

**15. Does it hold for transformers, such as SD3 or FLUX?**
On SD3 Medium rank 1 and the constants hold (100 captions). On FLUX.1-dev the weights
agree with the other methods (0.20 to 0.49), but the image test cannot decide: at 8
steps the base model is already within 0.4 points of the adapters. One RTX 4090 cannot
hold FLUX.1-dev for these tests, so the December run covers it by its weights only. The
run adds the bias split on SD3 Medium and tests on SD3.5 Medium.

**16. How is this different from existing work?**
Two arXiv papers from November 2026 make the same kind of claim for other fine-tunes:
2611.26627 for reinforcement-learning post-training, and 2611.32991 for language-model
LoRAs. What is new here: it is shown for few-step
distillation, adapters from separate groups write related biases, the adapter without its
bias does almost nothing, and the bias is read off the adapter without any training.
WaDi (2612.12549) reports that distillation changes the direction of the weights far
more than their norm.

**17. Is there a practical use?**
The reduced forms are far smaller than the LoRA: on Stable Diffusion 1.5 the bias (one
vector per layer and step) has about 1.26 million numbers and one constant per layer a
quarter of that, against 67 million for LCM-LoRA. Constants fitted on the base model
also carry over to fine-tuned models (90% to 110% of the gain). But the main contribution
is understanding what distillation changes, not a new compression method.

## The plan

**18. Why should we trust a single GPU run?**
Because the reading was fixed before it starts. The analysis plan was agreed with the
advisor on 10 December and committed before the run: the metric, the margin, the form
tested, the four-of-five rule, and the held-out captions that are used once. One script
reads every rule from the result files, and any later change to a rule is recorded as a
dated deviation.

**19. What happens if the run contradicts you?**
The plan says in advance what each outcome means. If the adapter without its bias keeps
over 50% of the gain, the paper only says that a bias suffices. If two of the three
outcomes against the main track happen, it goes to a workshop. Either way the result is
reported.

**20. Why COCO captions? Are photos representative?**
They are the standard captions for this kind of test, and they are photos. The December
run adds 800 prompts that are not photos (anime, concept art and paintings, from the HPS
v2 benchmark) and GenEval's 553 prompts, which check objects, counts, colours and
positions.

**21. How much compute does this take?**
The November runs took 41 hours on a rented machine with two RTX 4090 cards; the pilots
ran on a laptop. The December run is estimated at 170 to 210 GPU hours on one RTX 4090.

**22. What is a LoRA, briefly?**
A low-rank change of a weight matrix: ΔW = B·A, where A maps the input down to r numbers
and B maps them back up, with r = 64 here, much smaller than the layer's width. It is
added to chosen layers of a frozen base model and can be switched on and off.

**23. Can we see the code and the results?**
Yes: github.com/OmerFarukMerey/acceleration-adapter-anatomy (the link on the last slide).
Every study is a script there, every number in the talk is in `docs/RESULTS.md`, the
rules of the next run are in `docs/ANALYSIS_PLAN.md`, and the December run's results will
be added as they come in.

**24. Which baseline are the shares measured against?**
The base model at 4 steps with the same sampler as the adapter. For PCM and Hyper-SD
that is DDIM. For LCM-LoRA, TCD and Flash Diffusion it is their own sampler, which gives
the base model a lower score. Against one common DDIM base the bias alone keeps 93% to
100% instead of 95% to 100%, and the adapter without its bias −32% to 19% instead of 2%
to 19% (a negative share means below that base). The differences in PickScore points,
which decide the main test, do not depend on the baseline.

## Key numbers

| What | Number | Where |
|---|---|---|
| Base model, 4 steps, no adapter | PickScore 18.71 | 5,000 captions × 3 seeds |
| Full adapters, 4 steps | 21.13 to 21.71 | same |
| Base model, 25 steps with guidance (50 evaluations) | 21.51 | same |
| Energy in the top direction | 93% to 98% | nine adapters |
| Gain kept by rank 1 | 95% to 101% | five methods, 5,000 × 3 |
| Gain kept by one constant per layer | 96% to 101%; Flash 80% | four methods, 5,000 × 3 |
| Gain kept by two constants | 102% to 105%; Flash 89% | same |
| Bias alone | 95% to 100% | 500 captions, COCO means |
| Adapter without its bias | 2% to 19% (0% to 12% with the development prompts) | 500 captions |
| Controls (flipped, random, shuffled) | below 8% | pilots |
| Agreement of top directions between methods | 0.29 to 0.76 (random 0.02, style 0.02 to 0.07) | SD 1.5 |
| Cosine of the biases between methods | +0.22 to +0.79 | SD 1.5 |
| Adapter built from the other four methods | 93% to 105% on three hosts, 71% and 78% on two | 1,000 captions |
| Style LoRA without its bias | 17% to 38% (few-step adapters: 3% to 12%) | 50 captions |
| Lead over the guided base model at 8 evaluations | 0.69 to 1.29 points (0.64 to 1.20 on captions not used to choose its arm) | 200 captions, then 300 more |
| December run | studies 43 to 62, 49 jobs, about 170 to 210 GPU hours, 59 rules | estimate |
| Dates | results frozen 5 January; ICML 2027 abstract 14 January, paper 22 January | |
