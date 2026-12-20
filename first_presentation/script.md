# What do four-step diffusion LoRAs learn?

Ömer Faruk Merey · Generative Models for Multimedia · METU · December 2026

The talk has 15 slides, followed by a contact slide for questions. Aim to finish at **14:30**. The final 30 seconds cover pauses and slide changes before the 15:00 hard stop. The times below are elapsed time. The audience can ask questions afterward.

Read the plain paragraphs. The italic lines are silent cues. PowerPoint includes the same text and cues in Presenter View, followed by source notes.

**Rehearsal checkpoints**

Start the held-out results at 7:55 and the swap experiment at 10:55. If you are 30 seconds behind, use the short versions on slides 10 and 14. If you reach 14:20 before the conclusion, go straight to slide 15 and use its short close.

## Slide 1 · What do four-step diffusion LoRAs learn? (0:00–0:35)

*Point to the middle giraffe, then the one on the right.*

These pictures started with the same noise and the same description of a giraffe. On the right, a small adapter helps Stable Diffusion produce the image in four steps. In the middle, I replaced the adapter with its average contribution at each layer and step.

The giraffe still appears. How much does the adapter need to know about the image it’s helping to generate?

## Slide 2 · The cost of generating an image (0:35–1:30)

*Compare the two four-step images first.*

A diffusion model starts with noise and gradually removes it. With only four steps, the base model barely resolves the jar and carrots. Adding a trained adapter makes them recognizable.

The reference on the right uses twenty-five steps with classifier-free guidance. At each step the network makes one prediction with the prompt and another without it. That costs fifty network evaluations. The two four-step examples use just four evaluations each.

Distillation trains a student to approximate a longer generation process in fewer steps. My question concerns what the trained adapter contributes at that fixed budget. I measured network evaluations, so I can’t infer an exact speedup in seconds.

## Slide 3 · What earlier work established (1:30–2:35)

LoRA stands for low-rank adaptation. It keeps the original model weights frozen and learns a small correction. LCM-LoRA showed that a correction like this could turn an existing diffusion model into a few-step generator.

Two recent papers motivated my experiment. Meral and colleagues fitted fixed vectors inside diffusion models that had been trained with rewards. Those vectors recovered much of the reward improvement.

Dang and Ngo studied language models that make decisions. A fixed offset helped on its own, yet the models also kept much of their gain when the authors removed it.

That distinction matters here. A replacement can work even if the original adapter has another way of doing the same job. So I tested both replacement and removal.

## Slide 4 · Five adapters on the same base model (2:35–3:25)

I compared five public releases on Stable Diffusion 1.5. They use different ways to teach a model to take larger denoising steps. They also use different samplers, the algorithms that turn predictions into the next image state.

For each adapter, I ran the base model alone, the full release and each replacement. I kept the sampler fixed within that comparison. Each version received the same caption and starting noise.

This pairing lets me ask what changes when I replace a particular adapter. It also means that I’m careful about ranking releases that use different samplers.

## Slide 5 · Datasets and benchmarks (3:25–4:25)

I chose one caption per photograph from the 2014 COCO validation set. I developed the method on five thousand captions with three seeds each. I reserved another five thousand for the final comparison, with one matched noise draw per caption.

I estimated the stepwise averages from sixty-four other COCO captions. The simpler static replacement used sixteen separate prompts outside COCO. Neither used the held-out captions for calibration.

I also wanted to know what happens beyond photo descriptions. I tested eight hundred prompts for art and illustration from HPS, and five hundred and fifty-three GenEval prompts. GenEval checks whether the requested objects appear with the right properties and relationships. I used eight matched seeds there for the main comparisons.

## Slide 6 · Replacing a LoRA with fixed vectors (4:25–5:40)

*Read the equation as “the adapter adds delta W times x.”*

At one layer, x is the current input. The original model computes W times x. The adapter adds a correction, delta W times x, which can change with the input.

First I kept only the strongest direction of each weight update. That’s rank one. Its strength still depends on x.

For the main test, I fixed that strength to its average and reused the vector at every denoising step. Where attention reads the prompt, I kept the start token separate from the remaining positions. That’s what I call static shifts.

The stepwise version keeps all directions when estimating the average and allows a different vector at each step. In both replacements, the base model still reads the prompt. Only the adapter’s contribution is fixed.

## Slide 7 · Testing whether the shift matters (5:40–6:35)

*Follow the cat from left to right. These are development examples.*

If the mean works on its own, does the full adapter actually depend on it? I subtracted exactly the same stepwise vectors from the running adapter. In this example the cat disappears.

But a large intervention might damage generation regardless of what I remove. So I rotated each vector by ninety degrees, kept its length and subtracted that instead. The cat remains visible.

Finally, after removing the original mean, I added back an estimate from a different set of sixty-four captions. The image recovered. I measured all three effects across a thousand captions.

## Slide 8 · How I judged a replacement (6:35–7:55)

PickScore is a model trained to predict which image a person might prefer for a prompt. For each caption I subtracted the full adapter’s score from the replacement’s score. Positive means the replacement scored higher.

I resampled whole caption pairs ten thousand times to get a ninety-five percent confidence interval. I allowed a loss of one tenth of a point. That’s smaller than the development gap between two of the full adapters. The lower end of the interval had to exceed minus zero point one on at least four of the five releases.

I also checked two other preference models, HPS and ImageReward. GenEval measures prompt correctness. DINO compares individual images visually.

The original plan also required the image sets to stay close, using a distance called CMMD. Before opening the held-out data, I documented a proposal to read PickScore separately. I’ll give you both outcomes.

## Slide 9 · Four adapters cleared the PickScore margin (7:55–9:00)

*Point to Hyper-SD and then Flash. The brackets give 95% intervals.*

The four positive rows all have intervals above zero. Hyper-SD has the smallest positive difference, about five hundredths of a point. So the static replacement passed the PickScore rule on four of five methods.

Flash was the clear exception. It lost about four tenths of a point, almost exactly what I saw during development. Even the more flexible stepwise mean missed the margin for Flash.

The original joint test is inconclusive. I needed a reliable distance between two seeds of the full adapter as a denominator. Both estimates came out slightly negative. That can happen with this estimator near zero, so dividing by those estimates would be misleading.

## Slide 10 · What changes in a single image? (9:00–9:45)

*If behind, use just the first paragraph.*

Look at the large pan. The static version adds a handle at the bottom and rearranges the food. The stepwise version is much closer to the full image.

That pattern held across all five adapters. I compared images using features from a vision model called DINO. For Hyper-SD, switching from static shifts to stepwise means more than halved the median distance to the full image. The version with the higher average PickScore can produce a visibly different image.

## Slide 11 · Removing the measured shift erased most of the gain (9:45–10:55)

*Read the chart using the base model as zero and the full adapter as one hundred percent.*

Now return to the cat experiment. The vertical axis measures how much of the full adapter’s improvement over its own base sampler survives.

For PCM, removing the measured mean leaves about twenty-eight percent of the improvement. Removing an equally large vector pointing in a different direction leaves about ninety-nine percent. For Hyper-SD the first intervention goes below zero. That means the result scored worse than the unadapted base.

Restoring the independently estimated means brought all five methods back to about their full gain. The direction of the shift clearly matters. Each edit also changes later denoising steps, so the percentages needn’t add up to a hundred.

## Slide 12 · Swapping updates between images (10:55–11:50)

*Pause briefly on the bus and the plate before giving the number.*

Here I removed the averaging procedure entirely. I generated two images together, each with its own caption and noise. At every layer and step, I gave each image the adapter output computed for the other image.

The bus still looks like a bus, even though it received updates from the food image. The base network kept its own text and image state.

Across two hundred and fifty pairs, the five methods kept roughly ninety-four to ninety-nine percent of their PickScore gain. The two generations can influence each other, so this demonstrates robustness to swapping. It doesn’t prove complete independence.

## Slide 13 · Where the scores disagree (11:50–12:50)

The choice of metric changes the answer. On held-out COCO captions, four static replacements cleared the PickScore margin. ImageReward also passed four, while HPS passed three. Hyper-SD is the interesting disagreement. Its PickScore went up while HPS fell beyond the allowed margin.

On GenEval, Flash lost about three point eight percentage points. That exceeded the three-point limit. In the separate art benchmark, static shifts passed on four adapters and stepwise means on three.

I’d limit the claim to the scores I actually measured. I did not ask people to choose between these images, and an average score can hide individual failures.

## Slide 14 · How far does the result generalize? (12:50–13:35)

*If behind, use the first and last paragraphs.*

On Stable Diffusion 3 Medium, stepwise means kept at least ninety-two percent of the gain across three adapters.

On Stable Diffusion 3.5 Medium, StepX kept only fifteen percent with a static shift. Rank one alone kept eighteen percent. Most of the loss occurred before I fixed the coefficient.

A preference adapter also showed a strong fixed shift. Training controls suggest both guidance and fewer steps contribute, but I can’t say how much each explains in a public release.

## Slide 15 · Conclusion and future work (13:35–14:25)

*Short close if needed: “Four of five static replacements passed on PickScore. I’d next show people paired images to see whether they agree with the scores.”*

Fixed shifts met the PickScore margin for four of five adapters. Removing the shifts erased most of the gain, yet matching the score could still change the image.

I’d start with human judgments. For the same prompt, I’d show two images without model labels and ask which looks better and which follows the prompt more closely.

For Flash, I’d keep the full LoRA update only in the attention value projections and use fixed shifts everywhere else. How much of the gap closes?

For StepX, I’d compare stepwise averages with and without the rank-one restriction to see how much that restriction costs.

## Slide 16 · Questions? (14:25–14:30)

*Leave your email and the GitHub repository on screen during questions.*

Thank you. I’m happy to take questions.
