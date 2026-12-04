# The plan, explained from the start

A plain-language companion to [proposal.md](proposal.md), written for someone new to
generative AI. It explains what the project asks, what has been found so far, what is
left, and what each result would mean. Updated 30 November 2026, after the runs on a rented
GPU machine; one row of the risk table was updated on 4 December. The numbers are from the
studies in this repository; the full tables are in
[`docs/RESULTS.md`](../docs/RESULTS.md).

## 1. The problem: diffusion models are slow

A diffusion model makes an image by starting from pure noise and cleaning it up a little
at a time. Each clean-up pass is one **step**, and each step runs a large neural network.
Stable Diffusion normally uses 25 to 50 steps.

If you simply ask for 4 steps, each step has to remove far too much noise at once. The
result is a blurry image that ignores most of the prompt. You can see this in the left
columns of `results/pilots/c2_lora_controls.png`.

## 2. The fix: distillation

**Distillation** trains a copy of the model, the *student*, to produce in 4 steps what
the original, the *teacher*, produces in 50. The student is the same network with
slightly different numbers inside it.

Several research groups have their own recipe for this training. The ones we care about
are LCM, TCD, PCM, Hyper-SD and Flash Diffusion. They use different training objectives:
some ask the student to land where the teacher would land, some add a critic network
that judges realism, some match the overall distribution of images.

## 3. What a weight is, and what an adapter is

A neural network is a long chain of **layers**. Each layer is mostly a big table of
numbers called a **weight matrix**. Training means nudging those numbers.

After distillation, every layer's table has changed a little. Call the change for one
layer `ΔW` ("delta W"): the new table minus the old one.

Storing a full new model is wasteful, so the change is usually shipped separately as an
**adapter**. The common format is **LoRA**. It stores each `ΔW` in a compressed form that
can only express a limited number of independent patterns. That limit is the **rank**.
LCM-LoRA uses rank 64 in each of 278 layers and is a 135 MB file. You download it, add it
to Stable Diffusion, and the model can now sample in 4 steps.

## 4. Directions: the one piece of maths you need

A layer takes a list of numbers in and gives a list of numbers out. A change `ΔW` can
always be broken into simple pieces, each of which says:

> "The more the input looks like pattern `v`, the harder you push the output along pattern `u`. The overall strength is `s`."

Each such piece is a **direction**. A rank-64 change has 64 of them, sorted from strongest
to weakest. The tool that finds them is the **singular value decomposition** (SVD).

An analogy: a sound engineer's change to a recording might be described as 64 separate
knob movements. If one knob does almost all the work, the change is really "turn up the
bass", however many knobs the mixing desk has.

## 5. What we found: one direction per layer

We opened nine acceleration adapters from five research groups, split every layer's
change into its directions, and tested what happens when we keep only some of them.

| What we kept in each layer | Result, for every method |
|---|---|
| All directions | Sharp, on-prompt images (the normal adapter) |
| Only the strongest 1 | Still sharp and on-prompt |
| Everything except the strongest 1 | Blurry, as if there were no adapter at all |
| 1 direction picked at random | Blurry |

So in each of these adapters, the ability to sample in 4 steps sits in **one direction per
layer**. That direction holds 93% to 98% of the change's energy.

We then checked this with a quality score on 500 photo captions. **PickScore** is a model
trained on people's votes about which image they prefer. Adding an adapter raises it by
about 3 points. Keeping only the strongest direction costs at most 0.05 of those points
in four of the five methods, and 0.2 in the fifth.

We then repeated it at the size published papers use: 5,000 captions, each with three
different random starting noises ("seeds"). The answer is the same: at most 0.04 points in
four methods and 0.2 in the fifth.

The **decoder** half of the network matters most. Stable Diffusion's network first
compresses the image (encoder) and then rebuilds it (decoder). In every adapter, 80% to
94% of the change is in the decoder. In the four methods where we removed the decoder's
part of the adapter, 81% to 98% of its benefit was gone.

## 6. What we found: the methods partly agree

Take one layer. LCM's adapter changes it mainly along one direction. TCD's adapter does
too. Are the two directions the same?

We measure this with the **cosine**: 1 means identical, 0 means unrelated. In a space
with over a thousand dimensions, two unrelated directions give about 0.02.

| Which adapters we compared | Cosine |
|---|---|
| Two acceleration adapters from different research groups | 0.29 to 0.76 |
| An acceleration adapter and an art-style adapter | 0.02 to 0.07 |
| Two art-style adapters | 0.02 to 0.03 |
| Two random directions | about 0.02 |

So groups that trained with different recipes, independently, pushed the model in
similar directions. Adapters that do something else (an art style) did not. The picture
`results/study/s1_agreement.png` shows every pair.

We checked one thing that could have faked this: that one adapter was built on top of
another. It was not. Training leaves a fingerprint of its random starting point, and
adapters from different groups have unrelated fingerprints.

**It holds on bigger models.** We repeated the comparison on three larger base models:
SDXL, SD3 Medium and FLUX. Independent methods agree there too (0.14 to 0.68), and the
unrelated comparisons stay at or below 0.10. See `results/study/s8_models.png`.

**An adapter built from the others works.** The agreement is partial, not perfect.
Putting one method's direction straight into another's place gives images that are too
contrasty or too soft. Turn one "volume knob" and they come right: the direction was
good, only its strength was off. So for each method we built a replacement adapter that
uses nothing from that method: the direction and strength come from the other four, and
one volume setting is chosen on separate prompts. On 1,000 new captions it is slightly
better than the method's own adapter for two of the five methods, keeps 93% of the benefit
for a third, and keeps 71% and 78% for the other two. See
`results/study/s13_transfer.jpg`.

**Different step counts are the same change.** One group (Hyper-SD) publishes separate
adapters for 1, 2, 4 and 8 steps. For 2, 4 and 8 steps they turn out to be one direction
with a different volume setting, and even the setting hardly matters. The 1-step adapter
is a different change. See `results/study/s16_steps.jpg`.

The replacement adapter above was built from 4-step adapters. Run at 2 and at 8 steps it
still works for the two methods where it worked best, and keeps 58% to 81% of the benefit
for two others.

## 7. What we found: the direction is almost a constant push

Recall what a direction does: the more the input looks like pattern `v`, the harder it
pushes the output along `u`. We measured how much "looks like `v`" actually varies while
the model is making images. It barely does. It is nearly the same number for every
prompt, every part of the image and every step.

So we tried the simplest version: forget the input, and add the *same* fixed push to
each layer's output every time. On 5,000 captions with three seeds that costs at most 0.12
PickScore points in four of the five methods, out of the 3 points an adapter is worth. The
fifth method, Flash Diffusion, loses 0.7. Look at the second column of
`results/study/s3_mechanism_tcd.png`.

The distance to real photos (FID) does not get worse with the fixed push. For three
methods it gets better, and we do not yet know why.

On the larger SDXL model the fixed push works for all four methods we tested, and on the
newer SD3 Medium for all three. On FLUX our test could not tell: at the 8 steps its
adapters are made for, FLUX without an adapter is already almost as good as with one, so
there is little for a reduced adapter to keep or lose. See `results/study/s20_sd3.jpg` and
`results/study/s20_flux.jpg`.

**Why the fifth method was different.** We split the layers by kind and tried the fixed
push in one kind at a time. In most kinds it costs nothing. The loss came from the few
layers that read the prompt and not the image. The prompt reaches the model as 77 slots:
a start marker, the words, then filler. The start marker is identical for every prompt,
and we measured that the model gives it about 80% of its attention. Our single fixed push
was the average over all 77 slots, mostly filler, so it was the wrong number for the slot
that counts. Flash Diffusion puts over half of its change in these layers; the other
methods put about 5% there. With two fixed pushes in those layers, one for the start
marker and one for the rest, Flash Diffusion's loss is nearly halved (from 0.72 to 0.39
points), and for the other four methods the fixed push scores slightly above the full
adapter. It is still the same for every prompt. We had the idea after looking at the first
100 captions, so we checked it on 4,900 captions it had never seen: same result. See
`results/study/s17_flash.jpg`.

In plain terms, a large part of what distillation teaches the model is "shift each
layer's output by a fixed amount". That is a much simpler thing than an adapter with
millions of numbers.

We also tested a common suspicion, that these adapters are only **guidance** baked into
the model. They partly are, at the first step, and less so afterwards.

## 8. What we found: the direction can be trained, and found without any adapter

**Training only the strength.** If the direction is known, training does not have to
find it. We froze the whole model, fixed the shared direction, and trained only how
strongly to push along it: 1,112 numbers, where LCM-LoRA has 67 million. In 4 steps
PickScore went from 18.7 to 21.0. The public adapters score 21.2 to 21.8. The same
training on a random direction reached 19.9.

**Does training longer close the gap?** No. The first test used 200 captions. With 2,000
captions, twice the passes and three repeats, the score moved from 20.99 to 21.02. The
1,112 strengths have learned what they can from this simple training error; the remaining
0.2 to 0.8 points to the public adapters need something else, most likely the methods'
own, richer training errors.

**Does knowing the direction beat training freely?** No, and at first we thought it did.
We also trained a completely free push, 1.26 million numbers with no direction given. It
first scored 20.5, below the 1,112 strengths. That was our mistake: its training speed
(the learning rate) was set too high. With the speed chosen by a short search it draws
level, and with the longer training it ends slightly ahead (21.1 against 21.0). So the
direction does not give better images. It gives nearly the same images with a thousand
times fewer numbers to train.

**Finding the direction from the original model.** In that test the direction came from
the public adapters, so someone still had to do the expensive distillation first. Can the
original model tell us the direction on its own?

Training works by computing a **gradient**: for every weight, which way to nudge it so
that the error gets smaller. We wrote down a simple few-step training error and computed
its gradient on the original model, before any training. The strongest direction of that
gradient agrees with the direction the five methods share: cosine 0.44, against 0.03 for
a random direction. Training the 1,112 strengths on it gives 20.9, almost the same as
with the adapters' own direction (21.0), and no adapter was used anywhere.

We repeated this with the actual training error of one method (LCM), and then with
simplified versions of the two other kinds of training error the methods use: one that
matches the overall distribution of images, and one with a critic network. All four
gradients point much the same way.

So part of the reason the methods agree is simple: at the starting point, their training
errors all pull the model the same way. It is not the whole reason. The adapters agree
with each other more than with any of these gradients.

**It carries over to customised models.** People use these adapters on customised
versions of the model, tuned for a look such as photo-realism. We put our reduced
versions on four popular ones without re-fitting anything: the single direction, the fixed
push, the adapter built from the other methods and the trained strengths. On three of them
(DreamShaper 8, Realistic Vision 5.1, epiCRealism) all of these work about as well as on
the original model. On the fourth, an anime model, the single fixed push loses more, and
the two-push version of section 7 recovers most of it. The fixed push also carries over to
two customised versions of SDXL. See `results/study/s18_finetune_ds8.jpg` and
`results/study/s18_finetune_cf25.jpg`.

## 9. The question now

> Is few-step ability one shared, simple change to the model, whatever method found it?
> If so, what is that change, and can we get it without the expensive training?

It has three parts, and each is a block of work:

- **Is it universal?** It holds on four base models when we compare weights, and on three
  when we generate images (SD 1.5, SDXL, SD3 Medium). It holds on 5,000 captions. On FLUX
  our test could not tell.
- **What is it?** A constant push per layer, pointing where the first training step
  would go, for four of the five methods. Why is that enough, and how much of it is
  guidance?
- **Can we use it?** A thousand trained numbers get most of the way. With the simple
  training error we used they do not get all the way, however long we train.

## 10. What is done and what is left

### Part A. Check that it is universal

1. **Measure image quality properly.** Done on 500 captions with three kinds of score:
   - **FID** and **CMMD**: how close the set of generated images is to real photos.
   - **CLIP score**: how well an image matches its prompt.
   - **PickScore**: which image people would prefer.

   Then done on 5,000 captions with three random seeds, which is what published papers
   report, on a rented GPU machine.
2. **Repeat on bigger, newer models.** Done for the weights on SDXL, SD3 and FLUX, and
   with generated images on SDXL, SD3 and FLUX. Left: a FLUX test at fewer steps, where
   FLUX without an adapter fails and the test can tell something.
3. **Different step counts.** Done for the one method that publishes four of them, and for
   the direction shared between methods at 2 and 8 steps.

### Part B. Explain it

1. **Take the constant push apart.** Done: one push per layer is as good as one per
   layer and step; which kinds of layer take it; and why one method was an exception
   (section 7). The two-push version is repeated on new captions, on SDXL and on the
   customised models. Left: why the fixed push brings the images closer to real photos
   than the full adapter does, for three methods.
2. **Find where it comes from.** Done for four training errors (section 8), two of them
   in a simplified form. Left: why the adapters agree with each other more than with any
   of the gradients.
3. **Separate out guidance.** Partly done. Left: compare with an adapter trained only to
   replace guidance.

### Part C. Use it

1. **Fit only the strength.** Done, with a short and a long training run (section 8).
   Training longer does not close the gap to the public adapters.
2. **Train the constant push directly.** Done. With a well-chosen training speed and the
   long run it does slightly better than fitting the strength, with a thousand times more
   numbers. Left: one of the methods' real training errors, for both.
3. **Carry it over.** Done on four customised versions of the model and two of SDXL
   (section 8).

## 11. Why this matters, and what could go wrong

Most research on fast sampling looks at the images. We look at the numbers inside the
model and ask what changed. That is what "weight space" means. It is the same theme the
project started with, without the claim that an LLM can read weights.

| Risk | What it would mean |
|---|---|
| The results fade on thousands of captions | Tested on 5,000 captions with three seeds. They did not fade: the differences are the same as on 500 captions, with much narrower margins of error |
| It only works in images on Stable Diffusion 1.5 and SDXL | It also works on SD3 Medium. On FLUX the test could not tell, so for the newest model we still have only the weights, which is weaker evidence |
| We set the pass mark after seeing the results | The pass marks for the 5,000-caption test were meant to be agreed with the advisor beforehand. That did not happen in time. The ones we used were written down before any result was read, and the advisor still has to confirm them |
| Someone has already shown the constant-push result | We would confirm and extend it, not discover it. A search on 3 and 4 December found it shown in November 2026 for two other kinds of fine-tuning (models tuned with a reward, and language models), not for fast-sampling adapters. So the idea of a constant push is no longer new by itself; what is still ours is that separate groups arrive at the same push and that it can be read off without any training. The closest papers are on the reading list |
| The gradient result is already expected | Theory says a LoRA follows its first gradient. What would be new is that different training recipes share that gradient |
| The groups agree because they trained on the same images | The shared direction would say something about the data, not about speed. Hard to rule out without training our own |
| No further access to a GPU | The runs of 29 and 30 November cover what the plan needed a GPU for. Anything new, such as the FLUX test at fewer steps, needs another rental |

We decide on 6 December how much of the claim stands.

## 12. Glossary

| Term | Meaning |
|---|---|
| Diffusion model | A model that makes images by removing noise step by step |
| Step | One pass of the network during image generation |
| Teacher / student | The original slow model / the copy trained to be fast |
| Distillation | Training the student to imitate the teacher in fewer steps |
| Weight matrix | A layer's table of learned numbers |
| `ΔW` | The change to a weight matrix after training |
| Adapter, LoRA | A small file holding `ΔW` in compressed form |
| Fully fine-tuned model | A distilled model shipped whole, not as an adapter |
| Rank | How many independent directions a change contains |
| Direction | One "if input looks like `v`, push output along `u`" piece of a change |
| SVD | The method that splits a change into directions, strongest first |
| Energy | The squared strength of a direction; shares of energy add up to 100% |
| Cosine | A measure of the angle between two patterns: 1 same, 0 unrelated |
| Gradient | For every weight, the nudge that reduces the training error fastest |
| UNet, encoder, decoder | Stable Diffusion's network, its compressing half and its rebuilding half |
| Guidance | A trick that runs the network twice per step to follow the prompt more closely |
| LPIPS | A measure of how different two images look to a neural network |
| Recovery | Our measure of how much of the full adapter's effect a part reproduces: 1 is all, 0 is none |
| CLIP score | How well an image matches its prompt, judged by a neural network |
| PickScore | A score trained on people's choices between images; higher is better |
| FID, CMMD | Distances between a set of generated images and real photos; lower is better |
| Held-out captions | Captions that played no part in choosing any setting |
| Constant shift | The same fixed push added to a layer's output every time, whatever the input |
| Style adapter | A LoRA that teaches an art style; our example of a LoRA unrelated to speed |
