# The plan, explained from the start

A plain-language companion to [proposal.md](proposal.md), written for someone new to
generative AI. It explains what the project asks, what has been found so far, what is
left, and what each result would mean. Updated 30 November 2026, after the runs on a rented
GPU machine; one row of the risk table was updated on 4 December, and section 9 was added
on 5 December and extended on 6 December. The part of section 11 on the December run was
added on 13 December, with three optional studies the same day. The numbers are from the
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

In December we checked a second thing. Two random directions give 0.02 only if the space
is even, and a layer's outputs are not: they prefer some directions. Two directions that
simply follow those preferences agree at about 0.16 to 0.21. Against that harder
yardstick all ten pairs of acceleration adapters are still above chance when the whole
network is averaged, but layer by layer only the three most closely related methods
are. The art-style adapters agree with the acceleration adapters less than this
yardstick does, at 0.02 to 0.07, so adapters trained for something else really are
unrelated. The test we had written down beforehand asked for more than this, and it
failed (results, section 26).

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
is a different change. See `results/study/s16_steps.jpg`. In December the fixed push of
section 9 was tried at these step counts too: at 2 and at 8 steps it gives 92% to 103%
of what the adapter is worth, on three methods, and 86% on the 1-step adapter (results,
section 28).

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

## 9. What we found in December: the push alone, and the adapter without it

Section 7 showed that a fixed push per layer is *enough*. That leaves a gap. Perhaps the
rest of the adapter, the part that does depend on the prompt, would be enough as well, and
the fixed push is only one of two roads to the same place. So we cut every adapter into
two parts and ran each part alone.

- **The push alone.** For every layer and each of the four steps we took the average of
  what the adapter adds there, over 16 prompts and every part of the image, and added
  exactly that to the original model. Nothing else of the adapter is used.
- **The adapter without its push.** The full adapter, with that average taken out again at
  every layer. Taking it out changes what the later layers see, so the average was
  measured again on the new run and taken out again, until it stopped moving.

On 500 captions the push alone keeps 97% to 101% of what the adapter is worth, for all
five methods. The adapter without its push keeps 0% to 12%. For three of the methods its
images are as blurred as with no adapter at all. The first run had 200 captions; the 300
added later give the same numbers when read by themselves. So does a second run on the
first 200 captions that starts every image from other noise: 95% to 101% for the push
alone and 0% to 11% for the adapter without it. See
`results/study/s22_necessity.jpg` and the chart `results/study/s22_parts.png`.

One check changed a number. The averages above were taken over 16 prompts that are not
COCO captions. Taken over 64 COCO captions instead, the push alone scores the same. The
adapter without its push keeps 2% to 19%: three methods keep more than before and none
keeps less. So on those methods the rest of the adapter does a little by itself. It is
still far from what the push does, and with the push in place nothing of it is missed.

A further run asked what that little is. It took the average again for every single
image, so that the push could follow the caption. The rest of the adapter then keeps 2%
to 16%, nearly the same as before. So the little that is left does not come from a push
that depends on the caption. It comes from the part of the adapter that differs from
place to place in the image.

Three checks rule out that any push of that size would do. With its sign flipped, the push
makes the images worse than no adapter. A random direction of the same size does nothing.
The push that belongs to another layer does nothing.

**Flash Diffusion is no longer the exception.** The fixed push of section 7 was one number
per layer, the same at every step. The push here may differ from step to step and treats
the start marker of the prompt on its own. With that, Flash Diffusion keeps 97%.

**A method we had never looked at.** Everything above was designed while looking at five
adapters. A sixth, YOSO, from another group, was opened only afterwards. It is one
direction per layer as well (99%), points partly the same way as the five, and splits the
same way: its push alone scores what its full adapter scores, and the adapter without the
push keeps 1% to 3%.

**What an adapter is worth.** So far we compared with the original model at 4 steps
without guidance, which nobody uses. So we gave the original model guidance and three
different samplers, and counted the cost in runs of the network: a step with guidance
needs two runs, and an adapter needs 4 runs for an image. With 4 runs the original model
is 2.1 to 2.7 points behind the adapters. With 8 runs it is still 0.7 to 1.3 behind. With
16 runs it catches the two earliest methods, LCM-LoRA and TCD, and with 50 runs only
Hyper-SD is still ahead. So an adapter is worth four to twelve times the computing on
this score, and the lead of 3 points in the earlier sections was against a setting nobody
uses. The push alone holds the same place as the full adapter in this comparison.

**Where the fixed push is not quite enough.** An average can hide a group of captions that
always lose. So we read the 5,000-caption scores again, caption by caption and seed by
seed. With only the top direction, which caption loses changes with the random start: it
is noise. With the fixed push of section 7, a small part of the loss comes back every
time, and it is the same captions for every method: the ones about people. They score 0.07
to 0.18 points lower than the other captions. Even there the two-push form is not below
the full adapter; it just has no lead. The push of this section, which may differ from
step to step, shows no such gap on 500 captions in the main score.

**Is every adapter like this?** If any add-on file were mostly a fixed push, the result
would say little about speed. So we made the same split for add-ons that teach a style:
one for pixel art and two for Monet's paintings, made by different people. A style has
no "quality" score, so we measured how far each version moves the pictures the way the
full add-on moves all of them. The push alone gives 70% to 108% of that. So a style
add-on is mostly a fixed push too.

The difference is in the rest, and it is a matter of degree. Without its push a style
add-on still gives 17% to 38% of its effect, where a speed adapter gives 3% to 12%. We
checked that this does not come from how each kind is normally used. The gap is there
when the style add-on runs its usual way (25 steps with guidance), when the guidance is
switched off, and when it runs on top of a speed adapter at 4 steps. It is also there
when the push is worked out again for every single picture, which needs no averaging
beforehand. It is large for the pixel-art add-on and small for the two Monet ones; in
that last test one of them is no different from a speed adapter. So a speed adapter is
not the only kind of add-on that is mostly a push. It is the kind that is a push most
completely. This is three add-ons, all of them styles, and 50 captions, so it is a
first look.

**Is the push the same thing as the adapter, or does it only score the same?** A score
looks at the finished picture. We also compared the two where they act. At every step we
gave the model exactly the input the adapter had seen, and asked how much of the
adapter's change to the model's answer the push reproduces. The push that may differ
from step to step reproduces 91% to 96% of it, and at least 87% at every step. A push
that is the same at every step reproduces 71% to 86%, and only about half at the first
step. The adapter with its push taken out reproduces none of it (results, section 27;
100 captions).

**Does the fixed push make the same pictures?** No. For the 5,000-caption test every
caption was drawn three times from different random starts. With the fixed push of section
7 the three pictures differ more from each other than with the full adapter, by 16% to 28%
with one push per layer, and together they cover more of the variety of real photos. The
score is the same. So the fixed push is not a copy of the adapter. It is another way of
sampling that scores the same and repeats itself less. With only the top direction the
pictures vary as they do with the full adapter.

## 10. The question now

> Is few-step ability one shared, simple change to the model, whatever method found it?
> If so, what is that change, and can we get it without the expensive training?

It has three parts, and each is a block of work:

- **Is it universal?** It holds on four base models when we compare weights, and on three
  when we generate images (SD 1.5, SDXL, SD3 Medium). It holds on 5,000 captions. On FLUX
  our test could not tell.
- **What is it?** A constant push per layer, pointing where the first training step
  would go. With one push per layer it holds for four of the five methods; with one per
  layer and step it holds for all five, and the rest of the adapter adds almost nothing
  (section 9). Why is that enough, and how much of it is guidance?
- **Can we use it?** A thousand trained numbers get most of the way. With the simple
  training error we used they do not get all the way, however long we train.

## 11. What is done and what is left

### Part A. Check that it is universal

1. **Measure image quality properly.** Done on 500 captions with three kinds of score:
   - **FID** and **CMMD**: how close the set of generated images is to real photos.
   - **CLIP score**: how well an image matches its prompt.
   - **PickScore**: which image people would prefer.

   Then done on 5,000 captions with three random seeds, which is what published papers
   report, on a rented GPU machine.
2. **Repeat on bigger, newer models.** Done for the weights on SDXL, SD3 and FLUX, and
   with generated images on SDXL, SD3 and FLUX. Left: a FLUX test at fewer steps, where
   FLUX without an adapter fails and the test can tell something. The December run below
   covers FLUX by its weights only: one rented card cannot hold it for these tests.
3. **Different step counts.** Done for the one method that publishes four of them, and for
   the direction shared between methods at 2 and 8 steps.

### Part B. Explain it

1. **Take the constant push apart.** Done: one push per layer is as good as one per
   layer and step; which kinds of layer take it; and why one method was an exception
   (section 7). The two-push version is repeated on new captions, on SDXL and on the
   customised models. In December: the push alone against the adapter without its push
   (section 9). Left: why the fixed push brings the images closer to real photos than the
   full adapter does, for three methods.
2. **Find where it comes from.** Done for four training errors (section 8), two of them
   in a simplified form. Left: why the adapters agree with each other more than with any
   of the gradients.
3. **Separate out guidance.** Partly done. The adapters are now also compared with the
   original model under guidance at the same computing cost (section 9). Left: compare
   with an adapter trained only to replace guidance. This was part of the December run
   below, which took place from 14 to 19 December; its result is not written up here yet.

### Part C. Use it

1. **Fit only the strength.** Done, with a short and a long training run (section 8).
   Training longer does not close the gap to the public adapters.
2. **Train the constant push directly.** Done. With a well-chosen training speed and the
   long run it does slightly better than fitting the strength, with a thousand times more
   numbers. Left: one of the methods' real training errors, for both. This ran in the
   December run with LCM's own training error (study 50); its result is not written up
   here yet.
3. **Carry it over.** Done on four customised versions of the model and two of SDXL
   (section 8).

### The December run: the rules first, then the tests

The laptop runs of December were small: 50 to 500 captions and one random start. The
tests they could not reach, and the new questions below, make a second run on a rented
GPU machine. It took place from 14 to 19 December 2026, on a machine with two graphics
cards, and all 51 of its jobs finished. Its result tables are stored with the project;
what they show is not written up in this document yet, so the rest of this section is
the plan as it stood before the run.

**Why the rules come first.** A test convinces only if its pass mark was written down
before anyone saw the result; otherwise one can always find a mark the result passes. For
the 5,000-caption run of November that was meant to happen and did not in time (see the
risk table in section 12). Those November pass marks stay what they were: proposed, not
agreed. For the December run it did happen. On 10 December we agreed an
[analysis plan](../docs/ANALYSIS_PLAN.md) with the advisor, and the date of its commit
is the evidence that it came before anything of that run was made. In plain words it
fixes:

- **One score decides.** PickScore, compared picture by picture with the full adapter:
  the same caption and the same random start, so only the adapter differs.
- **How sure we must be.** The captions are drawn again and again at random (a
  *bootstrap*) to see how much the average difference could move. That gives a range
  that holds the true difference 95 times in 100.
- **The pass mark.** A reduced adapter passes if even the bad end of that range is at
  most 0.1 points below the full adapter. Why 0.1 and not 0.2: 0.2 points means people
  prefer one image about 55 times in 100, and two published adapters, LCM-LoRA and TCD,
  differ by 0.13. With a mark of 0.2 they would count as the same, so it is too loose.
  The reading at 0.2 is printed beside, as a check that decides nothing.
- **Which reduced adapter is tested.** The two-push form of section 7, and it has to
  pass on at least four of the five methods. Flash Diffusion is counted, not left out.
- **On which captions.** COCO captions 5,000 to 9,999 were put aside and nothing has
  been made for them. They are used once, by one study (45). The same test on the first
  5,000 captions, which every setting was chosen on, is reported beside it.
- **Which words the paper may use.** If the adapter without its push keeps at most a
  quarter of what it is worth, the paper may say the adapters *act as* a push; up to a
  half, that the push is *the main route*; above that, only that it *suffices*.
- **What would make it a smaller paper.** Three outcomes count against the main track
  of the conference: the push turns out to be mostly guidance; speed adapters turn out
  to be no more of a push than other add-ons; or the original model with the best
  sampler comes within 0.2 points at the same cost. Two of the three together send the
  paper to a workshop.

A part added on 12 December, before the file was committed, holds the rules of the
studies written since, and reads "the adapter without its push" with averages taken over
COCO captions, the stricter of the two readings in section 9. A script (study 52) reads
every rule against the result files and prints the verdict; the decision is still ours
and the advisor's.

**What the run asks.** Besides repeating the laptop tests at full size, on the captions
put aside, on 800 prompts that are not photos (anime, concept art and paintings), and on
GenEval, a test of whether the right objects, counts and colours are in the picture:

- **Could the original model do as well with a better sampler?** More samplers and time
  schedules, at 8 and 16 runs of the network (study 53).
- **Is it only colour, brightness or sharpness?** The original model's picture given the
  adapter picture's colours and sharpness, and the other way round (study 54).
- **What is the push?** Is it the original model's own guidance, a wrong time setting,
  or a fix that could sit outside the network, for example a shift of the text input
  (study 55)?
- **Which part of the push does the work?** The part it shares with the other methods,
  or the rest; and does a push turned sideways or flipped do anything (study 56)?
- **Does it need an average at all?** The adapter's contribution is swapped between the
  two pictures of a pair, at every layer and step. If the pictures stay as good, the
  adapter does not care which prompt it sees (study 57).
- **Are speed adapters special?** Their agreement is compared with that among 29
  unrelated public add-ons, picked by a fixed rule before any was opened; four more
  groups of speed adapters are compared by their weights (study 58). Two subject
  add-ons we train ourselves (study 51), a dog and a backpack from the DreamBooth photos,
  get the split of section 9 (study 24).
- **Same pictures, or only the same score?** How far the push's pictures are from the
  full adapter's, against how far two random starts are apart (study 59).

Three more studies were added on 13 December as optional, with their rules written down
in a second dated part before the run:

- **Is a whole fast model a push too?** Two speed-ups for SDXL also come as a complete
  retrained network, not only as an add-on. Their fixed push is put on the original
  network and taken out of the retrained one (study 60). If the push carries those too,
  the claim is about fast sampling in general, not only about add-ons.
- **Does the method find a push where we put one?** We train add-ons to copy a model to
  which we added a known push, and one whose change has no fixed part at all. The method
  should give back the push we put in, and say "no push" for the other (study 61).
- **Does the push carry over to other versions of the model?** The push read on the
  original model is put on two community versions of SD 1.5, as the add-ons themselves
  are, and compared with a push read on each version (study 62).

The earlier tests of this run ask whether adapters that leave guidance to the sampler
are still a push (studies 43 and 44), whether two more scores agree (study 46), whether
models trained only for people's taste share the direction (study 48), whether training
errors that have nothing to do with speed point the same way (study 49), and whether the
push trained with LCM's own training error does as well as a LoRA trained that way
(study 50).

## 12. Why this matters, and what could go wrong

Most research on fast sampling looks at the images. We look at the numbers inside the
model and ask what changed. That is what "weight space" means. It is the same theme the
project started with, without the claim that an LLM can read weights.

| Risk | What it would mean |
|---|---|
| The results fade on thousands of captions | Tested on 5,000 captions with three seeds. They did not fade: the differences are the same as on 500 captions, with much narrower margins of error |
| It only works in images on Stable Diffusion 1.5 and SDXL | It also works on SD3 Medium. On FLUX the test could not tell, so for the newest model we still have only the weights, which is weaker evidence |
| We set the pass mark after seeing the results | The pass marks for the 5,000-caption test were meant to be agreed with the advisor beforehand. That did not happen in time. The ones we used were written down before any result was read. For the tests still to run, the pass marks were agreed with the advisor on 10 December 2026 and written into a dated analysis plan, and the main test uses captions that nothing has looked at |
| The fixed push is enough, but so is the rest of the adapter | Tested in December (section 9). It is not: without its push an adapter keeps 0% to 12% of what it is worth, on 500 captions (2% to 19% when the average is taken over COCO captions) |
| Every add-on of this kind is mostly a fixed push, so the result is not about speed | Tested on three style add-ons in December (section 9). Partly true: a fixed push alone gives most of a style too (70% to 108%). Without the push 17% to 38% of the style is still there, where a speed adapter keeps 3% to 12%. That gap is there with guidance, without it, and at 4 steps on top of a speed adapter; it is large for one style add-on and small for the other two. So a speed adapter is a push more completely than a style add-on is, but it is not the only add-on that mostly is. Only three add-ons, all of them styles. The December run adds two subject add-ons we train ourselves and 29 unrelated public ones (prepared, not run) |
| Someone has already shown the constant-push result | We would confirm and extend it, not discover it. A search on 3 and 4 December found it shown in November 2026 for two other kinds of fine-tuning (models tuned with a reward, and language models), not for fast-sampling adapters. So the idea of a constant push is no longer new by itself; what is still ours is that separate groups arrive at the same push and that it can be read off without any training. The closest papers are on the reading list |
| The gradient result is already expected | Theory says a LoRA follows its first gradient. What would be new is that different training recipes share that gradient |
| The groups agree because they trained on the same images | The shared direction would say something about the data, not about speed. Hard to rule out without training our own |
| No further access to a GPU | The runs of 29 and 30 November cover what the first plan needed a GPU for. A second rental, the December run of section 11, took place from 14 to 19 December, so the tests on the captions put aside and the new questions no longer wait for a machine; a repeat or an addition would need a new rental |

How much of the claim stands is decided after the December run, by the rules of the
analysis plan (section 11).

## 13. Glossary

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
| Analysis plan | The rules for reading a run's tests, written and dated before the run |
| Bootstrap | Drawing the captions again at random, many times, to see how much a result could move |
| Margin | How much worse than the full adapter a reduced one may be and still pass: 0.1 PickScore points |
| Constant shift | The same fixed push added to a layer's output every time, whatever the input |
| Style adapter | A LoRA that teaches an art style; our example of a LoRA unrelated to speed |
