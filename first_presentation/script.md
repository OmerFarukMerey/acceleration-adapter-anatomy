# Speaker script: Few-step adapters are biases in disguise

A talk of about 15 minutes on 13 slides (`slides.pptx`; `slides.pdf` is the same deck as a
PDF). The text below is about 1,950 words, which is 15 minutes at a calm pace of 130 words
a minute. The times are a guide: if you run late, shorten slide 9 (keep only the style
LoRA sentence) and slide 10 (keep the first and the last point).

The same text is in the speaker notes of each slide, so the presenter view shows it.

Lines in *italics* are stage directions, not to be read out.

## Slide 1: Title (0:00 to 0:40)

Hello everyone. My project is about the small add-on files that make image diffusion
models fast: few-step acceleration adapters. The title is the claim I want to test, that
few-step adapters are biases in disguise.

*Point at the three images.

These three images come from the same model, the same caption and the same starting
noise. On the left is Stable Diffusion 1.5 after only four steps, with no help. On the
right, the same four steps with a public speed-up adapter. In the middle, we threw away
almost everything inside that adapter and kept only its average effect: one vector per
layer and per step. In the next fifteen minutes I will show what we found so far, and how
we plan to test the rest.

## Slide 2: Few-step adapters make diffusion fast (0:40 to 1:50)

First, the setting. A diffusion model makes an image by removing noise step by step.
Stable Diffusion 1.5 needs about 25 steps with classifier-free guidance, and guidance runs
the network twice per step, so that is 50 network evaluations for one image.

Few-step distillation trains the model to take much bigger steps, so that four steps are
enough. Many of these methods are released in the same form: a LoRA, a low-rank change of
the weights that you plug onto the frozen base model. We study five public ones from
separate groups: LCM-LoRA, TCD, PCM, Hyper-SD and Flash Diffusion.

*Point at the three numbers.*

The numbers are PickScore, a model trained to predict which image people prefer, averaged
over 5,000 COCO captions with three seeds. Without an adapter, four steps score 18.7.
With an adapter they score 21.1 to 21.7, which is where the base model gets with 25
guided steps. So the adapter buys about twelve times fewer network evaluations.

## Slide 3: The question (1:50 to 2:50)

So what does such an adapter actually change? Five groups trained them with different
recipes, and they all ship a change of the same layers. We ask three questions.

First, the weights: what shape is the change in each layer? Second, the function: when we
generate images, which part of that change does the work? Third, the methods: do
separate methods end up writing the same change?

Our working thesis is the title of the talk: per layer, a few-step adapter acts as one
constant vector added to the layer's output, in other words a bias, and the rest of the
low-rank change matters very little.

## Slide 4: Taking an adapter apart (2:50 to 4:20)

Here is how we take an adapter apart. A layer of the base model computes W times x. The
adapter adds Delta W times x, where Delta W is low rank.

*Point at the equation.*

We split that addition in two. The first part is Delta W times the mean input of the
layer. That is one vector per layer and per step, the same for every prompt and every
position in the image. We call it the bias. The second part is everything else: Delta W
times the deviation from the mean. That is where the prompt and the position could
matter. We call it the remainder.

Then we build simpler versions of the adapter. We keep only its strongest direction,
which is rank 1. We replace it by one fixed vector per layer. We put only the bias on the
base weights. And we keep the adapter but subtract its bias. We also run controls: the
bias with its sign flipped, a random vector of the same size, and constants shuffled
between layers.

*Point at the dark box.*

Every version draws the same captions from the same noise, at four steps, and we score
it with PickScore and FID, with paired bootstrap intervals. The number we report most is
the share of the adapter's gain that a version keeps: 100 percent means it is as good as
the full adapter.

## Slide 5: Finding 1, one direction per layer (4:20 to 5:20)

Finding one: each adapter is close to a single direction per layer.

*Point at the first number.*

The LoRAs have rank 64, but the strongest singular direction holds 93 to 98 percent of
the energy of the change in each layer. When we keep only that one direction, the
adapter keeps 95 to 101 percent of its PickScore gain, on all five methods, on 5,000
captions with three seeds. On four methods rank 1 costs at most 0.05 PickScore points;
Flash Diffusion loses 0.2.

So a rank-64 adapter behaves like a rank-1 adapter: in each layer it reads the input
along one direction and writes along one direction.

## Slide 6: Finding 2, one fixed vector per layer is enough (5:20 to 6:35)

Finding two goes further. A rank-1 adapter still depends on the input. What if we
replace the whole adapter by one fixed vector per layer, the same for every prompt,
every position and every step?

*Point at the images.*

On the left you see TCD: no adapter, one constant per layer, and the full adapter. The
constant does not give the same image, but it gives an equally good one.

*Point at the chart.*

The chart shows the share of the gain at 5,000 captions and three seeds. One constant
per layer keeps 96 to 101 percent on four methods, and its FID is equal to or lower than
the full adapter's. With a second constant in the cross-attention layers, where the model
reads the prompt, it keeps 102 to 105 percent. Flash Diffusion is the exception: 80
percent, and 89 with the second constant.

## Slide 7: Finding 3, the bias is needed, not only enough (6:35 to 7:55)

Finding three: the constant part is not only enough, it is needed. This was run on the
laptop as a pilot, on 500 captions.

*Point at the orange bars, then the grey bars.*

The orange bars are the bias alone, put on the base weights: it keeps 95 to 100 percent
of the gain. The grey bars are the adapter with its own bias subtracted: it keeps between
2 and 19 percent.

*Point at the two images.*

The images show this for Hyper-SD. The bias alone gives the bus. The adapter without its
bias falls back to the blur of the base model.

The controls, the flipped sign, the random vector and the shuffled layers, stay below 8
percent. The means here come from 64 COCO captions, the stricter of our two readings;
with our development prompts the remainder keeps 0 to 12 percent. A sixth method, YOSO,
which we never used to design anything, behaves the same way.

## Slide 8: Finding 4, separate methods write related changes (7:55 to 9:10)

Finding four is about the methods.

*Point at the heat map.*

The heat map compares the strongest direction of every pair of adapters, layer by layer.
Two random directions would agree at 0.02. Between methods we see 0.29 to 0.76, while
three style LoRAs, our controls, stay at 0.02 to 0.07.

The biases agree in sign too: their cosines are plus 0.22 to plus 0.79, with the same
sign in 87 to 99 percent of the layers. And the agreement does work in the images: an
adapter built only from the other four methods keeps 93 to 105 percent of a host's gain
on three hosts, and 71 and 78 percent on the other two.

One caution: four of the five methods train the same 278 modules at rank 64. So we say
separate groups with related recipes, not fully independent methods. The same agreement
shows up on SDXL, SD3 Medium and FLUX.1-dev.

## Slide 9: Finding 5, beyond SD 1.5 and beyond speed (9:10 to 10:20)

Finding five: how far does this reach?

On SDXL, one constant per layer stays within 0.15 PickScore points of the full adapter
for LCM, TCD, Hyper-SD and DMD2. On SD3 Medium, a transformer with a T5 text encoder,
rank 1 and the constants hold too; you see Hyper-SD, PCM and Flash Diffusion on the
left. Constants fitted on the base model also carry over to fine-tuned versions of
Stable Diffusion 1.5, such as DreamShaper, and keep 90 to 110 percent of the gain. On
FLUX.1-dev the test has too little room: the base model is already close to the
adapters.

And is this special to speed adapters? Partly. A style LoRA is mostly its bias too, but
without its bias it keeps 17 to 38 percent of its effect, where a few-step adapter keeps
3 to 12. So few-step adapters come closest to being a bias. It is a difference of degree,
and we will say so.

## Slide 10: What we cannot claim yet (10:20 to 11:30)

Now, what we cannot claim yet.

First, the same score is not the same image. The constants act like a different
sampler: their images are more varied, and recall against real photos goes up by 0.08 to
0.10. So we will never say the images are indistinguishable.

Second, Flash Diffusion stays an exception for the constant per layer. Third, most of our
evidence rests on one learned metric, PickScore.

Fourth, a fair baseline is the base model with guidance at the same cost. At eight
network evaluations the adapters still lead by 0.7 to 1.3 points, but at sixteen the base
model catches up with LCM-LoRA and TCD.

Fifth, we do not yet know how much of the bias is distilled guidance and how much is
skipping steps. And finally, the thresholds of our November run were proposed before the
run but not agreed in time. That is why the next run has a written plan.

## Slide 11: One last GPU run, read by a fixed plan (11:30 to 12:50)

This brings us to the plan. All further numbers will come from one rented GPU run, on one
RTX 4090.

*Point at the arrows, left to right.*

The code is written: twenty new studies, numbered 43 to 62, in 49 queued jobs, estimated
at about 170 to 210 GPU hours. Before any of it runs, the reading is fixed. On 10
December my advisor and I agreed an analysis plan: PickScore with 95 percent bootstrap
intervals, a margin of 0.1 points that decides, two constants per layer as the tested
form, and a rule holds only on at least four of the five methods. COCO captions 5,000 to
9,999 have never been looked at; they are used once, for the main test. One script reads
all 59 rules and prints the verdict, and the results are frozen on 5 January.

*Point at the boxes on the right.*

The run also adds GenEval, HPS v2.1 and ImageReward; guided samplers at equal cost;
SDXL, SD3 and SD3.5; LoRAs we train ourselves; and a calibration with teachers that carry
a bias we planted ourselves.

## Slide 12: What the outcomes will decide (12:50 to 14:05)

What will the outcomes decide?

*Point at the ladder on the left.*

The word we may use depends on the remainder, the adapter without its bias. If it keeps
at most 25 percent of the gain, with the upper end of its interval at most 35, on at
least four methods, the paper may say the adapters act as a bias. Up to 50 percent, the
bias is the main route. Above that, we can only say that a bias suffices.

*Point at the three flags.*

Three outcomes count against a main-track paper: if the gain is mostly distilled
guidance; if other kinds of LoRA turn out to be just as much a bias; or if a guided
solver comes within 0.2 points at 8 network evaluations. If two of these happen, the
paper goes to a workshop.

The target is ICML 2027, with the abstract due on 14 January and the paper on 22
January. If everything holds, the title can stay "Few-step LoRAs are biases in
disguise". Otherwise it becomes the more careful "A bias per layer suffices".

## Slide 13: Three takeaways (14:05 to 15:00)

To sum up, three takeaways.

One: per layer, a few-step adapter is close to one direction, and close to one fixed
vector.

Two: that bias carries nearly all of the gain, and separate methods write related
biases.

Three: what is still open, guidance or fewer steps, how specific this is and how general,
will be settled by one pre-registered GPU run in December, with the results frozen on 5
January.

*Point at the link at the bottom.*

If you want to follow the experiments, everything is on GitHub: the code, every result so
far and the plans. The results of the December run will appear there too.

Thank you. I am happy to take questions.
