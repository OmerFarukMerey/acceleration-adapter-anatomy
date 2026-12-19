# Study results: what acceleration adapters have in common

Results for the [project proposal](../research_ideas/proposal.md). Everything up to 24
November ran on one laptop (Apple M4 Pro, 24 GB). The first study, of 15 and 16 November
2026, compares nine public
few-step adapters for Stable Diffusion 1.5 in weight space and in function (sections 1 to
4). Sections 5 to 13 were added from 19 to 21 November: other base models, fully fine-tuned models,
image-quality metrics on COCO captions, a small training pilot, the function test on SDXL,
an ablation by block and layer type, a transfer test on held-out captions and the direction
read from two loss gradients. Sections 14 to 16 were added on 24 November: step counts, the
constant by layer type, and fine-tuned versions of the base model.

On 29 and 30 November the larger runs were made on a rented machine with two RTX 4090
cards, 41 hours in all. They are reported where they belong: a subsection "at larger
scale" in sections 7, 8, 9, 11, 14 and 16, and two new sections, 17 (SD3 Medium and
FLUX.1-dev in function) and 18 (two more losses). Findings 19 to 25 summarise them.

On 4 December the experiment plan for the paper was written
([paper-plan.md](../research_ideas/paper-plan.md)). Sections 19 onwards carry out the parts
of it that fit on the laptop, from 5 December on. Sections 19, 23 and 25 read the scores
and embeddings of the larger runs again. Section 26 compares weights with the base
model's activations, and section 27 compares network outputs on 100 captions; neither
makes an image. The others are new runs with 50 to 500 captions
and one seed, with a second seed for three arms of section 20. Findings 26 onwards
summarise them. The laptop runs were stopped on 6 December. The tests of the plan that
they did not reach are left for a rented GPU, where they can run at the plan's sizes;
section 30 checks that the two machines give the same scores. The scripts of those
tests (studies 43 to 52) were written by 9 December, studies 53 to 59 by 12 December and
three optional studies, 60 to 62, on 13 December.
Together they make the December GPU run, which took place from 14 to 19 December 2026
([GPU plan](../research_ideas/gpu-plan.md#a-second-run-the-december-studies));
its result tables are in `results/study/`, and this document has no result of theirs yet.
How their results are read was fixed before the run in the
[analysis plan](ANALYSIS_PLAN.md), agreed with the advisor on 10 December 2026.

## Findings

1. **Every acceleration adapter is close to one direction per layer.** The strongest of
   64 directions holds 93% to 98% of each adapter's energy. Keeping only that one keeps
   the full adapter's prompt alignment in all five methods tested.
2. **Independent methods partly agree on the direction.** The cosine between two
   methods' top output directions is 0.29 to 0.76. Random directions give 0.02 to 0.03.
   Finding 33 holds it against a harder reference.
3. **The agreement is specific to acceleration.** Style adapters agree with the
   acceleration adapters at 0.02 to 0.07, and with each other at 0.02 to 0.03.
4. **The agreement is not inherited.** Adapters from different methods did not start from
   the same point.
5. **A borrowed direction works once re-scaled.** The direction that the other methods
   agree on, with one global scale factor, gives the host adapter's prompt alignment on
   three of four hosts.
6. **The direction acts almost like a constant.** One fixed vector added to each layer's
   output, the same for every prompt, position and step, keeps prompt alignment within
   0.003 of the full adapter on four of five methods.
7. **It is partly built-in guidance.** The adapters' effect on the network output lines
   up with the guidance direction at the first step and less at later steps.

8. **The agreement holds on three other base models.** Independent methods agree at
   0.14 to 0.68 on SDXL (8 methods), 0.15 to 0.30 on SD3 Medium and 0.20 to 0.49 on
   FLUX.1-dev. Controls stay at or below 0.10, 0.013 and 0.023.
9. **Rank 1 is a property of the LoRA, the direction is not.** Fully fine-tuned few-step
   models spread their change over many directions (top direction 4% to 14% of the
   energy), yet their top direction agrees with the adapters' at 0.12 to 0.38, against
   0.02 to 0.04 for style adapters.
10. **Quality metrics agree with the earlier picture (500 COCO captions).** On four of
    five methods, rank 1 costs at most 0.05 PickScore points and one constant per layer at
    most 0.15, against 2.8 to 3.4 points for removing the adapter; FID and CMMD do not get
    worse. Flash Diffusion loses 0.7 points with constants; finding 17 says why.
11. **A strength per layer can be trained from scratch (pilot).** With the base model
    frozen and the shared direction fixed, 1,112 trained numbers move PickScore from 18.77
    to 21.08 in 4 steps. A random direction with the same budget reaches 19.70. A free
    vector with 1.26 million numbers reaches 20.97 to 21.03: no better, with a thousand
    times more trained numbers.

12. **Rank 1 and the constant also work on SDXL.** For LCM, TCD, Hyper-SD and DMD2 on 100
    captions, one fixed vector per layer stays within 0.15 PickScore points of the full
    adapter, against 3.5 to 4.9 for removing it.

13. **The acceleration sits in the up blocks.** Removing them loses 81% to 98% of the
    adapter's PickScore gain in all four methods tested; keeping only them loses at most
    0.32 points. Convolutions matter most among layer types.

14. **An adapter built from the other methods works on held-out captions.** Direction and
    strength come from the other four methods, with one scale factor chosen on separate
    prompts. On 100 COCO captions it is within 0.1 PickScore points of the host's own
    adapter, or above it, for LCM-LoRA, TCD and Flash Diffusion, and keeps about 70% of the
    gain for PCM and Hyper-SD. A random direction at the same strength does nothing.

15. **A plain few-step loss points along the shared direction.** At the base weights, the
    gradient of a simple teacher-matching loss agrees with the direction the five methods
    share at 0.44, against 0.03 for random directions and 0.04 to 0.06 for style adapters.
    With strengths trained on this gradient direction PickScore reaches 20.95, against
    21.08 on the adapters' direction, so the recipe of finding 11 needs no existing adapter.
    The gradient of LCM's own consistency loss points the same way (0.67 with the plain
    loss's gradient, 0.40 with the shared direction).

16. **Hyper-SD's 2, 4 and 8-step adapters are one change at different strengths.** One
    direction per layer, one profile of strengths over the layers and one number per step
    count keep 88%, 99% and 106% of the full adapter's PickScore gain. The 1-step adapter
    is a different change (60%).

17. **Convolutions take a constant at no cost; the exception is where the layer reads the
    prompt.** Flash Diffusion's loss with constants sits in the value layers of
    cross-attention. Attention gives about 80% of its weight to the start token, which is
    the same for every prompt, and that token's coefficient is 2.5 to 15 times the mean
    over all 77 tokens that the constant used. With one constant for the start token and
    one for the other tokens, still the same for every prompt, Flash Diffusion keeps 90% of
    its gain instead of 79% and the other four methods keep 100% to 103%.

18. **The reduced forms carry over to fine-tuned models.** On DreamShaper 8 and Realistic
    Vision 5.1, with nothing re-fitted: rank 1 is within 0.10 PickScore points of the full
    adapter on four methods, constants fitted on the base model keep 90% to 110% of the
    adapter's gain, and strengths trained on the base model keep 77% to 91% of theirs.

From the larger runs of 29 and 30 November:

19. **At 5,000 captions and three seeds, findings 10 and 17 hold.** Rank 1 keeps 95% to
    101% of the full adapter's PickScore gain on all five methods; FID stays within 1.7
    points on four and rises by 2.0 on Hyper-SD. One constant per layer keeps 96% to 101%
    on four methods, with FID 0.5 to 5.8 points lower than the full adapter's, and 80% on
    Flash Diffusion. Two constants keep 102% to 105% on four methods and 89% on Flash
    Diffusion, also on the 4,900 captions that played no part in designing them. Seeds
    differ by at most 0.03 PickScore points and 0.6 FID points.
20. **Longer training does not close the gap, and the free vector edges ahead.** With
    2,000 captions, 4 epochs and three seeds the 1,112 strengths reach 21.02 (20.99 at the
    pilot's size), a random direction 19.92 and the loss-gradient direction 20.91. The free
    vector with 1.26 million numbers reaches 21.10, which is 0.08 higher [0.04, 0.12]. The
    public adapters score 21.21 to 21.79. One strength per block (36 numbers) reaches 20.10.
21. **The transfer result holds at 1,000 captions and at other step counts.** The adapter
    built from the other four methods keeps 103% and 105% of the host's gain on LCM-LoRA
    and TCD, 93% on Flash Diffusion, 78% on PCM and 71% on Hyper-SD. Built from 4-step
    adapters and run at 2 and 8 steps, it keeps 95% to 111% on LCM-LoRA and TCD and 58% to
    81% on PCM and Hyper-SD.
22. **The reduced forms carry over to four fine-tunes of SD 1.5 and two of SDXL.** Rank 1
    keeps 91% to 103% of the gain on every SD 1.5 fine-tune. Constants fitted on the base
    model keep 91% to 108% on three of them and 68% to 93% on the anime model Counterfeit
    V2.5, where the second constant brings four methods back to 91% to 100%. On SDXL (500
    captions) rank 1 and the constant are within 0.14 points of the full adapter, and the
    base model's constants work on Juggernaut XL v9 and Animagine XL 3.1.
23. **Rank 1 and the constant work in function on SD3 Medium.** On 100 captions the three
    adapters add 1.9 to 4.1 PickScore points; rank 1 keeps 98% to 101% and one constant per
    layer 90% to 103%. Flash Diffusion is no exception there (98%).
24. **On FLUX.1-dev the test has too little room to decide.** At 8 steps the base model
    without an adapter is only 0.4 points below the adapters. Of that gain rank 1 keeps
    90% (Hyper-SD) and 71% (Turbo-Alpha), one constant per layer 63% and 74%.
25. **A distribution-matching loss and an adversarial loss point the same way.** Their
    gradients at the base weights agree with the shared direction at 0.33 and 0.30
    (random 0.03, style adapters 0.03 to 0.05) and with the gradients of finding 15 at
    0.50 to 0.72. The methods trained with these losses are not closer to them than
    LCM-LoRA and TCD are.

From the laptop runs that began on 5 December:

26. **Read as a test of "not worse by more than a margin", the main result holds for two
    constants on four methods.** At 5,000 captions two constants are 0.05 to 0.17
    PickScore points above the full adapter on LCM-LoRA, TCD, PCM and Hyper-SD. One
    constant passes a 0.1-point margin on three of them and misses it on LCM-LoRA (−0.12).
    Flash Diffusion fails every reduced form of section 7. Against the base model with
    guidance at the same number of steps, which is twice the network evaluations, the
    adapters lead by 0.70 to 1.29 points; of that lead one constant keeps 83% to 102% on
    four methods and 30% on Flash Diffusion.
27. **The constant part is needed, not only enough.** The bias is the mean of what an
    adapter adds, one vector per layer and step. Alone on the base weights it keeps 97% to
    101% of the PickScore gain on all five methods, Flash Diffusion included (97%), and
    gives nearly the full adapter's image. The adapter with its bias subtracted keeps 0%
    to 12% (500 captions; the same on the 300 of them that the first run did not have,
    and with a second noise seed on 200).
    With both means read from 64 COCO captions and not from the 16 development prompts,
    the bias alone keeps the same (95% to 100%) and the adapter without it 2% to 19%, and
    up to 27% in CLIP score: taking the mean out more exactly leaves three methods'
    remainders more, not less (500 captions). What they keep is not a constant that
    follows the caption. With the mean over positions taken out of every image they keep
    2% to 16%, so it lies in the part that varies over positions (200 captions).
    Sign-flipped, random and layer-shuffled constants stay below 8% (200 captions).
28. **A sixth method, not looked at while the tests were designed, behaves the same.** YOSO
    is 99% one direction per layer and agrees with the five at 0.17 to 0.34 (mismatched
    layers 0.03). At its model card's setting its bias alone scores what the full LoRA
    scores and the LoRA without its bias keeps 3% of the gain (200 captions).
29. **With guidance and a better solver the base model needs four times the cost to reach
    the first adapters.** Counted in network evaluations, its best setting at the adapters'
    cost of 4 is 2.1 to 2.7 PickScore points below them, and at 8 still 0.69 to 1.29 below
    (0.64 to 1.20 on captions that had no part in choosing the setting). At 16 it is level
    with LCM-LoRA and TCD; at 50 only Hyper-SD is above it. The bias alone keeps 86% to
    106% of the lead over the 8-evaluation setting, and 88% to 101% on the other captions
    (200 captions for the grid, 300 more for the chosen settings, three solvers).
30. **What the constants lose, they lose on captions with people.** Read per caption at
    5,000 captions and three seeds, the top direction's losses are noise of the seed. The
    constants have a small part that comes back with every seed and is shared between
    methods: captions that mention people are 0.07 to 0.18 PickScore points behind the
    other captions, on all five methods and on CLIP score too. Two constants are still not
    below the full adapter on those captions; one constant is, by 0.07 to 0.23. The bias,
    read at 500 captions and one seed, shows no such gap in PickScore (−0.03 [−0.07,
    +0.02]); in CLIP score that run is too small to tell. What the bias loses on a
    caption does not come back with a second seed (correlation −0.03 to +0.12 at 200
    captions, every interval including zero).
31. **A style LoRA is mostly its bias too. What is left without the bias is where it
    differs from a few-step adapter, and it differs by degree.** The same split on three
    public style LoRAs, two of them in most runs, on 50 captions. One fixed bias alone
    keeps 70% to 108% of the shift the LoRA gives every image; a few-step adapter's
    keeps 96% to 100%. Without its bias a style LoRA keeps 17% to 38% with the bias read
    from COCO captions, and a few-step adapter 3% to 12%. The difference is not one of
    setting: it is there at 25 steps with guidance (28% and 19%), at 25 steps without
    (38% and 26%), and on top of LCM-LoRA at the adapters' own 4 steps (29%, 26% and
    17%). With the mean over positions taken again for every image, the few-step
    adapters keep 3% to 10%. The pixel-art LoRA is above that in every run (21% to 38%).
    Monet A is above it without guidance (17% and 18%) and not with it (3%), and Monet B
    is inside it in its one run (8%). By size a style LoRA is a fixed bias as much as a
    few-step adapter is: 95% and 97% of what it adds, against 77% to 90%. So few-step
    adapters are the LoRAs that come closest to being their bias, not the only ones
    that mostly are (one seed; a shift of CLIP embeddings, not a rated quality).
32. **A constant that is the same at every step samples more variedly than the adapter it
    was read from.** Between the three seeds of a caption, images with one constant per
    layer are 1.16 to 1.28 times as far apart as the full adapter's and with two constants
    1.08 to 1.14 times; recall against the photos rises by 0.08 to 0.10 on four methods.
    One constant pays for it in precision and density, two constants on LCM-LoRA do not.
    The top direction samples as the full adapter does (5,000 captions, three seeds, read
    from stored CLIP embeddings). So does the bias of finding 27, which differs by step:
    1.01 to 1.03 times the full adapter's distance on four methods and 1.09 on Flash
    Diffusion (200 captions, two seeds).
33. **Against directions that follow the activations, the methods still agree, by less
    than the first controls suggested.** A layer's outputs are far from even: two
    directions drawn with a layer's output covariance have an absolute cosine of 0.16 to
    0.21 on average, where random vectors give 0.02 to 0.03. The rule written beforehand
    (every pair above that null's 99th percentile in the layers that hold 90% of its
    weight) fails. Only the three pairs among LCM-LoRA, TCD and PCM are above it in most
    of those layers (77% to 94%); pairs with Hyper-SD are in 39% to 63% and pairs with
    Flash Diffusion in 14% to 36%. As a weighted mean over layers all ten pairs are
    above the null, by 4.4 to 32.6 of its standard deviations. Three style LoRAs agree
    with the methods at 0.02 to 0.07, below that null, so it is a harsher reference than
    unrelated trained LoRAs are. The biases agree with their sign: cosine +0.22 to +0.79
    between methods, with the same sign in 87% to 99% of the layers, against −0.02 to
    +0.04 and chance for a style LoRA and a method (weights and activations on 16
    prompts; no image).
34. **At the network's output the bias does what the adapter does.** On the adapter's
    own sampling path the bias, one vector per layer and step, explains 91% to 96% of
    the adapter's change of the output on all five methods, and at least 87% at every
    step; the rule written beforehand asked for 70%. A random direction explains −8% to
    −3%, and the adapter without its bias 9% on LCM-LoRA and less than nothing on the
    other four. One constant per layer, the same at every step, explains 71% to 86%, and
    45% to 64% at the first step. A fixed offset added to the output itself explains
    nothing: the bias is a constant inside the network, and what it does to the output
    differs for every caption (100 captions, one seed; no image).
35. **The bias also serves at 2 and 8 steps, and less well at 1.** Read at the step count
    it is run at, the bias of the top direction keeps 92% to 103% of the gain at 2 steps
    (LCM-LoRA, TCD, Hyper-SD) and 97% to 103% at 8; the rule written beforehand asked for
    85% at 2 steps on three of four methods. What Hyper-SD loses at 2 steps (8%) its top
    direction loses too. On Hyper-SD's 1-step adapter the bias keeps 86%, 0.52 points
    below the full adapter. Without its bias the top direction keeps −8% to +4% at every
    step count (200 captions, 100 at 1 step; one seed).
36. **With guidance an adapter is still its bias, and guidance does not help it.**
    LCM-LoRA and PCM at 4 steps with guidance 1.5 and 2, the range their releases name:
    the bias alone keeps 100% to 122% of the adapter's gain over the base model in the
    same setting, and the bias read without guidance serves there too (92% to 101%).
    Without its bias LCM-LoRA keeps 2% and 8%, and PCM 20% and 26%, a larger share of a
    smaller gain. With guidance the two adapters score 0.18 to 0.75 points below
    themselves without it, at twice the network evaluations (100 captions, one seed).
37. **The laptop and the rented machine give the same scores.** The same arms, captions
    and seeds on both: on 500 captions no arm differs by more than 0.003 PickScore
    points, and over five sets 5 of 127 intervals exclude zero. The two machines' images
    of a caption have CLIP embeddings with a cosine of 0.99 or more, where two noise seeds
    give 0.76 to 0.86. So results from the two machines can be compared and paired
    (stored scores of 127 arms; no image).

## How far to trust this

- **Two machines.** Sections 1 to 16 and 19 to 29 ran on a laptop, the runs at larger
  scale on a rented machine with RTX 4090 cards. The same arms on both differ by at most
  0.003 PickScore points on 500 captions (section 30). The laptop runs of December are
  small, 50 to 500 captions and one seed. The December GPU run (14 to 19 December 2026)
  repeated them at the plan's sizes; its results are not in this document yet.
- **Sample sizes differ by section.** Sections 1 to 4 use 16 prompts and one seed, with no
  intervals. Sections 10, 12, 13 and 15 use 50 to 400 COCO captions and one seed. The
  larger runs use 5,000 captions and three seeds (section 7), 1,000 (section 11), 500
  (sections 8, 9, 14, 16), 200 (SDXL fine-tunes) and 100 (section 17). Only section 7 has
  more than one sampling seed. Sections 19, 23 and 25 read that run again. The other
  sections from 20 on are laptop runs with 50 to 500 captions and one seed; three arms
  of section 20 have a second seed on 200 captions. There the first seed turned out to
  be a favourable draw for PCM's full adapter: every reduced form is 0.10 to 0.19 points
  lower against it on that seed than on the next. A difference of that size at 200
  captions and one seed can be the seed.
- **The thresholds were not fixed with the advisor before the 5,000-caption run.** The
  proposal asked for that. The values used in section 7 were proposed on 29 November,
  before any score of the run was read, and were not agreed in time. The margins of
  section 19 and the rules that sections 20 onwards quote from the paper plan of 4
  December were written before those runs and were proposals when the runs were read.
  The advisor agreed to them on 10 December 2026, after these pilots: they are now the
  [analysis plan](ANALYSIS_PLAN.md), with a margin of 0.1 PickScore points deciding,
  and the test that counts is the one on captions 5,000 to 9,999, which is still to run.
  The plan leaves the thresholds of 29 November as they were: proposed, not agreed. Its
  section "Added on 12 December 2026" holds the rules of the studies added since and
  reads rule 0.9a on the means read from COCO captions, the stricter reading.
- **The bias of sections 20 onwards is read from 16 prompts,** the development prompts,
  which are photos of textures and scenes and not COCO captions. The adapter without its
  bias needs the mean to be measured again on its own sampling path. Section 20's first
  table stops after three rounds, when two methods' means were still moving by 6% to 7%;
  the runs after it go on until a round moves the mean by less than 1% or 2%.
- **How much the adapter without its bias keeps depends on where the mean is read.** With
  the development prompts' means it is 0% to 12% of the gain on COCO captions, with means
  read from 64 COCO captions 2% to 19%, and in CLIP score up to 27% (section 20, the
  means read from COCO captions; 500 captions). The bias alone scores the same either
  way. Every other section that runs an adapter without its bias uses the development
  prompts' means, so its remainder may be understated by as much: by 12 points of the
  gain on PCM, 8 on TCD and 3 on Hyper-SD. In the December run every study that splits
  an adapter reads both means from COCO items 10,000 to 10,063, as section 20's second
  reading does ([analysis plan](ANALYSIS_PLAN.md)).
- **Only three LoRAs of another kind were split,** all of them styles, on 50 captions
  and one seed, and one of the three in a single run (section 24). The measure there is
  a shift of CLIP embeddings, not a rated quality. A subject LoRA or one trained for a
  preference score may split differently. What the split shows is a difference of
  degree: without its bias a style LoRA keeps 17% to 38% of its effect and a few-step
  adapter 3% to 12%. With the mean taken per image, one of the three style LoRAs is
  inside the few-step adapters' range and a second is under guidance. That few-step
  adapters are the only LoRAs that act as a bias is not supported; that they are the
  ones that do so most nearly is, on these three. The December run adds two subject
  LoRAs trained for it on the DreamBooth data set's dog and backpack (study 51) and 29
  unrelated public LoRAs, weights only (study 58); it ran from 14 to 19 December 2026,
  and its results are not in this document yet.
- **A sixth method was held back, the other five were not.** The tests were designed while
  looking at LCM-LoRA, TCD, PCM, Hyper-SD and Flash Diffusion. Only YOSO (section 21) was
  first opened after the tests were fixed.
- **FID is against 5,000 photos.** Section 7 at scale scores each seed against the 5,000
  real photos of its captions. Published numbers often use 30,000 images and other
  reference sets, so the FID values compare within the table. The 500-caption FID of the
  first table is biased upward and only its differences mean anything.
- **Function was tested on four base models, unevenly.** SD 1.5 (5,000 captions), SDXL
  (500), SD3 Medium (100) and FLUX.1-dev (100). The FLUX.1-dev test has little room: at 8
  steps the base model is 0.4 points below the adapters, so it decides nothing. The
  December run covers FLUX.1-dev by its weights only (study 58): one RTX 4090 cannot
  hold it for these tests.
- **Training uses one simple loss.** The longer runs have 2,000 training captions, 4
  epochs, three orders of the training captions and 500 evaluation captions. The teacher
  is still guided 20-step sampling of the base model. Learning rates come from a short
  search on the training loss, and that search changed one conclusion of the pilot
  (section 8); the longer runs changed it again, by 0.08 points.
- **The gradient direction was taken for four losses,** two of them with definitions of
  our own. The distribution-matching and adversarial losses of section 18 need a second
  network, and each was put in its starting state. This is not those methods' training.
- **Scale factors were chosen on the test prompts.** Finding 5 picks the best of 7 or 8
  factors on the same 16 prompts, which flatters it. Section 11 repeats the test with the
  factor chosen on the development prompts and the score taken on COCO captions.
- **One test was designed after seeing its data.** The start-token split of section 15
  was thought of after the first results on the same 100 captions. Nothing was fitted on
  those captions. Section 7 at scale repeats it on 4,900 other captions, with the same
  result.
- **Fine-tunes.** Section 16 has four SD 1.5 fine-tunes that differ from the base model (a
  fifth, Openjourney v4, is nearly the base model in the layers compared) and section 9
  has two SDXL fine-tunes, each with one seed. PickScore favours some of their styles, so
  scores compare within a model.
- **How far the methods agree depends on the reference.** Against random vectors and
  unrelated trained LoRAs (0.02 to 0.07) every pair is far above. Against directions
  that follow the base model's activations (0.16 to 0.21 on average) the pairs across
  method families are above only as a mean over layers, not layer by layer, and the
  rule written for that test failed (section 26). LCM-LoRA, TCD, PCM and Hyper-SD also
  change the same 278 layers at rank 64 and are consistency methods of one kind or
  another, so "independent methods" overstates how separate they are.
- **Shared training data is not ruled out.** The methods are independent in starting
  point, but all were trained from the same base model, possibly on overlapping images.
- **The baseline of sections 1 to 18 has no guidance.** "None" is the base model at 4
  steps without guidance, so an adapter's measured effect mixes step-skipping and built-in
  guidance, and nobody uses that setting. Section 19 adds the base model with guidance at
  the same number of steps, and section 22 its best setting among three solvers at 4, 8
  and 16 network evaluations. At 8 evaluations, twice the adapters' cost, their lead is
  0.69 to 1.29 points, not 2.7 to 3.6; at 16 the base model is level with two of them.
  The solvers are general-purpose ones at library settings; a solver built or tuned for
  very few steps was not run.
- **A share depends on what it divides by.** Every share in this document is of the gain
  over the base model run with the method's own sampler. The analysis plan names the
  base model at 4 DDIM steps as the one reference. For PCM and Hyper-SD the two are the
  same. For LCM-LoRA, TCD and Flash Diffusion they are not: in section 20's reading with
  COCO means, the adapter without its bias keeps 2%, 8% and 2% by the own sampler and
  −32%, −7% and −29% by the DDIM base, where a negative share means a score below that
  base; the bias alone keeps 99%, 98% and 95% against 99%, 97% and 93%. Differences in
  PickScore points do not depend on this. Which of the two a rule reads is to be settled
  before the held-out captions are used (analysis plan, section of 14 December).
- **Two removals of a mean are two things.** Section 20 puts in the mean measured with
  the adapter running and takes out the mean measured again on the changed path. The two
  vectors differ by 43% to 66% of the bias's size. With the first one taken out instead
  (development prompts' means, 200 captions) the adapter keeps 6%, 7%, 12%, −42% and
  −8%. The December run reads that arm with COCO means as well.

## Setup

| Adapter | Source | Method family | Layers | Rank | Sampler used |
|---|---|---|---:|---:|---|
| LCM-LoRA | `latent-consistency/lcm-lora-sdv1-5` | Consistency | 278 | 64 | LCM |
| TCD | `h1t/TCD-SD15-LoRA` | Trajectory consistency | 278 | 64 | TCD |
| PCM (4-step) | `wangfuyun/PCM_Weights` | Phased consistency, adversarial | 278 | 64 | DDIM, trailing |
| PCM (LCM-like) | `wangfuyun/PCM_Weights` | Phased consistency, adversarial | 278 | 64 | weights only |
| Hyper-SD 1, 2, 4, 8-step | `ByteDance/Hyper-SD` | Segmented consistency, adversarial, preference | 278 | 64 | DDIM, trailing (4-step) |
| Flash Diffusion | `jasperai/flash-sd` | Distribution matching, adversarial | 128 | 128 | LCM |
| Style: Monet A | `neonforestmist/sd15-monet-lora` | Style (control) | 192 | 32 | weights; in section 24 DDIM at 25 steps, with guidance 7.5 and without, and LCM at 4 steps on top of LCM-LoRA |
| Style: Monet B | `J-YOON/lora-monet-sd1.5` | Style (control) | 192 | 8 | weights; in section 24 LCM at 4 steps on top of LCM-LoRA |
| Style: pixel art | `artificialguybr/pixelartredmond-1-5v-pixel-art-loras-for-sd-1-5` | Style (control) | 192 | 32 | weights; in section 24 as Monet A |

Flash Diffusion and the style adapters change attention layers only, so comparisons with
them cover those layers. Exact file names and revisions are in
`scripts/study/adapters.py`.

**Sampling.** 4 steps, no guidance, 16 prompts from the development split, one seed.

**Measures.**

- **Recovery:** 1 minus the LPIPS distance to the full adapter's same-seed image, divided
  by the distance of the base model with no adapter. 1 means identical to the full
  adapter, 0 means no better than no adapter.
- **CLIP:** similarity between the image and its prompt.
- **Agreement:** absolute cosine between two adapters' top output directions in a layer,
  averaged over shared layers and weighted by energy.

## 1. Each adapter is one direction per layer

| Adapter | Energy in top direction | Energy in decoder | Energy in time layers | Size of change |
|---|---:|---:|---:|---:|
| LCM-LoRA | 94% | 82% | 1% | 1.8 |
| TCD | 98% | 89% | 1% | 2.7 |
| PCM (4-step) | 97% | 94% | 19% | 5.6 |
| PCM (LCM-like) | 98% | 93% | 1% | 5.9 |
| Hyper-SD 1-step | 96% | 87% | 2% | 9.0 |
| Hyper-SD 2-step | 96% | 82% | 2% | 7.2 |
| Hyper-SD 4-step | 96% | 81% | 2% | 6.8 |
| Hyper-SD 8-step | 95% | 80% | 2% | 6.5 |
| Flash Diffusion | 93% | 93% | none | 7.1 |
| Style adapters (3) | 90% to 95% | 62% to 65% | none | 14 to 47 |

"Size of change" is the Frobenius norm of the whole adapter.

Function, per method, with its own sampler:

| Host adapter | CLIP: no adapter | Top direction only | All but the top direction | Random direction | Full adapter |
|---|---:|---|---|---|---:|
| LCM-LoRA | 0.218 | 0.87 / 0.321 | 0.01 / 0.217 | 0.00 / 0.219 | 0.320 |
| TCD | 0.260 | 0.93 / 0.328 | 0.03 / 0.263 | 0.00 / 0.260 | 0.330 |
| PCM | 0.272 | 0.83 / 0.325 | 0.11 / 0.286 | 0.01 / 0.272 | 0.322 |
| Hyper-SD 4-step | 0.272 | 0.62 / 0.316 | 0.10 / 0.292 | 0.00 / 0.273 | 0.322 |
| Flash Diffusion | 0.218 | 0.79 / 0.337 | 0.01 / 0.219 | 0.00 / 0.219 | 0.335 |

Cells with two numbers are recovery / CLIP.

- **The decoder holds most of the energy in every adapter,** 80% to 94%. The ablation
  below, measured by recovery, was run only on LCM-LoRA. Section 10 repeats it on four
  methods with PickScore.
- **PCM is the exception on time layers,** with 19% of its energy there.
- **Hyper-SD is the weakest case for rank 1.** Its top direction keeps prompt alignment
  but only 0.62 of the image.
- **Style adapters are also concentrated,** so concentration alone does not mark an
  adapter as an acceleration adapter. Agreement does.

For reference, the base model scores 0.336 on CLIP at 50 steps with guidance and 0.321 at
4 steps with guidance.

**Location, LCM-LoRA only** (pilot of 10 November). Recovery when one part is kept alone
and when it is removed:

| Part kept alone | Recovery | | Layer type | Energy share | Kept alone | Removed |
|---|---:|---|---|---:|---:|---:|
| Decoder (up) blocks | 0.75 | | ResNet convolutions | 40% | 0.15 | 0.39 |
| Encoder (down) blocks | 0.01 | | Feed-forward | 38% | 0.04 | 0.59 |
| Middle block | 0.00 | | Attention projections | 7% | 0.04 | 0.76 |
| | | | Self-attention | 7% | 0.02 | 0.82 |
| | | | Cross-attention | 6% | 0.02 | 0.75 |
| | | | Time-embedding projections | 1% | 0.00 | 0.94 |

No single layer type is enough alone; the decoder alone is most of it.

## 2. Independent methods agree on the direction

![Pairwise agreement of top output directions between twelve adapters](../results/study/s1_agreement.png)

| Pairs compared | Output-side agreement | Input-side agreement | Cosine of whole changes |
|---|---:|---:|---:|
| Two independent acceleration methods (10 pairs) | 0.29 to 0.76 | 0.33 to 0.69 | +0.13 to +0.48 |
| Hyper-SD at different step counts (6 pairs) | 0.85 to 0.99 | 0.93 to 1.00 | +0.80 to +0.99 |
| Acceleration against style (15 pairs) | 0.02 to 0.07 | 0.09 to 0.30 | -0.00 to +0.01 |
| Style against style (3 pairs) | 0.02 to 0.03 | 0.14 to 0.43 | -0.00 to +0.01 |
| Random directions | 0.02 to 0.03 | | 0 |
| Same pair, layers of equal shape mismatched | 0.02 to 0.04 | | |

The independent methods are LCM-LoRA, TCD, PCM, Hyper-SD 4-step and Flash Diffusion. The
last column is the layers' cosines weighted by the sizes of the two changes in each layer
(the summed inner products over the summed products of the layers' norms). It is not the
cosine of the two changes laid out as one long vector, which divides by the two whole
norms and is never larger; that one was not computed.

- **The closest pair is LCM-LoRA and TCD** (0.76), both consistency methods. **The
  furthest is Hyper-SD and Flash Diffusion** (0.29). Agreement falls as the training
  objectives differ more, and stays more than ten times the random value. Section 26
  holds it against directions that follow the activations, a harder reference.
- **The sign agrees too.** In 90% to 100% of layers, two acceleration adapters push in
  the same direction and not the opposite one. For pairs involving a style adapter it is
  38% to 64%, around chance.
- **Agreement is even across the network.** For LCM-LoRA and TCD it is 0.72 to 0.78 in
  every block group and 0.72 to 0.86 in every layer type.
- **The input side is partly generic.** Style adapters agree with everything at 0.09 to
  0.43 on the input side. All adapters seem to read from similar input directions; only
  acceleration adapters write to similar output directions.
- **Two Monet adapters do not agree** (0.03), although they learned the same style.

### Not inherited from a shared starting point

LoRA training starts from a random input-side matrix, and training barely moves the weak
directions. If two adapters shared a starting matrix, their weak input directions would
span the same subspace.

| Pairs | Overlap of weak input subspaces | Value for unrelated subspaces |
|---|---:|---:|
| Different methods (all 29 pairs) | 0.069 (0.198 with Flash) | 0.069 (0.197 with Flash) |
| Hyper-SD step counts | 0.98 to 1.00 | 0.069 |
| PCM versions | 0.96 | 0.069 |

Different methods match the unrelated value to three decimals. The Hyper-SD family and
the two PCM adapters do share a starting point, so they are same-method references, not
independent evidence.

### New directions, not the base model's own

The top directions lie mostly outside the base weight's dominant directions. Their share
in the strongest tenth of the base weight's singular directions is 0.14 to 0.19 on the
output side, where an unrelated direction would give 0.10. Their largest cosine with any
single base direction is 0.15 to 0.18. They are "intruder" directions in the sense of
Shuttleworth et al., and they still agree across methods.

## 3. Borrowed directions work once re-scaled

**Swap at the host's strength.** Each host's top direction is replaced, layer by layer,
with another method's. "Consensus" is the direction the other four methods agree on.
Cells are recovery / CLIP.

| Host | No adapter | From LCM | From TCD | From PCM | From Hyper-SD | From Flash | Consensus | Own |
|---|---:|---|---|---|---|---|---|---|
| LCM-LoRA | 0.218 | | 0.37 / 0.292 | 0.11 / 0.257 | 0.09 / 0.249 | 0.01 / 0.220 | 0.35 / 0.296 | 0.87 / 0.321 |
| TCD | 0.260 | 0.40 / 0.299 | | 0.37 / 0.324 | 0.31 / 0.319 | 0.09 / 0.274 | 0.60 / 0.326 | 0.93 / 0.328 |
| PCM | 0.272 | 0.17 / 0.263 | 0.31 / 0.286 | | 0.47 / 0.310 | 0.19 / 0.306 | 0.27 / 0.279 | 0.83 / 0.325 |
| Hyper-SD 4-step | 0.272 | 0.18 / 0.261 | 0.34 / 0.304 | 0.42 / 0.323 | | 0.14 / 0.306 | 0.30 / 0.296 | 0.62 / 0.316 |
| Flash Diffusion | 0.218 | 0.15 / 0.238 | 0.16 / 0.279 | 0.17 / 0.288 | 0.10 / 0.245 | | 0.14 / 0.266 | 0.79 / 0.337 |

A straight swap transfers only part of the effect. The images show why: they move the
right way, toward sharp and on-prompt, but by the wrong amount, over-contrasted or soft.

![TCD host. Columns: no adapter, random direction, all but the top direction, top direction, consensus, from LCM, from PCM, from Hyper-SD, from Flash, full adapter](../results/study/s2_function_tcd.png)

*TCD as host. Columns: no adapter, random direction, all but the top direction, top
direction, consensus of the other methods, direction from LCM, from PCM, from Hyper-SD,
from Flash, full adapter.*

**With one global scale factor.** The consensus direction is installed at the host's
per-layer strength times one number.

| Host | Full adapter CLIP | Best CLIP with consensus | At factor | Best recovery | At factor |
|---|---:|---:|---:|---:|---:|
| LCM-LoRA | 0.320 | 0.309 | 1.4 | 0.51 | 1.4 |
| TCD | 0.330 | 0.330 | 0.5 | 0.71 | 0.85 |
| PCM | 0.322 | 0.329 | 0.25 | 0.51 | 0.25 |
| Hyper-SD 4-step | 0.322 | 0.333 | 0.25 | 0.52 | 0.35 |

A random direction gives no recovery at any factor tried. So a direction built only from
*other* methods, plus one number, restores prompt alignment on three of four hosts and
comes within 0.011 on LCM-LoRA. Recovery of 0.5 to 0.7 means the images are sharp and
on-prompt but not the host's images. The factor was chosen on the same 16 prompts.

## 4. What the direction does

### Nearly a constant per layer

A rank-1 change adds `s · u · (v · x)` to a layer's output. If the coefficient `v · x`
hardly varies, this is a constant vector. Its per-step mean explains 72% to 90% of its
mean square (87% to 90% for the four adapters that change every layer type).

The coefficient was then replaced, in steps, by something simpler. Constants were
estimated on 8 prompts. Cells are recovery / CLIP on all 16 prompts.

| Host | Top direction (rank 1) | Coefficient averaged over positions | One constant per layer and step | One constant per layer | Full adapter CLIP |
|---|---|---|---|---|---:|
| LCM-LoRA | 0.87 / 0.321 | 0.71 / 0.312 | 0.67 / 0.310 | 0.57 / 0.317 | 0.320 |
| TCD | 0.93 / 0.328 | 0.85 / 0.323 | 0.86 / 0.320 | 0.63 / 0.330 | 0.330 |
| PCM | 0.83 / 0.325 | 0.77 / 0.323 | 0.78 / 0.325 | 0.53 / 0.325 | 0.322 |
| Hyper-SD 4-step | 0.62 / 0.316 | 0.54 / 0.313 | 0.55 / 0.308 | 0.47 / 0.319 | 0.322 |
| Flash Diffusion | 0.79 / 0.337 | 0.27 / 0.283 | 0.58 / 0.317 | 0.57 / 0.313 | 0.335 |

![TCD host. Columns: no adapter, one constant per layer, one constant per layer and step, coefficient averaged over positions, top direction, full adapter](../results/study/s3_mechanism_tcd.png)

*TCD as host. Columns: no adapter, one constant per layer, one constant per layer and
step, coefficient averaged over positions, top direction, full adapter.*

- **A fixed vector per layer gives sharp, on-prompt images.** It ignores the prompt, the
  position in the image and the step. Prompt alignment is within 0.003 of the full
  adapter for four methods and 0.022 lower for Flash Diffusion.
- **It generalises across prompts.** On the 8 prompts not used to estimate the
  constants, recovery is within 0.02 of the value on all 16.
- **The step matters for closeness.** One constant per layer and step recovers 0.55 to
  0.86 of the full adapter's image; a single constant recovers 0.47 to 0.63.
- **One odd result.** For Flash Diffusion, averaging the coefficient over positions does
  worse than a constant. Section 15 traces it to the averages being computed while
  sampling: recorded from a clean run and played back, they do better than the constant.

This alone is not a way to get few-step sampling without distillation: the vectors and
constants were read out of trained adapters. Sections 8 and 12 train the strengths and take
the direction from the base model.

### Partly built-in guidance

On each adapter's own sampling path, the change it makes to the network output was
compared with the base model's guidance direction (prompted minus unprompted output).

| Host | Cosine with guidance, steps 1 to 4 | Same, with another prompt's guidance (step 1) | Share explained by guidance and rescaling, steps 1 to 4 |
|---|---|---:|---|
| LCM-LoRA | 0.43, 0.24, 0.22, 0.13 | 0.05 | 0.47, 0.37, 0.38, 0.33 |
| TCD | 0.50, 0.26, 0.11, 0.12 | 0.08 | 0.42, 0.29, 0.29, 0.34 |
| PCM | 0.61, 0.39, 0.20, 0.11 | 0.12 | 0.40, 0.20, 0.19, 0.47 |
| Hyper-SD 4-step | 0.45, 0.16, 0.18, 0.18 | 0.07 | 0.25, 0.08, 0.09, 0.16 |
| Flash Diffusion | 0.20, 0.17, 0.12, 0.10 | 0.05 | 0.61, 0.60, 0.54, 0.47 |

- **At the first step the adapters act like guidance for the right prompt.** Cosines of
  0.20 to 0.61, against 0.05 to 0.12 for another prompt's guidance.
- **Later steps are something else.** The cosine falls to 0.10 to 0.18 by the last step.
- **Guidance plus a rescaling of the prediction explains under half** of the effect for
  the four adapters that change every layer type, and about half for Flash Diffusion.

## 5. Other base models

Weights only, no image generation. Same measures as sections 1 and 2. The transformer
adapters store no LoRA alpha and are read at scale 1, which leaves directions and energy
shares unchanged.

![Agreement on four base models](../results/study/s8_models.png)

| Base model | Independent methods | Pairs | Agreement (range, mean) | Largest control |
|---|---|---:|---|---:|
| SD 1.5 | LCM, TCD, PCM, Hyper-SD, Flash | 10 | 0.29 to 0.76, 0.47 | 0.07 |
| SDXL | LCM, TCD, PCM, Hyper-SD, DMD2, Lightning, Flash, TDD | 28 | 0.14 to 0.68, 0.36 | 0.10 |
| SD3 Medium | Hyper-SD, PCM, Flash | 3 | 0.15 to 0.30, 0.25 | 0.013 |
| FLUX.1-dev | Hyper-SD, Turbo-Alpha, TDD | 3 | 0.20 to 0.49, 0.32 | 0.023 |

- **Controls.** SDXL: three style adapters (acceleration against style 0.02 to 0.10,
  style against style 0.03 to 0.05), random directions and mismatched layers of equal
  shape (0.01 to 0.05). SD3 and FLUX: random directions and mismatched layers only; no
  style adapters were included.
- **Concentration.** Top-direction energy is 0.90 to 0.98 for seven of eight SDXL methods
  (Flash 0.82), 0.84 to 0.99 on SD3, and 0.91 to 0.95 on FLUX except Turbo-Alpha at 0.37.
  SDXL style adapters: 0.82, 0.11 and 0.48.
- **Starting point.** For every independent pair the overlap of the weak input directions
  equals that of unrelated subspaces. Same-family pairs differ: Hyper-FLUX 8-step and
  16-step overlap at 0.97.
- **Same family.** Agreement is higher within a release family, for example Hyper-SDXL
  4-step against 8-step 0.995 and against 1-step 0.64, Lightning 4-step against 2-step
  0.83, TDD with and without the adversarial loss 0.89.
- **Highest and lowest SDXL pairs.** TCD and TDD 0.68; Lightning and Flash 0.14.

## 6. Fully fine-tuned few-step models

A LoRA can only make a low-rank change. Three fully fine-tuned SD 1.5-family students
were compared with their own base model on the 278 layers the adapters touch.

| Student | Method | Top-direction energy | Share of rank for 90% energy | Agreement with acceleration adapters | With style adapters |
|---|---|---:|---:|---|---|
| DMD2 (1 step) | distribution matching, adversarial | 0.071 | 0.22 | 0.16 to 0.38 | 0.02 to 0.04 |
| LCM DreamShaper v7 | consistency, DreamShaper 7 base | 0.137 | 0.19 | 0.16 to 0.34 | 0.02 to 0.04 |
| 2-Rectified Flow | reflow | 0.040 | 0.33 | 0.12 to 0.14 | 0.02 to 0.04 |

- **The full change is not rank 1.** Concentration in one direction comes from the LoRA
  form, or from what LoRA training keeps, not from few-step training as such.
- **The direction is still there.** The top direction of each full change agrees with
  the adapters' top direction well above the controls, although at most 0.7% of the full
  change's energy lies along it.
- **Students agree with each other less:** DMD2 and LCM 0.23, DMD2 and reflow 0.13,
  reflow and LCM 0.09.
- **Rectified flow is the weakest match**, which fits its different training target
  (straight paths, not consistency or distribution matching).

## 7. Image quality on COCO captions

500 captions from MS-COCO 2014 val, one seed each, 512 px, 4 steps without guidance.
PickScore is a learned human-preference score (higher is better). CMMD is the CLIP-MMD
distance to the real COCO photos, FID and KID (times 1000) are clean-fid against the same
photos (all lower is better). FID is biased upward at 500 images, so only differences
between rows mean anything. PickScore differences are against the same method's full
adapter, with paired bootstrap 95% intervals.

| Arm | CLIP | PickScore | CMMD | FID | KID |
|---|---:|---:|---:|---:|---:|
| Real COCO photos | 0.303 | 21.26 | | | |
| Base model, 25 steps, guidance 7.5 | 0.315 | 21.55 | 0.48 | 97.1 | 3.5 |
| Base model, 4 steps, guidance 7.5 | 0.308 | 20.43 | 0.87 | 110.4 | 8.5 |
| Base model, 4 steps, no adapter, DDIM | 0.249 | 18.71 | 2.39 | 190.2 | 73.5 |
| Base model, 4 steps, no adapter, LCM sampler | 0.204 | 17.85 | 3.59 | 260.6 | 145.2 |
| Base model, 4 steps, no adapter, TCD sampler | 0.236 | 18.28 | 2.83 | 208.1 | 85.2 |

| Method | Version | CLIP | PickScore | CMMD | FID | KID | PickScore minus full | Wins against full |
|---|---|---:|---:|---:|---:|---:|---|---:|
| LCM | full | 0.305 | 21.21 | 0.51 | 105.2 | 7.6 | | |
| | rank 1 | 0.305 | 21.19 | 0.51 | 105.6 | 7.6 | -0.02 [-0.05, +0.02] | 0.50 |
| | constant per layer and step | 0.301 | 21.01 | 0.50 | 105.8 | 7.7 | -0.20 [-0.26, -0.15] | 0.38 |
| | constant per layer | 0.302 | 21.06 | 0.44 | 102.0 | 4.8 | -0.15 [-0.22, -0.07] | 0.45 |
| TCD | full | 0.308 | 21.32 | 0.44 | 98.6 | 4.6 | | |
| | rank 1 | 0.308 | 21.30 | 0.44 | 99.4 | 5.0 | -0.02 [-0.05, +0.00] | 0.47 |
| | constant per layer and step | 0.306 | 21.21 | 0.42 | 99.7 | 5.3 | -0.11 [-0.15, -0.07] | 0.43 |
| | constant per layer | 0.304 | 21.28 | 0.39 | 98.1 | 2.7 | -0.04 [-0.10, +0.02] | 0.49 |
| PCM | full | 0.304 | 21.49 | 0.47 | 102.0 | 8.1 | | |
| | rank 1 | 0.306 | 21.52 | 0.46 | 99.9 | 6.6 | +0.03 [-0.01, +0.07] | 0.56 |
| | constant per layer and step | 0.303 | 21.40 | 0.46 | 100.2 | 6.9 | -0.09 [-0.13, -0.04] | 0.44 |
| | constant per layer | 0.304 | 21.47 | 0.42 | 97.4 | 4.4 | -0.01 [-0.08, +0.05] | 0.53 |
| Hyper-SD | full | 0.314 | 21.79 | 0.69 | 101.7 | 6.2 | | |
| | rank 1 | 0.311 | 21.74 | 0.66 | 102.7 | 7.5 | -0.05 [-0.09, -0.01] | 0.47 |
| | constant per layer and step | 0.307 | 21.61 | 0.66 | 104.1 | 8.4 | -0.17 [-0.22, -0.12] | 0.40 |
| | constant per layer | 0.311 | 21.74 | 0.60 | 101.5 | 6.7 | -0.05 [-0.10, +0.01] | 0.49 |
| Flash | full | 0.310 | 21.50 | 0.52 | 96.2 | 2.0 | | |
| | rank 1 | 0.310 | 21.30 | 0.48 | 96.6 | 1.7 | -0.20 [-0.24, -0.16] | 0.33 |
| | constant per layer and step | 0.302 | 20.95 | 0.53 | 97.2 | 1.7 | -0.55 [-0.60, -0.49] | 0.17 |
| | constant per layer | 0.300 | 20.79 | 0.62 | 99.8 | 2.2 | -0.71 [-0.78, -0.65] | 0.15 |

- **PickScore separates what CLIP could not.** The guided base model at 4 steps matches
  the adapters on CLIP but is 0.8 to 1.4 points lower on PickScore.
- **Rank 1 costs at most 0.05 PickScore points on four methods** (0.20 on Flash), with FID
  and CMMD unchanged.
- **One constant per layer costs 0.01 to 0.15 points on four methods.** Two of the four
  intervals include zero. The gap to the base model without an adapter is 2.8 to 3.4
  points, so the constant keeps 95% or more of the adapter's gain. Its FID, KID and CMMD
  are equal to or lower than the full adapter's on those four methods.
- **One constant for all steps is no worse than one per step.** The per-step version was
  expected to be the closer copy and it is, on LPIPS to the full adapter's image (0.20 to
  0.40 against 0.41 to 0.51), but it scores slightly lower on PickScore.
- **The constant versions give different images of similar quality.** LPIPS to the full
  adapter's image is 0.4 to 0.5, so "within 0.15 points" is a statement about quality, not
  about reproducing the same picture.
- **Flash Diffusion loses 0.55 to 0.71 points with constants.** Its adapter covers attention
  layers only, and over half of it is in the layers that read the prompt's tokens, where
  one constant is the wrong summary (section 15). Its FID stays within 4 points.
- The constants were fitted on the 16 development prompts, none of which is a COCO caption.

### At 5,000 captions and three seeds

Run on 29 and 30 November on a rented machine with two RTX 4090 cards. The same arms on
5,000 COCO captions (the 500 above are the first 500 of them) with three seeds per
caption; the arm with one constant per layer and step has one seed. Section 15's arm with
two constants in the layers that read the prompt is added. Each seed is scored on its own,
with FID and KID against the 5,000 real photos of the same captions, and the tables give
the mean over the seeds with the lowest and the highest seed. PickScore differences are
averaged over the seeds per caption, with a paired bootstrap over the captions. On the
first 100 captions the machine reproduces the laptop: over the 30 arms the mean PickScore
differs by at most 0.006.

| Arm | CLIP | PickScore | CMMD | FID | KID |
|---|---:|---:|---:|---:|---:|
| Real COCO photos | 0.303 | 21.21 | | | |
| Base model, 25 steps, guidance 7.5 | 0.313 | 21.51 | 0.52 | 23.9 | 4.8 |
| Base model, 4 steps, guidance 7.5 | 0.307 | 20.42 | 0.89 | 33.9 | 8.8 |
| Base model, 4 steps, no adapter, DDIM | 0.249 | 18.71 | 2.43 | 110.7 | 74.8 |
| Base model, 4 steps, no adapter, LCM sampler | 0.203 | 17.85 | 3.59 | 207.7 | 146.3 |
| Base model, 4 steps, no adapter, TCD sampler | 0.234 | 18.28 | 2.84 | 134.7 | 87.2 |

| Method | Version | Seeds | PickScore | FID | PickScore minus full | FID minus full | Gain kept | Wins against full |
|---|---|---:|---:|---:|---|---|---:|---:|
| LCM | full | 3 | 21.13 | 33.0 (32.7 to 33.1) | | | | |
| | rank 1 | 3 | 21.12 | 32.4 (32.2 to 32.7) | -0.01 [-0.01, +0.00] | -0.6 (-0.8 to -0.4) | 100% | 0.49 |
| | constant per layer and step | 1 | 20.92 | 33.4 | -0.21 [-0.23, -0.19] | +0.8 | 94% | 0.38 |
| | constant per layer | 3 | 21.01 | 27.2 (27.1 to 27.2) | -0.12 [-0.13, -0.10] | -5.8 (-5.9 to -5.5) | 96% | 0.47 |
| | two constants | 3 | 21.29 | 27.1 (27.0 to 27.2) | +0.17 [+0.15, +0.18] | -5.9 (-6.1 to -5.7) | 105% | 0.61 |
| TCD | full | 3 | 21.26 | 26.0 (25.9 to 26.0) | | | | |
| | rank 1 | 3 | 21.25 | 26.2 (26.0 to 26.3) | -0.02 [-0.02, -0.01] | +0.2 (+0.1 to +0.3) | 99% | 0.47 |
| | constant per layer and step | 1 | 21.20 | 26.8 | -0.07 [-0.08, -0.06] | +0.7 | 98% | 0.44 |
| | constant per layer | 3 | 21.28 | 22.1 (22.0 to 22.1) | +0.01 [-0.00, +0.02] | -3.9 (-3.9 to -3.8) | 100% | 0.53 |
| | two constants | 3 | 21.37 | 22.6 (22.5 to 22.7) | +0.11 [+0.10, +0.12] | -3.4 (-3.4 to -3.3) | 104% | 0.59 |
| PCM | full | 3 | 21.41 | 30.7 (30.5 to 30.9) | | | | |
| | rank 1 | 3 | 21.44 | 29.1 (28.7 to 29.4) | +0.03 [+0.03, +0.04] | -1.7 (-1.8 to -1.4) | 101% | 0.55 |
| | constant per layer and step | 1 | 21.35 | 29.0 | -0.07 [-0.08, -0.05] | -1.5 | 98% | 0.46 |
| | constant per layer | 3 | 21.43 | 25.1 (24.8 to 25.3) | +0.02 [+0.01, +0.03] | -5.6 (-5.7 to -5.5) | 101% | 0.54 |
| | two constants | 3 | 21.54 | 25.5 (25.2 to 25.7) | +0.13 [+0.12, +0.14] | -5.2 (-5.3 to -5.2) | 105% | 0.61 |
| Hyper-SD | full | 3 | 21.71 | 31.5 (31.4 to 31.6) | | | | |
| | rank 1 | 3 | 21.67 | 33.4 (33.3 to 33.8) | -0.04 [-0.05, -0.04] | +2.0 (+1.8 to +2.2) | 99% | 0.46 |
| | constant per layer and step | 1 | 21.56 | 34.4 | -0.16 [-0.18, -0.14] | +3.0 | 95% | 0.39 |
| | constant per layer | 3 | 21.69 | 31.0 (30.8 to 31.1) | -0.03 [-0.04, -0.01] | -0.5 (-0.7 to -0.4) | 99% | 0.49 |
| | two constants | 3 | 21.77 | 30.5 (30.5 to 30.6) | +0.05 [+0.04, +0.06] | -1.0 (-1.0 to -0.9) | 102% | 0.55 |
| Flash | full | 3 | 21.45 | 21.0 (20.9 to 21.1) | | | | |
| | rank 1 | 3 | 21.26 | 20.8 (20.7 to 20.9) | -0.20 [-0.20, -0.19] | -0.2 (-0.2 to -0.2) | 95% | 0.31 |
| | constant per layer and step | 1 | 20.88 | 21.9 | -0.57 [-0.59, -0.55] | +0.8 | 84% | 0.18 |
| | constant per layer | 3 | 20.73 | 22.0 (21.8 to 22.1) | -0.72 [-0.74, -0.71] | +1.0 (+0.8 to +1.2) | 80% | 0.16 |
| | two constants | 3 | 21.06 | 20.3 (20.3 to 20.3) | -0.39 [-0.40, -0.38] | -0.7 (-0.8 to -0.6) | 89% | 0.26 |

"Gain kept" is the share of the full adapter's PickScore gain over the base model with the
same sampler and no adapter. Over the three seeds an arm's mean PickScore moves by at most
0.03 points and its FID by at most 0.6.

**The two constants on fresh captions.** Section 15 designed the two-constant version on
the first 100 of these captions. On the other 4,900 (PickScore, three seeds):

| Method | One constant minus full | Two constants minus full | Two minus one | Gain kept: one, two |
|---|---|---|---|---|
| LCM | -0.12 [-0.13, -0.10] | +0.17 [+0.15, +0.18] | +0.29 [+0.28, +0.30] | 96%, 105% |
| TCD | +0.01 [-0.00, +0.02] | +0.11 [+0.10, +0.12] | +0.10 [+0.09, +0.11] | 100%, 104% |
| PCM | +0.02 [+0.01, +0.03] | +0.13 [+0.12, +0.14] | +0.11 [+0.10, +0.12] | 101%, 105% |
| Hyper-SD | -0.03 [-0.04, -0.01] | +0.05 [+0.04, +0.06] | +0.08 [+0.07, +0.09] | 99%, 102% |
| Flash | -0.72 [-0.74, -0.71] | -0.39 [-0.41, -0.38] | +0.33 [+0.32, +0.34] | 80%, 89% |

**Against the thresholds.** The proposal left the numeric thresholds for this run to be
agreed with the advisor before it. That did not happen in time. The values used here were
proposed on 29 November, before any score of this run was read, and stay proposals, not
agreed: a reduced form holds if it keeps at least 90% of the full adapter's PickScore
gain and raises FID by at most 2 points. The [analysis plan](ANALYSIS_PLAN.md) of 10
December 2026 does not make them agreed after the fact; it fixes how the tests are read
from the December run on.

- **Rank 1 holds on four methods and sits on the limit for Hyper-SD.** It keeps 95% to
  101% of the gain on all five. FID moves by -1.7 to +0.2 points on four methods. On
  Hyper-SD it rises by 1.96 points on average (1.81, 1.90 and 2.16 in the three seeds).
- **One constant per layer holds on four methods and fails on Flash Diffusion.** It keeps
  96% to 101% of the gain on LCM, TCD, PCM and Hyper-SD, with FID lower than the full
  adapter's by 0.5 to 5.8 points. On Flash Diffusion it keeps 80%, with FID 1.0 higher.
- **Two constants hold on four methods and fall just short on Flash Diffusion.** 102% to
  105% of the gain on four methods, on the fresh captions too. On Flash Diffusion 89%,
  with FID 0.7 lower than the full adapter's.
- **The differences of the 500-caption table repeat.** The same signs and nearly the same
  sizes, with intervals about a fifth as wide: rank 1 costs at most 0.04 points on four
  methods and 0.20 on Flash Diffusion; one constant costs 0.12 on LCM, 0.03 on Hyper-SD
  and 0.72 on Flash Diffusion, and nothing on TCD and PCM.
- **With constants, FID is lower than with the full adapter on LCM, TCD and PCM,** by 3.9
  to 5.8 points, and CMMD and KID move the same way. TCD with constants (22.1 and 22.6) and
  Flash Diffusion in every version (20.3 to 22.0) are below the base model's 25 guided
  steps (23.9). Why the constant lowers FID was not tested.
- **One constant for all steps is again no worse than one per step,** except on Flash
  Diffusion. On LCM, TCD, PCM and Hyper-SD the per-step version scores 0.08 to 0.13 points
  lower on PickScore and 3.4 to 6.3 points higher on FID (seed 0). On Flash Diffusion it
  is 0.16 points higher on PickScore, with the same FID.
- **Limits.** One base model. FID is against 5,000 photos; published numbers often use
  30,000 images and other reference sets, so compare within the table. The constants were
  fitted on the 16 development prompts, none of which is a COCO caption.

## 8. Training only a strength per layer (pilot)

The base model is frozen. The teacher is the base model with 20 guided DDIM steps. The
student takes 4 DDIM steps without guidance and is trained to land on the teacher's state
at each next step. 200 COCO captions, 2 epochs unless stated, about 16 minutes per variant. Scored on 100
held-out captions with the seeds of section 7.

The first runs used learning rates fixed in advance. On 24 November the main variants were
trained again with the learning rate searched: of a short list in steps of 1, 3, 10, the
value with the lowest training loss after one pass over the first 100 training captions.
Every chosen value lies inside the range tried.

| What is trained | Trained numbers | Learning rate | Loss, first to last 50 | CLIP | PickScore | CMMD |
|---|---:|---|---|---:|---:|---:|
| Nothing (same sampler) | 0 | | | 0.250 | 18.77 | 2.39 |
| Strength per layer and step, shared direction | 1,112 | 0.03, fixed | 0.0058 to 0.0050 | 0.307 | 20.90 | 0.62 |
| | | 0.01, searched | 0.0063 to 0.0048 | 0.308 | 21.08 | 0.53 |
| Strength per layer and step, random direction | 1,112 | 0.03, fixed | 0.0092 to 0.0067 | 0.275 | 19.76 | 1.74 |
| | | 0.1, searched | 0.0086 to 0.0069 | 0.277 | 19.70 | 1.78 |
| Free vector per layer and step, Adam | 1,262,080 | 0.001, fixed | 0.0072 to 0.0059 | 0.295 | 20.51 | 1.14 |
| | | 0.0003, searched | 0.0068 to 0.0046 | 0.306 | 20.97 | 0.70 |
| Free vector, Adam with one scale per layer and step | 1,262,080 | 0.0001, searched | 0.0075 to 0.0045 | 0.307 | 21.03 | 0.63 |
| Free vector, plain gradient descent | 1,262,080 | 10, searched | 0.0075 to 0.0054 | 0.302 | 20.69 | 0.86 |
| Strength per layer and step, shared direction, 8 epochs | 1,112 | 0.03, fixed | 0.0058 to 0.0053 | 0.311 | 21.14 | 0.54 |
| Free vector per layer and step, Adam, 8 epochs | 1,262,080 | 0.001, fixed | 0.0072 to 0.0043 | 0.301 | 20.78 | 0.70 |
| Scale per layer on the shared rank-1 change | 278 | 0.03, fixed | 0.0064 to 0.0057 | 0.307 | 21.12 | 0.55 |
| For reference: public adapters, full | 67 million (LCM-LoRA) | | | 0.305 to 0.317 | 21.29 to 21.92 | 0.46 to 0.70 |

- **The direction carries most of the work.** With the shared direction given, about a
  thousand numbers bring 4-step sampling to 0.2 to 0.8 PickScore points below the public
  adapters. The same budget on a random direction gets 40% as far (0.93 of 2.31 points).
- **1,112 strengths match 1.26 million free numbers; they do not beat them.** With the
  learning rates searched, the strengths score 21.08 and the free vector 20.97 with Adam
  (difference +0.11 [-0.02, +0.24]) and 21.03 with one scale per layer and step (+0.05
  [-0.06, +0.16]). The fixed-rate rows (20.90 against 20.51) were first read as the
  direction beating the free vector. Most of that gap was the free vector's learning rate:
  0.001 is three times the searched value and costs it 0.46 points [0.34, 0.59]. The
  strengths gain 0.19 [0.10, 0.28] from the search, the random direction nothing.
- **The 8-epoch rows are at the fixed rates** and were not repeated with searched ones.
- **Plain gradient descent is the weakest way to train the free vector:** 20.69, which is
  0.28 below Adam [0.17, 0.39].
- **The free vector finds the shared direction only partly.** Its cosine with the
  direction the adapters share is 0.13 at the fixed rate, 0.22 at the searched rate, 0.26
  with plain gradient descent and 0.31 with one scale per layer and step, against 0.02 for
  a random direction and 0.02 to 0.03 for the style adapters' directions. It does not grow
  with training: in every run it is highest after the first epoch (0.13 falling to 0.11
  over eight epochs at the fixed rate). Section 12 compares this with the loss gradient.
- **So the shared direction is sufficient, not necessary.** A free vector that agrees
  with it at 0.2 to 0.3 reaches the same score. What the direction buys is the number of
  trained values: 1,112 in place of 1.26 million.
- **The shared direction was computed from the five public adapters.** Section 12 finds a
  usable direction without them.
- **The trained strengths resemble the adapters' own constants only loosely.** Against
  each adapter's constant projected on the shared direction: correlation 0.23 to 0.44 over
  layers and steps, same sign in 59% to 66% of cases, overall size 0.7 to 1.5 times the
  adapter's. Different strengths on the same directions reach similar scores.
- **The teacher here is guided 20-step sampling**, a simpler target than any of the
  methods' own losses.

### Longer runs: 2,000 captions, three seeds

Run on 29 and 30 November on the rented GPU machine (section 7). The same training with ten
times the captions and twice the epochs: 2,000 training captions, 4 epochs (32,000 updates
against 1,600), the learning rate falling to zero along a half cosine, and three seeds. A
seed changes the order of the training captions. The learning rate is searched as above.
The images are scored on 500 held-out captions, not 100, so the scores below are not on
the same captions as the table above.

| What is trained | Trained numbers | Learning rate, searched | Loss, first to last 50 | CLIP | PickScore, mean of three seeds (lowest to highest) | CMMD |
|---|---:|---|---|---:|---|---:|
| Nothing (same sampler) | 0 | | | 0.251 | 18.69 | 2.35 |
| Strength per layer and step, shared direction | 1,112 | 0.01 | 0.0060 to 0.0051 | 0.308 | 21.02 (21.02 to 21.02) | 0.53 |
| Strength per layer and step, loss-gradient direction | 1,112 | 0.01 | 0.0063 to 0.0055 | 0.305 | 20.91 (20.91 to 20.91) | 0.64 |
| Strength per layer and step, random direction | 1,112 | 0.1 | 0.0083 to 0.0069 | 0.284 | 19.92 (19.90 to 19.92) | 1.39 |
| Strength per block and step, shared direction | 36 | 0.03 | 0.0080 to 0.0077 | 0.295 | 20.10 (20.10 to 20.10) | 1.00 |
| Free vector per layer and step, Adam | 1,262,080 | 0.0003 | 0.0065 to 0.0039 | 0.309 | 21.10 (21.09 to 21.11) | 0.52 |
| Free vector, Adam with one scale per layer and step | 1,262,080 | 0.0001 | 0.0072 to 0.0042 | 0.309 | 21.06 (21.06 to 21.07) | 0.53 |
| For reference: public adapters, full | 67 million (LCM-LoRA) | | | 0.304 to 0.314 | 21.21 to 21.79 | 0.44 to 0.69 |

The same variants at three training sizes (seed 0, cosine decay, the same 500 evaluation
captions):

| What is trained | 200 captions, 2 epochs | 500 captions, 4 epochs | 2,000 captions, 4 epochs |
|---|---:|---:|---:|
| Strength per layer and step, shared direction | 20.99 | 21.01 | 21.02 |
| Free vector per layer and step, Adam | 20.92 | 21.05 | 21.11 |

- **More training does not close the gap to the public adapters.** With twenty times the
  updates the strengths move from 20.99 to 21.02 (+0.03 [-0.01, +0.07]). The public
  adapters are 0.19 (LCM-LoRA) to 0.77 (Hyper-SD) points higher, and every interval
  excludes zero.
- **The free vector now leads, by under 0.1 points.** It gains 0.18 points [0.13, 0.24]
  from the longer training and ends 0.08 above the strengths [0.04, 0.12]; with one scale
  per layer and step it is 0.04 above [0.00, 0.09]. The pilot's "level" was a question of
  training length: 1,112 strengths are trained out after 200 captions, 1.26 million free
  numbers are not.
- **The direction still carries most of the work.** A random direction with the same
  budget reaches 19.92, which is 53% of the strengths' gain (40% in the pilot). The
  difference is 1.10 points [1.04, 1.17].
- **The gradient direction, which uses no adapter, reaches 95% of the gain:** 20.91, which
  is 0.11 below the shared direction [0.06, 0.15].
- **One strength per block is not enough.** 36 numbers reach 20.10, 61% of the gain of one
  strength per layer, and only 0.19 above 1,112 numbers on a random direction. The
  strength has to differ between the layers of a block.
- **The order of the training captions does not matter.** Over the three seeds each
  variant's score moves by at most 0.02 points.
- **The free vector's agreement with the shared direction does not grow with training:**
  0.22 with Adam and 0.30 with one scale per layer and step after the last epoch, a little
  below their values after the first (0.23 and 0.33).
- **Limits.** One loss (matching a guided 20-step teacher), one base model, one evaluation
  seed. The three seeds change the order of the training captions only.

## 9. Rank 1 and the constant on SDXL

Sections 1 to 4 and 7 are on SD 1.5. This repeats the function test on SDXL for four
methods: 100 COCO captions, one seed each, 1024 px, 4 steps without guidance, each adapter
with the sampler its release recommends. The constants are one fixed vector per layer, the
same at every step, fitted on the 16 development prompts. Images are scored at 512 px.

![SDXL, three captions. Rows: LCM, TCD, Hyper-SD, DMD2. In each group of four: no adapter, full adapter, top direction only, one constant per layer](../results/study/s11_sdxl.jpg)

*Rows: LCM, TCD, Hyper-SD, DMD2. In each group of four: no adapter, full adapter, top
direction only, one constant per layer.*

| Method | Version | CLIP | PickScore | CMMD | PickScore minus full | Wins against full |
|---|---|---:|---:|---:|---|---:|
| Base SDXL, 4 steps, no adapter (DDIM / LCM / TCD sampler) | | 0.257 / 0.203 / 0.257 | 19.10 / 18.05 / 19.10 | 3.26 / 3.88 / 3.27 | | |
| LCM | full | 0.320 | 22.39 | 0.66 | | |
| | rank 1 | 0.320 | 22.43 | 0.62 | +0.04 [-0.04, +0.12] | 0.61 |
| | constant per layer | 0.322 | 22.44 | 0.51 | +0.05 [-0.07, +0.15] | 0.56 |
| TCD | full | 0.316 | 22.61 | 0.68 | | |
| | rank 1 | 0.317 | 22.58 | 0.67 | -0.03 [-0.12, +0.06] | 0.49 |
| | constant per layer | 0.316 | 22.62 | 0.61 | +0.01 [-0.10, +0.10] | 0.52 |
| Hyper-SD | full | 0.321 | 23.10 | 0.83 | | |
| | rank 1 | 0.318 | 22.87 | 0.72 | -0.23 [-0.32, -0.14] | 0.25 |
| | constant per layer | 0.321 | 22.98 | 0.72 | -0.12 [-0.23, -0.01] | 0.49 |
| DMD2 | full | 0.325 | 22.94 | 0.53 | | |
| | rank 1 | 0.326 | 23.10 | 0.52 | +0.16 [+0.07, +0.25] | 0.64 |
| | constant per layer | 0.329 | 23.09 | 0.51 | +0.15 [+0.04, +0.26] | 0.64 |

- **Both results carry over.** One fixed vector per layer stays within 0.15 PickScore
  points of the full adapter on all four methods, against 3.5 to 4.9 points for removing
  the adapter. On DMD2 the rank-1 and constant versions score slightly higher than the
  full adapter.
- **Hyper-SD is the only method with a measurable loss:** 0.23 for rank 1 and 0.12 for the
  constant. It also has the lowest top-direction energy of the four (0.905).
- **DMD2 was not among the SD 1.5 methods,** so this is also a sixth method for which the
  constant works.
- **FID is not reported:** 100 images are too few. PickScore of the real COCO photos on
  these captions is 21.28.
- All 788 adapter layers are used; top-direction energy is 0.97, 0.96, 0.91 and 0.97.

### At 500 captions, and on two fine-tunes of SDXL

Run on 30 November on the rented GPU machine (section 7): 500 COCO captions, one seed, and
section 15's two constants as a further version. In SDXL too the start token's coefficient
is far larger than the other tokens' (46 to 70 against 4, mean absolute value over the 140
layers that read the prompt). Without an adapter the base model scores 18.98, 18.01 and
18.98 with the DDIM, LCM and TCD samplers; the real photos score 21.26.

| Method | Version | CLIP | PickScore | CMMD | PickScore minus full | Wins against full |
|---|---|---:|---:|---:|---|---:|
| LCM | full | 0.316 | 22.20 | 0.65 | | |
| | rank 1 | 0.316 | 22.26 | 0.62 | +0.06 [+0.02, +0.09] | 0.58 |
| | constant per layer | 0.318 | 22.30 | 0.51 | +0.09 [+0.04, +0.14] | 0.58 |
| | two constants | 0.317 | 22.29 | 0.51 | +0.09 [+0.04, +0.14] | 0.56 |
| TCD | full | 0.315 | 22.46 | 0.66 | | |
| | rank 1 | 0.316 | 22.43 | 0.66 | -0.03 [-0.05, +0.00] | 0.47 |
| | constant per layer | 0.316 | 22.49 | 0.62 | +0.03 [-0.01, +0.07] | 0.56 |
| | two constants | 0.316 | 22.47 | 0.62 | +0.01 [-0.03, +0.06] | 0.55 |
| Hyper-SD | full | 0.317 | 22.97 | 0.83 | | |
| | rank 1 | 0.315 | 22.83 | 0.76 | -0.14 [-0.18, -0.10] | 0.35 |
| | constant per layer | 0.317 | 22.92 | 0.78 | -0.05 [-0.10, -0.01] | 0.45 |
| | two constants | 0.317 | 22.90 | 0.77 | -0.07 [-0.12, -0.02] | 0.43 |
| DMD2 | full | 0.318 | 22.82 | 0.57 | | |
| | rank 1 | 0.319 | 22.93 | 0.57 | +0.11 [+0.07, +0.16] | 0.60 |
| | constant per layer | 0.322 | 22.93 | 0.53 | +0.11 [+0.06, +0.16] | 0.58 |
| | two constants | 0.322 | 22.96 | 0.54 | +0.14 [+0.09, +0.19] | 0.59 |

The same arms on two fine-tunes of SDXL, 200 captions each: Juggernaut XL v9
(`RunDiffusion/Juggernaut-XL-v9`) and Animagine XL 3.1 (`cagliostrolab/animagine-xl-3.1`,
an anime model). The constants are those fitted on base SDXL; nothing is fitted on a
fine-tune. PickScore, and the difference to the full adapter on the same model.

| Method | Version | Juggernaut XL v9 | Minus full | Animagine XL 3.1 | Minus full |
|---|---|---:|---|---:|---|
| No adapter (DDIM / LCM / TCD sampler) | | 19.45 / 18.42 / 19.45 | | 18.43 / 17.89 / 18.43 | |
| LCM | full | 22.46 | | 20.92 | |
| | rank 1 | 22.50 | +0.04 [-0.01, +0.09] | 20.99 | +0.07 [+0.01, +0.12] |
| | constant per layer | 22.53 | +0.07 [-0.01, +0.14] | 21.15 | +0.23 [+0.13, +0.33] |
| | two constants | 22.54 | +0.08 [+0.00, +0.16] | 21.16 | +0.24 [+0.14, +0.34] |
| TCD | full | 22.55 | | 21.18 | |
| | rank 1 | 22.56 | +0.01 [-0.02, +0.04] | 21.19 | +0.01 [-0.03, +0.05] |
| | constant per layer | 22.65 | +0.10 [+0.04, +0.17] | 21.41 | +0.23 [+0.16, +0.30] |
| | two constants | 22.65 | +0.10 [+0.03, +0.16] | 21.42 | +0.24 [+0.17, +0.31] |
| Hyper-SD | full | 23.01 | | 21.91 | |
| | rank 1 | 22.95 | -0.06 [-0.11, -0.00] | 21.97 | +0.05 [-0.01, +0.11] |
| | constant per layer | 22.96 | -0.05 [-0.13, +0.03] | 22.14 | +0.23 [+0.14, +0.31] |
| | two constants | 22.96 | -0.05 [-0.13, +0.03] | 22.12 | +0.21 [+0.12, +0.29] |
| DMD2 | full | 22.68 | | 21.75 | |
| | rank 1 | 22.79 | +0.10 [+0.05, +0.15] | 21.93 | +0.18 [+0.12, +0.25] |
| | constant per layer | 22.52 | -0.17 [-0.26, -0.08] | 21.69 | -0.06 [-0.16, +0.03] |
| | two constants | 22.58 | -0.10 [-0.20, -0.01] | 21.69 | -0.06 [-0.15, +0.04] |

- **At 500 captions both results hold on SDXL.** Rank 1 is within 0.14 points of the full
  adapter and one constant per layer within 0.11, against 3.5 to 4.8 points for removing
  the adapter. For LCM and DMD2 both score above the full adapter.
- **Hyper-SD is still the only measurable loss:** 0.14 for rank 1 and 0.05 for the
  constant (0.23 and 0.12 at 100 captions).
- **The second constant changes nothing on SDXL.** It differs from one constant by at most
  0.03 points on the base model, although the start token's coefficient is as different
  from the others' as on SD 1.5.
- **On the two fine-tunes the constants of the base model still work.** On Juggernaut XL
  v9 every version is within 0.10 points of the full adapter except DMD2's constant (0.17
  lower). On Animagine XL 3.1 the constant scores 0.23 above the full adapter for LCM, TCD
  and Hyper-SD.
- **Animagine XL 3.1 is far from photographs:** its full adapters score 20.9 to 21.9 with
  CMMD 1.5 to 1.8, against 0.36 to 0.52 on Juggernaut XL v9.
- **Limits.** One seed. 200 captions for the fine-tunes, and how far each is from base
  SDXL was not measured.

## 10. Where the acceleration sits

Parts of each adapter were removed and 4-step images generated for 50 COCO captions (the
captions and seeds of section 7). Cells give the change in PickScore against the full
adapter with a paired bootstrap 95% interval, and in brackets the share of the adapter's
energy that was removed.

| Removed | LCM | TCD | PCM | Hyper-SD |
|---|---|---|---|---|
| Everything (no adapter) | -3.53 | -3.04 | -2.80 | -3.08 |
| Down blocks | +0.01 [-0.20, +0.21] (14%) | -0.17 [-0.31, -0.02] (8%) | -0.12 [-0.31, +0.05] (4%) | -0.25 [-0.47, -0.03] (15%) |
| Mid block | -0.06 [-0.17, +0.05] (4%) | -0.09 [-0.22, +0.04] (4%) | -0.08 [-0.21, +0.04] (2%) | -0.12 [-0.21, -0.04] (4%) |
| Up blocks | -3.45 [-3.82, -3.09] (82%) | -2.61 [-2.95, -2.28] (89%) | -2.26 [-2.55, -1.97] (94%) | -2.63 [-2.95, -2.31] (81%) |
| All but the up blocks | -0.08 [-0.28, +0.12] (18%) | -0.15 [-0.31, +0.00] (11%) | -0.19 [-0.44, +0.06] (6%) | -0.32 [-0.54, -0.12] (19%) |
| Time projections | +0.10 [+0.00, +0.21] (1%) | -0.01 [-0.05, +0.03] (1%) | -0.00 [-0.10, +0.09] (19%) | +0.09 [+0.00, +0.18] (2%) |
| Convolutions | -1.21 [-1.48, -0.94] (40%) | -0.72 [-0.98, -0.46] (34%) | -0.47 [-0.72, -0.21] (19%) | -0.38 [-0.61, -0.14] (16%) |
| Self-attention | +0.13 [-0.01, +0.28] (7%) | +0.04 [-0.07, +0.14] (3%) | +0.11 [-0.00, +0.22] (3%) | -0.00 [-0.11, +0.11] (3%) |
| Cross-attention | -0.17 [-0.40, +0.08] (6%) | -0.07 [-0.20, +0.06] (13%) | -0.21 [-0.35, -0.09] (8%) | -0.13 [-0.30, +0.04] (14%) |
| Feed-forward | -0.38 [-0.56, -0.19] (38%) | -0.15 [-0.31, +0.00] (46%) | -0.19 [-0.42, +0.05] (49%) | -0.06 [-0.29, +0.18] (61%) |
| Attention in/out projections | +0.05 [-0.10, +0.23] (7%) | +0.01 [-0.10, +0.11] (4%) | +0.06 [-0.06, +0.17] (3%) | +0.13 [-0.08, +0.32] (3%) |

- **The up blocks carry the acceleration in all four methods.** Removing them loses 81%
  to 98% of the adapter's gain. Keeping only them loses 0.08 to 0.32 points.
- **Convolutions matter most among layer types,** in every method, and more than their
  energy share suggests in LCM and TCD.
- **Feed-forward layers hold 38% to 61% of the energy and can mostly be removed** (0.06 to
  0.38 points). Energy is a poor guide to importance by layer type.
- **Self-attention, the attention projections and the time projections can be removed
  with no measurable loss,** including PCM's time projections, which hold 19% of its energy.
- The four methods agree on the location as well as on the direction.

## 11. A direction from other methods, on held-out captions

Section 3 swapped directions on the 16 development prompts and chose the scale factor on
those same prompts. Here the choice and the test are separated. The one free number is
picked on the development prompts, by PickScore, from eight values between 0.15 and 2.0.
The result is scored on 100 COCO captions (those of section 7, same seeds), 4 steps without
guidance, each host with its own sampler. Two versions per host:

- **Other methods' direction, host's strength:** the direction the other four methods agree
  on, at the host adapter's per-layer strength times the factor.
- **Leave-one-out adapter:** that direction at the other four methods' own mean strength,
  times the factor. Nothing of the host is used except its sampler.

![Three captions. Rows: LCM, TCD, PCM, Hyper-SD, Flash as host. In each group of three: no adapter, the host's full adapter, the leave-one-out adapter built from the other four methods](../results/study/s13_transfer.jpg)

*Rows: LCM, TCD, PCM, Hyper-SD, Flash as host. In each group of three: no adapter, the
host's full adapter, the leave-one-out adapter built from the other four methods.*

PickScore, and the difference to the host's full adapter with a paired bootstrap 95%
interval:

| Host (sampler) | No adapter | Full adapter | All but the top direction | Random direction | Other methods' direction, host's strength | Leave-one-out adapter | Gain kept by leave-one-out |
|---|---:|---:|---:|---:|---|---|---:|
| LCM-LoRA (LCM) | 17.87 | 21.29 | -3.40 | -3.43 | -0.11 [-0.25, +0.03] | +0.10 [-0.09, +0.29] | 103% |
| TCD (TCD) | 18.35 | 21.42 | -2.91 | -3.07 | +0.17 [+0.06, +0.27] | +0.17 [+0.06, +0.27] | 105% |
| PCM (DDIM) | 18.78 | 21.70 | -2.47 | -2.92 | -0.76 [-0.93, -0.59] | -0.78 [-0.96, -0.61] | 73% |
| Hyper-SD (DDIM) | 18.78 | 21.92 | -2.46 | -3.14 | -0.97 [-1.14, -0.79] | -1.01 [-1.18, -0.83] | 68% |
| Flash Diffusion (LCM) | 17.87 | 21.50 | -3.61 | -3.63 | -1.49 [-1.71, -1.27] | -0.09 [-0.27, +0.08] | 97% |

Factors chosen on the development prompts: 1.4, 0.7, 0.25, 0.25, 0.7 for the host's
strength and 1.4, 0.7, 0.5, 0.5, 1.0 for the leave-one-out adapter. Every curve has its
maximum inside the range tried.

- **An adapter built only from other methods matches the host's own on three of five
  hosts.** For LCM-LoRA, TCD and Flash Diffusion the leave-one-out adapter is within 0.1
  points of the full adapter or above it. The host's weights never entered.
- **On PCM and Hyper-SD it keeps about 70% of the gain:** 0.78 and 1.01 points below the
  full adapter, 2.1 points above no adapter. These are the two hosts sampled with DDIM.
- **The direction matters, the strength profile hardly.** With the host's per-layer
  strengths or the other methods' mean strengths the scores are equal on TCD, PCM and
  Hyper-SD (differences of 0.00 to 0.04, intervals include zero).
- **Flash Diffusion needs all layers.** Its own adapter covers 128 attention layers. The
  other methods' direction on those layers loses 1.49 points; the leave-one-out adapter,
  which covers all 278 layers, loses 0.09.
- **Controls.** A random direction at the same strength scores the same as no adapter, to
  0.01 points. All but the top direction keeps 1% to 22% of the gain.
- **Distance to the COCO photos stays close:** CMMD of the leave-one-out adapter is 0.47
  to 0.60, against 0.46 to 0.70 for the full adapters (up to 0.08 higher on four hosts,
  lower on Hyper-SD).
- **Limits.** 100 captions, one seed. One number per host is still tuned, on other prompts.
  Samplers are not independent of methods: except for TCD, each host's sampler is also the
  recommended one for one of the other four adapters.

### At 1,000 captions

Run on 30 November on the rented GPU machine (section 7): the same arms and the same
factors, on the first 1,000 COCO captions of the fixed order, one seed.

| Host (sampler) | No adapter | Full adapter | All but the top direction | Random direction | Other methods' direction, host's strength | Leave-one-out adapter | Gain kept by leave-one-out |
|---|---:|---:|---:|---:|---|---|---:|
| LCM-LoRA (LCM) | 17.85 | 21.20 | -3.30 | -3.35 | -0.11 [-0.16, -0.07] | +0.09 [+0.04, +0.14] | 103% |
| TCD (TCD) | 18.28 | 21.32 | -2.86 | -3.03 | +0.15 [+0.12, +0.19] | +0.15 [+0.11, +0.18] | 105% |
| PCM (DDIM) | 18.70 | 21.48 | -2.34 | -2.77 | -0.59 [-0.64, -0.53] | -0.62 [-0.67, -0.56] | 78% |
| Hyper-SD (DDIM) | 18.70 | 21.77 | -2.33 | -3.07 | -0.86 [-0.92, -0.81] | -0.88 [-0.93, -0.82] | 71% |
| Flash Diffusion (LCM) | 17.85 | 21.49 | -3.60 | -3.65 | -1.53 [-1.60, -1.47] | -0.25 [-0.30, -0.20] | 93% |

- **The picture of 100 captions holds, with intervals about a third as wide.** For LCM-LoRA and
  TCD the leave-one-out adapter scores above the host's own (+0.09 and +0.15, intervals
  exclude zero). For PCM and Hyper-SD it keeps 78% and 71% of the gain.
- **Flash Diffusion now shows a small loss:** 0.25 points [0.20, 0.30], 93% of the gain.
  At 100 captions it was 0.09 with an interval that included zero. The loss is about the
  size of Flash Diffusion's own rank-1 loss (0.19 on these captions).
- **Controls and strength profile as before.** A random direction scores the same as no
  adapter, to 0.01 points; all but the top direction keeps 1% to 24% of the gain. With the
  host's strengths or the other methods' mean strengths the scores are equal on TCD, PCM
  and Hyper-SD (differences of 0.00 to 0.03).
- **CMMD** of the leave-one-out adapter is 0.46 to 0.60, against 0.45 to 0.70 for the full
  adapters.
- **Limits.** One seed. One number per host is still tuned, on other prompts.

## 12. The direction without any adapter

Section 8 took the direction from the public adapters. Here it comes from the base model
alone. For the training loss of section 8 (4 DDIM steps without guidance, each matched to
the 20-step guided teacher), the gradient with respect to every layer's weight was averaged
over the 200 training captions at the base weights. No training step is taken. The top
singular direction of the negative gradient is the best rank-1 first-order change to that
layer. It is compared with the adapters as in section 2.

| Gradient direction against | Output-side agreement | Input-side agreement | Layers where the change goes down the gradient |
|---|---:|---:|---:|
| The direction the five methods share | 0.44 | 0.60 | 95% |
| LCM-LoRA | 0.44 | 0.61 | 95% |
| TCD | 0.43 | 0.46 | 96% |
| PCM (4-step, LCM-like) | 0.33, 0.35 | 0.37, 0.40 | 92%, 93% |
| Flash Diffusion | 0.30 | 0.30 | 88% |
| Hyper-SD 1, 2, 4, 8-step | 0.29, 0.28, 0.26, 0.24 | 0.35 to 0.39 | 85% to 86% |
| Fully fine-tuned: DMD2, LCM, 2-rectified flow | 0.19, 0.18, 0.11 | 0.33, 0.37, 0.12 | 76%, 79%, 59% |
| Style adapters (3) | 0.04 to 0.06 | 0.11 to 0.21 | 36% to 52% |
| Random directions | 0.03 | | 50% |
| Same pairs, layers of equal shape mismatched | 0.02 to 0.03 | | |

- **A plain few-step loss points along the shared direction.** Its gradient agrees with the
  direction the five methods share at 0.44 (0.45 in the median layer), against 0.03 for
  random directions and 0.04 to 0.06 for style adapters. Against single adapters it is 0.24
  to 0.44, where two independent methods agree with each other at 0.29 to 0.76: the gradient
  behaves like one more method, somewhat further away. Nothing from any adapter went into it.
- **The sign is right.** In 85% to 96% of layers the adapters moved down this gradient and
  not up it. For style adapters it is 36% to 52%, around chance.
- **It is closest to the consistency methods** (LCM-LoRA 0.44, TCD 0.43) **and furthest from
  Hyper-SD** (0.24 to 0.29), whose training adds adversarial and human-preference losses.
  The loss used here, matching a guided teacher, is closest in kind to consistency training.
- **The gradient is itself concentrated.** Its top direction holds 67% of its energy in the
  median layer (83% at the first step).
- **Summing the steps helps.** One step's gradient agrees with the shared direction at 0.27,
  0.38, 0.37 and 0.27 (steps 1 to 4); the sum reaches 0.44. Neighbouring steps' gradients
  agree at 0.43 to 0.69, the first and last at 0.18.
- **It holds across the network:** 0.36 in the down blocks, 0.41 in the mid block, 0.47 in
  the up blocks, and 0.39 to 0.50 for every layer type.
- **It does not depend on which captions are used.** The directions from the even-numbered
  and from the odd-numbered captions agree at 0.92 (0.96 in the median layer), and each half
  agrees with the shared direction at 0.44. More captions would not raise that number.

**Training on it.** Section 8's strengths were trained again with this direction in place of
the adapters' one: same captions and epochs, same 100 held-out captions, first at section
8's fixed learning rates and then with the learning rate searched as in section 8.

| What is trained | Trained numbers | Adapters used | PickScore, fixed rate | CLIP, PickScore, CMMD with the rate searched |
|---|---:|---|---:|---|
| Nothing (same sampler) | 0 | none | 18.77 | |
| Strength per layer and step, random direction | 1,112 | none | 19.76 | 0.277, 19.70, 1.78 |
| Free vector per layer and step, Adam | 1,262,080 | none | 20.51 | 0.306, 20.97, 0.70 |
| **Strength per layer and step, gradient direction** | 1,112 | none | 20.75 | 0.304, 20.95, 0.79 |
| Strength per layer and step, shared direction | 1,112 | five | 20.90 | 0.308, 21.08, 0.53 |
| **Scale per layer on the gradient's rank-1 change** | 278 | none | 20.62 | |
| Scale per layer on the shared rank-1 change | 278 | five | 21.12 | |

- **The gradient direction gives 94% of the shared direction's gain** (2.18 of 2.31
  PickScore points, rates searched; 93% at the fixed rates). It is 0.13 below the shared
  direction [0.01, 0.25] and 1.26 above a random direction [1.09, 1.43].
- **It is level with the free vector,** which has a thousand times more trained numbers:
  20.95 against 20.97 (-0.02 [-0.12, +0.09]). At the fixed rates it was 0.24 above; that
  gap was the free vector's learning rate (section 8).
- **So the recipe needs no existing adapter:** one gradient pass over 200 captions (11
  minutes on the laptop) for the direction, then 1,112 trained numbers.
- **The adapters' direction is still better.** CMMD is 0.79 against 0.53, and the rank-1
  version loses 0.5 points to the shared one (20.62 against 21.12, fixed rates). The
  gradient at the base weights is a first step toward the direction the methods end on,
  not the same thing.
- **Limits.** One loss, one teacher, 200 captions, one seed. The gradient and the strengths
  use the same 200 captions; the scores are on 100 other captions.

**Why the free vector of section 8 does not end on it.** The gradient for a vector added
to each layer's output was taken in the same way. The free vector was then trained with
three update rules: Adam, which divides every coordinate by its own running scale; Adam
with one scale per layer and step, so that an update keeps the direction of the gradient;
and plain gradient descent.

| Vector per layer | Agreement with the shared direction | Cosine with the loss gradient of its own step, steps 1 to 4 |
|---|---:|---|
| Loss gradient, summed over steps | 0.56 (median layer 0.43) | |
| Loss gradient, steps 1 to 4 | 0.19, 0.37, 0.50, 0.53 | |
| Sign of the loss gradient, steps 1 to 4 | 0.22, 0.28, 0.25, 0.17 | |
| Random vector | 0.02 to 0.04 | |
| Trained, Adam, learning rate 0.001, after 1 and 8 epochs | 0.13, 0.11 | 0.21 to 0.27 after 2 epochs |
| Trained, Adam, searched rate, after 1 and 2 epochs | 0.25, 0.22 | 0.39, 0.40, 0.40, 0.32 |
| Trained, plain gradient descent, after 1 and 2 epochs | 0.27, 0.26 | 0.44, 0.43, 0.54, 0.43 |
| Trained, Adam with one scale per layer and step, after 1 and 2 epochs | 0.33, 0.31 | 0.70, 0.67, 0.64, 0.56 |

- **The loss does point a free vector toward the shared direction** (0.56), and that
  gradient is nearly the weight gradient's output direction (cosine 0.97 in the median layer).
- **Part of the gap is the update rule.** Adam's first update keeps only the sign of each
  coordinate, which alone gives 0.17 to 0.28. With one scale per layer and step the trained
  vector stays closer to the first gradient (0.56 to 0.70 against 0.32 to 0.40) and to the
  shared direction (0.31 against 0.22).
- **Part was the learning rate:** 0.13 at 0.001, 0.22 at the searched 0.0003.
- **Plain gradient descent does not close the gap.** It ends at 0.26, and at 0.43 to 0.54
  with the first gradient: the gradient turns as the vector moves, so even an update that
  follows it exactly leaves the first direction.
- **No update rule keeps the vector on the shared direction.** The highest value is 0.33,
  after the first epoch, and every run falls from there. The loss points along the shared
  direction at the base weights; a free vector trained on it settles elsewhere and scores
  the same (section 8).

## 13. The same test with a method's own loss

Section 12 used a plain loss. Here the loss is latent consistency distillation as in the
diffusers LCM-LoRA training script, with its default settings: a guided teacher takes one
DDIM solver step (50 solver steps, guidance scale drawn from 5 to 15), and the student must
predict the same clean latent from both ends. At the base weights the adapter is zero, so
student, teacher and target are all the base model and no trained adapter is involved. The
gradient is averaged over 400 COCO photos with their captions (used for no score), each with
one random timestep.

| Consistency-loss gradient against | Output-side agreement | Input-side agreement | Layers where the change goes down the gradient |
|---|---:|---:|---:|
| The plain loss's gradient (section 12) | 0.67 | 0.87 | 99% |
| The direction the five methods share | 0.40 | 0.59 | 96% |
| LCM-LoRA | 0.40 | 0.61 | 95% |
| TCD | 0.38 | 0.45 | 97% |
| PCM (4-step, LCM-like) | 0.27, 0.30 | 0.34, 0.40 | 95%, 94% |
| Flash Diffusion | 0.22 | 0.30 | 82% |
| Hyper-SD 1, 2, 4, 8-step | 0.24, 0.24, 0.22, 0.19 | 0.33 to 0.38 | 82% to 85% |
| Style adapters (3) | 0.04 to 0.05 | 0.09 to 0.20 | 38% to 67% |
| Random directions | 0.03 | | 50% |

- **Two different losses point the same way.** The consistency loss's gradient agrees with
  the plain loss's at 0.67 (0.71 in the median layer). Its own two halves, from even and odd
  images, agree at 0.69, so 0.67 is about as high as 400 images can show. The two losses
  share little else: one noises real photos to random timesteps and takes one solver step,
  the other follows a 20-step teacher from pure noise at four fixed timesteps.
- **Both agree with the adapters at about 0.4** (0.40 and 0.44 with the shared direction),
  and they order the methods alike: LCM-LoRA and TCD closest, Hyper-SD furthest.
- **LCM-LoRA is no closer to its own loss's gradient** (0.40) than to the plain loss's
  (0.44), and both are well below its agreement with TCD (0.76). The adapters share more
  with each other than with either first gradient. The first gradient explains part of the
  shared direction, not all of it.

**The released adapters do not sit at a lower value of this loss.** With an adapter
installed in student and target, as in training, the loss on 200 of the images is 3.6
(LCM-LoRA), 3.8 (TCD), 4.2 (Flash), 9.5 (PCM) and 25 (Hyper-SD) times the base model's. For
the style adapters it is 0.85 to 1.13 times. Along the line from the base model to LCM-LoRA
(100 images, loss times 1000):

| Fraction of LCM-LoRA installed | 0 | 0.02 | 0.05 | 0.1 | 0.2 | 0.5 | 1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Target moves with the student (as in training) | 3.53 | 3.59 | 3.69 | 3.85 | 4.18 | 5.64 | 14.98 |
| Target fixed at the base model | 3.53 | 3.29 | 2.97 | 2.60 | 2.54 | 11.47 | 86.05 |

- **Against a fixed target, a small step along LCM-LoRA lowers the loss,** by 28% at a
  fifth of the adapter. That is the case the gradient describes, and it confirms that the
  adapter's direction is a descent direction of this loss. The full adapter is several
  times past that point.
- **With the target moving, the loss rises from the first step.** This loss compares the
  model with itself at a neighbouring timestep. Our reading: the base model's blurry
  predictions at neighbouring timesteps already resemble each other, so the value of the
  loss does not measure how good a few-step model is. Its gradient direction is what carries
  over to the adapters.
- **Limits.** One method's loss, with the script's defaults, which may differ from the
  settings behind the released LCM-LoRA. 400 images, one timestep each. The adversarial and
  distribution-matching losses of the other methods are taken up in section 18.

## 14. One direction for several step counts

Hyper-SD releases adapters for 1, 2, 4 and 8 steps. They come from one method and one
starting point and their top directions agree at 0.85 to 0.99 (section 2), so they are not
independent evidence. The question here is narrower: are the four the same change at
different strengths? One direction per layer was built from all four (the top direction of
the sum of their unit rank-1 changes), and each adapter was reduced to its strength along
it: one number per layer and step count.

**Weights.**

| Hyper-SD adapter for | 1 step | 2 steps | 4 steps | 8 steps |
|---|---:|---:|---:|---:|
| Energy in its own top direction | 96% | 96% | 96% | 95% |
| Energy along the shared direction | 77% | 93% | 93% | 90% |
| Energy along the direction of the other three | 65% | 91% | 91% | 86% |
| Size of its strengths, relative to 4 steps | 1.19 | 1.05 | 1.00 | 0.93 |
| Correlation of its strengths over layers with those for 4 steps | 0.98 | 1.00 | | 0.99 |

- **The strengths are one profile over layers times one number per step count.** That
  product holds 99.3% of the energy of the table of strengths (278 layers by 4 step
  counts). The numbers are 1.19, 1.05, 1.00 and 0.92: fewer steps, a larger change of the
  same shape. The sign agrees in every layer.
- **The 1-step adapter stands apart in direction:** 77% of its energy lies along the
  shared direction, against 90% to 93% for the others.

**Images.** 100 COCO captions (those of section 7, same seeds), no guidance, each step
count with the sampler its release names (TCD for 1 step, DDIM for the others). PickScore,
with the share of the full adapter's gain over the base model in brackets.

![Two captions. Rows: 1, 2, 4 and 8 steps. In each group of seven: no adapter, full adapter, its own top direction, the shared direction at its own strengths, the shared direction with one profile times one number, the shared direction at another step count's strengths, a random direction](../results/study/s16_steps.jpg)

*Rows: 1, 2, 4 and 8 steps. In each group of seven: no adapter, full adapter, its own top
direction, the shared direction at its own strengths, the shared direction with one profile
times one number, the shared direction at another step count's strengths (those for 8
steps in rows 1 and 2, for 1 step in rows 3 and 4), a random direction.*

| Version | 1 step | 2 steps | 4 steps | 8 steps |
|---|---:|---:|---:|---:|
| No adapter | 17.78 | 17.98 | 18.78 | 19.44 |
| Full adapter | 21.44 | 21.65 | 21.92 | 21.92 |
| Its own top direction | 21.11 (91%) | 21.38 (93%) | 21.85 (98%) | 21.86 (97%) |
| Shared direction, its own strengths | 19.96 (60%) | 21.22 (88%) | 21.90 (99%) | 22.06 (106%) |
| Shared direction, one profile times one number | 19.80 (55%) | 21.20 (88%) | 21.90 (99%) | 22.06 (106%) |
| Direction of the other three step counts | 19.55 (48%) | 21.20 (88%) | 21.90 (99%) | 22.05 (105%) |
| Shared direction, strengths of another step count | 19.22 to 19.77 | 21.09 to 21.22 | 21.76 to 21.91 | 22.00 to 22.05 |
| Random direction | 17.78 (0%) | 17.97 (0%) | 18.79 (0%) | 19.45 (0%) |

- **For 2, 4 and 8 steps, one direction and one number per step count are enough.** The
  shared direction keeps 88%, 99% and 106% of the full adapter's gain. Against the
  adapter's own top direction that is -0.15 [-0.24, -0.06] at 2 steps, +0.06 [-0.03, +0.14]
  at 4 and +0.21 [+0.11, +0.30] at 8. Replacing each adapter's strengths by the one-profile
  fit changes nothing measurable (0.01 to 0.02, intervals include zero).
- **Even the number hardly matters.** With the strengths of another step count the score
  moves by at most 0.14 points at 2, 4 and 8 steps. The four sets of strengths differ in
  size by up to 28% (1.19 against 0.93), and the model tolerates that.
- **The 1-step adapter is a different change.** Its own top direction keeps 91% of its
  gain, the shared direction 60% and the direction of the other three 48%. It is also the
  only one sampled with TCD.
- **Control.** A random direction at the adapter's strength scores the same as no adapter.
- **Limits.** One method, one base model, 100 captions, one seed. The four adapters share a
  starting point, so this shows that Hyper-SD's 2, 4 and 8-step adapters are one change,
  not that step count never changes the direction. Whether the direction that independent
  methods share (section 11) also serves at 2 and 8 steps is tested below.

### The direction of other methods at 2 and 8 steps

Run on 30 November on the rented GPU machine (section 7): 500 COCO captions, one seed.
Section 11's leave-one-out adapter is built from the other four methods' 4-step adapters
and run at 2 and at 8 steps on four hosts. LCM-LoRA and TCD use one adapter at every step
count. For PCM and Hyper-SD the full adapter is the release for that step count. Flash
Diffusion is released for 4 steps only, so it is one of the other methods and never the
host. The scale factor is chosen on the development prompts at that step count; the factor
section 11 chose at 4 steps is a second version. PickScore minus the full adapter with a
95% interval, and the share of the full adapter's gain in brackets.

| Host | Steps | No adapter | Full adapter | Its own top direction | Leave-one-out adapter, factor chosen at this step count | Leave-one-out adapter, the 4-step factor | Random direction |
|---|---:|---:|---:|---|---|---|---:|
| LCM-LoRA | 2 | 17.83 | 20.57 | -0.03 [-0.06, -0.00] (99%) | +0.09 [+0.02, +0.15] (103%) | -0.06 [-0.15, +0.02] (98%) | 17.83 (0%) |
| LCM-LoRA | 8 | 17.86 | 21.25 | +0.04 [-0.01, +0.08] (101%) | +0.25 [+0.18, +0.32] (107%) | +0.29 [+0.22, +0.37] (109%) | 17.86 (0%) |
| TCD | 2 | 17.91 | 20.77 | -0.04 [-0.06, -0.02] (99%) | -0.15 [-0.20, -0.10] (95%) | -0.15 [-0.20, -0.10] (95%) | 17.92 (0%) |
| TCD | 8 | 18.68 | 21.38 | +0.02 [-0.01, +0.05] (101%) | +0.30 [+0.25, +0.35] (111%) | +0.30 [+0.25, +0.35] (111%) | 18.68 (0%) |
| PCM | 2 | 18.01 | 21.15 | -0.01 [-0.03, +0.01] (100%) | -0.61 [-0.68, -0.54] (81%) | -1.24 [-1.32, -1.16] (61%) | 18.01 (0%) |
| PCM | 8 | 19.30 | 21.48 | -0.02 [-0.06, +0.02] (99%) | -0.74 [-0.82, -0.66] (66%) | -0.43 [-0.50, -0.36] (80%) | 19.30 (0%) |
| Hyper-SD | 2 | 18.01 | 21.59 | -0.30 [-0.34, -0.26] (92%) | -1.01 [-1.09, -0.94] (72%) | -1.67 [-1.75, -1.58] (53%) | 18.01 (0%) |
| Hyper-SD | 8 | 19.30 | 21.76 | +0.00 [-0.04, +0.04] (100%) | -1.03 [-1.12, -0.95] (58%) | -0.74 [-0.81, -0.67] (70%) | 19.30 (0%) |

Factors chosen at 2 and at 8 steps: 1.0 and 1.0 for LCM-LoRA (1.4 at 4 steps), 0.7 and 0.7
for TCD (0.7), 0.7 and 0.35 for PCM (0.5), 0.7 and 0.35 for Hyper-SD (0.5). Every curve
has its maximum inside the range tried.

- **For LCM-LoRA and TCD the other methods' 4-step direction also serves at 2 and 8
  steps.** The leave-one-out adapter keeps 95% to 111% of the host's gain. At 8 steps it
  scores above the host's own adapter, by 0.25 and 0.30 points.
- **For PCM and Hyper-SD it keeps 58% to 81%,** as at 4 steps (78% and 71%). These are
  again the two hosts sampled with DDIM, and here their full adapter is a separate release
  for each step count.
- **The factor chosen on 16 prompts is not reliable for these two hosts.** At 8 steps the
  factor from 4 steps scores higher than the one chosen at 8 steps (80% and 70% against 66%
  and 58%). At 2 steps it is the other way round (61% and 53% against 81% and 72%).
- **Rank 1 holds at both step counts:** 99% to 101% in seven of the eight cells. Hyper-SD
  at 2 steps keeps 92% (0.30 points lost), as in the table above.
- **Control.** A random direction at the leave-one-out adapter's strength scores the same
  as no adapter.
- **Limits.** One seed. One number per host and step count is tuned, on other prompts. The
  direction always comes from 4-step adapters.

## 15. Which layers take a constant, and why Flash Diffusion did not

Section 7 put a constant in every layer at once. Four methods lost at most 0.15 PickScore
points and Flash Diffusion 0.7. Here the constant goes into one group of layers at a time,
with the top direction kept in the others. 100 COCO captions (those of section 7, same
seeds); the constants are section 7's. Differences are against the same adapter's top
direction, which is what the constant simplifies, with paired bootstrap 95% intervals.

**Where each adapter's change is.** Share of the adapter's energy in the weights and, after
the slash, in what it adds to the layer outputs (16 development prompts, top direction
running).

| Layer group | LCM-LoRA | TCD | PCM | Hyper-SD | Flash Diffusion |
|---|---:|---:|---:|---:|---:|
| Convolutions | 42% / 90% | 34% / 77% | 19% / 60% | 16% / 61% | none |
| Feed-forward | 39% / 6% | 46% / 13% | 49% / 29% | 62% / 26% | none |
| Time and block projections | 8% / 2% | 4% / 2% | 22% / 2% | 5% / 2% | none |
| Cross-attention keys and values | 4% / 1% | 7% / 5% | 4% / 6% | 5% / 5% | 55% / 64% |
| Other attention projections | 7% / 1% | 9% / 3% | 7% / 3% | 12% / 6% | 45% / 36% |

- **Four methods act mostly through convolutions:** 60% to 90% of what they add to the
  outputs. Flash Diffusion changes attention only, and over half of it is in the key and
  value layers of cross-attention.
- **Those 32 layers are the only ones that read the prompt.** Their input is the prompt's
  77 token embeddings, not image features.

**Four methods: the constant in one group.** PickScore minus the top direction.

| Constant in | LCM-LoRA | TCD | PCM | Hyper-SD |
|---|---|---|---|---|
| Convolutions | +0.12 [+0.03, +0.22] | +0.10 [+0.01, +0.19] | +0.13 [+0.02, +0.24] | +0.14 [+0.05, +0.24] |
| Feed-forward | +0.09 [+0.02, +0.16] | +0.01 [-0.06, +0.08] | +0.06 [-0.03, +0.14] | +0.07 [-0.02, +0.16] |
| Time and block projections | +0.10 [+0.01, +0.19] | +0.03 [-0.04, +0.10] | +0.06 [+0.00, +0.12] | +0.10 [+0.01, +0.18] |
| Attention, all eight projections | -0.22 [-0.33, -0.11] | -0.05 [-0.13, +0.02] | -0.02 [-0.08, +0.04] | -0.02 [-0.10, +0.07] |
| Every layer | -0.22 [-0.38, -0.06] | -0.05 [-0.18, +0.09] | -0.12 [-0.27, +0.03] | +0.08 [-0.04, +0.21] |

- **Convolutions, feed-forward layers and projections take a constant at no cost.** In
  convolutions the constant scores 0.10 to 0.14 points above the top direction on all four
  methods.
- **LCM-LoRA's loss is in attention:** -0.22 with constants there only, the same as with
  constants everywhere. The other three lose nothing measurable in attention.

**Flash Diffusion: the constant in one projection type.**

![Three captions. Columns: no adapter, full adapter, top direction, constant in every layer, constant in the value layers only, two constants in the value layers only, two constants in every layer that reads the prompt, coefficient averaged over positions while sampling, the same averages played back](../results/study/s17_flash.jpg)

*Flash Diffusion, three captions. Columns: no adapter, full adapter, top direction, constant
in every layer, constant in the value layers only, two constants in the value layers only,
two constants in every layer that reads the prompt, coefficient averaged over positions
while sampling, the same averages played back.*

| Constant in | PickScore | Minus the top direction | LPIPS to the full adapter |
|---|---:|---|---:|
| Nowhere (top direction) | 21.36 | | 0.24 |
| Query layers | 21.36 | -0.00 [-0.05, +0.04] | 0.25 |
| Output layers | 21.32 | -0.04 [-0.12, +0.03] | 0.32 |
| Key layers | 21.28 | -0.08 [-0.15, -0.02] | 0.28 |
| Value layers | 20.19 | -1.18 [-1.34, -1.02] | 0.67 |
| Every layer | 20.73 | -0.63 [-0.76, -0.51] | 0.49 |
| Every layer but the keys | 20.91 | -0.45 [-0.59, -0.32] | 0.47 |
| Coefficient averaged over positions, while sampling | 19.88 | -1.49 [-1.65, -1.32] | 0.67 |
| The same averages, recorded and played back | 20.91 | -0.46 [-0.60, -0.32] | 0.42 |

- **The loss is in the value layers.** Query and output layers take a constant at no cost.
  The value layers alone cost 1.18 points, more than constants everywhere (0.63), so the
  groups do not simply add up.
- **Key layers explain little.** A constant added to every key changes nothing, because
  softmax ignores a shift common to all keys. That arm gives the same images as removing
  the key layers' change, and costs 0.08.
- **The odd result of section 4 is feedback.** Averaging the coefficient over positions
  while sampling loses 1.49 points. The same averages, recorded from a run with the top
  direction and played back, lose 0.46, less than the constant. Computed while sampling,
  the averages come from a run that has already drifted, and the error feeds itself.

**Why the value layers.** In a cross-attention value layer the coefficient is one number
per token of the prompt. Its size was measured per kind of token, and so was the weight
attention gives each kind.

| Adapter | Start token | Words | End token and padding | Plain mean over the 77 tokens | Attention weight on the start token |
|---|---:|---:|---:|---:|---:|
| LCM-LoRA | 27.3 | 0.5 | 1.7 | 1.8 | 82% |
| TCD | 10.0 | 2.5 | 3.3 | 3.3 | 80% |
| PCM | 9.9 | 2.4 | 3.2 | 3.2 | 81% |
| Hyper-SD | 12.2 | 1.9 | 2.9 | 2.9 | 76% |
| Flash Diffusion | 8.7 | 2.8 | 3.6 | 3.5 | 78% |

Columns 2 to 5: mean absolute coefficient over the 16 cross-attention value layers,
weighted by energy, on 100 COCO captions. A caption has 13.7 tokens on average with start
and end, so about 63 of the 77 are padding. Last column: share of cross-attention weight on
the start token, averaged over the 16 layers, their heads, image positions and steps, on
the 16 development prompts with the top direction running. The words get 9% to 12%.

- **The start token is the same for every prompt.** CLIP's text encoder reads left to
  right, so its first output never depends on the words after it. The coefficient at that
  token varies by less than 0.00001 across captions.
- **Attention reads mostly that token:** 76% to 82% of its weight.
- **One constant per layer is the wrong summary here.** It is the plain mean over 77
  tokens, most of them padding. The start token's coefficient is 2.5 (Flash Diffusion) to
  15 (LCM-LoRA) times that mean, and in 5 of Flash Diffusion's 16 value layers it has the
  opposite sign.
- **It hurts Flash Diffusion most because that is where its change is:** 25% of its weight
  energy is in these value layers, against 1% to 5% for the other four.

**Two constants where the layer reads the prompt.** In the 32 key and value layers of
cross-attention the single constant was replaced by two: one for the start token and one
for the other 76 tokens. Both come from the development prompts and are the same for every
prompt. All other layers keep one constant. PickScore differences are against the full
adapter.

| Method | One constant per layer | Two constants in those 32 layers | Share of the full adapter's gain: one, two |
|---|---|---|---|
| LCM-LoRA | -0.23 [-0.41, -0.05] | +0.10 [-0.07, +0.28] | 93%, 103% |
| TCD | -0.08 [-0.22, +0.05] | +0.08 [-0.05, +0.20] | 97%, 102% |
| PCM | -0.17 [-0.32, -0.02] | -0.01 [-0.16, +0.14] | 94%, 100% |
| Hyper-SD | +0.01 [-0.12, +0.14] | +0.09 [-0.05, +0.22] | 100%, 103% |
| Flash Diffusion | -0.77 [-0.92, -0.62] | -0.35 [-0.48, -0.23] | 79%, 90% |

- **In Flash Diffusion's value layers the loss disappears:** from 1.18 points to 0.04
  [-0.12, +0.05] against the top direction, with the other layers unchanged.
- **With every layer constant, Flash Diffusion's loss falls by more than half.** 0.35
  points against the full adapter, of which 0.13 is the cost of rank 1 itself. What is
  left against the top direction, 0.22, is close to the sum of the single groups (keys
  0.08, outputs 0.04, values 0.04).
- **The other four methods now keep 100% to 103% of the full adapter's gain.** LCM-LoRA's
  loss is gone (+0.32 [+0.21, +0.44] against one constant).
- **The shift is still independent of the prompt.** It needs 32 numbers more than section
  7's version: a second constant in each of the 32 layers.
- **Limits.** 100 captions, one seed, and the numbers differ a little from section 7's at
  500 captions. The split was thought of after the first results on these captions, so it
  had to be repeated on fresh ones; section 7 at scale does that, with the same result.
  Why the base model's attention puts most of its weight on the start token was not looked
  at.

## 16. On fine-tuned versions of the base model

Public adapters are trained on the base model and then used on community fine-tunes of it.
The reduced forms of the earlier sections were applied to two fine-tunes in the same way.
Nothing was fitted or trained on a fine-tune: the directions, constants, scale factors and
trained strengths all come from the base model.

| Fine-tune | Source | Change of the UNet weights, relative to the base weights | The same, in units of LCM-LoRA's change |
|---|---|---:|---:|
| DreamShaper 8 | `Lykon/dreamshaper-8` | 0.215 | 136 |
| Realistic Vision 5.1 | `SG161222/Realistic_Vision_V5.1_noVAE` | 0.168 | 107 |

The change is taken over the 278 layers the adapters change. Both fine-tunes are over a
hundred times further from the base model than an adapter moves it. Each is run with its
own UNet, VAE and text encoder.

100 COCO captions (those of section 7, same seeds), 4 steps without guidance unless stated,
each method with its own sampler. PickScore; in brackets the share of the full adapter's
gain over the same model without an adapter.

| Reference | Base model | DreamShaper 8 | Realistic Vision 5.1 |
|---|---:|---:|---:|
| 25 steps, guidance 7.5 | 21.68 | 22.47 | 22.60 |
| 4 steps, guidance 7.5 | 20.49 | 20.70 | 20.52 |
| 4 steps, no adapter, LCM sampler | 17.87 | 19.23 | 18.90 |
| 4 steps, no adapter, TCD sampler | 18.35 | 20.12 | 19.89 |
| 4 steps, no adapter, DDIM | 18.78 | 20.30 | 20.06 |

| Method | Version | Base model | DreamShaper 8 | Minus full | Realistic Vision 5.1 | Minus full |
|---|---|---:|---:|---|---:|---|
| LCM | full | 21.29 | 22.22 | | 22.28 | |
| | rank 1 | 21.29 (100%) | 22.27 (102%) | +0.05 [-0.02, +0.12] | 22.27 (100%) | -0.02 [-0.11, +0.07] |
| | constant per layer | 21.07 (93%) | 22.50 (110%) | +0.28 [+0.18, +0.39] | 22.40 (103%) | +0.12 [-0.02, +0.25] |
| | from the other four methods | 21.39 (103%) | 22.53 (111%) | +0.32 [+0.17, +0.46] | 22.51 (107%) | +0.23 [+0.08, +0.38] |
| TCD | full | 21.42 | 22.45 | | 22.41 | |
| | rank 1 | 21.38 (99%) | 22.47 (101%) | +0.01 [-0.04, +0.06] | 22.37 (99%) | -0.04 [-0.09, +0.02] |
| | constant per layer | 21.34 (97%) | 22.62 (107%) | +0.17 [+0.07, +0.27] | 22.50 (104%) | +0.09 [-0.02, +0.21] |
| | from the other four methods | 21.59 (105%) | 22.47 (101%) | +0.02 [-0.06, +0.10] | 22.43 (101%) | +0.02 [-0.07, +0.11] |
| PCM | full | 21.70 | 22.49 | | 22.49 | |
| | rank 1 | 21.65 (98%) | 22.60 (105%) | +0.10 [+0.03, +0.18] | 22.47 (99%) | -0.02 [-0.10, +0.06] |
| | constant per layer | 21.53 (94%) | 22.49 (100%) | -0.00 [-0.13, +0.12] | 22.50 (101%) | +0.01 [-0.09, +0.12] |
| | from the other four methods | 20.92 (73%) | 22.10 (82%) | -0.40 [-0.53, -0.26] | 22.00 (80%) | -0.49 [-0.61, -0.37] |
| Hyper-SD | full | 21.92 | 22.60 | | 22.63 | |
| | rank 1 | 21.85 (98%) | 22.54 (97%) | -0.06 [-0.15, +0.03] | 22.57 (98%) | -0.06 [-0.16, +0.04] |
| | constant per layer | 21.93 (100%) | 22.49 (95%) | -0.11 [-0.23, +0.00] | 22.42 (92%) | -0.20 [-0.33, -0.08] |
| | from the other four methods | 20.91 (68%) | 22.19 (82%) | -0.41 [-0.53, -0.30] | 22.07 (78%) | -0.56 [-0.70, -0.42] |
| Flash | full | 21.50 | 22.31 | | 22.42 | |
| | rank 1 | 21.36 (96%) | 22.16 (95%) | -0.15 [-0.23, -0.07] | 22.16 (93%) | -0.26 [-0.34, -0.17] |
| | constant per layer | 20.73 (79%) | 22.04 (91%) | -0.27 [-0.39, -0.16] | 22.08 (90%) | -0.34 [-0.45, -0.23] |
| | from the other four methods | 21.40 (97%) | 22.36 (101%) | +0.04 [-0.08, +0.16] | 22.31 (97%) | -0.10 [-0.25, +0.04] |

"Constant per layer" is section 7's single constant, fitted on the base model. "From the
other four methods" is section 11's adapter, with the scale factor chosen on the base
model.

![DreamShaper 8, two captions. Rows 1 to 3: LCM-LoRA, TCD, Hyper-SD, each with no adapter, full adapter, rank 1, constant per layer, adapter from the other four methods. Row 4: 25 guided steps, 4 guided steps, 4 steps without an adapter, trained strengths on the shared direction, trained strengths on the gradient direction](../results/study/s18_finetune_ds8.jpg)

*DreamShaper 8, two captions. Rows 1 to 3: LCM-LoRA, TCD and Hyper-SD, each with no
adapter, full adapter, rank 1, constant per layer, adapter from the other four methods.
Row 4: 25 guided steps, 4 guided steps, 4 steps without an adapter, strengths trained on
the shared direction, strengths trained on the gradient direction.*

![Realistic Vision 5.1, same layout](../results/study/s18_finetune_rv51.jpg)

*Realistic Vision 5.1, same layout.*

**Strengths trained on the base model** (sections 8 and 12; the runs at the fixed learning
rate), with the gain over the same model at 4 DDIM steps without an adapter.

| Direction of the trained strengths | Base model | DreamShaper 8 | Realistic Vision 5.1 |
|---|---:|---:|---:|
| Shared by the five methods | 20.90 (+2.11) | 21.99 (+1.69) | 21.97 (+1.91) |
| Loss gradient at the base weights | 20.75 (+1.97) | 21.81 (+1.52) | 21.85 (+1.79) |

- **The full adapters work on the fine-tunes, as in practice.** They score 22.2 to 22.6,
  level with each fine-tune's own 25 guided steps.
- **Rank 1 carries over.** Within 0.10 points of the full adapter on four methods on both
  fine-tunes. Flash Diffusion loses 0.15 and 0.26, against 0.13 on the base model.
- **Constants fitted on the base model carry over.** They keep 90% to 110% of the full
  adapter's gain. The constants were measured from the base model's activations and the
  fine-tune's are never consulted. Flash Diffusion loses less than on the base model (0.27
  and 0.34 against 0.77).
- **The adapter built from the other four methods carries over.** As on the base model it
  matches or beats the host's own for LCM-LoRA, TCD and Flash Diffusion. For PCM and
  Hyper-SD it keeps 78% to 82% of the gain (73% and 68% on the base model).
- **Trained strengths keep most of their gain.** 80% and 90% of the gain on the base model
  for the shared direction, 77% and 91% for the gradient direction, which involves no
  public adapter. They end at 21.8 to 22.0, below every full adapter on the same model
  (22.2 to 22.6).
- **The baseline is higher on the fine-tunes.** Without an adapter they score 1.0 to 1.8
  points above the base model at 4 steps, so some gains are smaller in points while the
  shares hold.
- **CMMD stays in the same range.** Against COCO photos, constants give 0.42 to 0.59 and
  the full adapters 0.43 to 0.60 on Realistic Vision 5.1; 0.68 to 1.03 and 0.74 to 1.10 on
  DreamShaper 8, whose style is further from photographs. Without an adapter it is 1.9 to
  2.7.
- **Limits.** Two fine-tunes of one base model, 100 captions, one seed. PickScore favours
  both fine-tunes' styles, so scores compare within a model, not across models. The two
  constants of section 15 were not tried here; they are in the larger run below.

### At 500 captions, and three more fine-tunes

Run on 30 November on the rented GPU machine (section 7). The same test on 500 captions,
with section 15's two constants as a further version and three more fine-tunes. The
base-model column is the same run on the base model. Nothing was fitted or trained on a
fine-tune.

| Fine-tune | Source | Change of the UNet weights, relative to the base weights | The same, in units of LCM-LoRA's change |
|---|---|---:|---:|
| DreamShaper 8 | `Lykon/dreamshaper-8` | 0.215 | 136 |
| Realistic Vision 5.1 | `SG161222/Realistic_Vision_V5.1_noVAE` | 0.168 | 107 |
| epiCRealism | `emilianJR/epiCRealism` | 0.193 | 123 |
| Counterfeit V2.5 (anime) | `gsdf/Counterfeit-V2.5` | 0.272 | 173 |
| Openjourney v4 | `prompthero/openjourney-v4` | 0.002 | 1 |

Openjourney v4's UNet differs from the base model by 0.2% in these layers, about as much
as one LCM-LoRA. Its column is close to a repeat of the base model and is not counted as a
separate fine-tune below.

| Reference (PickScore) | Base model | DreamShaper 8 | Realistic Vision 5.1 | epiCRealism | Counterfeit V2.5 | Openjourney v4 |
|---|---:|---:|---:|---:|---:|---:|
| 25 steps, guidance 7.5 | 21.55 | 22.33 | 22.44 | 22.49 | 21.13 | 21.66 |
| 4 steps, guidance 7.5 | 20.43 | 20.58 | 20.50 | 20.53 | 20.10 | 20.65 |
| 4 steps, no adapter, LCM sampler | 17.85 | 19.02 | 18.87 | 19.25 | 17.84 | 18.12 |
| 4 steps, no adapter, TCD sampler | 18.28 | 19.90 | 19.67 | 20.06 | 18.18 | 18.77 |
| 4 steps, no adapter, DDIM | 18.71 | 20.10 | 19.88 | 20.32 | 18.40 | 19.10 |

PickScore minus the full adapter on the same model, with the share of the full adapter's
gain in brackets. A star marks a difference whose 95% interval excludes zero; the intervals
are 0.04 to 0.15 points wide.

| Method | Version | Base model | DreamShaper 8 | Realistic Vision 5.1 | epiCRealism | Counterfeit V2.5 | Openjourney v4 |
|---|---|---|---|---|---|---|---|
| LCM | full (PickScore) | 21.21 | 22.13 | 22.10 | 22.15 | 20.72 | 21.38 |
| | rank 1 | -0.02 (99%) | +0.04 (101%)* | +0.00 (100%) | +0.02 (101%) | +0.03 (101%) | -0.02 (99%) |
| | constant per layer | -0.15 (96%)* | +0.24 (108%)* | +0.18 (105%)* | +0.11 (104%)* | -0.32 (89%)* | +0.07 (102%)* |
| | two constants | +0.10 (103%)* | +0.27 (109%)* | +0.27 (108%)* | +0.17 (106%)* | +0.01 (100%) | +0.20 (106%)* |
| | from the other four methods | +0.10 (103%)* | +0.19 (106%)* | +0.23 (107%)* | +0.19 (107%)* | +0.20 (107%)* | -0.12 (96%)* |
| TCD | full (PickScore) | 21.32 | 22.31 | 22.31 | 22.28 | 20.88 | 21.46 |
| | rank 1 | -0.02 (99%) | +0.00 (100%) | -0.03 (99%)* | -0.00 (100%) | -0.00 (100%) | -0.00 (100%) |
| | constant per layer | -0.04 (99%) | +0.12 (105%)* | +0.09 (103%)* | +0.07 (103%)* | -0.18 (93%)* | +0.10 (104%)* |
| | two constants | +0.05 (102%) | +0.12 (105%)* | +0.11 (104%)* | +0.08 (104%)* | -0.04 (98%) | +0.13 (105%)* |
| | from the other four methods | +0.14 (105%)* | +0.04 (102%)* | -0.01 (100%) | +0.03 (101%) | +0.00 (100%) | +0.15 (106%)* |
| PCM | full (PickScore) | 21.49 | 22.30 | 22.36 | 22.38 | 20.89 | 21.56 |
| | rank 1 | +0.03 (101%) | +0.06 (103%)* | +0.00 (100%) | +0.02 (101%) | +0.05 (102%)* | +0.07 (103%)* |
| | constant per layer | -0.01 (100%) | +0.02 (101%) | -0.01 (100%) | -0.02 (99%) | -0.22 (91%)* | +0.15 (106%)* |
| | two constants | +0.10 (104%)* | +0.06 (103%)* | +0.03 (101%) | -0.00 (100%) | -0.05 (98%) | +0.19 (108%)* |
| | from the other four methods | -0.65 (77%)* | -0.36 (83%)* | -0.50 (80%)* | -0.32 (84%)* | -0.60 (76%)* | -0.44 (82%)* |
| Hyper-SD | full (PickScore) | 21.79 | 22.41 | 22.49 | 22.50 | 20.99 | 21.67 |
| | rank 1 | -0.04 (99%)* | -0.02 (99%) | -0.05 (98%)* | -0.04 (98%)* | -0.16 (94%)* | -0.10 (96%)* |
| | constant per layer | -0.04 (99%) | -0.09 (96%)* | -0.16 (94%)* | -0.17 (92%)* | -0.27 (90%)* | -0.00 (100%) |
| | two constants | +0.04 (101%) | -0.15 (94%)* | -0.21 (92%)* | -0.23 (90%)* | -0.24 (91%)* | -0.01 (100%) |
| | from the other four methods | -0.92 (70%)* | -0.42 (82%)* | -0.57 (78%)* | -0.40 (82%)* | -0.65 (75%)* | -0.50 (80%)* |
| Flash | full (PickScore) | 21.50 | 22.19 | 22.24 | 22.23 | 20.58 | 21.64 |
| | rank 1 | -0.20 (95%)* | -0.14 (96%)* | -0.23 (93%)* | -0.18 (94%)* | -0.25 (91%)* | -0.17 (95%)* |
| | constant per layer | -0.71 (81%)* | -0.21 (93%)* | -0.29 (91%)* | -0.20 (93%)* | -0.88 (68%)* | -0.46 (87%)* |
| | two constants | -0.37 (90%)* | -0.15 (95%)* | -0.21 (94%)* | -0.16 (95%)* | -0.46 (83%)* | -0.27 (92%)* |
| | from the other four methods | -0.21 (94%)* | +0.02 (101%) | -0.09 (97%)* | -0.02 (99%) | +0.19 (107%)* | -0.31 (91%)* |

![Counterfeit V2.5, two captions, same layout as the two sheets above](../results/study/s18_finetune_cf25.jpg)

*Counterfeit V2.5, same layout as the two sheets above. The two sheets above were made
again from this run.*

Strengths trained on the base model (the pilot runs at the fixed learning rate), with the
gain over the same model at 4 DDIM steps without an adapter:

| Direction of the trained strengths | Base model | DreamShaper 8 | Realistic Vision 5.1 | epiCRealism | Counterfeit V2.5 | Openjourney v4 |
|---|---:|---:|---:|---:|---:|---:|
| Shared by the five methods | 20.78 (+2.07) | 21.77 (+1.67) | 21.80 (+1.92) | 22.02 (+1.71) | 20.25 (+1.85) | 20.97 (+1.87) |
| Loss gradient at the base weights | 20.65 (+1.93) | 21.63 (+1.53) | 21.69 (+1.81) | 21.88 (+1.57) | 20.19 (+1.79) | 20.93 (+1.83) |

- **Rank 1 carries over to every fine-tune.** It keeps 91% to 103% of the full adapter's
  gain in all 25 cells. The lowest cells are Flash Diffusion (91% to 96%), as on the base
  model, and Hyper-SD on Counterfeit V2.5 (94%).
- **Constants fitted on the base model carry over to three of the four.** On DreamShaper
  8, Realistic Vision 5.1 and epiCRealism one constant per layer keeps 91% to 108% and two
  constants 90% to 109%. For LCM-LoRA and TCD the constants score above the full adapter
  there.
- **The anime model is the hard case.** On Counterfeit V2.5 one constant loses 0.18 to 0.32
  points on four methods (89% to 93%) and 0.88 on Flash Diffusion (68%). The second
  constant recovers most of it: 98% to 100% on LCM-LoRA, TCD and PCM, 91% on Hyper-SD and
  83% on Flash Diffusion.
- **The second constant helps Flash Diffusion on every model,** by 0.04 to 0.42 points.
  Hyper-SD does not gain from it: on DreamShaper 8, Realistic Vision 5.1 and epiCRealism
  it is 0.05 to 0.06 lower with two constants than with one.
- **The adapter built from the other four methods behaves as on the base model.** It
  matches or beats the host's own for LCM-LoRA, TCD and Flash Diffusion (97% to 107% on the
  four fine-tunes) and keeps 75% to 84% for PCM and Hyper-SD.
- **Trained strengths keep 81% to 93% of their base-model gain** on the four fine-tunes
  with the shared direction, and 79% to 94% with the gradient direction.
- **CMMD against COCO photos:** with the full adapters 0.42 to 0.60 on Realistic Vision
  5.1, 0.45 to 0.55 on epiCRealism, 0.77 to 1.11 on DreamShaper 8 and 2.45 to 2.90 on
  Counterfeit V2.5, whose drawings are far from photographs. One constant per layer gives
  0.41 to 0.54, 0.43 to 0.53, 0.72 to 1.10 and 2.65 to 3.06.
- **Limits.** One seed. Four fine-tunes that differ from the base model, one of them an
  anime model. PickScore compares within a model, not across models.

## 17. Rank 1 and the constant on SD3 Medium and FLUX.1-dev

Section 5 compared the adapters of these two transformer models in weights only. Here they
are run (30 November, rented GPU machine): 100 COCO captions, one seed, 1024 px, scored at
512 px. Each adapter runs with the steps, guidance, LoRA scale and sampler of its release.
"No adapter" is the base model with the same settings, and the reference is the base model
at 28 steps. The constants are the mean coefficient of the top direction over positions
and the 16 development prompts, as in section 4, one per layer or one per layer and step.

| Model | Adapter | LoRA scale | Steps | Guidance | Sampler |
|---|---|---:|---:|---:|---|
| SD3 Medium | Hyper-SD | 0.125 | 4 | 3.0 | Euler, shift 3 |
| | PCM | 1 | 4 | 1.2 | Euler on PCM's four time points, shift 3 |
| | Flash Diffusion | 0.125 | 4 | 0 | Re-noising after every step |
| FLUX.1-dev | Hyper-SD | 0.125 | 8 | 3.5 | Euler |
| | Turbo-Alpha | 1 | 8 | 3.5 | Euler |
| | TDD | 0.125 | 8 | 2.0 | Euler, 256 prompt tokens |

The top direction per layer holds 85% to 99% of the energy for five of the six adapters
and 37% for Turbo-Alpha. SD3 Medium runs in float32 without its T5 text encoder, as Flash Diffusion's release does
(base reference: 28 steps, guidance 7.0). FLUX.1-dev runs in bfloat16 with its transformer
spread over two GPUs (base reference: 28 steps, guidance 3.5).

![SD3 Medium, two captions. Rows: Hyper-SD, PCM, Flash Diffusion, each with no adapter, full adapter, rank 1, one constant per layer and step, one constant per layer. Last row: the base model at 28 steps](../results/study/s20_sd3.jpg)

*SD3 Medium, two captions. Rows: Hyper-SD, PCM, Flash Diffusion. In each group of five: no
adapter, full adapter, rank 1, one constant per layer and step, one constant per layer.
Last row: the base model at 28 steps.*

**SD3 Medium.** The base model at 28 steps scores 22.80 (CLIP 0.324, CMMD 0.52).

| Adapter | Version | CLIP | PickScore | CMMD | PickScore minus full | Gain kept | Wins against full | LPIPS to the full adapter's image |
|---|---|---:|---:|---:|---|---:|---:|---:|
| Hyper-SD, 4 steps | no adapter | 0.309 | 20.62 | 1.49 | -1.88 [-2.12, -1.65] | | 0.04 | 0.67 |
| | full | 0.322 | 22.50 | 0.49 | | | | |
| | rank 1 | 0.324 | 22.45 | 0.48 | -0.05 [-0.13, +0.04] | 98% | 0.44 | 0.32 |
| | constant per layer and step | 0.323 | 22.42 | 0.44 | -0.09 [-0.21, +0.02] | 95% | 0.47 | 0.35 |
| | constant per layer | 0.322 | 22.31 | 0.46 | -0.20 [-0.30, -0.09] | 90% | 0.38 | 0.43 |
| PCM, 4 steps | no adapter | 0.290 | 20.00 | 2.04 | -2.50 [-2.76, -2.25] | | 0.00 | 0.74 |
| | full | 0.319 | 22.50 | 0.58 | | | | |
| | rank 1 | 0.319 | 22.52 | 0.61 | +0.02 [-0.02, +0.07] | 101% | 0.46 | 0.07 |
| | constant per layer and step | 0.319 | 22.56 | 0.61 | +0.06 [+0.01, +0.12] | 103% | 0.61 | 0.09 |
| | constant per layer | 0.319 | 22.57 | 0.46 | +0.07 [-0.01, +0.16] | 103% | 0.57 | 0.38 |
| Flash Diffusion, 4 steps | no adapter | 0.234 | 18.56 | 3.03 | -4.12 [-4.41, -3.84] | | 0.00 | 0.83 |
| | full | 0.322 | 22.68 | 0.62 | | | | |
| | rank 1 | 0.322 | 22.64 | 0.63 | -0.03 [-0.08, +0.01] | 99% | 0.39 | 0.06 |
| | constant per layer and step | 0.323 | 22.64 | 0.54 | -0.03 [-0.09, +0.02] | 99% | 0.45 | 0.10 |
| | constant per layer | 0.324 | 22.58 | 0.35 | -0.10 [-0.22, +0.01] | 98% | 0.39 | 0.32 |

- **Both reduced forms work on SD3 Medium.** The adapters add 1.9 to 4.1 PickScore points
  over the base model with the same settings. Rank 1 keeps 98% to 101% of that and no
  interval excludes zero. One constant per layer keeps 90% to 103%.
- **Hyper-SD is the one measurable loss with a single constant:** 0.20 points [0.09, 0.30].
  With one constant per step it is 0.09, and the interval includes zero.
- **Flash Diffusion is not an exception here.** With one constant per layer it keeps 98%
  of its gain, against 80% on SD 1.5.
- **For PCM and Flash Diffusion, rank 1 gives nearly the full adapter's image** (LPIPS 0.07
  and 0.06). The constant per layer gives a different image of the same quality (0.32 to
  0.43), as on SD 1.5.
- **CMMD does not get worse:** the constant per layer gives 0.35 to 0.46, the full
  adapters 0.49 to 0.62.

![FLUX.1-dev, two captions. Rows: Hyper-SD, Turbo-Alpha, TDD, each with no adapter, full adapter, rank 1, one constant per layer and step, one constant per layer. Last row: the base model at 28 steps](../results/study/s20_flux.jpg)

*FLUX.1-dev, same layout. Rows: Hyper-SD, Turbo-Alpha, TDD.*

**FLUX.1-dev.** The base model at 28 steps scores 23.29 (CLIP 0.314, CMMD 0.73).

| Adapter | Version | CLIP | PickScore | CMMD | PickScore minus full | Gain kept | Wins against full | LPIPS to the full adapter's image |
|---|---|---:|---:|---:|---|---:|---:|---:|
| Hyper-SD, 8 steps | no adapter | 0.319 | 22.95 | 0.56 | -0.45 [-0.60, -0.30] | | 0.26 | 0.53 |
| | full | 0.314 | 23.40 | 0.75 | | | | |
| | rank 1 | 0.315 | 23.35 | 0.74 | -0.05 [-0.08, -0.01] | 90% | 0.49 | 0.13 |
| | constant per layer and step | 0.315 | 23.33 | 0.73 | -0.07 [-0.14, -0.01] | 84% | 0.38 | 0.22 |
| | constant per layer | 0.316 | 23.23 | 0.73 | -0.17 [-0.25, -0.09] | 63% | 0.30 | 0.31 |
| Turbo-Alpha, 8 steps | no adapter | 0.319 | 22.95 | 0.56 | -0.41 [-0.54, -0.28] | | 0.22 | 0.47 |
| | full | 0.313 | 23.36 | 0.73 | | | | |
| | rank 1 | 0.317 | 23.24 | 0.67 | -0.12 [-0.21, -0.03] | 71% | 0.40 | 0.34 |
| | constant per layer and step | 0.317 | 23.27 | 0.65 | -0.09 [-0.19, +0.00] | 78% | 0.42 | 0.33 |
| | constant per layer | 0.316 | 23.26 | 0.68 | -0.11 [-0.20, -0.01] | 74% | 0.39 | 0.34 |
| TDD, 8 steps | no adapter | 0.319 | 22.92 | 0.56 | -0.08 [-0.22, +0.05] | | 0.44 | 0.52 |
| | full | 0.313 | 23.00 | 0.71 | | | | |
| | rank 1 | 0.314 | 22.97 | 0.69 | -0.03 [-0.10, +0.03] | | 0.52 | 0.11 |
| | constant per layer and step | 0.314 | 22.91 | 0.65 | -0.09 [-0.18, +0.01] | | 0.34 | 0.20 |
| | constant per layer | 0.314 | 22.96 | 0.65 | -0.04 [-0.14, +0.06] | | 0.51 | 0.29 |

- **On FLUX.1-dev this test has little room.** At 8 steps the base model without an
  adapter already scores 22.95, which is 0.34 below its own 28 steps. Hyper-SD and
  Turbo-Alpha add 0.45 and 0.41 points. TDD adds 0.08 and the interval includes zero, so
  its rows test nothing and no share is given for them.
- **Rank 1 keeps most of the small gain for Hyper-SD (90%) and less for Turbo-Alpha
  (71%).** Turbo-Alpha is the adapter whose top direction holds 37% of the energy, so a
  loss was expected.
- **One constant per layer keeps 63% (Hyper-SD) and 74% (Turbo-Alpha).** In points the
  losses are 0.17 and 0.11, about the size of Hyper-SD's loss on SD3 Medium (0.20). Against
  a gain of 0.4 points they are a large share.
- **By CMMD the base model without an adapter is closest to the COCO photos** (0.56,
  against 0.71 to 0.75 with an adapter and 0.73 at 28 steps). The image sheet shows why
  the room is small: the 8-step images without an adapter are already sharp.
- **So FLUX.1-dev neither confirms nor contradicts the SD3 result.** A test at fewer steps,
  where the base model fails, would be needed.
- **Limits of this section.** 100 captions, one seed, no FID. SD3 Medium without T5. The
  two constants of section 15 were not tried on either model. Settings follow each
  release; no setting was tuned.

## 18. The direction in a distribution-matching and an adversarial loss

Sections 12 and 13 took the gradient at the base weights for a plain teacher-matching loss
and for LCM's consistency loss. DMD2, Flash Diffusion, Hyper-SD and PCM add two other kinds
of term, and each needs a second network. Here each second network is put in the simplest
state it has at the start of training. These definitions are our choices.

- **Student.** The base model as a one-step denoiser: the latent of a COCO photo is noised
  to one of the timesteps 999, 749, 499, 249 and the student predicts the clean latent. The
  prediction is noised again to a random timestep before either loss sees it, as in DMD2.
- **Distribution matching,** in DMD2's form. A "real" model (the base model with guidance
  7.5) and a "fake" model of the student's outputs both predict the clean latent, and their
  difference is the gradient on the student's output. Training starts the fake model as a
  copy of the base model, and the gradient is taken there. The difference is then the base
  model's own guidance term.
- **Adversarial.** The discriminator is a small head on the bottleneck features of the
  frozen base UNet, the design DMD2, SDXL-Lightning and Flash Diffusion share. A head is
  trained to tell photo latents from the student's predictions on half of the images, and
  the student's gradient is taken on the other half; then the halves swap. The head stops
  at the pass where its loss on a fifth of its training images, kept aside, is lowest.

400 COCO photos with their captions, used for no score. The top direction per layer of each
gradient is compared as in section 12.

| Gradient against | Distribution matching: output side | Input side | Layers going down the gradient | Adversarial: output side | Input side | Layers going down the gradient |
|---|---:|---:|---:|---:|---:|---:|
| The direction the five methods share | 0.33 | 0.59 | 96% | 0.30 | 0.59 | 93% |
| LCM-LoRA | 0.33 | 0.61 | 93% | 0.31 | 0.61 | 92% |
| TCD | 0.31 | 0.45 | 96% | 0.29 | 0.45 | 94% |
| PCM (4-step, LCM-like) | 0.23, 0.24 | 0.34, 0.41 | 92%, 93% | 0.20, 0.26 | 0.34, 0.40 | 92%, 91% |
| Flash Diffusion | 0.18 | 0.30 | 83% | 0.20 | 0.30 | 80% |
| Hyper-SD 1, 2, 4, 8-step | 0.21, 0.21, 0.19, 0.17 | 0.31 to 0.37 | 79% to 84% | 0.18, 0.17, 0.15, 0.13 | 0.31 to 0.37 | 81% to 85% |
| Fully fine-tuned: DMD2, LCM, 2-Rectified Flow | 0.14, 0.13, 0.09 | 0.33, 0.37, 0.12 | 68%, 69%, 56% | 0.17, 0.14, 0.08 | 0.33, 0.37, 0.12 | 75%, 72%, 49% |
| Style adapters (3) | 0.03 to 0.05 | 0.09 to 0.19 | 44% to 66% | 0.03 to 0.04 | 0.10 to 0.20 | 38% to 44% |
| Random directions | 0.03 | | | 0.03 | | |
| The plain loss's gradient (section 12) | 0.61 | 0.86 | 97% | 0.50 | 0.88 | 93% |
| The consistency loss's gradient (section 13) | 0.72 | 0.92 | 99% | 0.59 | 0.93 | 95% |
| The other of these two gradients | 0.52 | 0.93 | 96% | 0.52 | 0.93 | 96% |
| Its own two halves (even against odd images) | 0.57 | 0.89 | | 0.66 | 0.92 | |

- **Both gradients agree with the shared direction at about 0.3** (0.33 and 0.30), against
  0.03 for random directions and 0.03 to 0.05 for the style adapters. The plain loss gave
  0.44 and the consistency loss 0.40. In 96% and 93% of the layers the shared direction
  goes down these gradients.
- **Four losses point much the same way.** The four gradients agree with each other at 0.50
  to 0.72. The two halves of the images agree at 0.57 and 0.66 for these two losses, so
  the agreement between losses is about as high as 400 images can show.
- **A loss does not pick out the methods that use it.** Flash Diffusion is trained with
  distribution-matching and adversarial terms, yet it agrees with these two gradients at
  0.18 and 0.20. LCM-LoRA and TCD, which use neither term, agree at 0.29 to 0.33. Among the
  fully fine-tuned models, DMD2, trained with both terms, is no closer (0.14 and 0.17) than
  the LCM model (0.13 and 0.14). The order of the methods is the one sections 12 and 13
  found: LCM-LoRA and TCD closest, Hyper-SD furthest.
- **Where they agree.** With the shared direction the agreement is highest in the up
  blocks (0.36 and 0.34) and lowest in the down blocks (0.21 and 0.19); by layer type it is
  lowest in cross-attention (0.23 and 0.17).
- **The discriminator is weak at low noise.** The two heads are right on 72% of the images
  they were not trained on: 82% to 87% at timestep 999 and 52% to 54% at 249. The
  adversarial gradient therefore comes mostly from the noisier timesteps.
- **Limits.** All four gradients pass through the same network at the same weights, which
  by itself gives them something in common; the comparison that carries the result is
  with the adapters and the controls. The second networks are in their starting state, not
  as they are later in training. The distribution-matching gradient at the start is the
  guidance term, so it also restates section 4's link to guidance. 400 images, one base
  model.

## 19. The main test read as a non-inferiority test, with two references

Sections 7 to 18 report how much of an adapter's PickScore gain a reduced form keeps. That
share depends on what the gain is measured from. This section reads the scores of the run
at scale again, with no new image (study 29; 5,000 captions, seeds 0 to 2, scored on the
rented machine).

- **Primary reading:** the PickScore difference between a reduced form and the same
  adapter's full version, per caption, seeds averaged, with a bootstrap interval over
  captions. A form is "not worse by more than a margin" when the lower end of the interval
  is above minus the margin. Two margins are shown, 0.1 and 0.2 points. Both were
  proposals when this section was read. Since 10 December 2026 the
  [analysis plan](ANALYSIS_PLAN.md) makes 0.1 the margin that decides and 0.2 a
  sensitivity reading.
- **Secondary reading:** the share of the gain kept, against two floors. A: the base model
  at 4 DDIM steps without guidance, the same floor for every method (18.71). B: the base
  model at 4 DDIM steps with guidance 7.5, which costs 8 network evaluations (20.42). The
  base model at 25 guided steps scores 21.51.

Difference from the full adapter in PickScore points, with 95% intervals. The per-step
constant uses image seed 0 for the form, the full adapter and both floors. The other forms
and the standalone full and base scores use all three image seeds. This corrects an earlier
comparison of single-seed results with three-seed references. The margin decisions are unchanged.

| Method (full) | Rank 1 | One constant per layer | Two constants | One per layer and step | Full minus guided base (B) |
|---|---:|---:|---:|---:|---:|
| LCM-LoRA (21.13) | −0.01 [−0.01, 0.00] | −0.12 [−0.13, −0.10] | +0.17 [+0.15, +0.18] | −0.21 [−0.23, −0.19] | +0.70 |
| TCD (21.26) | −0.02 [−0.02, −0.01] | +0.01 [0.00, +0.02] | +0.11 [+0.10, +0.12] | −0.07 [−0.08, −0.06] | +0.84 |
| PCM (21.41) | +0.03 [+0.03, +0.04] | +0.02 [+0.01, +0.03] | +0.13 [+0.12, +0.14] | −0.07 [−0.08, −0.05] | +0.98 |
| Hyper-SD (21.71) | −0.04 [−0.05, −0.04] | −0.03 [−0.04, −0.01] | +0.05 [+0.04, +0.06] | −0.16 [−0.17, −0.14] | +1.29 |
| Flash Diffusion (21.45) | −0.20 [−0.20, −0.19] | −0.72 [−0.74, −0.71] | −0.39 [−0.40, −0.38] | −0.57 [−0.59, −0.55] | +1.03 |

Share of the gain kept against floor A and against floor B:

| Method | Rank 1 (A / B) | One constant (A / B) | Two constants (A / B) | One per layer and step (A / B) |
|---|---:|---:|---:|---:|
| LCM-LoRA | 100% / 99% | 95% / 83% | 107% / 124% | 91% / 70% |
| TCD | 99% / 98% | 100% / 101% | 104% / 113% | 97% / 92% |
| PCM | 101% / 103% | 101% / 102% | 105% / 113% | 98% / 93% |
| Hyper-SD | 99% / 97% | 99% / 98% | 102% / 104% | 95% / 88% |
| Flash Diffusion | 93% / 81% | 74% / 30% | 86% / 62% | 79% / 44% |

- **At a margin of 0.1 points, two constants pass on four methods and one constant on
  three.** Two constants are above the full adapter on LCM-LoRA, TCD, PCM and Hyper-SD.
  One constant passes on TCD, PCM and Hyper-SD and fails on LCM-LoRA (−0.12); at 0.2 it
  passes there too. Rank 1 passes on those four at either margin.
- **Flash Diffusion fails every form at either margin,** rank 1 included (−0.20, lower end
  −0.205).
- **How large is 0.1.** Two public adapters differ by more: LCM-LoRA is 0.14 below TCD,
  TCD 0.14 below PCM, PCM 0.31 below Hyper-SD. Two seeds of the same adapter differ by at
  most 0.016 in the mean. A margin of 0.2 would call LCM-LoRA and TCD equivalent.
- **Against the guided base the picture of the four methods stays and Flash Diffusion's
  gets worse.** The full adapters are 0.70 to 1.29 points above the base model with
  guidance at 8 evaluations, not the 2.7 to 3.6 of section 7. Of that smaller gain, one
  constant keeps 83% on LCM-LoRA and 98% to 102% on TCD, PCM and Hyper-SD; on Flash
  Diffusion it keeps 30% and two constants 62%.
- **The floor of section 7 was not the same for every method.** There the adapter-free arm
  used each method's own sampler; with the LCM sampler the base model scores 17.85, with
  DDIM 18.71. That made the gain of LCM-LoRA and Flash Diffusion 0.86 points larger. With
  the common floor Flash Diffusion's one-constant share is 74%, not 80%.
- **The adapter built from the other four methods (section 11, 1,000 captions, image seed 0)**
  is above the host's own adapter on LCM-LoRA (+0.09 [+0.04, +0.14]) and TCD (+0.15
  [+0.12, +0.18]) and fails either margin on PCM (−0.62), Hyper-SD (−0.88) and Flash
  Diffusion (−0.25). Against floor B on the same seed it keeps 112%, 117%, 40%, 33% and 76%.
- **The free vector and the trained strengths on the shared direction (section 8) are
  above the guided base and below every public adapter.** All comparisons use 500 captions
  and image seed 0, averaging the trained forms over three training seeds. The free vector
  scores 21.10, or 0.67 [0.60, 0.74] above the guided base at twice the cost and
  0.11 [0.04, 0.19] below LCM-LoRA, 0.69 below Hyper-SD. The 1,112 strengths score
  0.59 above the guided base and the random direction scores 0.51 below it.
- **For planning:** with 1,000 captions and one seed the interval of such a difference is
  about ±0.02 to ±0.05 points wide on each side.
- **Limits.** The margins were proposals when this was read. Raising the margin from 0.1
  to 0.2 also lets one constant on LCM-LoRA and the per-step constant on Hyper-SD pass.
  PickScore is one learned score. Floor B uses plain DDIM with guidance 7.5; section 22
  looks for a better setting of the base model at the same cost.

### Development CMMD sensitivity

On 14 December 2026 I recomputed the three CMMD estimates on the 5,000 existing
development CLIP embeddings per arm. The seed comparison uses the full adapter at
seeds 0 and 1. The form comparison uses `const2` and full at seed 0. All rows use
the same caption order, Gaussian bandwidth 10 and multiplier 1,000.

| Method | Kernel pairs | Full vs second seed | Two constants vs full | Ratio |
|---|---|---:|---:|---:|
| LCM-LoRA | Original | −0.00101046 | 0.0256991 | Undefined |
| LCM-LoRA | Omit same-caption pairs throughout | 0.00001715 | 0.0269962 | Descriptive only |
| LCM-LoRA | Include all pairs | 0.00077119 | 0.0275272 | 35.7× |
| Hyper-SD | Original | −0.00114840 | 0.1817775 | Undefined |
| Hyper-SD | Omit same-caption pairs throughout | −0.00000067 | 0.1830999 | Descriptive only |
| Hyper-SD | Include all pairs | 0.00060899 | 0.1835879 | 301.5× |

The original 1.5× criterion is indeterminate here. Both all-pairs ratios exceed
1.5. Removing the same-caption pairs leaves seed estimates close to zero. These
development results motivated the [proposed separation of PickScore and CMMD](ANALYSIS_PLAN.md#deviations).
They say nothing yet about the held-out split.

## 20. The constant part alone, and the adapter without it

Sections 4, 7 and 15 kept the mean of an adapter's coefficient, dropped the rest, and the
images stayed as good. That shows the constant part is enough. It does not show that the
rest does nothing. Here the two parts are separated exactly and each runs alone (study
22).

A change of rank r adds `U (s * (V x))` to a layer's output. The mean of the coefficient
`V x` over the 16 development prompts and over positions is a fixed vector per layer and
step. In the 32 key and value layers of cross-attention it is taken separately for the
start token and for the other 76 tokens (section 15).

- **The bias:** that mean times `U s`, added to the layer's output on the base weights. No
  weight changes. It is the same for every prompt and every position: one vector per layer
  and step. In the adapter's own basis that is 64 numbers per layer and step, about 79,000
  in all for a rank-64 adapter on 278 layers; LCM-LoRA has 67 million.
- **The remainder:** the adapter, with that vector subtracted from each layer's output.
  Without the bias the later layers and steps receive something else, so the mean was
  measured again on the remainder's own sampling path and subtracted again, three rounds
  over.
- **The bias of the other four methods:** the plain average of their four biases, on the
  base weights, with the host's sampler. Nothing of the host's adapter is used and no
  number is fitted to it.
- **Three controls** on the two-constant form of section 15, on the base weights: every
  constant with its sign flipped; a random unit direction per layer, same size; every
  layer given the constant of another layer of the same shape.

200 COCO captions (the first 200 of section 7, same seeds), one seed, 4 steps without
guidance, generated and scored on the laptop. "Gain kept" is the share of the full
adapter's PickScore gain over the base model without an adapter at the same sampler, with
a bootstrap 95% interval over captions.

![Two captions. Rows: LCM-LoRA, TCD, PCM, Hyper-SD, Flash Diffusion. In each group of six: no adapter, full adapter, the bias alone, the adapter without its bias, the bias of the other four methods, the constants with their sign flipped](../results/study/s22_necessity.jpg)

*Two captions. Rows: LCM-LoRA, TCD, PCM, Hyper-SD, Flash Diffusion. In each group of six:
no adapter, full adapter, the bias alone, the adapter without its bias, the bias of the
other four methods, the constants with their sign flipped.*

| Method | No adapter | Full adapter | Bias alone, gain kept | Adapter without its bias, gain kept | Bias alone minus full adapter |
|---|---:|---:|---:|---:|---:|
| LCM-LoRA | 17.83 | 21.25 | 101% [99, 103] | 0% [−1, 1] | +0.04 [−0.03, +0.12] |
| TCD | 18.30 | 21.37 | 98% [96, 99] | 0% [−1, 2] | −0.07 [−0.12, −0.02] |
| PCM | 18.77 | 21.61 | 95% [94, 97] | 7% [5, 9] | −0.13 [−0.19, −0.08] |
| Hyper-SD | 18.77 | 21.86 | 99% [97, 101] | 12% [10, 15] | −0.04 [−0.10, +0.02] |
| Flash Diffusion | 17.83 | 21.55 | 96% [95, 98] | 1% [1, 2] | −0.14 [−0.20, −0.07] |

LPIPS distance to the full adapter's image of the same caption and seed (lower is closer),
and the CLIP score of four arms:

| Method | Bias alone | Adapter without its bias | Rank 1 | One constant per layer (section 7) | CLIP: no adapter / remainder / bias / full |
|---|---:|---:|---:|---:|---|
| LCM-LoRA | 0.25 | 0.95 | 0.13 | 0.51 | 0.202 / 0.205 / 0.307 / 0.306 |
| TCD | 0.16 | 0.90 | 0.07 | 0.41 | 0.235 / 0.234 / 0.308 / 0.309 |
| PCM | 0.20 | 0.78 | 0.16 | 0.43 | 0.247 / 0.250 / 0.306 / 0.306 |
| Hyper-SD | 0.24 | 0.82 | 0.35 | 0.50 | 0.247 / 0.258 / 0.314 / 0.316 |
| Flash Diffusion | 0.27 | 0.93 | 0.23 | 0.49 | 0.202 / 0.205 / 0.310 / 0.313 |

CMMD, the CLIP-MMD distance between the 200 images and the real COCO photos of the same
captions (lower is better; it is not a learned preference score), and the share of
captions on which the bias alone has the higher PickScore of the two:

| Method | No adapter | Full adapter | Bias alone | Adapter without its bias | Bias of the other four | Captions where the bias beats the full adapter |
|---|---:|---:|---:|---:|---:|---:|
| LCM-LoRA | 3.61 | 0.51 | 0.49 | 3.57 | 0.54 | 51% |
| TCD | 2.83 | 0.42 | 0.44 | 2.86 | 0.59 | 42% |
| PCM | 2.39 | 0.46 | 0.48 | 2.25 | 0.70 | 35% |
| Hyper-SD | 2.39 | 0.69 | 0.64 | 2.17 | 0.64 | 46% |
| Flash Diffusion | 3.61 | 0.53 | 0.47 | 3.48 | 0.55 | 39% |

Gain kept by the controls, by the two parts of the top direction alone, and by the adapter
with the bias subtracted only once (the mean measured with the adapter running, not again
on the remainder's own path):

| Method | Sign flipped | Random direction | Layers shuffled | Bias of the top direction | Top direction without its bias | Bias subtracted once |
|---|---:|---:|---:|---:|---:|---:|
| LCM-LoRA | −6% [−8, −5] | −1% [−1, 0] | 1% [0, 3] | 100% [98, 103] | 0% [−1, 0] | 6% [4, 8] |
| TCD | −30% [−35, −26] | −1% [−2, 0] | 8% [6, 9] | 98% [96, 100] | −4% [−5, −2] | 7% [5, 9] |
| PCM | −50% [−56, −43] | −3% [−5, −2] | 3% [2, 5] | 97% [95, 99] | −1% [−3, 1] | 12% [9, 14] |
| Hyper-SD | −47% [−53, −41] | −2% [−4, −1] | 1% [−1, 3] | 97% [94, 99] | 3% [2, 5] | −42% [−47, −37] |
| Flash Diffusion | −12% [−14, −10] | −1% [−2, 0] | −7% [−9, −6] | 93% [91, 95] | 1% [0, 1] | −8% [−9, −6] |

The bias of the other four methods on each host. "Against the guided base" is the share of
the full adapter's lead over the base model at 4 DDIM steps with guidance 7.5 (20.46 on
these captions, 8 network evaluations).

| Host | PickScore | Minus the host's full adapter | Gain kept | Against the guided base | LPIPS to the full adapter |
|---|---:|---:|---:|---:|---:|
| LCM-LoRA | 21.47 | +0.22 [+0.11, +0.32] | 106% [103, 110] | 127% | 0.49 |
| TCD | 21.46 | +0.09 [0.00, +0.18] | 103% [100, 106] | 110% | 0.40 |
| PCM | 21.06 | −0.55 [−0.64, −0.45] | 81% [78, 84] | 52% | 0.50 |
| Hyper-SD | 20.99 | −0.87 [−0.97, −0.77] | 72% [69, 75] | 38% | 0.46 |
| Flash Diffusion | 21.28 | −0.26 [−0.38, −0.14] | 93% [90, 96] | 76% | 0.58 |

- **The bias alone keeps 95% to 101% of the gain; the adapter without it keeps 0% to
  12%.** On LCM-LoRA, TCD and Flash Diffusion the remainder scores like the base model
  without an adapter, and its CLIP score is the base model's (0.20 to 0.24, against 0.31
  for the full adapter). On PCM and Hyper-SD it keeps 7% and 12%.
- **The rule written down before the run holds on all five methods.** The plan asked that
  the remainder keep at most 25% of the gain and that every control stay below 10%. The
  largest remainder is 12% [10, 15], the largest control 8% [6, 9]. The two numbers of the
  rule were a proposal when this was read, like the margins of section 19. The analysis
  plan agreed them on 10 December 2026; its section added on 12 December reads the rule
  on the means read from COCO captions (the subsection on them below), not on these.
- **The bias gives nearly the full adapter's image, not only its score.** LPIPS 0.16 to
  0.27, against 0.41 to 0.51 for the one constant per layer of section 7 and 0.78 to 0.95
  for the remainder. On Hyper-SD the bias is closer to the full adapter's image than the
  adapter's own top direction is (0.24 against 0.35).
- **A second measure says the same.** CMMD of the bias alone is within 0.06 of the full
  adapter's on every method (the two halves of the captions differ by up to 0.06), and
  the remainder's is the base model's: 2.2 to 3.6 against 0.4 to 0.7. For comparison, the
  base model with guidance scores 0.87 at 4 steps and 0.48 at 25.
- **Against the guided base** (section 19's floor B) the bias keeps 105%, 93%, 89%, 97%
  and 88% of the full adapter's lead.
- **Against a margin of 0.1 points 200 captions are too few to decide.** The bias is
  between 0.04 above and 0.14 below the full adapter, and the intervals are about ±0.06
  wide. LCM-LoRA and Hyper-SD pass (lower ends −0.03 and −0.10); TCD, PCM and Flash
  Diffusion do not (−0.12, −0.19, −0.20). At 0.2 four pass and Flash Diffusion sits on
  the line. The subsection below reads it at 500 captions, and the last one with a
  second seed.
- **Flash Diffusion is a bias as well, once the bias may differ by step and by token
  group.** One constant per layer keeps 79% on these captions and two constants 90%. The
  bias keeps 96% and is level with Flash Diffusion's top direction (+0.02 [−0.04, +0.09]).
  The exception of sections 7 and 15 came from the form of the constant.
- **Sign, direction and layer all matter.** A random direction of the same size does
  nothing (−3% to 0%). The constants of other layers do little (−7% to +8%). Flipping the
  sign makes the images worse than without an adapter, on PCM and Hyper-SD by half of the
  gain.
- **A bias made from the other four methods works on LCM-LoRA and TCD with nothing fitted
  to the host:** 0.22 and 0.09 points above the host's own full adapter. On Flash
  Diffusion it keeps 93%, on PCM 81%, on Hyper-SD 72%. Section 11 found the same order
  with the re-scaled rank-1 direction (+0.09, +0.15, −0.62, −0.88 and −0.25 at 1,000
  captions). The image is a different one (LPIPS 0.40 to 0.58).
- **The top direction splits the same way:** its bias keeps 93% to 100%, the top direction
  without its bias −4% to 3%.
- **Subtracting the bias once is not enough.** With the mean measured only on the
  adapter's own path the remainder keeps 6% to 12% on LCM-LoRA, TCD and PCM and falls far
  below the base model on Hyper-SD (−42%). The mean on the remainder's own path differs
  from the first one by 35% to 59% of its size, so the test needs the re-measured version.
- **How far the re-measuring had settled.** In the third round the remainder's mean moved
  by 0.3% to 0.5% of its size on LCM-LoRA, TCD and Flash Diffusion, and still by 6% and 7%
  on PCM and Hyper-SD. Those are the two methods whose remainder keeps something. The
  subsection below goes on until the mean has settled, and the two remainders keep the
  same.
- **On other captions part of the mean is left.** The means come from 16 prompts. On 32
  other captions the remainder's coefficient averages to 15% to 22% of the size of the
  mean that was subtracted, not to zero. The running adapter's own mean differs between
  the two prompt sets by about as much (11% to 25%), so this is the prompt set and not
  the subtraction. The 200 scored captions are other captions too, so the remainder arms
  carry this leftover. A later subsection reads the means from COCO captions, which
  removes it.
- **Limits.** 200 captions and one seed, on the laptop in single precision; the last
  subsection adds a second seed for three arms. PickScore is one learned score; CMMD at
  200 images is the only other measure here. The means were read from 16 prompts on the
  adapter's own sampling path. The bias has one vector per layer and step (two where the
  layer reads the prompt), not one per layer. The remainder was tested at 4 steps without
  guidance only.

### At 500 captions, with the remainder's mean settled

The same test on the first 500 captions of section 7: the 200 above and 300 more. Three
arms were generated for the new captions: the bias alone, the bias of the other four
methods, and the adapter without its bias. Two things differ from the run above.

- **The remainder's mean was re-measured until it stopped moving:** until a round moved it
  by less than 1% of its size, not for three rounds whatever happened. LCM-LoRA, TCD and
  Flash Diffusion needed one more round (it moved by 0.02% to 0.05%), PCM and Hyper-SD two
  (1.4% then 0.2%, and 2.3% then 0.6%). The settled mean is 1.2% away from the three-round
  one on PCM and 2.0% on Hyper-SD. This arm was generated for all 500 captions.
- **The 300 new captions are also read on their own.** The forms, the measures and the
  rule were fixed on the first 200. For the bias alone and the bias of the other methods
  the first 200 rows are the images of the tables above, so only the 300 are a new sample.

| Method | No adapter | Full adapter | Bias alone, gain kept | Bias alone minus full adapter | Adapter without its bias, gain kept | New captions: bias alone | New captions: adapter without its bias |
|---|---:|---:|---:|---:|---:|---:|---:|
| LCM-LoRA | 17.85 | 21.21 | 101% [99, 102] | +0.02 [−0.03, +0.06] | 1% [0, 1] | 100% [99, 102] | 1% [0, 2] |
| TCD | 18.28 | 21.32 | 98% [97, 99] | −0.06 [−0.09, −0.02] | 0% [−1, 1] | 98% [97, 100] | 0% [−1, 2] |
| PCM | 18.71 | 21.49 | 97% [96, 99] | −0.08 [−0.11, −0.04] | 7% [6, 9] | 99% [97, 100] | 8% [5, 10] |
| Hyper-SD | 18.71 | 21.79 | 99% [98, 101] | −0.02 [−0.06, +0.02] | 12% [11, 14] | 100% [98, 101] | 12% [10, 14] |
| Flash Diffusion | 17.85 | 21.50 | 97% [96, 98] | −0.12 [−0.16, −0.08] | 1% [1, 2] | 97% [95, 98] | 1% [0, 2] |

The other measures on the 500 captions, and the bias against the two constants per layer
of section 15 (same captions and seed; those images come from the rented machine):

| Method | LPIPS to the full adapter: bias alone / adapter without its bias | CMMD: no adapter / full adapter / bias alone / adapter without its bias | Captions where the bias beats the full adapter | Bias alone minus two constants |
|---|---|---|---:|---:|
| LCM-LoRA | 0.25 / 0.95 | 3.59 / 0.51 / 0.50 / 3.51 | 51% | −0.09 [−0.15, −0.03] |
| TCD | 0.16 / 0.90 | 2.83 / 0.44 / 0.43 / 2.84 | 44% | −0.11 [−0.17, −0.05] |
| PCM | 0.20 / 0.78 | 2.39 / 0.47 / 0.48 / 2.22 | 42% | −0.17 [−0.23, −0.12] |
| Hyper-SD | 0.23 / 0.82 | 2.39 / 0.69 / 0.64 / 2.12 | 50% | −0.05 [−0.11, 0.00] |
| Flash Diffusion | 0.26 / 0.92 | 3.59 / 0.52 / 0.48 / 3.46 | 39% | +0.25 [+0.20, +0.30] |

The bias of the other four methods on each host (the base model at 4 DDIM steps with
guidance 7.5 scores 20.43 on these captions):

| Host | PickScore | Minus the host's full adapter | Gain kept | Against the guided base | LPIPS to the full adapter | CMMD | Minus the full adapter on the new captions |
|---|---:|---:|---:|---:|---:|---:|---:|
| LCM-LoRA | 21.46 | +0.25 [+0.19, +0.32] | 107% [105, 110] | 132% | 0.49 | 0.56 | +0.27 [+0.19, +0.36] |
| TCD | 21.43 | +0.11 [+0.06, +0.16] | 104% [102, 105] | 112% | 0.40 | 0.58 | +0.12 [+0.06, +0.19] |
| PCM | 20.98 | −0.51 [−0.57, −0.44] | 82% [80, 84] | 52% | 0.50 | 0.68 | −0.48 [−0.57, −0.40] |
| Hyper-SD | 20.92 | −0.87 [−0.93, −0.81] | 72% [70, 74] | 36% | 0.46 | 0.62 | −0.87 [−0.94, −0.79] |
| Flash Diffusion | 21.29 | −0.21 [−0.29, −0.14] | 94% [92, 96] | 80% | 0.57 | 0.57 | −0.18 [−0.28, −0.09] |

- **The result holds at two and a half times the captions.** The bias alone keeps 97% to
  101% of the gain (95% to 101% at 200), the adapter without its bias 0% to 12%. On the
  300 new captions alone the two ranges are 97% to 100% and 0% to 12%.
- **Settling the mean changes nothing on PCM and Hyper-SD.** Their remainders keep 7%
  [6, 9] and 12% [11, 14], as after three rounds. So what is left there is not an
  unsettled mean. It is at most half of what the rule allowed (25%). This run does not
  say what it is. One candidate is the part of the mean that 16 prompts do not capture
  (the bullet "On other captions part of the mean is left" above); the other is a part
  that depends on the prompt and helps a little. The next subsection tests the first and
  rules it out, and finds what is kept in the part of the adapter that varies over
  positions.
- **Against a margin of 0.1 points three methods pass; against 0.2 all five do.** The
  lower ends are −0.03 (LCM-LoRA), −0.09 (TCD), −0.11 (PCM), −0.06 (Hyper-SD) and −0.16
  (Flash Diffusion). PCM misses 0.1 narrowly. Flash Diffusion's bias is 0.12 below its
  full adapter, which is past that margin at any number of captions.
- **A bias made from the other four methods is above the host's own adapter on LCM-LoRA
  and TCD,** by 0.25 and 0.11 points, and by 0.27 and 0.12 on the new captions alone. On
  Flash Diffusion it keeps 94%, on PCM 82%, on Hyper-SD 72%. Nothing in it was fitted to
  the host.
- **CMMD and LPIPS read as before.** The bias alone is within 0.05 of the full adapter's
  CMMD on every method, and the remainder's is the base model's. The base model with
  guidance scores 0.87 at 4 steps and 0.48 at 25 on these captions.
- **The bias is not the highest-scoring constant on four methods.** Two constants per
  layer, the same at every step, score 0.05 to 0.17 points above the bias on LCM-LoRA,
  TCD, PCM and Hyper-SD (and at or above the full adapter, sections 7 and 19). On Flash
  Diffusion the bias is 0.25 above them. What the bias has is that it is the adapter's
  own mean: the adapter splits exactly into it and a remainder, and its image is close to
  the adapter's (LPIPS 0.16 to 0.26, against 0.41 to 0.51 for one constant per layer).
- **Limits.** One seed; the last subsection adds a second on the first 200 captions. The
  remainder was still tested at 4 steps without guidance only.

### The means read from COCO captions

The means above come from the 16 development prompts, and on other captions the
remainder's coefficient still averaged to 15% to 22% of the mean that was subtracted. The
subsection above left two candidates for what the remainders of PCM and Hyper-SD keep.
This run tests the first: is it the part of the mean that 16 prompts miss? Two more arms
then test whether it is a constant that follows the caption. (Study 40.)

- **Both means are read from 64 COCO captions that no table scores** (items 10,000 to
  10,063 of the fixed order): the bias with the adapter running, and the remainder's own
  mean, re-measured from the settled one above until a round moves it by less than 1% of
  its size.
- **64 further captions** (items 10,064 to 10,127) only check how much mean is left.
- **Both parts then run on the first 500 captions of section 7,** same seed, and are
  compared with the same part from the subsection above on the same captions. The first
  200 were run and read first; the 300 after them are also read on their own.
- **Two more arms take the mean again for every image.** A mean over captions is one
  vector for all of them. Here the mean of the coefficient over positions is taken while
  the image is made, for each image, layer and step (in the layers that read the prompt
  separately for the start token and the other tokens, as above). Nothing is read
  beforehand and nothing is left over. *The mean per image alone* adds that mean on the
  base weights: it is constant over positions, but it follows the caption and the noise.
  *The adapter without its mean per image* keeps only what differs from position to
  position. Both run on the first 200 captions.

![Two captions. Rows: LCM-LoRA, TCD, PCM, Hyper-SD, Flash Diffusion. In each group of seven: no adapter, full adapter, the bias alone with its mean from COCO captions, the adapter without its bias with the development prompts' means, the adapter without its bias with the means from COCO captions, the mean per image alone, the adapter without its mean per image](../results/study/s40_caption_means.jpg)

*Two captions. Rows: LCM-LoRA, TCD, PCM, Hyper-SD, Flash Diffusion. In each group of
seven: no adapter, full adapter, the bias alone with its mean from COCO captions, the
adapter without its bias with the development prompts' means, the adapter without its
bias with the means from COCO captions, the mean per image alone, the adapter without its
mean per image.*

Sizes are those of a difference against the size of the second mean, over layers and
steps:

| Method | Rounds until settled (moved per round) | Bias, against the development prompts' | Remainder's mean, against the development prompts' | Mean left on the 64 other captions | Left there with the development prompts' means |
|---|---|---:|---:|---:|---:|
| LCM-LoRA | 3 (14.6%, 1.4%, 0.1%) | 19% | 15% | 2.1% | 13.5% |
| TCD | 3 (14.4%, 2.3%, 0.2%) | 19% | 15% | 2.6% | 12.9% |
| PCM | 4 (20.8%, 6.4%, 2.0%, 0.4%) | 21% | 20% | 3.4% | 19.1% |
| Hyper-SD | 3 (14.5%, 3.0%, 0.9%) | 11% | 14% | 4.4% | 13.7% |
| Flash Diffusion | 2 (16.6%, 0.7%) | 14% | 17% | 3.2% | 15.8% |

Gain kept on the 500 captions, and the difference in PickScore between the two readings
of the same part (COCO captions minus development prompts, paired by caption):

| Method | Bias alone: means from COCO captions | From the development prompts | Difference | Adapter without its bias: means from COCO captions | From the development prompts | Difference |
|---|---:|---:|---:|---:|---:|---:|
| LCM-LoRA | 99% [98, 100] | 101% [99, 102] | −0.05 [−0.08, −0.02] | 2% [1, 3] | 1% [0, 1] | +0.04 [+0.02, +0.05] |
| TCD | 98% [97, 99] | 98% [97, 99] | −0.01 [−0.04, +0.01] | 8% [7, 9] | 0% [−1, 1] | +0.24 [+0.21, +0.26] |
| PCM | 98% [96, 99] | 97% [96, 99] | +0.01 [−0.02, +0.04] | 19% [17, 21] | 7% [6, 9] | +0.33 [+0.30, +0.36] |
| Hyper-SD | 100% [98, 101] | 99% [98, 101] | +0.01 [−0.02, +0.03] | 15% [14, 17] | 12% [11, 14] | +0.09 [+0.08, +0.10] |
| Flash Diffusion | 95% [93, 96] | 97% [96, 98] | −0.07 [−0.10, −0.05] | 2% [1, 3] | 1% [1, 2] | +0.02 [+0.01, +0.04] |

The same two arms on the 300 captions that the first run did not have:

| Method | Bias alone, gain kept | Bias alone minus full adapter | Adapter without its bias, gain kept |
|---|---:|---:|---:|
| LCM-LoRA | 99% [97, 101] | −0.03 [−0.09, +0.03] | 2% [1, 3] |
| TCD | 97% [96, 99] | −0.09 [−0.13, −0.04] | 8% [6, 10] |
| PCM | 99% [97, 100] | −0.04 [−0.09, +0.01] | 20% [17, 23] |
| Hyper-SD | 100% [98, 101] | −0.01 [−0.06, +0.03] | 15% [13, 18] |
| Flash Diffusion | 95% [93, 96] | −0.20 [−0.25, −0.14] | 2% [1, 3] |

The other measures of the two arms on the 500 captions:

| Method | Bias alone minus full adapter | LPIPS to the full adapter: bias alone / adapter without its bias | CMMD: no adapter / full adapter / bias alone / adapter without its bias | CLIP: no adapter / remainder / bias / full |
|---|---:|---|---|---|
| LCM-LoRA | −0.03 [−0.08, +0.01] | 0.26 / 0.94 | 3.59 / 0.51 / 0.49 / 3.42 | 0.204 / 0.209 / 0.305 / 0.305 |
| TCD | −0.07 [−0.10, −0.04] | 0.15 / 0.88 | 2.83 / 0.44 / 0.42 / 2.58 | 0.236 / 0.244 / 0.308 / 0.308 |
| PCM | −0.07 [−0.10, −0.03] | 0.19 / 0.75 | 2.39 / 0.47 / 0.46 / 1.91 | 0.249 / 0.264 / 0.305 / 0.304 |
| Hyper-SD | −0.01 [−0.05, +0.02] | 0.21 / 0.82 | 2.39 / 0.69 / 0.65 / 2.04 | 0.249 / 0.263 / 0.313 / 0.314 |
| Flash Diffusion | −0.20 [−0.24, −0.15] | 0.26 / 0.92 | 3.59 / 0.52 / 0.48 / 3.43 | 0.204 / 0.209 / 0.308 / 0.310 |

The share of the full adapter's gain that each part keeps, by measure. For CMMD the gain
is the fall in the distance to the real photos; it is one number per set of images and has
no interval. The last column is the adapter without its bias with the development prompts'
means, on the same captions:

| Method | Bias alone: PickScore / CLIP score / CMMD | Adapter without its bias: PickScore | CLIP score | CMMD | With the development prompts' means: PickScore / CLIP score / CMMD |
|---|---|---:|---:|---:|---|
| LCM-LoRA | 99% / 100% / 101% | 2% [1, 3] | 6% [4, 7] | 5% | 1% / 3% / 2% |
| TCD | 98% / 100% / 100% | 8% [7, 9] | 12% [9, 14] | 10% | 0% / −2% / 0% |
| PCM | 98% / 102% / 100% | 19% [17, 21] | 27% [24, 30] | 25% | 7% / 6% / 9% |
| Hyper-SD | 100% / 98% / 103% | 15% [14, 17] | 21% [19, 24] | 21% | 12% / 16% / 16% |
| Flash Diffusion | 95% / 98% / 101% | 2% [1, 3] | 5% [4, 6] | 5% | 1% / 4% / 4% |

The two arms with the mean per image, on the first 200 captions. Each stands next to the
same part with one mean for all captions (the arms above, same captions and seed), with
the paired difference in PickScore. The last column is the share of the gain in CLIP score
and in CMMD:

| Method | Mean per image alone, gain kept | Bias alone, one mean | Difference | Adapter without its mean per image, gain kept | Adapter without its bias, one mean | Difference | Adapter without its mean per image: CLIP score / CMMD |
|---|---:|---:|---:|---:|---:|---:|---|
| LCM-LoRA | 102% [100, 104] | 99% [97, 101] | +0.11 [+0.06, +0.16] | 2% [1, 3] | 1% [0, 2] | +0.01 [−0.01, +0.04] | 6% [4, 8] / 5% |
| TCD | 98% [97, 100] | 99% [97, 100] | 0.00 [−0.04, +0.03] | 6% [5, 7] | 8% [6, 10] | −0.06 [−0.12, −0.01] | 11% [9, 14] / 9% |
| PCM | 95% [93, 97] | 96% [94, 98] | −0.03 [−0.07, +0.02] | 16% [14, 18] | 18% [15, 21] | −0.06 [−0.13, 0.00] | 24% [20, 29] / 21% |
| Hyper-SD | 98% [96, 100] | 100% [98, 101] | −0.06 [−0.09, −0.02] | 15% [13, 17] | 15% [13, 18] | −0.02 [−0.05, +0.02] | 19% [16, 23] / 19% |
| Flash Diffusion | 95% [94, 97] | 95% [93, 96] | +0.02 [−0.04, +0.07] | 2% [1, 3] | 2% [1, 3] | +0.01 [−0.01, +0.03] | 5% [3, 6] / 5% |

- **For the bias alone it does not matter where the mean is read.** It keeps 95% to 100%
  of the gain with the mean from COCO captions and 97% to 101% with the mean from the
  development prompts. The two biases differ by 11% to 21% of their size and the scores by
  0.07 points at most. On LCM-LoRA and Flash Diffusion the COCO reading is 0.05 and 0.07
  lower; on the other three the two are within 0.01.
- **The leftover mean is gone.** On the 64 other captions the remainder's coefficient
  averages to 2% to 4% of the mean that was subtracted. With the development prompts'
  means it is 13% to 19% there.
- **The remainders keep more, not less.** With the mean taken out that exactly, the
  remainders of TCD, PCM and Hyper-SD keep 8% [7, 9], 19% [17, 21] and 15% [14, 17] of
  the gain; with the development prompts' means they keep 0%, 7% and 12% on the same
  captions. LCM-LoRA and Flash Diffusion stay at 2%. So the first candidate is ruled out:
  what these remainders keep is not a part of the mean that 16 prompts miss.
- **The 300 new captions say the same.** Read alone they give 95% to 100% for the bias and
  2%, 8%, 20%, 15% and 2% for the five remainders. The first 200 alone gave 95% to 100%
  and 1%, 8%, 18%, 15% and 2%.
- **What the development prompts' means left in the remainder was costing it.** On COCO
  captions that leftover is one more constant per layer and step, 11% to 21% of the bias
  in size. It is not a piece of the bias with the wrong sign: its cosine with the bias is
  −0.12 to +0.18 and its projection on it −2% to +2%. It is nearly the difference of the
  two biases (cosine 0.77 to 0.97), so it is what separates the two prompt sets. With it
  the three remainders score 0.09 to 0.33 points lower.
- **The rule still holds in PickScore, with less room.** The largest remainder is 19%
  [17, 21]; the plan allowed 25% of the PickScore gain. By the two other measures PCM's
  remainder is at that line: 27% [24, 30] of the gain in CLIP score and 25% in CMMD.
- **The two parts do not add up.** On PCM the bias alone keeps 98% and the remainder alone
  19%; on Hyper-SD 100% and 15%; on TCD 98% and 8%. What the remainder can do alone, the
  bias alone does not miss.
- **The other measures give these remainders a little more.** On TCD, PCM and Hyper-SD
  they keep 12%, 27% and 21% of the gain in CLIP score and 10%, 25% and 21% in CMMD, and
  5% to 6% on LCM-LoRA and Flash Diffusion. The bias alone keeps 98% to 103% in both. The
  remainders' images stay blurred like the base model's and far from the full adapter's
  (LPIPS 0.75 to 0.88).
- **The remainder's own mean is close to the bias.** Taken on the remainder's sampling
  path, where the images stay blurred, the mean of the coefficient has 0.80 to 1.29 times
  the bias's size and a cosine of 0.79 to 0.96 with it. The adapter reads nearly the same
  constant off the network's activations on either path.
- **What the three remainders keep is spread over most captions.** They score above the
  base model without an adapter on 72% (TCD), 85% (PCM) and 84% (Hyper-SD) of the 500
  captions, with a median gain of 0.14, 0.38 and 0.36 points; the bias alone gains 2.6 to
  3.0. Caption by caption their gain has little to do with the full adapter's (correlation
  0.18 to 0.22, against 0.95 for the bias alone).
- **It is not a constant that follows the caption either.** That was the second candidate:
  a part that is the same at every position of an image but changes with the caption. The
  adapter without its mean per image has no such part left, and it keeps 6% [5, 7] on TCD,
  16% [14, 18] on PCM and 15% [13, 17] on Hyper-SD. With one mean for all captions the
  same three keep 8%, 18% and 15% on these captions. The two differ by 0.06 PickScore
  points at most, which is about two points of the gain, and on PCM and Hyper-SD the
  interval includes zero. So what these remainders keep lies in the part of the adapter
  that differs from position to position. CLIP score and CMMD agree: 11%, 24% and 19%
  against 12%, 27% and 21%, and 9%, 21% and 19% against 10%, 24% and 18%.
- **The mean per image alone does what the bias does.** It keeps 95% to 102% of the gain.
  Against the bias with one mean it is level on TCD, PCM and Flash Diffusion, 0.11 points
  higher on LCM-LoRA and 0.06 lower on Hyper-SD. Its images are a little closer to the
  full adapter's: LPIPS 0.11 to 0.21, against 0.16 to 0.27 for the bias with one mean on
  the same captions. So letting the constant follow the caption and the noise buys
  closeness to the adapter's image, not score.
- **Split by position alone, the picture is the same.** This split needs no mean read
  beforehand and leaves nothing over. The part that is constant over positions keeps 95%
  to 102% of the gain, the part that varies over positions 2% to 16%.
- **Limits.** One seed. The arms with the mean per image have 200 captions. The means were
  read from 64 captions; the check on 64 others says how much is left on average, not
  caption by caption. Where in the image the part that varies over positions acts was not
  looked at. All of it is at 4 steps without guidance.

### A second noise seed

The tables above have one noise seed per caption. Three arms were generated again on the
first 200 captions with a second seed, the one section 7 calls seed 1: the bias alone, the
adapter without its bias (settled mean) and the bias of the other four methods. The base
model and the full adapter were made for that seed as well. The means are the ones read
before, from the development prompts; nothing was fitted again. For this seed the laptop's
scores of the full adapters and of the base model agree with those of the run at scale to
0.004 points per arm.

The second seed alone, 200 captions:

| Method | No adapter | Full adapter | Bias alone, gain kept | Bias alone minus full adapter | Adapter without its bias, gain kept | Bias of the other four, gain kept | Bias of the other four minus full adapter |
|---|---:|---:|---:|---:|---:|---:|---:|
| LCM-LoRA | 17.88 | 21.21 | 101% [99, 102] | +0.02 [−0.03, +0.08] | 1% [0, 1] | 104% [101, 108] | +0.15 [+0.05, +0.25] |
| TCD | 18.34 | 21.38 | 99% [98, 101] | −0.02 [−0.07, +0.03] | 0% [−2, 2] | 104% [101, 106] | +0.11 [+0.03, +0.18] |
| PCM | 18.71 | 21.46 | 101% [99, 103] | +0.03 [−0.03, +0.08] | 7% [5, 9] | 84% [80, 87] | −0.45 [−0.55, −0.35] |
| Hyper-SD | 18.71 | 21.82 | 101% [99, 103] | +0.03 [−0.03, +0.09] | 11% [9, 13] | 72% [70, 75] | −0.86 [−0.96, −0.77] |
| Flash Diffusion | 17.88 | 21.63 | 95% [93, 97] | −0.18 [−0.25, −0.12] | 2% [1, 3] | 90% [87, 93] | −0.37 [−0.48, −0.26] |

Both seeds on the same 200 captions. The two scores of a caption are averaged before the
interval is taken:

| Method | Bias alone minus full adapter: first seed | Second seed | Both seeds | Bias alone, gain kept | Adapter without its bias, gain kept | Bias of the other four minus full adapter | Bias of the other four, gain kept |
|---|---:|---:|---:|---:|---:|---:|---:|
| LCM-LoRA | +0.04 | +0.02 | +0.03 [−0.01, +0.08] | 101% [100, 102] | 0% [0, 1] | +0.18 [+0.11, +0.26] | 105% [103, 108] |
| TCD | −0.07 | −0.02 | −0.04 [−0.08, −0.01] | 99% [97, 100] | 0% [−1, 1] | +0.10 [+0.04, +0.16] | 103% [101, 105] |
| PCM | −0.13 | +0.03 | −0.05 [−0.09, −0.01] | 98% [97, 99] | 7% [5, 9] | −0.50 [−0.58, −0.42] | 82% [80, 85] |
| Hyper-SD | −0.04 | +0.03 | 0.00 [−0.05, +0.04] | 100% [98, 101] | 12% [10, 14] | −0.86 [−0.95, −0.78] | 72% [70, 74] |
| Flash Diffusion | −0.14 | −0.18 | −0.16 [−0.21, −0.11] | 96% [94, 97] | 2% [1, 2] | −0.32 [−0.41, −0.22] | 92% [89, 94] |

The other measures on the second seed:

| Method | LPIPS to the full adapter: bias alone / adapter without its bias | CMMD: no adapter / full adapter / bias alone / adapter without its bias | CLIP: no adapter / remainder / bias / full | Captions where the bias beats the full adapter |
|---|---|---|---|---:|
| LCM-LoRA | 0.25 / 0.94 | 3.60 / 0.55 / 0.52 / 3.53 | 0.204 / 0.208 / 0.304 / 0.305 | 55% |
| TCD | 0.15 / 0.89 | 2.79 / 0.46 / 0.44 / 2.84 | 0.237 / 0.234 / 0.310 / 0.308 | 44% |
| PCM | 0.19 / 0.78 | 2.41 / 0.48 / 0.49 / 2.27 | 0.248 / 0.252 / 0.306 / 0.305 | 51% |
| Hyper-SD | 0.22 / 0.82 | 2.41 / 0.71 / 0.68 / 2.16 | 0.248 / 0.259 / 0.316 / 0.316 | 50% |
| Flash Diffusion | 0.26 / 0.91 | 3.60 / 0.55 / 0.48 / 3.48 | 0.204 / 0.208 / 0.311 / 0.310 | 28% |

- **The second seed gives the same split.** The bias alone keeps 95% to 101% of the gain
  and the adapter without its bias 0% to 11%. On the first seed and the same captions the
  two ranges were 95% to 101% and 0% to 12%; with both seeds averaged they are 96% to 101%
  and 0% to 12%. LPIPS, CMMD and CLIP score read as on the first seed: the bias alone is
  within 0.07 of the full adapter's CMMD, and the remainder's is the base model's.
- **At 200 captions one seed moves the difference to the full adapter by up to 0.16
  points.** PCM's bias is 0.13 below its full adapter on the first seed and 0.03 above it
  on the second. The bias scores 21.48 on both; the full adapter scores 21.61 and 21.46.
  The run at scale has the same on these 200 captions: its three seeds give PCM's full
  adapter 21.61, 21.46 and 21.42, and each form of section 7 is 0.10 to 0.19 points lower
  against it on the first seed than on the second. On all 5,000 captions the seeds agree
  within 0.02. So on these captions the first seed was a favourable draw for PCM's full
  adapter, and the first table of this section understated PCM's bias.
- **Against a margin of 0.1 points four methods pass with two seeds; Flash Diffusion does
  not.** The lower ends are −0.01 (LCM-LoRA), −0.08 (TCD), −0.09 (PCM), −0.05 (Hyper-SD)
  and −0.21 (Flash Diffusion). PCM is at the line either way: −0.11 at 500 captions and
  one seed, −0.09 here. Flash Diffusion's bias is 0.16 below its full adapter here and
  0.12 at 500 captions, past that margin both times, and at the margin of 0.2 its lower
  end is −0.21 here and −0.16 there.
- **A bias made from the other four methods keeps its order.** On the second seed it is
  0.15 and 0.11 points above the host's own adapter on LCM-LoRA and TCD, and keeps 90% on
  Flash Diffusion, 84% on PCM and 72% on Hyper-SD. With both seeds LCM-LoRA and TCD are at
  +0.18 [+0.11, +0.26] and +0.10 [+0.04, +0.16].
- **Caption by caption, what the bias loses does not come back with the other seed**
  (correlation −0.03 to +0.12, section 23), and the bias's images differ between the two
  seeds as much as the full adapter's do (1.01 to 1.09 times its distance, section 25).
- **Limits.** Two seeds on 200 captions. The controls and the arms of the subsection above
  have one seed. The means are the development prompts', so the remainders carry the
  leftover that the subsection above removes.

## 21. A sixth method: YOSO

Sections 1 to 20 use five methods, and their tests were designed while looking at those
five. YOSO (Luo et al., [2403.12931](https://arxiv.org/abs/2403.12931)) is a sixth: a
few-step LoRA for Stable Diffusion 1.5 from another group, trained, by its paper's title,
as a self-cooperative diffusion GAN. Its file was first opened on 5 December, after the
tests of section 20 were fixed. It has LCM-LoRA's shape, rank 64 on the same 278 layers,
and was read without running any code from it (study 36).

**Weights.** Agreement is the absolute cosine between top output directions, as in section
2. The bias is section 20's, at 4 steps, each method's read on its own sampling path.

| Method | Top direction's share of the energy | Agreement with YOSO | The same with layers mismatched | Signed cosine of its bias with YOSO's | The same with layers mismatched | Layers where the two biases have the same sign |
|---|---:|---:|---:|---:|---:|---:|
| LCM-LoRA | 94% | 0.31 | 0.04 | +0.23 | +0.07 | 95% |
| TCD | 98% | 0.34 | 0.03 | +0.27 | +0.06 | 95% |
| PCM | 97% | 0.27 | 0.03 | +0.24 | +0.04 | 95% |
| Hyper-SD | 96% | 0.17 | 0.03 | +0.10 | +0.02 | 92% |
| Flash Diffusion | 93% | 0.26 | 0.03 | +0.16 | 0.00 | 84% |
| YOSO | 99% | | | | | |

**Function.** Two settings, both with the LCM sampler that the model card names: the
card's own (2 steps with guidance 1.5, which is 4 network evaluations) and the setting of
the other sections (4 steps without guidance). 200 COCO captions, the first 200 of section
7 with the same seeds. Bias and remainder are section 20's, with one change: the
remainder's mean was measured again until a round moved it by less than 1% of its size,
which took five rounds in both settings. With guidance the bias is the mean over both
passes of a step.

![Two captions. Top row: 2 steps with guidance 1.5. Bottom row: 4 steps without guidance. In each group of five: base model, full LoRA, its top direction, its bias alone, the LoRA without its bias](../results/study/s36_yoso.jpg)

*Two captions. Top row: 2 steps with guidance 1.5. Bottom row: 4 steps without guidance.
In each group of five: base model, full LoRA, its top direction, its bias alone, the LoRA
without its bias.*

Share of the full LoRA's PickScore gain over the base model at the same setting, and the
difference to the full LoRA in points:

| Setting | Base model | Full LoRA | Rank 1 | Bias alone | LoRA without its bias | Rank 1 minus full | Bias alone minus full |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2 steps, guidance 1.5 | 18.03 | 21.04 | 97% [96, 98] | 100% [98, 102] | 3% [2, 5] | −0.09 [−0.13, −0.06] | 0.00 [−0.06, +0.06] |
| 4 steps, no guidance | 17.83 | 21.06 | 100% [98, 101] | 96% [94, 99] | 1% [0, 1] | −0.01 [−0.07, +0.04] | −0.12 [−0.21, −0.04] |

| Setting | LPIPS to the full LoRA: rank 1 / bias / remainder | CLIP: base / remainder / bias / full | CMMD: base / remainder / bias / full |
|---|---|---|---|
| 2 steps, guidance 1.5 | 0.11 / 0.19 / 0.92 | 0.220 / 0.227 / 0.307 / 0.306 | 3.49 / 3.34 / 0.71 / 0.69 |
| 4 steps, no guidance | 0.16 / 0.23 / 0.90 | 0.202 / 0.203 / 0.299 / 0.300 | 3.61 / 3.61 / 0.81 / 0.76 |

- **YOSO is close to one direction per layer as well:** 99% of the energy in the top
  direction (98% in the median layer), the highest of the six.
- **It shares the direction, less than the five share it among themselves.** 0.17 to 0.34
  against 0.03 to 0.04 with layers mismatched; the five agree at 0.29 to 0.76. Its bias
  has the same sign as each of theirs in 84% to 95% of the layers, with a signed cosine of
  +0.10 to +0.27.
- **It splits the same way.** At the card's setting the bias alone scores what the full
  LoRA scores (0.00 [−0.06, +0.06]) and the LoRA without its bias keeps 3% of the gain.
  At 4 steps without guidance the bias keeps 96% and the remainder 1%.
- **Both parts move with the full LoRA on the other measures too:** CLIP and CMMD of the
  bias alone are the full LoRA's, and those of the remainder are the base model's.
- **On these captions it is below the five methods:** 21.04 and 21.06, against 21.25 to
  21.86 for their full adapters and 20.46 for the base model with guidance at 4 steps.
  The model card calls the file an old version and shows it on a fine-tuned model; here
  it runs on the base model.
- **Limits.** One further method, 200 captions, one seed. Guidance 1.5 is weak, so this is
  not a test of the bias under the guidance scales the base model is normally used with.
  The card shows no example at 4 steps.

## 22. Against the base model with guidance, at equal cost

Section 7 measured each adapter's gain from the base model at 4 steps without guidance, a
setting nobody uses. Section 19 added one guided arm. Here the base model, with no
adapter, gets a grid of solvers, step counts and guidance scales, and the cost is counted
in network evaluations (study 23). A step with guidance is two evaluations, one with the
prompt and one without. An adapter at 4 steps without guidance costs 4.

- **Solvers:** DDIM, DPM-Solver++ (2M) and UniPC (order 2), as diffusers 0.42.1 ships
  them, all with trailing timestep spacing.
- **Grid:** 2, 4 and 8 steps with guidance 3, 5 and 7.5; 4 and 8 steps without guidance;
  8 steps with guidance 10, added after the first table because at 8 steps the score was
  still rising with the scale.
- **Captions:** the first 200 COCO captions of section 7 with the same seeds, one seed,
  generated and scored on the laptop. The three DDIM arms that section 7 already had (4
  steps with guidance 7.5 and without, 25 steps with 7.5) are its images.
- **The best arm at each cost is chosen on the 200 captions it is reported on,** which
  favours the base model. The best arm at 4 evaluations and the best two at 8 and at 16
  were then run on captions 200 to 499, which had no part in the choice.

PickScore of the base model on the first 200 captions. The cost with guidance is in
brackets; without guidance it is the step count.

| Solver | Steps (evaluations) | No guidance | Guidance 3 | Guidance 5 | Guidance 7.5 | Guidance 10 |
|---|---|---:|---:|---:|---:|---:|
| DDIM | 2 (4) | | 18.91 | 19.09 | 18.79 | |
| DDIM | 4 (8) | 18.77 | 20.19 | 20.46 | 20.46 | |
| DDIM | 8 (16) | 19.38 | 20.81 | 21.16 | 21.30 | 21.24 |
| DPM-Solver++ | 2 (4) | | 18.87 | 19.03 | 18.75 | |
| DPM-Solver++ | 4 (8) | 19.03 | 20.34 | 20.54 | 20.50 | |
| DPM-Solver++ | 8 (16) | 19.63 | 21.01 | 21.22 | 21.33 | 21.17 |
| UniPC | 2 (4) | | 18.87 | 19.03 | 18.75 | |
| UniPC | 4 (8) | 19.14 | 20.39 | 20.56 | 20.47 | |
| UniPC | 8 (16) | 19.73 | 21.06 | 21.29 | 21.32 | 21.12 |
| DDIM | 25 (50) | | | | 21.61 | |

The best arm at each cost. CLIP score and CMMD are on the first 200 captions; the five
full adapters have CLIP 0.306 to 0.316 and CMMD 0.42 to 0.69 there.

| Cost | Best arm | PickScore, first 200 | PickScore, captions 200 to 499 | CLIP | CMMD |
|---:|---|---:|---:|---:|---:|
| 4 | UniPC, 4 steps, no guidance | 19.14 | 19.00 | 0.262 | 1.86 |
| 8 | UniPC, 4 steps, guidance 5 | 20.56 | 20.54 | 0.307 | 0.78 |
| 16 | DPM-Solver++, 8 steps, guidance 7.5 | 21.33 | 21.26 | 0.313 | 0.50 |
| 50 | DDIM, 25 steps, guidance 7.5 (the reference; not chosen) | 21.61 | 21.50 | 0.315 | 0.48 |

![Three captions. Columns: base model at 4 evaluations (UniPC, no guidance), at 8 (UniPC, 4 steps, guidance 5), at 16 (DPM-Solver++, 8 steps, guidance 7.5), at 50 (25 steps), then LCM-LoRA and Hyper-SD at 4 steps without guidance](../results/study/s23_solvers.jpg)

*Three captions. Columns: the base model at 4 evaluations (UniPC, no guidance), at 8
(UniPC, 4 steps, guidance 5), at 16 (DPM-Solver++, 8 steps, guidance 7.5) and at 50 (25
steps); then LCM-LoRA and Hyper-SD at 4 steps without guidance.*

The full adapter (4 evaluations) minus the best base arm at each cost, in PickScore
points with 95% intervals, on the first 200 captions:

| Method (full) | Base at 4 evaluations | Base at 8 | Base at 16 | Base at 50 |
|---|---:|---:|---:|---:|
| LCM-LoRA (21.25) | +2.12 [+1.96, +2.28] | +0.69 [+0.57, +0.81] | −0.08 [−0.20, +0.03] | −0.36 [−0.47, −0.24] |
| TCD (21.37) | +2.24 [+2.09, +2.38] | +0.81 [+0.71, +0.92] | +0.04 [−0.07, +0.14] | −0.24 [−0.33, −0.14] |
| PCM (21.61) | +2.47 [+2.31, +2.64] | +1.04 [+0.92, +1.16] | +0.27 [+0.17, +0.38] | 0.00 [−0.11, +0.10] |
| Hyper-SD (21.86) | +2.72 [+2.56, +2.88] | +1.29 [+1.18, +1.42] | +0.52 [+0.40, +0.64] | +0.25 [+0.14, +0.36] |
| Flash Diffusion (21.55) | +2.41 [+2.25, +2.57] | +0.98 [+0.87, +1.10] | +0.21 [+0.09, +0.33] | −0.06 [−0.18, +0.05] |

The same on captions 200 to 499, with the arms fixed beforehand:

| Method | Base at 4 evaluations | Base at 8 | Base at 16 | Base at 50 |
|---|---:|---:|---:|---:|
| LCM-LoRA | +2.18 [+2.04, +2.32] | +0.64 [+0.53, +0.75] | −0.08 [−0.18, +0.02] | −0.32 [−0.42, −0.23] |
| TCD | +2.28 [+2.15, +2.42] | +0.74 [+0.64, +0.84] | +0.02 [−0.07, +0.11] | −0.22 [−0.30, −0.14] |
| PCM | +2.41 [+2.27, +2.56] | +0.87 [+0.76, +0.98] | +0.15 [+0.06, +0.24] | −0.09 [−0.18, 0.00] |
| Hyper-SD | +2.74 [+2.60, +2.89] | +1.20 [+1.09, +1.31] | +0.48 [+0.39, +0.57] | +0.24 [+0.15, +0.32] |
| Flash Diffusion | +2.47 [+2.34, +2.61] | +0.93 [+0.82, +1.04] | +0.21 [+0.11, +0.31] | −0.03 [−0.13, +0.06] |

The reduced forms against the same arms, on the first 200 captions: the two constants of
section 15 (their images come from the rented machine) and the bias alone of section 20.
"Share" is the share of the full adapter's lead over the 8-evaluation arm.

| Method | Two constants minus base at 8 | Bias alone minus base at 8 | Share kept by the bias | Two constants minus base at 16 | Bias alone minus base at 16 |
|---|---:|---:|---:|---:|---:|
| LCM-LoRA | +0.80 [+0.67, +0.93] | +0.73 [+0.61, +0.86] | 106% | +0.03 [−0.11, +0.16] | −0.04 [−0.16, +0.08] |
| TCD | +0.92 [+0.81, +1.03] | +0.74 [+0.64, +0.85] | 92% | +0.15 [+0.04, +0.26] | −0.03 [−0.14, +0.08] |
| PCM | +1.08 [+0.97, +1.18] | +0.91 [+0.80, +1.03] | 87% | +0.31 [+0.20, +0.41] | +0.14 [+0.03, +0.25] |
| Hyper-SD | +1.30 [+1.18, +1.42] | +1.26 [+1.14, +1.38] | 97% | +0.53 [+0.42, +0.64] | +0.48 [+0.37, +0.60] |
| Flash Diffusion | +0.60 [+0.48, +0.72] | +0.85 [+0.73, +0.97] | 86% | −0.17 [−0.30, −0.05] | +0.08 [−0.04, +0.19] |

The same on captions 200 to 499, where the bias comes from section 20's run at 500
captions:

| Method | Two constants minus base at 8 | Bias alone minus base at 8 | Share kept by the bias | Two constants minus base at 16 | Bias alone minus base at 16 |
|---|---:|---:|---:|---:|---:|
| LCM-LoRA | +0.74 [+0.63, +0.85] | +0.64 [+0.54, +0.75] | 101% | +0.02 [−0.08, +0.13] | −0.08 [−0.17, +0.02] |
| TCD | +0.76 [+0.66, +0.86] | +0.69 [+0.59, +0.79] | 93% | +0.04 [−0.06, +0.13] | −0.03 [−0.12, +0.06] |
| PCM | +1.01 [+0.91, +1.11] | +0.83 [+0.73, +0.93] | 95% | +0.29 [+0.20, +0.38] | +0.11 [+0.02, +0.20] |
| Hyper-SD | +1.26 [+1.15, +1.36] | +1.19 [+1.09, +1.30] | 99% | +0.54 [+0.45, +0.63] | +0.47 [+0.38, +0.56] |
| Flash Diffusion | +0.57 [+0.47, +0.67] | +0.82 [+0.72, +0.92] | 88% | −0.15 [−0.26, −0.05] | +0.10 [0.00, +0.19] |

![Per method, PickScore of the base model without an adapter, the full adapter, the bias alone and the adapter without its bias, with vertical lines for the base model with guidance at 8, 16 and 50 network evaluations](../results/study/s22_parts.png)

*Per method: the base model without an adapter, the full adapter, the bias alone and the
adapter without its bias, all at 4 steps without guidance, on 500 captions (section 20;
YOSO from section 21, on 200). Vertical lines: the base model with guidance at 8, 16 and
50 network evaluations, on the same 500 captions.*

- **At equal cost the base model is 2.1 to 2.7 points below the adapters.** Its best arm
  at 4 evaluations is 4 UniPC steps without guidance (19.14). Spending the 4 evaluations
  on 2 guided steps gives less (18.75 to 19.09).
- **At twice the cost it is still 0.69 to 1.29 points below,** and 0.64 to 1.20 on the
  captions that had no part in choosing the arm. The rule written down before the run
  asked that the best 8-evaluation arm stay at least 0.4 below the adapters. It holds on
  all five, and every interval is above 0.4 (lowest lower end 0.53). The better solver
  moved this floor by 0.10: 20.56 against the 20.46 of section 19's DDIM arm.
- **At four times the cost it reaches LCM-LoRA and TCD.** The base model scores 21.33 at
  16 evaluations: LCM-LoRA is 0.08 below it [−0.20, +0.03] and TCD 0.04 above [−0.07,
  +0.14]. Flash Diffusion, PCM and Hyper-SD stay 0.21, 0.27 and 0.52 above.
- **At 50 evaluations only Hyper-SD is above the base model** (+0.25). PCM and Flash
  Diffusion are level with it, TCD is 0.24 and LCM-LoRA 0.36 below. In PickScore, 4
  evaluations with LCM-LoRA or TCD buy what about 16 guided evaluations of the base model
  buy, and with PCM or Flash Diffusion what about 50 buy.
- **The step count and the guidance scale matter more than the solver.** At 8 steps with
  guidance 7.5 the three solvers are within 0.03 of each other. At 4 steps with guidance 5
  DPM-Solver++ and UniPC are 0.08 and 0.10 above DDIM. Without guidance UniPC is 0.37
  above DDIM at 4 steps and 0.34 at 8. At 2 steps DPM-Solver++ and UniPC score the same to
  three decimals.
- **The best guidance scale is inside the grid.** It is 5 at 2 and at 4 steps and 7.5 at 8
  steps; guidance 10 at 8 steps is 0.06 to 0.20 below 7.5.
- **The bias alone holds the adapter's place against these arms.** It is 0.73 to 1.26
  above the best 8-evaluation arm, which is 86% to 106% of the full adapter's lead, and
  level with the 16-evaluation arm on LCM-LoRA, TCD and Flash Diffusion. On captions 200
  to 499 it is 0.64 to 1.19 above the 8-evaluation arm, 88% to 101% of the lead. Shares
  of the lead at 16 evaluations are not given: on two methods the lead is near zero.
- **CMMD agrees on four methods, and CLIP score does not separate the arms.** CMMD is 0.78
  for the best 8-evaluation arm, 0.50 at 16 and 0.48 at 50. LCM-LoRA, TCD, PCM and Flash
  Diffusion have 0.42 to 0.53. Hyper-SD, the highest in PickScore, has 0.69, between the
  base model's 8- and 16-evaluation arms. CLIP score is 0.307 for the 8-evaluation arm and
  0.306 to 0.316 for the adapters, so the lead at 8 evaluations is not a lead in agreement
  with the prompt as CLIP measures it.
- **What it changes in the earlier sections.** On these captions the adapters are 2.8 to
  3.7 points above the base model without guidance at their own sampler. Against the best
  the base model does at the same cost that is 2.1 to 2.7, and against twice the cost 0.7
  to 1.3. The shares kept by the reduced forms hold against either floor (sections 19 and
  20).
- **Limits.** 200 captions and one seed for the grid, 300 further captions for six arms.
  Three general-purpose solvers at library settings: no learned or searched timestep
  schedule, no Karras sigmas, no solver built for very few steps. Evaluations count
  compute, not time: a guided step can run its two passes as one batch, so in wall-clock
  time a guided 4-step run is closer to an adapter than the count says. PickScore is one
  learned score, the captions describe photos, and this is one base model. Study 53 of
  the December run gives the base model more samplers and schedules at 8 and 16
  evaluations; it ran, and its result is not in this document yet.

## 23. Captions on which a reduced form falls behind

Sections 7, 19 and 20 report means over captions. A form could keep the mean and still
lose on some captions every time. This section reads the per-image scores of the run at
scale again; no image is generated (study 38). For a reduced form, d is its PickScore
minus the full adapter's on the same caption and seed. 5,000 captions, three seeds, the
three forms of section 7.

- **Does a caption's d come back with another seed?** The correlation of d between two
  seeds, over captions, averaged over the three pairs of seeds. It is zero if d is noise
  of the seed, and otherwise the share of d's variance that belongs to the caption. Two
  yardsticks: for the full adapter's own score this correlation is 0.63 to 0.71, and for
  the difference between two public adapters 0.07 to 0.20.
- **The lowest 5%.** The 250 captions with the lowest d on two seeds, and their d on the
  third seed, which had no part in choosing them.
- **By kind of caption.** d on the captions that mention people, a count, a colour, a
  position or writing, and on captions longer than the median, minus d on the other
  captions. The word lists are in `scripts/study/s38_by_caption.py`; they were written
  before any of these numbers was read, and they are crude.

Correlation of d between seeds, with 95% intervals:

| Method | Rank 1 | One constant per layer | Two constants |
|---|---:|---:|---:|
| LCM-LoRA | 0.02 [0.00, 0.04] | 0.08 [0.06, 0.10] | 0.06 [0.04, 0.08] |
| TCD | 0.02 [0.00, 0.04] | 0.06 [0.04, 0.07] | 0.05 [0.03, 0.07] |
| PCM | 0.02 [0.00, 0.04] | 0.09 [0.07, 0.11] | 0.09 [0.07, 0.11] |
| Hyper-SD | 0.08 [0.06, 0.10] | 0.11 [0.10, 0.13] | 0.11 [0.09, 0.12] |
| Flash Diffusion | 0.06 [0.04, 0.08] | 0.12 [0.10, 0.14] | 0.08 [0.06, 0.10] |

The lowest 5% of captions on two seeds: d on those two seeds / d of the same captions on
the third seed / d of the other captions on the third seed.

| Method | Rank 1 | One constant per layer | Two constants |
|---|---|---|---|
| LCM-LoRA | −0.65 / −0.05 / 0.00 | −1.59 / −0.38 / −0.11 | −1.04 / +0.03 / +0.17 |
| TCD | −0.50 / −0.05 / −0.02 | −1.18 / −0.07 / +0.01 | −0.99 / 0.00 / +0.12 |
| PCM | −0.60 / +0.04 / +0.03 | −1.18 / −0.16 / +0.03 | −0.98 / −0.01 / +0.14 |
| Hyper-SD | −0.82 / −0.16 / −0.04 | −1.17 / −0.28 / −0.01 | −1.06 / −0.19 / +0.07 |
| Flash Diffusion | −0.98 / −0.28 / −0.19 | −2.17 / −1.04 / −0.71 | −1.58 / −0.58 / −0.38 |

By kind of caption: d inside the kind minus d outside it, seeds averaged, pooled over
LCM-LoRA, TCD, PCM and Hyper-SD. The last column is the same split for the full adapter's
gain over the base model, as its range over the five methods.

| Kind (captions of 5,000) | Rank 1 | One constant | Two constants | Two constants, CLIP score × 100 | Full adapter's gain |
|---|---:|---:|---:|---:|---:|
| People (1,846) | −0.03 [−0.04, −0.02] | −0.15 [−0.17, −0.13] | −0.12 [−0.13, −0.10] | −0.18 [−0.22, −0.13] | −0.26 to +0.27 |
| A count (1,006) | −0.01 [−0.02, 0.00] | −0.02 [−0.04, 0.00] | −0.02 [−0.04, 0.00] | −0.03 [−0.09, +0.02] | +0.03 to +0.19 |
| A colour (988) | 0.00 [−0.01, +0.01] | 0.00 [−0.02, +0.02] | +0.01 [−0.01, +0.03] | −0.03 [−0.08, +0.03] | +0.19 to +0.33 |
| A position (1,003) | 0.00 [−0.01, +0.01] | 0.00 [−0.02, +0.02] | +0.01 [−0.01, +0.03] | +0.01 [−0.05, +0.06] | +0.19 to +0.25 |
| Writing (170) | −0.01 [−0.03, 0.00] | +0.02 [−0.01, +0.06] | −0.04 [−0.08, −0.01] | −0.02 [−0.15, +0.11] | −0.97 to −0.76 |
| Long captions (2,047) | −0.01 [−0.02, 0.00] | −0.02 [−0.03, 0.00] | −0.01 [−0.03, 0.00] | +0.03 [−0.02, +0.07] | −0.02 to +0.10 |

Captions with people against the others, per method: d inside the kind / d outside it.

| Method | One constant per layer | Two constants |
|---|---|---|
| LCM-LoRA | −0.23 / −0.05 | +0.10 / +0.21 |
| TCD | −0.07 / +0.06 | +0.04 / +0.15 |
| PCM | −0.10 / +0.09 | +0.02 / +0.20 |
| Hyper-SD | −0.09 / +0.01 | 0.00 / +0.08 |
| Flash Diffusion | −0.78 / −0.69 | −0.44 / −0.37 |

- **For the top direction, which caption loses is the seed's doing.** On LCM-LoRA, TCD
  and PCM the correlation between seeds is 0.02, and the lowest 5% of captions are back at
  the mean on the third seed (−0.05, −0.05, +0.04 against 0.00, −0.02, +0.03). On Hyper-SD
  and Flash Diffusion a small part repeats (0.08 and 0.06).
- **For the constants a small part belongs to the caption.** The correlation is 0.05 to
  0.12, below what separates two public adapters (0.07 to 0.20). The captions that were
  lowest on two seeds stay 0.1 to 0.3 points behind the others on the third.
- **That part is shared between methods.** The seed-averaged d of two methods correlates
  at 0.21 for one constant (0.06 to 0.37 over the ten pairs) and 0.17 for two constants,
  against 0.03 for the top direction. The same captions are behind whichever adapter the
  constant was read from.
- **The captions are those with people.** With one constant they are 0.09 to 0.18 points
  behind the other captions on every one of the five methods, with two constants 0.07 to
  0.17. CLIP score shows the same split. A count, a colour, a position and the caption's
  length make no difference above 0.02; writing costs two constants 0.04.
- **In absolute terms two constants are still not below the full adapter on captions
  with people** (0.00 to +0.10 on four methods); their lead of section 19 comes from the
  other captions (+0.08 to +0.21). One constant is 0.07 to 0.23 below the full adapter
  there on those four methods; LCM-LoRA's −0.23 is beyond either margin of section 19.
- **All eight captions with the lowest d for two constants are about people,** for
  example "Two women reaching for food on a table" and "A person sits at a desk in front
  of a computer and keyboard" (pooled over the four methods and three seeds, d between
  −0.85 and −1.13).
- **A side result on the adapters themselves:** on the 170 captions that mention writing
  every full adapter gains 0.8 to 1.0 points less over the base model than on the other
  captions.
- **Limits.** One learned score, with CLIP score as the only check. The kinds are word
  lists, 37% of the captions fall under "people", and the kinds overlap. The forms are
  those of the run at scale, read from 16 prompts; the bias of section 20 is not among
  them. It is read below, at a tenth of the captions.

### The bias alone, at 500 captions

The bias of section 20 has 500 captions with one seed, and 200 of them with a second. So
two of the three reads above are possible: the split by kind on the 500, and the
correlation between seeds on the 200. 184 of the 500 captions mention people. d is the
bias alone minus the full adapter on the same caption. The three forms of section 7 are
read on the same 500 captions and the same seed (their images come from the rented
machine). Captions with people minus the other captions, pooled over LCM-LoRA, TCD, PCM
and Hyper-SD:

| Form | PickScore | CLIP score × 100 | The bias alone minus this form, PickScore |
|---|---:|---:|---:|
| Rank 1 | −0.01 [−0.05, +0.04] | −0.10 [−0.22, +0.03] | −0.02 [−0.07, +0.02] |
| One constant per layer | −0.11 [−0.19, −0.03] | −0.28 [−0.52, −0.04] | +0.08 [+0.01, +0.15] |
| Two constants | −0.07 [−0.15, +0.01] | −0.23 [−0.46, +0.02] | +0.04 [−0.03, +0.11] |
| The bias alone | −0.03 [−0.07, +0.02] | −0.17 [−0.32, −0.02] | |

Correlation of d between the two seeds, over the 200 captions that have both, with 95%
intervals. For the adapter without its bias, d is its score minus the base model's
without an adapter:

| Method | Bias alone minus full adapter | Bias of the other four minus full adapter | Adapter without its bias minus no adapter |
|---|---:|---:|---:|
| LCM-LoRA | +0.04 [−0.12, +0.19] | +0.02 [−0.17, +0.20] | −0.05 [−0.21, +0.09] |
| TCD | +0.04 [−0.16, +0.23] | +0.18 [+0.04, +0.32] | +0.28 [+0.14, +0.40] |
| PCM | −0.03 [−0.19, +0.14] | +0.30 [+0.16, +0.44] | +0.27 [+0.14, +0.42] |
| Hyper-SD | +0.12 [−0.02, +0.26] | +0.33 [+0.18, +0.46] | +0.23 [+0.08, +0.39] |
| Flash Diffusion | +0.10 [−0.03, +0.24] | +0.40 [+0.27, +0.52] | +0.03 [−0.07, +0.14] |

- **In PickScore the bias shows no gap on captions with people:** −0.03 [−0.07, +0.02],
  and −0.02 [−0.06, +0.02] with Flash Diffusion included. One constant per layer shows
  −0.11 on the same captions and seed, and the bias is 0.08 ahead of it there [+0.01,
  +0.15]. Against two constants the difference is not resolved.
- **In CLIP score the order is the same, and the forms are not separated:** rank 1 −0.10,
  the bias −0.17, two constants −0.23, one constant −0.28, with intervals of ±0.13 to
  ±0.24. The bias's own interval does not include zero.
- **No other kind stands out for the bias.** A count, a colour, a position, writing and
  length are all within 0.03 in PickScore, with intervals that include zero.
- **What the remainders of PCM and Hyper-SD keep is not tied to a kind either.** The gain
  of the adapter without its bias over the base model differs by −0.01 [−0.06, +0.03]
  between captions with people and the others (five methods pooled), and by at most 0.07
  for any other kind, with intervals that include zero.
- **The bias of the other four methods is further ahead on captions with people.** Pooled
  over LCM-LoRA, TCD and Flash Diffusion, its difference to the host's full adapter is
  0.17 higher on those captions [+0.07, +0.26]. This was not looked for and has one seed.
- **Which caption the bias loses on does not come back with another seed.** The
  correlation is −0.03 to +0.12 and every interval includes zero. The intervals are
  about ±0.15 wide, so a part as small as the constants' at scale (0.05 to 0.12) could
  not be seen here; a large one is excluded.
- **Where a bias from the other four methods falls short does come back:** 0.30 to 0.40
  on PCM, Hyper-SD and Flash Diffusion, the three hosts on which it is below the host's
  own adapter. That is above what separates two public adapters at scale (0.07 to
  0.20). On TCD it is 0.18 and on LCM-LoRA zero.
- **The remainders of TCD, PCM and Hyper-SD act on the same captions with either seed**
  (0.23 to 0.28), TCD's too although its mean gain is zero. So what they do is tied to
  the caption, though to none of the kinds above. On LCM-LoRA and Flash Diffusion the
  correlation is zero.
- **Limits.** The split by kind has one seed and 184 captions with people: the intervals
  are three to five times wider than at scale. In PickScore the bias's interval excludes
  the gap two constants have at scale (−0.12); in CLIP score it does not exclude theirs
  (−0.18). The correlations have two seeds and 200 captions.

## 24. The same split on style LoRAs

Sections 20 to 23 split a few-step adapter into its bias and the rest, and find that the
bias carries the adapter. Every LoRA adds something to each layer's output, so every LoRA
has a bias. Does the bias do the work in a LoRA that was trained for something else?
Study 24 makes the same split for the style LoRAs of the setup table: the pixel-art one
and Monet A in every run, and Monet B in the last. They change the 192 layers of the
attention blocks, the first two with rank 32 and Monet B with rank 8. Monet A's file also
changes the text encoder; only the UNet part is loaded here, in every arm, so "full"
means the full UNet part.

The answer has three parts.

- **The bias alone brings most of a style LoRA's effect:** 70% to 108% of its consistent
  shift (defined below), over all runs. By size a style LoRA is a fixed bias as much as
  a few-step adapter is. Neither sets the few-step adapters apart.
- **What is left without the bias sets them apart, by degree.** A few-step adapter
  without its bias keeps 0% to 12% of its consistent shift. A style LoRA keeps 17% to
  38% with the bias read from COCO captions, and 35% to 67% with the bias of the
  development prompts, which take out less of a style LoRA's mean.
- **The difference is not one of setting.** It is there with guidance and without it, at
  25 steps and at the few-step adapters' own 4 steps, with a fixed bias and with the
  mean taken again for every image. It is large on the pixel-art LoRA, 21% or more in
  every run. It is smaller on the two Monet LoRAs: with the mean per image, Monet A
  under guidance (3%) and Monet B on top of LCM-LoRA (8%) are inside the few-step
  adapters' range of 3% to 10%.

The two tables give the share of the consistent shift that each half keeps: first with one
fixed bias, then with the mean over positions taken again for every image, which needs
nothing read beforehand. The few-step rows are the range over the five adapters, at 200
and 500 captions; a style LoRA's rows have 50 captions each.

| LoRA or adapter | Setting | The bias is read from | Bias alone | Without its bias |
|---|---|---|---:|---:|
| Pixel art | 25 steps, guidance 7.5 | the development prompts, one for both passes | 77% [69, 86] | 43% [32, 54] |
| |  | COCO captions, one per pass | 75% [66, 83] | 28% [18, 37] |
| | 25 steps, no guidance | the development prompts | 73% [68, 77] | 41% [33, 49] |
| |  | COCO captions | 73% [68, 77] | 38% [31, 46] |
| | On LCM-LoRA, 4 steps, no guidance | COCO captions | 70% [64, 76] | 29% [21, 36] |
| Monet A | 25 steps, guidance 7.5 | the development prompts, one for both passes | 81% [73, 88] | 67% [57, 77] |
| |  | COCO captions, one per pass | 108% [100, 119] | 19% [8, 31] |
| | 25 steps, no guidance | the development prompts | 96% [94, 98] | 35% [27, 44] |
| |  | COCO captions | 99% [97, 102] | 26% [19, 33] |
| | On LCM-LoRA, 4 steps, no guidance | COCO captions | 101% [95, 108] | 26% [16, 37] |
| Monet B | On LCM-LoRA, 4 steps, no guidance | COCO captions | 77% [68, 89] | 17% [10, 25] |
| Five few-step adapters | 4 steps, no guidance | the development prompts | 97% to 100% | 0% to 6% |
| | | COCO captions | 96% to 99% | 3% to 12% |

| LoRA or adapter | Setting | Mean per image alone | Without its mean per image |
|---|---|---:|---:|
| Pixel art | 25 steps, guidance 7.5, a mean per pass | 77% [70, 84] | 21% [12, 30] |
| | 25 steps, no guidance | 74% [69, 79] | 38% [30, 46] |
| | On LCM-LoRA, 4 steps, no guidance | 71% [65, 77] | 33% [25, 40] |
| Monet A | 25 steps, guidance 7.5, a mean per pass | 110% [103, 118] | 3% [−4, 10] |
| | 25 steps, no guidance | 96% [94, 99] | 17% [13, 20] |
| | On LCM-LoRA, 4 steps, no guidance | 97% [93, 102] | 18% [11, 25] |
| Monet B | On LCM-LoRA, 4 steps, no guidance | 80% [70, 91] | 8% [2, 15] |
| Five few-step adapters | 4 steps, no guidance | 97% to 99% | 3% to 10% |

The first run uses the pixel-art LoRA and Monet A as their model cards say. Four
subsections follow: other ways of taking the mean, the same without guidance, the style
LoRAs on top of LCM-LoRA at 4 steps, and the sizes of the parts.

- **Sampling** follows the model cards: the trigger words in the prompt (`<caption>, pixel
  art, PixArFK` and `Monet Style, <caption>`), 25 DDIM steps, guidance 7.5. The captions
  are the first 50 of section 7, with its seeds. The base model gets the same prompt,
  trigger words included, so what is measured is what the LoRA adds to them. A later
  subsection takes the guidance away.
- **The split** is section 20's, per layer and step. With guidance a step has a prompted
  and an unprompted pass, and one bias is shared by both. The means are read from the 16
  development prompts with the trigger words added. The remainder's mean was measured
  again until a round moved it by less than 2% of its size, which took three or four
  rounds.
- **Arms.** The base model, the full LoRA, its top direction per layer, the bias of the
  top direction, the top direction without its bias, the bias of all ranks, and the LoRA
  without its bias. *The base model with another noise seed* was added as a control. Its
  image differs from the base model's and has nothing of the LoRA in it, so it shows what
  each measure gives to a mere change of the image.

**Measures.** PickScore does not rate a style: the pixel-art LoRA leaves it where it was
(19.66 without, 19.63 with). Three measures on the CLIP embeddings of the images are used
instead. None is trained to rate quality.

- **Consistent shift.** A LoRA moves the embedding of every caption's image. The part of
  that move that is the same on every caption is its consistent shift. For a caption it
  is taken as the mean move over the other 49 captions, and an arm's share is its own
  move along that direction against the LoRA's. An image that only differs from the base
  model's, with nothing of the LoRA in it, scores zero on average: the base model with
  another noise seed scores −4% [−19, 9] and −1% [−16, 11].
- **Away from the photos.** The LoRA moves the set of images away from the COCO photos,
  measured in CMMD. An arm's share of that move, with no interval.
- **Style words.** The gain in CLIP similarity to a description of the style ("pixel art",
  "an impressionist painting by Claude Monet"). With guidance the gain is small, 0.222
  to 0.244 and 0.218 to 0.230, so at 50 captions its intervals are wide.

The projection of an arm's move on the LoRA's move of the same caption is not used. With
25 guided steps every arm changes the layout of the image (LPIPS between the base model's
image and the LoRA's is 0.69), and an image unrelated to both lies about half way between
them: the base model with another noise seed scores 48% and 46% on it. The projection is
kept in the results file. Only 8% and 12% of the two LoRAs' move of the embedding is the
same on every caption; for the few-step adapters it is 32% to 37%.

![Two captions, one under the other. In each, the top row is the pixel-art LoRA and the bottom row Monet A. Columns: base model, full LoRA, then five pairs, each a mean alone and the LoRA without it: one mean for all images shared by the passes (the bias), one mean for all images per pass, the same read from COCO captions, a mean per image shared by the passes, a mean per image and pass](../results/study/s24_specificity.jpg)

*Two captions, one under the other. In each, the top row is the pixel-art LoRA and the
bottom row Monet A. Columns: base model, full LoRA, then five pairs, each a mean alone and
the LoRA without it: one mean for all images shared by the passes (the bias), one mean for
all images per pass, the same read from COCO captions, a mean per image shared by the
passes, a mean per image and pass. The last four pairs belong to the first subsection.*

Share of the full LoRA's effect that each arm keeps (50 captions, guidance 7.5). The
control has no LPIPS: the full LoRA's images had been deleted after scoring.

| LoRA | Arm | Consistent shift | Away from the photos | Style words | LPIPS to the full LoRA |
|---|---|---:|---:|---:|---:|
| Pixel art | Top direction | 89% [83, 96] | 89% | 79% [60, 95] | 0.35 |
| | Bias of the top direction | 55% [45, 64] | 64% | 64% [37, 84] | 0.50 |
| | Top direction without its bias | 36% [25, 47] | 20% | 3% [−49, 37] | 0.59 |
| | **Bias alone** | 77% [69, 86] | 89% | 73% [46, 94] | 0.46 |
| | **LoRA without its bias** | 43% [32, 54] | 30% | 33% [−1, 60] | 0.56 |
| | Base model, another noise seed | −4% [−19, 9] | 1% | −17% [−88, 27] | |
| Monet A | Top direction | 102% [96, 108] | 103% | 80% [42, 112] | 0.18 |
| | Bias of the top direction | 73% [65, 80] | 81% | 67% [19, 105] | 0.41 |
| | Top direction without its bias | 61% [50, 73] | 55% | 53% [15, 128] | 0.51 |
| | **Bias alone** | 81% [73, 88] | 94% | 67% [7, 103] | 0.39 |
| | **LoRA without its bias** | 67% [57, 77] | 64% | 72% [34, 161] | 0.49 |
| | Base model, another noise seed | −1% [−16, 11] | −1% | −2% [−111, 58] | |

The consistent shift of the five few-step adapters, from the images of section 20: 200
captions, 4 steps, no guidance, the shift from the base model at 4 steps to the adapter.

| Method | Top direction | One constant per layer | Bias of the top direction | Top direction without its bias | **Bias alone** | **Adapter without its bias** | Constant with the sign flipped / random / layers shuffled |
|---|---:|---:|---:|---:|---:|---:|---:|
| LCM-LoRA | 99% [98, 99] | 96% [94, 97] | 99% [99, 100] | −1% [−2, −1] | 99% [98, 100] | 1% [0, 2] | −4% / −0% / 4% |
| TCD | 100% [99, 100] | 100% [99, 101] | 100% [99, 101] | −3% [−4, −2] | 100% [99, 100] | −0% [−1, 1] | −0% / −1% / 6% |
| PCM | 99% [98, 99] | 96% [95, 98] | 99% [98, 99] | −1% [−2, −0] | 99% [98, 99] | 4% [3, 5] | −15% / −2% / 3% |
| Hyper-SD | 95% [94, 95] | 91% [90, 92] | 94% [93, 95] | 1% [−0, 1] | 99% [98, 100] | 5% [4, 6] | −12% / −0% / 4% |
| Flash Diffusion | 95% [94, 95] | 87% [86, 89] | 94% [93, 95] | 1% [0, 2] | 97% [97, 98] | 2% [1, 3] | −4% / −0% / −1% |

The same measure for the other ways of taking the mean in section 20.

| Method | Bias alone, 500 captions | Adapter without its bias, settled mean | Bias alone, means from COCO captions, 500 captions | Adapter without its bias, the same means | Mean per image alone, 200 captions | Adapter without its mean per image |
|---|---:|---:|---:|---:|---:|---:|
| LCM-LoRA | 99% [98, 99] | 1% [1, 2] | 96% [96, 97] | 3% [2, 4] | 98% [97, 99] | 3% [2, 4] |
| TCD | 99% [99, 100] | −0% [−1, 1] | 97% [96, 97] | 5% [5, 6] | 98% [97, 98] | 5% [4, 5] |
| PCM | 99% [98, 99] | 4% [3, 5] | 97% [96, 97] | 12% [11, 13] | 97% [96, 98] | 10% [9, 11] |
| Hyper-SD | 99% [99, 99] | 6% [6, 7] | 99% [99, 100] | 8% [7, 9] | 99% [99, 100] | 7% [6, 8] |
| Flash Diffusion | 97% [97, 98] | 2% [2, 3] | 96% [96, 97] | 3% [2, 3] | 97% [96, 98] | 3% [2, 3] |

- **A style LoRA's bias alone brings most of its effect.** It keeps 77% and 81% of the
  consistent shift and 89% and 94% of the move away from the photos. That most of the
  effect sits in one vector per layer and step does not set few-step adapters apart.
- **Without its bias a style LoRA keeps much more than a few-step adapter does.** It
  keeps 43% and 67% of the consistent shift, and 30% and 64% of the move away from the
  photos. A few-step adapter without its bias keeps 0% to 6%. Constants with the sign
  flipped, random ones and ones with their layers shuffled score −15% to +6% on the
  same measure.
- **Part of that is the reading of the mean, not the LoRA.** The bias of this run is
  shared by the two passes and read from the development prompts. The first subsection
  reads a mean per pass from COCO captions, and the rest falls to 28% and 19%. The
  few-step adapters keep 3% to 12% with means from COCO captions.
- **The two halves of a style LoRA overlap.** The bias alone and the LoRA without it
  together come to 121% and 147% of the consistent shift. On the five few-step adapters
  the sum is 99% to 104%.
- **The top direction carries a style LoRA too:** 89% and 102%. As section 1 says of the
  weights, concentration in one direction per layer does not mark an acceleration
  adapter. Inside the top direction the fixed bias splits it as it splits the whole
  LoRA: the bias keeps 55% and 73% (few-step: 94% to 100%) and the top direction without
  its bias 36% and 61% (few-step: −3% to 1%).
- **A few-step adapter that runs with guidance** was split in section 21: YOSO at 2 steps
  with guidance 1.5 is carried by a bias that its two passes share, 100% [98, 102] of
  the PickScore gain against 3% without it.
- **The rule written before the run** (paper plan, 0.9c) asked for a style LoRA's bias
  alone to keep clearly less than a few-step adapter's 96% to 100%. It does on the
  pixel-art LoRA in every run (64% to 77% with a fixed bias) and on Monet B in its one
  run (77% [68, 89]). It does not on Monet A: 81% with the bias of this run, and 96% to
  108% once the mean is read per pass or the guidance is taken away. The half of the
  split that separates the families in every run is the other one, what is left
  without the bias.
- **In the images** the bias alone brings the palette and the brushwork, or the pixel
  grid, with a layout of its own. The LoRA without its bias paints on some captions and
  returns the base model's picture on others: in the figure the bus is a photograph
  again.
- **Limits.** Three LoRAs, all of them styles, and two of them in most runs. 50 captions
  and one seed, against 200 and 500 captions for the few-step adapters. No subject
  LoRA, none trained for a preference score and none trained on LCM-LoRA's 278 layers
  was run. The measures are on CLIP embeddings; nobody judged the style. The December
  run adds a style LoRA and two subject LoRAs trained on LCM-LoRA's 278 layers (study
  51); it ran, and its result is not in this document yet.

### Four ways of taking the mean

The bias is one mean for all images, and the two passes of guidance share it. Either can
be given up: the mean can be taken again for every image, and each pass can have its own.
That makes four pairs of arms, each pair a mean alone on the base weights and the LoRA
with that mean subtracted.

| | One mean for all images | A mean per image |
|---|---|---|
| **Shared by the two passes** | The bias, as above | Taken while the network runs, over the positions of both passes |
| **One per pass** | Read from the development prompts for each pass, and settled the same way | Taken while the network runs, over the positions of one pass, as in section 20 (the means read from COCO captions) |

A mean per image needs nothing read beforehand. For the one that the passes share, the
two passes of a step run as one batch of two; on the base model that gives the image
of two separate passes (mean pixel difference 0.002). The two passes' fixed means
average to the shared bias to seven digits, and half their difference is 0.23 (pixel
art) and 0.14 (Monet A) of its size.

The development prompts are not the captions the images are scored on. A fifth pair
reads the fixed mean per pass from 16 COCO captions instead (items 10,000 to 10,015 of
the fixed order, the ones the size subsection reads, trigger words added) and settles
it the same way. With the remainder running on 8 further COCO captions, 6% (pixel art)
and 19% (Monet A) of that mean is still there. Read from the development prompts, 38%
and 40% is.

| LoRA | The mean over positions | Alone: consistent shift | Away from the photos | Style words | LoRA without it: consistent shift | Away from the photos | Style words |
|---|---|---:|---:|---:|---:|---:|---:|
| Pixel art | **One for all images, shared by the passes (the bias)** | 77% [69, 86] | 89% | 73% [46, 94] | 43% [32, 54] | 30% | 33% [−1, 60] |
| | One for all images, one per pass | 64% [55, 72] | 70% | 52% [18, 73] | 52% [44, 62] | 58% | 63% [35, 88] |
| | The same, read from COCO captions | 75% [66, 83] | 83% | 57% [25, 79] | 28% [18, 37] | 37% | 58% [28, 83] |
| | One per image, shared by the passes | 79% [72, 87] | 90% | 72% [47, 89] | 22% [12, 31] | 14% | 11% [−24, 39] |
| | One per image and pass | 77% [70, 84] | 90% | 70% [44, 88] | 21% [12, 30] | 32% | 51% [27, 77] |
| Monet A | **One for all images, shared by the passes (the bias)** | 81% [73, 88] | 94% | 67% [7, 103] | 67% [57, 77] | 64% | 72% [34, 161] |
| | One for all images, one per pass | 100% [93, 108] | 115% | 115% [82, 192] | 45% [31, 60] | 28% | 20% [−52, 85] |
| | The same, read from COCO captions | 108% [100, 119] | 130% | 139% [109, 225] | 19% [8, 31] | 0% | −23% [−110, 32] |
| | One per image, shared by the passes | 87% [80, 95] | 101% | 93% [55, 147] | 50% [42, 59] | 60% | 70% [37, 158] |
| | One per image and pass | 110% [103, 118] | 129% | 143% [116, 237] | 3% [−4, 10] | 3% | 8% [−42, 61] |

- **Most of the rest is a constant over positions too.** With the mean taken per image
  and pass, the mean alone keeps 77% and 110% of the consistent shift and the LoRA
  without it 21% and 3%. For Monet A that is the level of another noise seed; for pixel
  art it is above it. The few-step adapters on the same split give 97% to 99% and 3% to
  10%. So with guidance what varies over positions carries as little of Monet A as of
  a few-step adapter, and about a fifth of the pixel-art LoRA. Without guidance it
  carries more of both (next subsection).
- **On pixel art the pass does not matter.** A mean per image leaves 22% when the two
  passes share it and 21% when each has its own. Read from the development prompts, one
  fixed mean per pass does no better than the bias: it leaves 52% against 43%, and alone
  it keeps 64% against 77%.
- **On Monet A the pass matters.** One fixed mean per pass is enough for the mean alone,
  which goes from 81% to 100% of the consistent shift; read from the development
  prompts it still leaves 45% in the rest. A mean per image that the passes share leaves
  50%. The mean per image and pass leaves nothing (3%).
- **Read from COCO captions, a fixed mean per pass does much better.** Alone it keeps 75%
  and 108% of the consistent shift, and the LoRA without it 28% [18, 37] and 19% [8, 31],
  against 52% and 45% with the development prompts' means. About half of what the rest
  kept there was mean that had been read on the wrong prompts. For a few-step adapter
  the development prompts are no worse a reading: without its bias it keeps 0% to 6%
  with their means and 3% to 12% with means from COCO captions.
- **With a mean read well, pixel art keeps a fifth and Monet A less.** On pixel art a
  fixed mean per pass from COCO captions (28%) is close to a mean per image (21% and
  22%): with guidance about a fifth of this LoRA is not a mean over positions at all.
  On Monet A the fixed mean leaves 19% and the mean per image and pass 3%; the interval
  of the first reaches down to 8%.
- **The halves overlap less when the mean follows the image.** The mean alone and the LoRA
  without it together come to 121% and 147% of the consistent shift with the bias, 116%
  and 145% with a fixed mean per pass, 101% and 137% with a mean per image that the
  passes share, and 99% and 113% with a mean per image and pass. On the five few-step
  adapters the sum is 99% to 104% with the bias and 100% to 107% per image.

### Without guidance

So far each family ran its own way: a few-step adapter at 4 steps without guidance, a
style LoRA at 25 steps with guidance 7.5. Guidance alone could make the rest count. A
guided step returns what its two passes share plus 2 × 7.5 − 1 = 14 times half of what
they differ by, so a small part of the LoRA that differs between the passes weighs 14
times as much at the output. This run takes the guidance away from the style LoRAs: the
same prompts, seeds and 25 DDIM steps, with one pass per step. The base model and the
full LoRA are made again this way, and the means are read again.

- **The fit.** The remainder's mean settled in four rounds on pixel art and in five on
  Monet A. On 8 other captions the remainder's coefficient averages to 20% and 18% of
  the size of the mean that was subtracted. With guidance it is 38% to 42%; for the five
  few-step adapters it is 15% to 22% (section 20).
- **The images.** Without guidance the base model's images are weaker (PickScore 18.80
  and 18.73, against 19.66 and 20.47 with guidance) and the LoRAs change them as much
  as before (LPIPS between the base model's image and the LoRA's 0.61 and 0.62). The
  measures have more to hold on to: 20% and 35% of the move of the embedding is the same
  on every caption, and the similarity to the style words rises from 0.150 to 0.241 and
  from 0.200 to 0.248.
- **Three pairs and a control.** The first pair uses the bias read from the development
  prompts. The second reads it from the 16 COCO captions of the first subsection and
  settles it the same way; on 8 further captions 8% of it is left, for either LoRA. The
  third takes the mean per image, over the positions of the one pass, while the network
  runs, as in section 20. It needs nothing read beforehand. The control is the base
  model with another noise seed.

![Two captions, one under the other, without guidance. In each, the top row is the pixel-art LoRA and the bottom row Monet A. Columns: base model, full LoRA, then pairs, each a mean alone and the LoRA without it: the bias read from the development prompts, the bias read from COCO captions, a mean per image](../results/study/s24_unguided.jpg)

*Two captions, one under the other, without guidance. In each, the top row is the
pixel-art LoRA and the bottom row Monet A. Columns: base model, full LoRA, then pairs,
each a mean alone and the LoRA without it: the bias read from the development prompts,
the bias read from COCO captions, a mean per image.*

Share of the full LoRA's effect that each arm keeps without guidance (50 captions).

| LoRA | The mean over positions | Alone: consistent shift | Away from the photos | Style words | LoRA without it: consistent shift | Away from the photos | Style words |
|---|---|---:|---:|---:|---:|---:|---:|
| Pixel art | **One for all images (the bias), read from the development prompts** | 73% [68, 77] | 92% | 75% [70, 80] | 41% [33, 49] | 35% | 53% [43, 63] |
| | The same, read from COCO captions | 73% [68, 77] | 93% | 75% [70, 80] | 38% [31, 46] | 35% | 51% [41, 61] |
| | One per image | 74% [69, 79] | 90% | 76% [70, 82] | 38% [30, 46] | 34% | 50% [40, 60] |
| Monet A | **One for all images (the bias), read from the development prompts** | 96% [94, 98] | 99% | 105% [99, 112] | 35% [27, 44] | 13% | 29% [18, 41] |
| | The same, read from COCO captions | 99% [97, 102] | 104% | 106% [101, 114] | 26% [19, 33] | 7% | 17% [6, 29] |
| | One per image | 96% [94, 99] | 98% | 105% [100, 112] | 17% [13, 20] | 12% | 19% [12, 27] |

The bias alone and the LoRA without it are 0.34 and 0.45 from the full LoRA's image in
LPIPS on pixel art, and 0.10 and 0.50 on Monet A. The control scores 1% [−7, 9] and 8%
[−0, 16] on the consistent shift, and −3% on the move away from the photos for both.

- **Taking the guidance away does not empty the rest.** Without its bias a style LoRA
  keeps 41% and 35% of the consistent shift with the bias of the development prompts,
  and 38% and 26% with the bias read from COCO captions. A few-step adapter keeps 0% to
  6% and 3% to 12%.
- **On pixel art the rest does not depend on how the mean is taken:** 41%, 38% and 38%
  for the three pairs. A mean per image leaves nothing to read, so this is no leftover
  of a fit. More than a third of this LoRA's consistent shift is carried by what varies
  over the positions of an image.
- **On Monet A the bias alone does what a few-step adapter's does.** It keeps 96%
  [94, 98] of the consistent shift, 99% [97, 102] read from COCO captions, and 99% of
  the move away from the photos; its image is 0.10 from the LoRA's in LPIPS. The rest
  falls as the mean gets better, from 35% to 26% to 17% [13, 20], and stays above what
  a few-step adapter keeps.
- **Like for like the two families differ by degree.** The split with a mean per image
  is the same computation for both, and both run without guidance. The five few-step
  adapters keep 3% to 10% without that mean, the highest being PCM with 10% [9, 11].
  The style LoRAs keep 38% [30, 46] and 17% [13, 20].
- **The mean is taken out as well as a few-step adapter's.** With the means of the
  development prompts 20% and 18% of the mean is left on other captions; the few-step
  adapters leave 15% to 22% and keep 0% to 6%. With the means from COCO captions 8% is
  left, and the few-step adapters leave 2% to 4% (section 20).
- **Guidance does not make the rest count.** With the bias of the development prompts
  the rest was 43% and 67% under guidance and is 41% and 35% without it. That
  comparison mixes in the mean that the passes do not share and the reading of the
  development prompts (first subsection). With a mean per image, and per pass under
  guidance, the rest was 21% and 3% and is 38% and 17% without guidance. So the rest
  counts for more without guidance. Why is not established; on pixel art it is not the
  fixed difference between the passes, which a mean that the passes share leaves in
  the rest without the rest growing (22%).
- **Limits.** Without guidance a style LoRA is run outside of what its model card says,
  and the base model's images are poor. The style LoRAs still run for 25 steps and the
  few-step adapters for 4; the next subsection puts both on the same 4 steps.

### On top of LCM-LoRA, at 4 steps

One difference between the families is left in every run above: a style LoRA made 25 or
50 network calls for an image, and a few-step adapter 4. This run puts the style LoRAs
into the few-step setting. LCM-LoRA is in the weights in every arm. A style LoRA is added
on top of it and sampled the way LCM-LoRA is: its sampler, 4 steps, no guidance, with the
trigger words in the prompt. LCM-LoRA's authors combine it with style LoRAs in this way
(Luo et al., [2311.05556](https://arxiv.org/abs/2311.05556)). Only the style LoRA is
split. The shift that is measured goes from LCM-LoRA alone to LCM-LoRA with the style
LoRA, on the 50 captions of this section. A third style LoRA joins here: Monet B, another
author's LoRA for the same style, of rank 8 (trigger `msl monet, <caption>`).

- **The means** are read with LCM-LoRA in the weights, from 64 COCO captions that no
  table scores (items 10,000 to 10,063 of the fixed order, trigger words added), and
  settled as before, in three or four rounds. On 32 further captions 3% of the mean
  is left, for each of the three LoRAs; the few-step adapters leave 2% to 4% with
  means from COCO captions.
- **Arms.** LCM-LoRA alone, LCM-LoRA with the style LoRA, the style LoRA's bias alone,
  the style LoRA without its bias, the mean per image alone, the style LoRA without its
  mean per image, and LCM-LoRA alone with another noise seed as the control.
- **The reading was fixed before the run.** If without its bias a style LoRA keeps no
  more here than a few-step adapter does (12% at most, on all three), the split marks
  the setting, few steps without guidance, and not the kind of LoRA. If it keeps clearly
  more on at least two of the three, the kind of LoRA matters.

![Two captions, one under the other, at 4 steps on top of LCM-LoRA. In each, one row per style LoRA: pixel art, Monet A, Monet B. Columns: LCM-LoRA alone, with the style LoRA, the style LoRA's bias alone, the style LoRA without its bias, its mean per image alone, the style LoRA without its mean per image](../results/study/s24_stacked.jpg)

*Two captions, one under the other, at 4 steps on top of LCM-LoRA. In each, one row per
style LoRA: pixel art, Monet A, Monet B. Columns: LCM-LoRA alone, with the style LoRA,
the style LoRA's bias alone, the style LoRA without its bias, its mean per image alone,
the style LoRA without its mean per image.*

Share of the style LoRA's effect on top of LCM-LoRA that each arm keeps (50 captions, 4
steps, no guidance).

| LoRA | Arm | Consistent shift | Away from the photos | Style words | LPIPS to LCM-LoRA with the style LoRA |
|---|---|---:|---:|---:|---:|
| Pixel art | **Bias alone** | 70% [64, 76] | 88% | 76% [63, 86] | 0.34 |
| | **LoRA without its bias** | 29% [21, 36] | 37% | 63% [45, 80] | 0.66 |
| | Mean per image alone | 71% [65, 77] | 94% | 80% [65, 90] | 0.34 |
| | LoRA without its mean per image | 33% [25, 40] | 45% | 69% [52, 86] | 0.67 |
| | LCM-LoRA alone, another noise seed | −5% [−19, 7] | −5% | −11% [−53, 17] | 0.86 |
| Monet A | **Bias alone** | 101% [95, 108] | 105% | 126% [108, 157] | 0.20 |
| | **LoRA without its bias** | 26% [16, 37] | 20% | 24% [3, 48] | 0.70 |
| | Mean per image alone | 97% [93, 102] | 99% | 117% [103, 138] | 0.18 |
| | LoRA without its mean per image | 18% [11, 25] | 14% | 6% [−13, 26] | 0.73 |
| | LCM-LoRA alone, another noise seed | 4% [−10, 16] | 16% | 1% [−55, 37] | 0.81 |
| Monet B | **Bias alone** | 77% [68, 89] | | 59% [37, 85] | 0.55 |
| | **LoRA without its bias** | 17% [10, 25] | | 23% [1, 50] | 0.74 |
| | Mean per image alone | 80% [70, 91] | | 71% [43, 100] | 0.45 |
| | LoRA without its mean per image | 8% [2, 15] | | 20% [−2, 42] | 0.77 |
| | LCM-LoRA alone, another noise seed | 4% [−5, 13] | | −8% [−47, 18] | 0.87 |

- **In the few-step setting a style LoRA still keeps more without its bias than a
  few-step adapter does:** 29% [21, 36], 26% [16, 37] and 17% [10, 25] of the consistent
  shift, against 3% to 12% (the highest is PCM with 12% [11, 13]). By the reading fixed
  beforehand the kind of LoRA matters: two of the three intervals lie above 12%. Monet
  B's does not.
- **With the mean per image** the three keep 33% [25, 40], 18% [11, 25] and 8% [2, 15],
  against 3% to 10% for the few-step adapters. Pixel art is well above that range, Monet
  A above it, Monet B inside it.
- **The numbers are close to those at 25 steps without guidance.** With the bias from
  COCO captions and with the mean per image, pixel art kept 38% and 38% there and keeps
  29% and 33% here. Monet A kept 26% and 17% there and keeps 26% and 18% here. Neither
  the number of steps nor the sampler made the rest of a style LoRA count.
- **The bias alone** keeps 70% [64, 76], 101% [95, 108] and 77% [68, 89], against 96% to
  99%. Monet A's bias carries it as a few-step adapter's does. The other two fall short
  by a quarter.
- **The control**, LCM-LoRA alone with another noise seed, scores −5% [−19, 7], 4%
  [−10, 16] and 4% [−5, 13].
- **What a style LoRA does on top of LCM-LoRA.** It changes the image as much as at 25
  steps: LPIPS from LCM-LoRA's image 0.70, 0.77 and 0.80. Of the move of the embedding
  11%, 17% and 7% is the same on every caption. The similarity to the style words
  rises from 0.211 to 0.242, from 0.194 to 0.217 and from 0.159 to 0.188. PickScore
  goes from 19.52 to 19.07, from 19.88 to 20.30 and from 20.45 to 19.61.
- **The move away from the photos** agrees on pixel art: 37% and 45% without the mean.
  On Monet A it gives 20% and 14%, which is what the control scores there (16%). It is
  left out for Monet B, where it cannot be read: the LoRA moves the set by 0.27 in
  CMMD (1.04 to 1.31), and another noise seed alone by 0.23 the other way.
- **In the images** the bias alone gives nearly the picture of LCM-LoRA with the style
  LoRA, for pixel art and Monet A. Without its bias Monet A returns LCM-LoRA's
  photograph. The pixel-art LoRA without its bias still draws in flat colours, and on
  the second caption in pixels.
- **Limits.** One few-step adapter underneath, 50 captions, one seed, three LoRAs of two
  styles. The style LoRAs were not trained with LCM-LoRA in the weights.

### By size, every one of them is a fixed bias

The arms above compare images. This run compares sizes and keeps no image. At one position
a LoRA adds `U (s · V x)` to a layer's output. For each caption apart, with the LoRA
running, the mean of the coefficient `V x` over positions was recorded for every layer and
network call, and with it the mean squared size of what is added. Summed over layers and
calls, that squared size is the sum of three parts:

- **the same on every caption:** the mean over positions that all captions have, which is
  a fixed bias;
- **changing with the caption:** what a caption's mean over positions has beyond that;
- **varying over positions:** what is left inside an image once its mean is taken out.

With guidance a step has two passes, and the first two parts are each written as what the
passes share and half of what they differ by. The squared size of a mean over k captions
holds 1/k of their spread; that share is taken out, so few captions do not flatter the
first part. The style LoRAs were read on 16 COCO captions that no table scores (items
10,000 to 10,015 of the fixed order, trigger words added, 25 steps, guidance 7.5), the
few-step adapters on 32 (4 steps, no guidance). The ± is a jackknife standard error over
captions. The last column is how far one caption's mean lies from the mean of the other
captions, against that mean's size: the mean over captions, and the range.

| LoRA or adapter | Same on every caption, shared by the passes | Same on every caption, between the passes | Changes with the caption, shared | Changes with the caption, between the passes | Varies over positions | A caption's mean against the others' |
|---|---:|---:|---:|---:|---:|---:|
| Pixel art | 90.5% ± 0.5 | 4.5% ± 0.2 | 1.1% ± 0.3 | 0.16% ± 0.02 | 3.6% ± 0.2 | 0.11 (0.06 to 0.25) |
| Monet A | 94.5% ± 0.5 | 2.3% ± 0.1 | 1.0% ± 0.3 | 0.16% ± 0.03 | 2.1% ± 0.2 | 0.10 (0.06 to 0.24) |
| LCM-LoRA | 76.8% ± 0.9 | | 6.7% ± 0.8 | | 16.5% ± 0.5 | 0.29 (0.13 to 0.50) |
| TCD | 85.7% ± 0.6 | | 4.4% ± 0.5 | | 9.9% ± 0.3 | 0.22 (0.12 to 0.34) |
| PCM | 82.5% ± 0.5 | | 4.6% ± 0.5 | | 12.9% ± 0.3 | 0.23 (0.12 to 0.38) |
| Hyper-SD | 90.4% ± 0.4 | | 2.4% ± 0.3 | | 7.3% ± 0.2 | 0.16 (0.10 to 0.32) |
| Flash Diffusion | 90.3% ± 0.7 | | 4.4% ± 0.7 | | 5.3% ± 0.3 | 0.21 (0.12 to 0.45) |

The same in absolute terms: the squared size of what is added, summed over the layers and
averaged over positions, captions and network calls, and how much of it is not the fixed
part. Both are also given against the squared size of the outputs they are added to: the
same layers' own outputs with the LoRA running, summed the same way. The right half counts
only the layers of the attention blocks, which the style LoRAs and the few-step adapters
both change; Flash Diffusion changes 128 of those 192.

| LoRA or adapter | Layers | Added per network call | Fixed share | Not fixed, per call | Added, against the layers' outputs | Not fixed, against the outputs | In the attention blocks: layers | Added per call | Fixed share | Not fixed, per call | Added, against the outputs | Not fixed, against the outputs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pixel art | 192 | 1,836 | 95.1% | 91 | 0.89% | 0.044% | 192 | 1,836 | 95.1% | 91 | 0.89% | 0.044% |
| Monet A | 192 | 3,356 | 96.8% | 109 | 1.6% | 0.051% | 192 | 3,356 | 96.8% | 109 | 1.6% | 0.051% |
| LCM-LoRA | 278 | 122 | 76.8% | 28 | 0.021% | 0.005% | 192 | 11.2 | 93.3% | 0.8 | 0.005% | 0.0003% |
| TCD | 278 | 129 | 85.7% | 18 | 0.021% | 0.003% | 192 | 28.6 | 94.4% | 1.6 | 0.013% | 0.0007% |
| PCM | 278 | 289 | 82.5% | 51 | 0.047% | 0.008% | 192 | 110 | 94.1% | 6.5 | 0.048% | 0.003% |
| Hyper-SD | 278 | 674 | 90.4% | 65 | 0.11% | 0.011% | 192 | 266 | 95.8% | 11 | 0.12% | 0.005% |
| Flash Diffusion | 128 | 472 | 90.3% | 46 | 0.53% | 0.052% | 128 | 472 | 90.3% | 46 | 0.53% | 0.052% |

- **By size a style LoRA is a fixed bias.** 95% and 97% of what it adds is the same on
  every caption. For the five few-step adapters it is 77% to 90%, and 93% to 96% on the
  layers of the attention blocks, where the two families can be compared.
- **So the split by size does not tell the families apart,** and it does not say what
  the split does to an image. A style LoRA's mean over positions varies less from caption
  to caption than a few-step adapter's (0.10 and 0.11 of its size against 0.16 to 0.29),
  and still the style LoRA is the one whose rest counts.
- **The rest of a style LoRA is small only next to its own bias.** A style LoRA adds 3 to
  27 times what a few-step adapter adds per network call. The part that is not fixed is
  91 and 109 per call, against 18 to 65 for the few-step adapters. In the attention
  blocks the four adapters that also change other layers have 0.8 to 11 of it. A style
  LoRA also acts over 25 steps, not 4.
- **Against the outputs it is added to, a style LoRA is the larger change, with one
  exception.** It adds 0.89% and 1.6% of the squared size of its layers' outputs.
  LCM-LoRA, TCD, PCM and Hyper-SD add 0.02% to 0.11%, and Flash Diffusion 0.53%. The
  sums are led by a few layers: in one layer of Flash Diffusion what the adapter adds
  is 57% of the output in squared size. For the median layer the order is another:
  0.06% and 0.04% for the style LoRAs, 0.003% to 0.03% for the four adapters and 0.09%
  for Flash Diffusion.
- **The size of the rest does not decide whether it counts.** Against its layers'
  outputs, the part of Flash Diffusion that is not fixed is as large as a style LoRA's:
  0.052%, against 0.044% and 0.051%. Without its mean per image Flash Diffusion keeps
  3% [2, 3] of its consistent shift; the style LoRAs, without guidance, keep 38% and
  17%. The count of network calls differs there, 4 against 25. On top of LCM-LoRA
  both make 4, and the pixel-art LoRA keeps 33% and Monet A 18%. The sizes were not
  read again in that setting.
- **Where the two passes differ, guidance weighs it.** The fixed part that differs
  between the passes is 4.5% and 2.3% of what the style LoRAs add, and the part that
  differs between the passes and changes with the caption is 0.16%. At the output of a
  step half the difference between the passes is weighted 14 times. On Monet A that
  part matters: a mean that the passes share leaves 50% in the rest and a mean per pass
  3%. On pixel art it does not (22% and 21%).
- **On the LoRA's own path the development prompts' mean is no worse a reading for a
  style LoRA.** It lies 0.26 (pixel art) and 0.15 (Monet A) of its size from the mean
  over these COCO captions, and 0.12 to 0.27 for the few-step adapters. The difference
  shows once the bias is taken out and the remainder runs on a path of its own: with
  guidance the development prompts' mean then leaves 38% and 40% of itself in place on
  COCO captions (first subsection).
- **Limits.** 16 and 32 captions. The sizes are read on the LoRA's own sampling path.
  The part that varies over positions is not split by pass. Sizes are summed over layers
  whose outputs differ in scale, so a few layers lead every sum.

## 25. How varied the images are, read from stored embeddings

The run at scale (section 7: 5,000 captions, three seeds) kept one CLIP embedding per
image, from the encoder that CMMD uses. Study 41 reads from them how varied each form's
images are. No image is generated. A first look by hand on 3 December gave the recall and
density values of the paper plan; the script reproduces them.

- **Between seeds.** For a caption, the mean squared distance between the embeddings of
  its three seeds' images. The embeddings have length one, so the distance runs from 0
  to 4. A sampler that returns nearly the same picture for every seed scores low. The
  papers on the diversity of distilled models measure this, in other features
  ([literature review](LITERATURE_REVIEW.md), section 11).
- **Against the photos.** Precision and recall (Kynkäänniemi et al.,
  [1904.06991](https://arxiv.org/abs/1904.06991)) and density and coverage (Naeem et al.,
  [2002.09797](https://arxiv.org/abs/2002.09797)) of the 5,000 generated images against
  the 5,000 photos, with 5 nearest neighbours. One value per seed; the tables give the
  mean, and no value moves by more than 0.03 between seeds.

Distance between seeds. The base model at 25 steps with guidance has 0.336 [0.332, 0.340]:

| Method | Full adapter | Against the base model at 25 steps | Top direction, against the full adapter | One constant | Two constants |
|---|---:|---:|---:|---:|---:|
| LCM-LoRA | 0.378 | 1.13 [1.11, 1.14] | 1.01 [1.01, 1.02] | 1.24 [1.23, 1.25] | 1.08 [1.07, 1.09] |
| TCD | 0.368 | 1.10 [1.09, 1.11] | 1.00 [1.00, 1.01] | 1.16 [1.15, 1.17] | 1.08 [1.07, 1.08] |
| PCM | 0.341 | 1.02 [1.01, 1.03] | 1.03 [1.03, 1.04] | 1.23 [1.22, 1.24] | 1.14 [1.13, 1.14] |
| Hyper-SD | 0.307 | 0.91 [0.91, 0.92] | 1.04 [1.03, 1.05] | 1.17 [1.16, 1.18] | 1.10 [1.09, 1.11] |
| Flash Diffusion | 0.376 | 1.12 [1.11, 1.13] | 1.07 [1.06, 1.07] | 1.28 [1.27, 1.29] | 1.11 [1.10, 1.11] |

Against the photos. Cells are full adapter / top direction / one constant / two constants
/ one constant per step; the last has one seed.

| Method | Recall | Precision | Density | Coverage |
|---|---|---|---|---|
| LCM-LoRA | 0.19 / 0.19 / 0.28 / 0.27 / 0.19 | 0.66 / 0.64 / 0.59 / 0.66 / 0.58 | 0.53 / 0.49 / 0.41 / 0.53 / 0.42 | 0.51 / 0.50 / 0.49 / 0.55 / 0.46 |
| TCD | 0.24 / 0.24 / 0.33 / 0.32 / 0.25 | 0.71 / 0.71 / 0.68 / 0.70 / 0.68 | 0.69 / 0.66 / 0.56 / 0.61 / 0.62 | 0.60 / 0.60 / 0.58 / 0.60 / 0.59 |
| PCM | 0.21 / 0.24 / 0.31 / 0.31 / 0.25 | 0.71 / 0.70 / 0.63 / 0.66 / 0.67 | 0.65 / 0.61 / 0.46 / 0.51 / 0.55 | 0.57 / 0.58 / 0.54 / 0.56 / 0.55 |
| Hyper-SD | 0.13 / 0.16 / 0.21 / 0.22 / 0.17 | 0.62 / 0.60 / 0.57 / 0.59 / 0.59 | 0.49 / 0.43 / 0.39 / 0.40 / 0.41 | 0.47 / 0.46 / 0.45 / 0.46 / 0.44 |
| Flash Diffusion | 0.23 / 0.26 / 0.21 / 0.23 / 0.23 | 0.66 / 0.63 / 0.50 / 0.60 / 0.54 | 0.52 / 0.46 / 0.28 / 0.39 / 0.34 | 0.55 / 0.54 / 0.39 / 0.50 / 0.44 |
| Base model, 25 steps with guidance | 0.27 | 0.71 | 0.62 | 0.60 |
| Base model, 4 steps with guidance | 0.09 | 0.53 | 0.29 | 0.36 |

The bias of section 20 has two seeds on 200 captions, made on the laptop. Distance between
the two seeds' images: the full adapter's own, then each arm's against it.

| Method | Full adapter | Bias alone | Bias of the other four methods | Adapter without its bias | No adapter |
|---|---:|---:|---:|---:|---:|
| LCM-LoRA | 0.374 | 1.01 [0.97, 1.06] | 0.86 [0.82, 0.91] | 0.71 [0.65, 0.78] | 0.71 [0.65, 0.78] |
| TCD | 0.360 | 1.03 [0.99, 1.06] | 0.84 [0.80, 0.89] | 0.97 [0.90, 1.06] | 1.00 [0.92, 1.09] |
| PCM | 0.336 | 1.03 [0.99, 1.06] | 0.93 [0.88, 0.98] | 1.17 [1.08, 1.27] | 1.16 [1.07, 1.26] |
| Hyper-SD | 0.298 | 1.02 [0.99, 1.07] | 1.10 [1.03, 1.16] | 1.31 [1.21, 1.42] | 1.31 [1.21, 1.43] |
| Flash Diffusion | 0.360 | 1.09 [1.05, 1.13] | 0.98 [0.93, 1.03] | 0.77 [0.71, 0.83] | 0.74 [0.68, 0.80] |

- **The top direction samples as the full adapter does.** Its distance between seeds is
  1.00 to 1.07 times the full adapter's, and recall and precision are within 0.03.
- **A constant that is the same at every step gives more varied images.** The distance
  between seeds is 1.16 to 1.28 times the full adapter's with one constant and 1.08 to
  1.14 times with two. Recall rises by 0.08 to 0.10 on LCM-LoRA, TCD, PCM and Hyper-SD
  with either form. On Flash Diffusion it does not rise.
- **Using one constant for all steps does it, not dropping the prompt-dependent part.**
  One constant per step has no prompt-dependent part either, and its recall is the full
  adapter's on LCM-LoRA, TCD and Flash Diffusion and 0.04 above it on PCM and Hyper-SD
  (one seed).
- **The variety costs some fidelity, except with two constants on LCM-LoRA.** One constant
  lowers precision by 0.04 to 0.16 and density by 0.10 to 0.24 on every method. Two
  constants keep LCM-LoRA's precision and density and raise its coverage; on the other
  four they lose 0.01 to 0.06 in precision and 0.08 to 0.14 in density. PickScore is the
  same or higher (section 7), so the constants are a different sampler of equal score,
  not the same sampler.
- **Against the base model at 25 steps with guidance,** the full adapters are not closer
  together between seeds, Hyper-SD apart (0.91 times its distance). Their recall is
  lower on all five, 0.13 to 0.24 against 0.27. With two constants LCM-LoRA, TCD and PCM
  reach it (0.27, 0.32, 0.31).
- **The bias alone samples as the full adapter does.** Between two seeds its images are
  1.01 to 1.03 times as far apart as the full adapter's on LCM-LoRA, TCD, PCM and
  Hyper-SD, with intervals that include 1, and 1.09 times on Flash Diffusion. The bias
  is a constant as well, but it has one vector per step and is the adapter's own mean.
  This agrees with the bullet above on one constant per step.
- **A bias averaged over the other four methods is less varied than the host's adapter**
  on LCM-LoRA, TCD and PCM (0.84 to 0.93 times) and more varied on Hyper-SD (1.10).
- **The adapter without its bias varies as the base model without an adapter does:** 0.71
  to 1.31 times the full adapter's distance, against 0.71 to 1.31.
- **Limits.** These are CLIP embeddings and three seeds; the papers on diversity use DINO
  features and eight to ten seeds. A blurred image also differs between seeds: the base
  model at 4 steps without guidance has 0.82 to 1.14 times the reference's distance and a
  recall of zero, so the distance between seeds needs the set measures beside it. The
  bias of section 20 has two seeds on 200 captions, too few images for the set measures.
  The proposal's hypotheses make no claim about diversity.

## 26. Against what is the agreement between methods high?

Section 2 found that the top output directions of two few-step methods agree at 0.29 to
0.76, and held that against random vectors (0.02 to 0.03), against layers of equal shape
mismatched, and against style LoRAs (0.02 to 0.07). Random vectors are a weak reference.
A layer's outputs do not fill their space evenly, and two directions that both lean on
the directions the outputs prefer would agree far more than random vectors do, whatever
the adapters were trained for. Study 27 builds that reference from the base model's own
activations, and adds a comparison that has a sign.

- **The activation null.** The base model's outputs at the 278 layers that LCM-LoRA
  changes were recorded on the 16 development prompts (4 DDIM steps, no guidance). For
  each layer, 2,000 pairs of directions were drawn from a Gaussian with the covariance
  of that layer's outputs, and the absolute cosine of each pair was taken. A second
  version draws with the uncentred second moment, which adds the layer's mean output.
- **How uneven the outputs are.** The covariance of a layer's outputs has a median
  effective rank of 27, at a median width of 640. The mean output holds a median 36% of
  the uncentred second moment.
- **The rule written beforehand** (paper plan, 0.5): every one of the ten pairs is above
  the null's 99th percentile in the layers that hold 90% of the pair's weight. The
  weight of a layer is the product of the two adapters' sizes there, as in section 2;
  those layers are called heavy below.

Layer by layer, as the rule asks. The null's mean and 99th percentile are averaged over
layers with the pair's weights.

| Pair | Layers | Seen | Null: mean | Null: 99th percentile | Heavy layers | Above the layer's 99th percentile | Above the layer's null mean | With the mean output in the null: mean | 99th percentile | Heavy layers above it |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LCM-LoRA and TCD | 278 | 0.764 | 0.164 | 0.466 | 100 | 94% | 100% | 0.316 | 0.755 | 65% |
| LCM-LoRA and PCM | 278 | 0.548 | 0.179 | 0.484 | 97 | 77% | 94% | 0.332 | 0.771 | 34% |
| LCM-LoRA and Hyper-SD | 278 | 0.346 | 0.157 | 0.453 | 101 | 39% | 89% | 0.313 | 0.759 | 7% |
| LCM-LoRA and Flash Diffusion | 128 | 0.431 | 0.195 | 0.556 | 67 | 27% | 87% | 0.322 | 0.721 | 16% |
| TCD and PCM | 278 | 0.661 | 0.179 | 0.492 | 90 | 83% | 97% | 0.342 | 0.783 | 48% |
| TCD and Hyper-SD | 278 | 0.422 | 0.160 | 0.463 | 94 | 54% | 89% | 0.321 | 0.770 | 10% |
| TCD and Flash Diffusion | 128 | 0.431 | 0.207 | 0.582 | 59 | 36% | 92% | 0.367 | 0.762 | 15% |
| PCM and Hyper-SD | 278 | 0.468 | 0.194 | 0.496 | 86 | 63% | 86% | 0.350 | 0.791 | 20% |
| PCM and Flash Diffusion | 128 | 0.353 | 0.210 | 0.587 | 55 | 18% | 80% | 0.372 | 0.770 | 11% |
| Hyper-SD and Flash Diffusion | 128 | 0.287 | 0.196 | 0.559 | 63 | 14% | 70% | 0.330 | 0.751 | 5% |

- **The rule fails.** No pair is above the null's 99th percentile in all of its heavy
  layers. LCM-LoRA, TCD and PCM are above it in most (77% to 94%). Pairs with Hyper-SD
  are above it in 39% to 63%, and pairs with Flash Diffusion in 14% to 36%.
- **The null is far above random vectors.** Two directions that follow a layer's output
  covariance have an absolute cosine of 0.16 to 0.21 on average, and of 0.45 to 0.59 at
  the 99th percentile. Random vectors in an even space give 0.02 to 0.03.
- **Still more layers are above the 99th percentile than chance gives.** Under the null
  one heavy layer in a hundred would be. For the weakest pair, Hyper-SD and Flash
  Diffusion, 9 of 63 are.

A single layer is a hard test for a mean. With an effective rank of 27, the cosine of one
pair of draws varies widely, and the agreement that section 2 reports is a weighted mean
over 128 or 278 layers. So the same weighted mean was formed under the null, once for
each of the 2,000 draws; the draws of different layers are independent. This comparison
was not written down before the run.

| Pair | Layers | Seen | Weighted mean under the null | Its 99th percentile | Largest of 2,000 | Seen, in its standard deviations | With the mean output in the null | Largest of 2,000 | Seen, in standard deviations | Heavy layers above the layer's 99th percentile |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LCM-LoRA and TCD | 278 | 0.764 | 0.164 ± 0.018 | 0.211 | 0.231 | +32.6 | 0.316 ± 0.035 | 0.450 | +12.8 | 94% |
| LCM-LoRA and PCM | 278 | 0.548 | 0.179 ± 0.022 | 0.235 | 0.259 | +17.0 | 0.332 ± 0.041 | 0.490 | +5.2 | 77% |
| LCM-LoRA and Hyper-SD | 278 | 0.346 | 0.157 ± 0.020 | 0.214 | 0.231 | +9.6 | 0.313 ± 0.041 | 0.471 | +0.8 | 39% |
| LCM-LoRA and Flash Diffusion | 128 | 0.431 | 0.195 ± 0.020 | 0.243 | 0.260 | +11.8 | 0.322 ± 0.026 | 0.403 | +4.2 | 27% |
| TCD and PCM | 278 | 0.661 | 0.179 ± 0.024 | 0.239 | 0.260 | +20.2 | 0.342 ± 0.045 | 0.505 | +7.1 | 83% |
| TCD and Hyper-SD | 278 | 0.422 | 0.160 ± 0.022 | 0.219 | 0.237 | +12.2 | 0.321 ± 0.043 | 0.480 | +2.3 | 54% |
| TCD and Flash Diffusion | 128 | 0.431 | 0.207 ± 0.024 | 0.265 | 0.306 | +9.1 | 0.367 ± 0.032 | 0.473 | +2.0 | 36% |
| PCM and Hyper-SD | 278 | 0.468 | 0.194 ± 0.026 | 0.260 | 0.284 | +10.4 | 0.350 ± 0.050 | 0.532 | +2.4 | 63% |
| PCM and Flash Diffusion | 128 | 0.353 | 0.210 ± 0.026 | 0.272 | 0.295 | +5.5 | 0.372 ± 0.035 | 0.487 | −0.5 | 18% |
| Hyper-SD and Flash Diffusion | 128 | 0.287 | 0.196 ± 0.021 | 0.246 | 0.269 | +4.4 | 0.330 ± 0.029 | 0.432 | −1.5 | 14% |

- **As a weighted mean, every pair is above the null.** Under the null the weighted mean
  is 0.16 to 0.21 with a standard deviation of 0.02, and the largest of 2,000 draws is
  0.23 to 0.31. The seen values are 4.4 to 32.6 standard deviations above the null's
  mean, and above the largest draw for all ten pairs.
- **In 70% to 100% of the heavy layers the seen value is above the null's mean.**
- **With the mean output in the null the picture splits.** That null's weighted mean is
  0.31 to 0.37. LCM-LoRA, TCD and PCM are 5.2 to 12.8 standard deviations above it, and
  LCM-LoRA and Flash Diffusion 4.2. Three pairs are 2.0 to 2.4 above. LCM-LoRA and
  Hyper-SD (+0.8), PCM and Flash Diffusion (−0.5) and Hyper-SD and Flash Diffusion
  (−1.5) are not above it.
- **The adapters do not write along the mean output, though.** Their top directions
  have an absolute cosine of 0.08 to 0.14 with the layer's mean output and of 0.06 to
  0.11 with the first principal direction of its outputs. A draw from the uncentred
  second moment leans on the mean output far more than that, so the second null
  describes directions the adapters do not have.

| Method | Top direction against the layer's mean output | Against its first principal direction |
|---|---:|---:|
| LCM-LoRA | 0.098 | 0.067 |
| TCD | 0.096 | 0.082 |
| PCM | 0.135 | 0.110 |
| Hyper-SD | 0.081 | 0.068 |
| Flash Diffusion | 0.084 | 0.064 |

### Trained LoRAs of another kind on the same scale

A Gaussian null is a model of what unrelated directions do. The three style LoRAs of the
setup table are a measured case: trained LoRAs that were not trained for few steps. Each
was compared with each method, and the three with each other, in the layers they share
(192, and 128 with Flash Diffusion).

| Pair | Layers | Seen | Weighted mean under the null | Its 99th percentile | Largest of 2,000 | Seen, in its standard deviations | With the mean output in the null | Largest of 2,000 | Seen, in standard deviations | Heavy layers above the layer's 99th percentile |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pixel art and LCM-LoRA | 192 | 0.024 | 0.143 ± 0.026 | 0.214 | 0.266 | −4.6 | 0.325 ± 0.058 | 0.548 | −5.2 | 0% |
| Pixel art and TCD | 192 | 0.030 | 0.150 ± 0.027 | 0.225 | 0.265 | −4.3 | 0.330 ± 0.058 | 0.557 | −5.2 | 0% |
| Pixel art and PCM | 192 | 0.024 | 0.150 ± 0.030 | 0.235 | 0.278 | −4.2 | 0.332 ± 0.063 | 0.578 | −4.9 | 0% |
| Pixel art and Hyper-SD | 192 | 0.022 | 0.142 ± 0.027 | 0.214 | 0.261 | −4.5 | 0.328 ± 0.060 | 0.556 | −5.1 | 0% |
| Pixel art and Flash Diffusion | 128 | 0.071 | 0.191 ± 0.023 | 0.246 | 0.282 | −5.2 | 0.302 ± 0.029 | 0.408 | −8.0 | 0% |
| Monet A and LCM-LoRA | 192 | 0.034 | 0.136 ± 0.028 | 0.211 | 0.264 | −3.7 | 0.320 ± 0.064 | 0.559 | −4.5 | 0% |
| Monet A and TCD | 192 | 0.036 | 0.141 ± 0.030 | 0.220 | 0.263 | −3.6 | 0.325 ± 0.065 | 0.570 | −4.5 | 0% |
| Monet A and PCM | 192 | 0.039 | 0.141 ± 0.033 | 0.232 | 0.288 | −3.1 | 0.328 ± 0.071 | 0.597 | −4.0 | 0% |
| Monet A and Hyper-SD | 192 | 0.030 | 0.136 ± 0.029 | 0.211 | 0.261 | −3.7 | 0.327 ± 0.066 | 0.571 | −4.5 | 0% |
| Monet A and Flash Diffusion | 128 | 0.067 | 0.175 ± 0.016 | 0.216 | 0.230 | −6.7 | 0.283 ± 0.022 | 0.376 | −9.8 | 0% |
| Monet B and LCM-LoRA | 192 | 0.026 | 0.138 ± 0.022 | 0.198 | 0.239 | −5.0 | 0.309 ± 0.050 | 0.502 | −5.7 | 0% |
| Monet B and TCD | 192 | 0.033 | 0.144 ± 0.023 | 0.206 | 0.234 | −4.8 | 0.316 ± 0.050 | 0.506 | −5.7 | 1% |
| Monet B and PCM | 192 | 0.030 | 0.144 ± 0.026 | 0.215 | 0.254 | −4.4 | 0.320 ± 0.056 | 0.533 | −5.2 | 0% |
| Monet B and Hyper-SD | 192 | 0.031 | 0.138 ± 0.023 | 0.199 | 0.235 | −4.6 | 0.317 ± 0.052 | 0.504 | −5.5 | 0% |
| Monet B and Flash Diffusion | 128 | 0.048 | 0.175 ± 0.017 | 0.217 | 0.231 | −7.3 | 0.275 ± 0.023 | 0.370 | −9.9 | 0% |
| Pixel art and Monet A | 192 | 0.022 | 0.134 ± 0.031 | 0.213 | 0.265 | −3.6 | 0.332 ± 0.074 | 0.587 | −4.2 | 0% |
| Pixel art and Monet B | 192 | 0.020 | 0.135 ± 0.025 | 0.198 | 0.240 | −4.6 | 0.316 ± 0.059 | 0.524 | −5.0 | 0% |
| Monet A and Monet B | 192 | 0.027 | 0.131 ± 0.027 | 0.201 | 0.245 | −3.8 | 0.317 ± 0.065 | 0.543 | −4.5 | 0% |

- **A style LoRA agrees with a few-step method at 0.02 to 0.07,** as section 2 found.
  That is below the activation null, by 3.1 to 7.3 of its standard deviations. Hardly
  any heavy layer is above the layer's 99th percentile (0% to 1%), and 4% to 14% are
  above the null's mean.
- **The style LoRAs do not agree with each other either:** 0.02 to 0.03, the two Monet
  LoRAs included.
- **So the activation null is harsher than what unrelated trained LoRAs show.** Their
  top directions sit at the level of random vectors in an even space, not at the level
  of directions that follow the outputs. Trained LoRAs seem to avoid the directions the
  outputs prefer; section 2 found the same against the base weights' own directions.
- **Against either reference the few-step methods agree.** 0.29 to 0.76 is 4 to 35 times
  what a style LoRA shows against a method, and 1.5 to 4.7 times the activation null's
  mean.

### The biases, with their sign

A top direction is defined up to its sign. The bias is not: it is the mean of what the
adapter adds to a layer's output (section 20), one vector per layer and step. Its cosine
between two methods has a sign, and under any null that treats a direction and its
opposite alike it is zero on average. Three versions were compared: the bias on the
adapter's own sampling path, the same for the top direction alone, and the bias on the
base model's path, which is the weight change times the base model's mean input and
needs no fit. The control mismatches layers of equal shape, as in section 2.

| Pair | Own path, all ranks: cosine (mismatched layers) | Layers with the same sign | Own path, top direction only | Same sign | Base model's path, all ranks | Same sign |
|---|---:|---:|---:|---:|---:|---:|
| LCM-LoRA and TCD | +0.79 (+0.24) | 99% | +0.79 (+0.23) | 96% | +0.80 (+0.26) | 100% |
| LCM-LoRA and PCM | +0.59 (+0.13) | 98% | +0.60 (+0.13) | 96% | +0.64 (+0.18) | 100% |
| LCM-LoRA and Hyper-SD | +0.38 (+0.08) | 98% | +0.36 (+0.07) | 91% | +0.45 (+0.08) | 97% |
| LCM-LoRA and Flash Diffusion | +0.34 (−0.01) | 95% | +0.34 (−0.01) | 91% | +0.30 (−0.01) | 96% |
| TCD and PCM | +0.71 (+0.12) | 99% | +0.71 (+0.12) | 95% | +0.77 (+0.21) | 100% |
| TCD and Hyper-SD | +0.44 (+0.09) | 98% | +0.43 (+0.09) | 92% | +0.53 (+0.12) | 99% |
| TCD and Flash Diffusion | +0.34 (−0.00) | 90% | +0.34 (−0.00) | 83% | +0.28 (+0.00) | 90% |
| PCM and Hyper-SD | +0.49 (+0.08) | 98% | +0.48 (+0.08) | 90% | +0.58 (+0.13) | 99% |
| PCM and Flash Diffusion | +0.22 (+0.01) | 87% | +0.22 (+0.01) | 82% | +0.15 (+0.02) | 86% |
| Hyper-SD and Flash Diffusion | +0.22 (−0.01) | 87% | +0.21 (−0.01) | 78% | +0.19 (−0.01) | 88% |

The style LoRAs' biases on the base model's path, against the methods' and against each
other:

| Pair | Layers | Base model's path: cosine (mismatched layers) | Layers with the same sign |
|---|---:|---:|---:|
| Pixel art and LCM-LoRA | 192 | −0.01 (+0.00) | 36% |
| Pixel art and TCD | 192 | −0.01 (−0.00) | 36% |
| Pixel art and PCM | 192 | −0.01 (−0.01) | 39% |
| Pixel art and Hyper-SD | 192 | +0.00 (−0.01) | 42% |
| Pixel art and Flash Diffusion | 128 | −0.02 (+0.02) | 41% |
| Monet A and LCM-LoRA | 192 | +0.02 (−0.01) | 61% |
| Monet A and TCD | 192 | +0.04 (−0.01) | 59% |
| Monet A and PCM | 192 | +0.04 (−0.01) | 61% |
| Monet A and Hyper-SD | 192 | +0.03 (−0.00) | 64% |
| Monet A and Flash Diffusion | 128 | +0.02 (−0.01) | 52% |
| Monet B and LCM-LoRA | 192 | −0.00 (−0.00) | 43% |
| Monet B and TCD | 192 | −0.00 (−0.01) | 45% |
| Monet B and PCM | 192 | +0.01 (−0.00) | 51% |
| Monet B and Hyper-SD | 192 | +0.02 (−0.01) | 54% |
| Monet B and Flash Diffusion | 128 | −0.01 (−0.01) | 43% |
| Pixel art and Monet A | 192 | +0.01 (+0.00) | 60% |
| Pixel art and Monet B | 192 | +0.00 (−0.00) | 56% |
| Monet A and Monet B | 192 | +0.01 (+0.01) | 73% |

- **The methods' biases point the same way.** The cosine is +0.22 to +0.79 on the
  adapters' own paths and +0.15 to +0.80 on the base model's, and it has the same sign
  in 86% to 100% of the layers. With the top direction alone the cosine is the same
  (+0.21 to +0.79), with the same sign in 78% to 96% of the layers.
- **A style LoRA's bias has nothing in common with a method's:** −0.02 to +0.04, with
  the same sign in 36% to 64% of the layers, which is chance.
- **Part of the agreement inside LCM-LoRA, TCD and PCM is not tied to the layer.** With
  the layers mismatched their biases still agree at +0.12 to +0.26. For pairs with
  Flash Diffusion that control is zero (−0.01 to +0.02), and for pairs with Hyper-SD
  +0.08 to +0.13. So layers of equal shape share a direction in which these adapters
  push, and the agreement that belongs to the layer is what lies above the control.
- **The same three pairs lead every table:** LCM-LoRA and TCD, then TCD and PCM, then
  LCM-LoRA and PCM. The four pairs with Flash Diffusion are the lowest layer by layer
  and in the biases. LCM-LoRA, TCD, PCM and Hyper-SD are consistency methods of one
  kind or another and change the same 278 layers at rank 64; Flash Diffusion matches a
  distribution and changes 128 layers. So the agreement follows how close the methods
  are, and what is shared across families is the smaller part.
- **What this changes.** "0.29 to 0.76 against 0.02 to 0.07" stays true against
  unrelated trained LoRAs. Against directions that follow the activations the margin is
  smaller: all ten pairs are above that null as a weighted mean, and only the three
  pairs among LCM-LoRA, TCD and PCM are above it layer by layer.
- **Limits.** The null is Gaussian: it has the outputs' second moments and nothing else.
  It is read on the base model's path at 4 DDIM steps from 16 prompts. The weighted
  mean under the null treats the layers as independent; a trained LoRA's directions in
  different layers need not be, so its spread may be understated. Three style LoRAs are
  the only measured case of unrelated training. The 99th percentiles come from 2,000
  pairs per layer. Study 58 of the December run takes 29 unrelated public LoRAs of SD 1.5
  as the reference; it ran, and its result is not in this document yet.

## 27. At the network's output, step by step

Sections 7 and 20 compare the scores of finished images. Two models can score the same
and still be different functions. Study 26 makes the comparison where the adapter acts:
at the network's output, at each of the 4 steps. The full adapter samples the first 100
captions of section 7. At every step the input it saw is given again to the base model
and to each reduced form, and the form's change of the output (the form's output minus
the base model's) is compared with the adapter's change. No image is made.

- **Explained** is 1 minus the squared distance between the form's change and the
  adapter's change, over the squared size of the adapter's change. 100% is the adapter's
  change exactly; 0% is no better than the base model; below zero is worse than it.
  Sums are taken over captions before the ratio.
- **Cosine and size** split that: the angle between the two changes, and the size of
  the form's change against the adapter's.
- **The rule written beforehand** (paper plan, 0.7): the bias, one vector per layer and
  step, explains at least 70% at every step, and a random control is near zero. The plan
  named 200 captions and three methods; the run has 100 captions and all five.

Share of the adapter's change of the output that each form explains, the four steps
together.

| Form | LCM-LoRA | TCD | PCM | Hyper-SD | Flash Diffusion |
|---|---:|---:|---:|---:|---:|
| Top direction | 99% | 99% | 96% | 85% | 96% |
| **Bias: one vector per layer and step** | 95% | 96% | 92% | 91% | 96% |
| Bias of the top direction | 95% | 96% | 91% | 82% | 94% |
| Bias with its means read from COCO captions | 95% | 96% | 92% | 91% | 96% |
| Mean over positions per image, alone | 96% | 98% | 93% | 93% | 97% |
| One constant per layer, the same at every step | 86% | 79% | 72% | 71% | 86% |
| Two constants per layer | 89% | 81% | 74% | 76% | 92% |
| Mean of the other four methods' biases | 66% | 15% | 39% | 39% | 57% |
| Shift at the 38 block outputs | 10% | −44% | 27% | −40% | 13% |
| **Adapter without its bias** | 9% | −8% | −19% | −35% | −58% |
| Adapter without its bias, the mean settled on its own path | −11% | −9% | 5% | −6% | −2% |
| Top direction without its bias | −3% | −19% | −40% | −36% | −56% |
| Adapter without its mean per image | 11% | 12% | 14% | 7% | 7% |
| Bias and adapter without it, the two changes added | 98% | 97% | 90% | 82% | 77% |
| Random direction per layer | −4% | −7% | −4% | −3% | −8% |
| A fixed offset of the output per step | −2% | −2% | −2% | −2% | −2% |
| One number per channel and step at the output | 0% | 0% | 0% | 0% | 0% |

The same step by step, first step to last, for the forms that add a vector to each layer.

| Form | LCM-LoRA | TCD | PCM | Hyper-SD | Flash Diffusion |
|---|---:|---:|---:|---:|---:|
| **Bias: one vector per layer and step** | 93%, 94%, 95%, 96% | 95%, 95%, 97%, 96% | 91%, 90%, 90%, 94% | 92%, 87%, 91%, 92% | 94%, 95%, 96%, 96% |
| Top direction | 98%, 99%, 99%, 99% | 99%, 99%, 99%, 99% | 93%, 93%, 96%, 98% | 87%, 85%, 85%, 85% | 84%, 94%, 97%, 96% |
| One constant per layer, the same at every step | 63%, 87%, 89%, 85% | 64%, 91%, 89%, 66% | 48%, 79%, 79%, 69% | 45%, 71%, 75%, 68% | 54%, 77%, 86%, 89% |
| Two constants per layer | 75%, 92%, 93%, 87% | 70%, 95%, 91%, 66% | 52%, 82%, 81%, 70% | 45%, 75%, 81%, 72% | 77%, 89%, 93%, 92% |
| Random direction per layer | −2%, −3%, −4%, −5% | −2%, −4%, −6%, −10% | −1%, −4%, −7%, −3% | −0%, −2%, −3%, −4% | 10%, 4%, −5%, −14% |

- **The rule holds on all five methods.** The bias explains 87% to 97% of the adapter's
  change at every step, and 91% to 96% over the four steps. The random direction is
  between −14% and +10%.
- **So the bias is close to the adapter as a function,** and not only in its score. Its
  change of the output has a cosine of 0.93 to 0.98 with the adapter's and 0.90 to 1.05
  of its size. Section 20 found its image 0.16 to 0.26 from the adapter's in LPIPS.
- **It does not matter where the bias is read.** With the means from COCO captions it
  explains the same share to the point (91% to 96%), and with the mean taken again for
  every image one or two points more (93% to 98%).
- **One constant per layer, the same at every step, explains less: 71% to 86%.** It is
  weakest at the first step, 45% to 64%, where its change has half the size of the
  adapter's (0.39 to 0.55), and on LCM-LoRA and TCD it is too large at the last step
  (1.20 and 1.41). The adapter's bias differs from step to step; a constant cannot. The
  second constant adds 2 to 6 points. The images of these forms are 0.41 to 0.51 from
  the adapter's in LPIPS (section 20).
- **The top direction explains 96% to 99% on four methods and 85% on Hyper-SD.**

Cosine and size for five of the forms.

| Form | Method | Cosine with the adapter's change, steps 1 to 4 | Size against the adapter's change, steps 1 to 4 |
|---|---|---:|---:|
| **Bias: one vector per layer and step** | LCM-LoRA | 0.97, 0.97, 0.98, 0.98 | 0.95, 0.99, 0.97, 0.95 |
|  | TCD | 0.98, 0.98, 0.98, 0.98 | 1.05, 1.03, 0.97, 0.94 |
|  | PCM | 0.95, 0.95, 0.95, 0.97 | 0.99, 0.93, 0.92, 0.90 |
|  | Hyper-SD | 0.96, 0.93, 0.95, 0.96 | 0.90, 0.98, 0.97, 0.92 |
|  | Flash Diffusion | 0.97, 0.97, 0.98, 0.98 | 0.95, 0.98, 0.98, 0.97 |
| One constant per layer, the same at every step | LCM-LoRA | 0.88, 0.93, 0.95, 0.95 | 0.50, 0.88, 1.02, 1.20 |
|  | TCD | 0.89, 0.96, 0.95, 0.94 | 0.50, 0.86, 1.10, 1.41 |
|  | PCM | 0.81, 0.93, 0.89, 0.84 | 0.39, 0.66, 1.00, 0.95 |
|  | Hyper-SD | 0.68, 0.87, 0.87, 0.85 | 0.55, 0.68, 0.82, 1.05 |
|  | Flash Diffusion | 0.81, 0.90, 0.93, 0.94 | 0.46, 0.72, 0.85, 0.96 |
| Mean of the other four methods' biases | LCM-LoRA | 0.80, 0.75, 0.82, 0.89 | 1.47, 1.23, 1.01, 0.98 |
|  | TCD | 0.89, 0.86, 0.91, 0.94 | 1.64, 1.61, 1.65, 1.86 |
|  | PCM | 0.75, 0.75, 0.86, 0.84 | 1.25, 1.37, 1.71, 1.14 |
|  | Hyper-SD | 0.81, 0.59, 0.61, 0.65 | 1.01, 0.76, 0.68, 0.71 |
|  | Flash Diffusion | 0.58, 0.60, 0.73, 0.83 | 1.04, 0.83, 0.78, 0.76 |
| **Adapter without its bias** | LCM-LoRA | 0.49, 0.57, 0.41, 0.32 | 0.10, 0.11, 0.12, 0.17 |
|  | TCD | 0.03, −0.41, −0.32, −0.11 | 0.07, 0.10, 0.12, 0.16 |
|  | PCM | −0.11, −0.43, −0.23, −0.36 | 0.11, 0.15, 0.20, 0.24 |
|  | Hyper-SD | 0.05, −0.21, −0.28, −0.36 | 0.33, 0.28, 0.33, 0.43 |
|  | Flash Diffusion | 0.57, 0.07, −0.44, −0.52 | 0.34, 0.23, 0.36, 0.56 |
| A fixed offset of the output per step | LCM-LoRA | 0.08, 0.03, 0.01, 0.01 | 0.19, 0.15, 0.15, 0.15 |
|  | TCD | 0.07, 0.01, 0.00, 0.00 | 0.18, 0.15, 0.14, 0.14 |
|  | PCM | 0.09, 0.01, 0.00, 0.00 | 0.19, 0.14, 0.14, 0.14 |
|  | Hyper-SD | 0.08, 0.01, 0.01, 0.01 | 0.18, 0.15, 0.14, 0.14 |
|  | Flash Diffusion | 0.02, 0.00, 0.00, 0.00 | 0.15, 0.14, 0.14, 0.14 |

- **The adapter without its bias does not move the output the adapter's way.** Given the
  adapter's own inputs, it changes the output by 0.07 to 0.56 of the adapter's change.
  On four methods that change points away from the adapter's at the later steps
  (cosine down to −0.52), so it explains less than nothing: −8% to −58%. On LCM-LoRA it
  explains 9%.
- **The two parts nearly add up on LCM-LoRA and TCD.** The change of the bias plus the
  change of the adapter without it explains 98% and 97% of the adapter's change. On
  PCM it is 90%, on Hyper-SD 82% and on Flash Diffusion 77%; the rest is what the two
  parts do together inside the network.
- **The adapter's change of the output has no constant part.** The mean of that change
  over the other half of the captions, added to the base model's output as a fixed
  offset per step, explains −2%. Its cosine with the change on a caption is 0.00 to
  0.09, and its size is what the mean of 50 unrelated changes would have (0.14 to
  0.19). So the bias is a constant inside the network, at each layer, and what it does
  to the output is different for every caption and noise.
- **The other methods' biases point the right way at another strength.** The plain
  average of the other four methods' biases changes the output with a cosine of 0.58
  to 0.94 to the host adapter's change. It explains 66% on LCM-LoRA, 57% on Flash
  Diffusion, 39% on PCM and Hyper-SD, and 15% on TCD, where its change is 1.6 to 1.9
  times as large as the adapter's. On TCD the same form scores 0.09 to 0.11 PickScore
  points above the host's own adapter (section 20). A score does not say whether two
  forms are the same function.
- **The shift at the 38 block outputs** (study 37, reported in a later section) explains
  46% to 57% at the first step and falls from there, to below zero at the last step on
  four methods.
- **Limits.** 100 captions, one seed, and the adapter's own sampling path: every form
  sees the inputs the adapter made, not the inputs it would make itself. The distance
  is taken in the space of the network's output; how much of an image hangs on the few
  percent that are not explained is not measured here. Study 59 of the December run
  reads how far the bias's images are from the full adapter's; it ran, and its result is
  not in this document yet.

## 28. The bias at other step counts

Sections 7 and 20 read the bias at 4 steps and ran it at 4 steps. Section 14 found that
the top direction serves at 2 and 8 steps as well. Study 25 reads the bias of the top
direction at the other step counts an adapter is released for and runs it there: LCM-LoRA
and TCD at 2 and 8 steps, where one file serves every count, and Hyper-SD at 1, 2 and 8
steps with its release for that count. The captions are the first 200 of section 7 with
its seeds, without guidance. Hyper-SD at 1 step has 100, as far as its references go.

- **Arms.** *The bias of the top direction* is one vector per layer and step, with the
  start token apart where the layer reads the prompt, read from the 16 development
  prompts at that step count. *One vector for all steps* is that bias averaged over the
  steps, which is the two-constant form of section 15. *The top direction without its
  bias* has its mean subtracted, measured again until a round moved it by less than 1%
  of its size. The base model, the full adapter and its top direction at these step
  counts were made for section 14 and are read from there.
- **The rule written beforehand** (paper plan, 2.6): at 2 steps the bias keeps at least
  85% of the gain on three of four methods. The plan named LCM-LoRA, TCD, Hyper-SD and
  PCM, at 1,000 captions. PCM's 2-step release is not on this machine, so three methods
  were run, at 200 captions.

PickScore, with the share of the full adapter's gain over the base model in brackets.

| Method | Steps | Captions | No adapter | Full adapter | Top direction | Bias of the top direction | The same, one vector for all steps | Top direction without its bias |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Hyper-SD | 1 | 100 | 17.78 | 21.44 | 21.11 (91% [89, 93]) | 20.92 (86% [83, 88]) | 20.92 (86% [83, 88]) | 17.77 (−0% [−1, 0]) |
| LCM-LoRA | 2 | 200 | 17.84 | 20.57 | 20.56 (99% [98, 101]) | 20.66 (103% [101, 105]) | 20.69 (104% [101, 107]) | 17.81 (−1% [−2, −0]) |
| TCD | 2 | 200 | 17.92 | 20.81 | 20.77 (99% [98, 99]) | 20.75 (98% [96, 100]) | 20.89 (103% [100, 105]) | 17.87 (−2% [−3, −1]) |
| Hyper-SD | 2 | 200 | 17.98 | 21.62 | 21.32 (92% [90, 94]) | 21.33 (92% [90, 94]) | 21.31 (91% [89, 94]) | 18.13 (4% [3, 6]) |
| LCM-LoRA | 8 | 200 | 17.85 | 21.27 | 21.30 (101% [99, 103]) | 21.27 (100% [98, 102]) | 21.48 (106% [103, 109]) | 17.84 (−0% [−1, 1]) |
| TCD | 8 | 200 | 18.73 | 21.45 | 21.44 (100% [99, 101]) | 21.51 (103% [101, 105]) | 21.52 (103% [99, 107]) | 18.52 (−8% [−11, −5]) |
| Hyper-SD | 8 | 200 | 19.38 | 21.83 | 21.81 (99% [96, 102]) | 21.76 (97% [94, 100]) | 21.97 (106% [102, 110]) | 19.41 (1% [−1, 3]) |

The difference to the full adapter in PickScore points, and how the fit went.

| Method | Steps | Top direction minus full adapter | Bias of the top direction minus full adapter | One vector for all steps minus full adapter | Rounds until the remainder's mean settled (moved per round) |
|---|---:|---:|---:|---:|---|
| Hyper-SD | 1 | −0.33 [−0.43, −0.25] | −0.52 [−0.62, −0.43] | −0.52 [−0.62, −0.43] | 4 (0.454, 0.124, 0.024, 0.006) |
| LCM-LoRA | 2 | −0.02 [−0.06, +0.02] | +0.08 [+0.03, +0.14] | +0.12 [+0.03, +0.20] | 3 (0.272, 0.021, 0.001) |
| TCD | 2 | −0.04 [−0.07, −0.02] | −0.06 [−0.11, −0.01] | +0.08 [+0.00, +0.16] | 3 (0.312, 0.033, 0.002) |
| Hyper-SD | 2 | −0.29 [−0.36, −0.23] | −0.29 [−0.36, −0.21] | −0.31 [−0.40, −0.23] | 4 (0.569, 0.173, 0.036, 0.006) |
| LCM-LoRA | 8 | +0.03 [−0.05, +0.10] | −0.00 [−0.08, +0.08] | +0.21 [+0.10, +0.31] | 3 (0.402, 0.043, 0.003) |
| TCD | 8 | −0.00 [−0.04, +0.03] | +0.07 [+0.01, +0.13] | +0.08 [−0.02, +0.17] | 3 (0.360, 0.047, 0.007) |
| Hyper-SD | 8 | −0.02 [−0.09, +0.04] | −0.07 [−0.14, −0.00] | +0.14 [+0.06, +0.23] | 5 (0.686, 0.305, 0.105, 0.023, 0.007) |

- **The rule holds, whatever PCM would give.** At 2 steps the bias of the top direction
  keeps 103% [101, 105] on LCM-LoRA, 98% [96, 100] on TCD and 92% [90, 94] on Hyper-SD.
- **At 8 steps it keeps 97% to 103%.**
- **What Hyper-SD loses at 2 steps is lost by the top direction, not by the bias.** The
  top direction keeps 92% there and its bias the same 92%; both are 0.29 points below
  the full adapter.
- **At 1 step the bias falls short:** 86% [83, 88] on Hyper-SD's 1-step adapter, 0.52
  points below the full adapter, where the top direction keeps 91%. With one step there
  is one vector per layer and nothing to average. Section 14 found this adapter to be a
  different change from the others.
- **One vector for all steps scores above the full adapter at 8 steps on LCM-LoRA and
  Hyper-SD,** by 0.21 [0.10, 0.31] and 0.14 [0.06, 0.23] points, and at 2 steps on
  LCM-LoRA and TCD by about 0.1. Section 7 saw the same at 4 steps with two constants.
  On Hyper-SD at 2 steps it is 0.31 below, like the bias.
- **Without its bias the top direction does nothing at any step count:** −8% to +4% of
  the gain.
- **Limits.** Three methods, 200 captions, one seed. This is the bias of the top
  direction, not of all ranks. Its means come from the 16 development prompts. PCM's
  and Flash Diffusion's other step counts were not run. The reference arms at 2 and 8
  steps come from the rented machine and the new arms from the laptop; section 30 finds
  no shift between the two machines.

## 29. Two adapters with guidance

Sections 20 and 21 split an adapter into its bias and the rest at 4 steps without
guidance; YOSO alone ran with guidance, at 2 steps. Two of the five adapters are
documented for guidance. LCM-LoRA's model card says to switch it off or to use 1 to 2,
and the PCM file used throughout is the "smallcfg" release, for guidance 1 to 2. Study 39
runs both at 4 steps with guidance 1.5 and 2, which is 8 network evaluations, with the
samplers of the other sections, and makes the split again in each setting. The captions
are the first 100 of section 7 with its seeds. This study is not in the paper
plan.

- **Arms.** The base model with the same sampler, steps and guidance; the adapter; *its
  bias read in this setting*, per layer and step the mean of the coefficient over the 16
  development prompts, the positions and the two passes of a step; *the bias read
  without guidance* (section 20's) used in this setting; and the adapter without its
  bias, the mean measured again until a round moved it by less than 1% of its size.
- **On the same captions** the base model scores 17.87 and 18.78 at 4
  steps without guidance (LCM and DDIM samplers), 20.49 at 4 DDIM steps with
  guidance 7.5, and 21.68 at 25 steps with guidance 7.5.

| Method | Guidance | Base model, same sampler, steps and guidance | Adapter | Gain | The adapter without guidance (4 evaluations) | With guidance minus without | Minus the base model's best arm at 8 evaluations |
|---|---:|---:|---:|---:|---:|---:|---:|
| LCM-LoRA | 1.5 | 17.98 | 21.12 | +3.14 [+2.90, +3.38] | 21.29 | −0.18 [−0.28, −0.07] | +0.48 [+0.29, +0.66] |
| LCM-LoRA | 2 | 18.24 | 20.54 | +2.29 [+2.06, +2.53] | 21.29 | −0.75 [−0.94, −0.57] | −0.10 [−0.32, +0.11] |
| PCM | 1.5 | 19.39 | 21.44 | +2.05 [+1.84, +2.26] | 21.70 | −0.26 [−0.33, −0.19] | +0.80 [+0.65, +0.97] |
| PCM | 2 | 19.83 | 21.06 | +1.23 [+1.02, +1.44] | 21.70 | −0.65 [−0.75, −0.54] | +0.42 [+0.25, +0.59] |

The split in each setting. The gain is the adapter's over the base model in that setting.

| Method | Guidance | Bias read in this setting: gain kept | Minus the adapter | LPIPS to the adapter | Bias read without guidance: gain kept | Minus the adapter | Adapter without its bias: gain kept | PickScore, against the base model's |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LCM-LoRA | 1.5 | 100% [97, 104] | +0.01 [−0.10, +0.11] | 0.29 | 101% [97, 105] | +0.02 [−0.10, +0.14] | 2% [−0, 4] | 18.04 against 17.98 |
| LCM-LoRA | 2 | 100% [95, 107] | +0.01 [−0.12, +0.14] | 0.32 | 97% [92, 104] | −0.06 [−0.20, +0.08] | 8% [5, 13] | 18.44 against 18.24 |
| PCM | 1.5 | 106% [101, 111] | +0.12 [+0.02, +0.21] | 0.25 | 100% [96, 103] | −0.01 [−0.09, +0.07] | 20% [14, 27] | 19.81 against 19.39 |
| PCM | 2 | 122% [113, 132] | +0.27 [+0.17, +0.36] | 0.28 | 92% [83, 101] | −0.10 [−0.20, +0.01] | 26% [18, 34] | 20.14 against 19.83 |

| Method | Guidance | Rounds until the remainder's mean settled (moved per round) | Bias read without guidance against the one read here: size | Cosine |
|---|---:|---|---:|---:|
| LCM-LoRA | 1.5 | 3 (0.350, 0.045, 0.004) | 0.94 | 0.99 |
| LCM-LoRA | 2 | 3 (0.374, 0.052, 0.005) | 0.93 | 0.98 |
| PCM | 1.5 | 5 (0.655, 0.190, 0.058, 0.013, 0.003) | 0.93 | 0.99 |
| PCM | 2 | 5 (0.633, 0.202, 0.060, 0.014, 0.004) | 0.93 | 0.98 |

- **The bias alone does what the adapter does, with guidance too.** Read in the setting
  it runs in, it keeps 100% and 100% of the gain on LCM-LoRA and 106% and 122% on PCM.
  Its image is 0.25 to 0.32 from the adapter's in LPIPS. On PCM at guidance 2 it scores
  0.27 points above the adapter [0.17, 0.36].
- **One bias serves with and without guidance.** The bias read without guidance has a
  cosine of 0.98 to 0.99 with the one read under guidance and 0.93 to 0.94 of its size.
  Used under guidance it keeps 92% to 101% of the gain; no interval of its difference
  to the adapter is clear of zero.
- **Without its bias LCM-LoRA keeps 2% and 8%, and PCM 20% and 26%.** PCM's share is at
  the line of section 20's rule (at most 25%). The gain it is a share of is smaller
  here, 2.05 and 1.23 points, because the base model is better with guidance. In points
  the remainder puts PCM 0.42 and 0.32 above the base model. The means are those of the
  development prompts, which understate PCM's remainder (section 20).
- **Guidance does not help these two adapters at 4 steps.** At guidance 1.5 they score
  0.18 and 0.26 points below themselves without guidance, at guidance 2 0.75 and 0.65
  below, and each image costs twice the network evaluations.
- **At equal cost the lead over the base model shrinks.** Against the base model's best
  arm at 8 evaluations (UniPC, 4 steps, guidance 5; section 22), LCM-LoRA is 0.48 points
  ahead at guidance 1.5 and level at guidance 2 (−0.10 [−0.32, +0.11]); PCM is 0.80 and
  0.42 ahead. Without guidance, at 4 evaluations, the two adapters are 0.65 and 1.06
  ahead of that arm on these captions.
- **Limits.** Two methods, two scales, 100 captions, one seed. Under guidance one
  bias is shared by the two passes of a step; a bias per pass was not tried here.

## 30. Two machines, the same scores

The studies of this file ran on two machines: a laptop (Apple M4 Pro, PyTorch on its GPU)
and, for the runs at larger scale, a rented machine with RTX 4090 cards. Section 28 puts
them side by side: its reference arms come from the rented machine and its new arms from
the laptop. Study 42 asks what the machine changes. It makes no image. Five sets of arms
were sampled on both machines with the same captions and seeds: the first 500 captions of
section 7, which are the first tenth of its run at scale, and the first 100 captions of
section 9 (SDXL), of section 11 (held-out captions) and of two fine-tunes of section 16.
Their stored scores and CLIP embeddings are compared caption by caption.

| Set | Arms | Captions | PickScore, rented machine minus laptop, lowest and highest arm | Arms whose interval excludes zero | Mean absolute difference per image | Lowest correlation between the machines | Cosine between the two machines' image embeddings |
|---|---:|---:|---:|---:|---:|---:|---:|
| Section 7, Stable Diffusion 1.5 | 25 | 500 | −0.001 to +0.003 | 0 | 0.011 to 0.024 | 0.999 | 0.9989 to 0.9998 |
| Section 11, held-out captions | 33 | 100 | −0.004 to +0.004 | 1 | 0.011 to 0.021 | 0.999 | 0.9990 to 0.9998 |
| Section 9, SDXL | 15 | 100 | −0.013 to +0.008 | 1 | 0.018 to 0.095 | 0.992 | 0.9905 to 0.9995 |
| Section 16, DreamShaper 8 | 27 | 100 | −0.027 to +0.005 | 1 | 0.011 to 0.054 | 0.996 | 0.9953 to 0.9998 |
| Section 16, Realistic Vision 5.1 | 27 | 100 | −0.003 to +0.011 | 2 | 0.015 to 0.041 | 0.998 | 0.9968 to 0.9998 |

- **The machine does not move a mean.** On 500 captions no arm differs by more than 0.003
  PickScore points between the two machines. Over the five sets 5 of 127 intervals
  exclude zero, which is what chance gives at 95%, and the largest difference is 0.027
  points. The effects this file reports are 0.1 to 3 points.
- **The two machines make the same picture.** Their images of a caption have CLIP
  embeddings with a cosine of 0.99 or more. Two noise seeds on one machine give 0.76 to
  0.86. Per image the PickScore differs by 0.01 to 0.1 points.
- **The scorer is the same on both.** The photos score alike to 0.00001 points, and CLIP
  score differs by at most 0.0006 for any arm.
- **So arms from the two machines can be paired by caption,** as section 28 does, and a
  run on the laptop can be repeated at larger scale on a rented GPU without a shift
  between the two.
- **Limits.** Stable Diffusion 1.5 and SDXL at 4 steps, and two reference arms at 25
  steps. SD3 Medium and FLUX.1-dev were sampled on the rented machine only. A first check
  of this kind, on 100 captions, was made when the rented machine was set up
  ([GPU plan](../research_ideas/gpu-plan.md)).

## What this means for the proposal

| Earlier hypothesis (second version) | Result at this scale |
|---|---|
| Other adapters are also near rank 1 | Held for all five methods on prompt alignment |
| Output directions agree across methods | Held: 0.29 to 0.76 against 0.02 to 0.07 for controls |
| The agreement is functional | Held on three of five hosts and partly on two, with one scale factor chosen on other prompts (section 11) |
| Location agrees across adapters | Held on energy (decoder 80% to 94%) and by ablation on four methods (section 10) |
| A shared direction is usable | Held on prompt alignment for three of four hosts, with one scale; on PickScore for held-out captions in section 11 |

New at this stage, and not in any earlier version: the constant-per-layer result and the
guidance comparison. The third version of the proposal was built around them.

| Hypothesis in the one-page proposal and the fourth version | Status after sections 5 to 16 (24 November) |
|---|---|
| H1: one direction per layer | Held for the LoRAs on four base models; not for fully fine-tuned few-step models. Rank 1 also holds when the adapter is used on two fine-tunes of SD 1.5 (section 16) |
| H2: independent methods agree | Held on four base models and against full fine-tunes. In function, an adapter built from the other four methods matches the host's own on three of five methods and keeps about 70% of the gain on two; the same on two fine-tunes (about 80% on those two). Within one method, Hyper-SD's 2, 4 and 8-step adapters are one direction at different strengths (section 14) |
| H3: a fixed vector per layer | Held for four of five methods on SD 1.5 (500 captions) and four of four on SDXL (100 captions). The exception is explained: with a second constant for the start token in the 32 layers that read the prompt, Flash Diffusion keeps 90% of its gain instead of 79% and the other four 100% to 103% (section 15, 100 captions). Constants fitted on the base model also work on two fine-tunes (section 16) |
| H4: train only the strength | Pilot positive. 1,112 strengths reach 21.08, level with a free vector of 1.26 million numbers (20.97 to 21.03) and 1.4 above a random direction. The direction can be read from a loss gradient at the base weights instead of from adapters (20.95). Strengths trained on the base model keep 77% to 91% of their gain on two fine-tunes |

After the larger runs of 29 and 30 November. "Holds" for H1 and H3 at 5,000 captions is
read against the thresholds proposed before the run (at least 90% of the PickScore gain
kept, FID at most 2 points higher), which were not agreed in time.

| Hypothesis | Status after the larger runs |
|---|---|
| H1: one direction per layer | In function at 5,000 captions and three seeds: rank 1 keeps 95% to 101% of the gain on all five SD 1.5 methods. FID is unchanged on four and 2.0 points higher on Hyper-SD, which is on the limit. It also holds on SDXL at 500 captions (within 0.14 points), on SD3 Medium (98% to 101%), on four SD 1.5 fine-tunes (91% to 103%) and at 2 and 8 steps. On FLUX.1-dev the test has too little room: 90% and 71% of a 0.4-point gain |
| H2: independent methods agree | In function at 1,000 captions: the adapter built from the other four methods keeps 103%, 105% and 93% of the gain on LCM-LoRA, TCD and Flash Diffusion, and 78% and 71% on PCM and Hyper-SD. The same split at 2 and 8 steps and on four fine-tunes. So it holds fully on three of five hosts and to about three quarters on two |
| H3: a fixed vector per layer | One constant per layer holds on four of five SD 1.5 methods at 5,000 captions (96% to 101%, FID equal or lower) and fails on Flash Diffusion (80%). With the second constant: 102% to 105% on four and 89% on Flash Diffusion, just under the threshold, on fresh captions too. It holds on SDXL (within 0.11 points), on SD3 Medium (90% to 103%), and with the base model's constants on three of four SD 1.5 fine-tunes and two SDXL fine-tunes. The anime fine-tune needs the second constant |
| H4: train only the strength | Positive, with a limit. At 2,000 captions and three seeds the strengths reach 21.02, against 19.92 on a random direction and 20.91 on the loss-gradient direction. More training does not help them (20.99 at a tenth of the captions), and the gap to the public adapters stays at 0.2 to 0.8 points. A free vector is now 0.08 higher, so the direction saves trained numbers and does not add quality. One strength per block is too few |
| The direction and the losses (section 18) | The gradients of four few-step losses at the base weights agree with each other at 0.50 to 0.72 and with the shared direction at 0.30 to 0.44. The direction is not tied to one kind of loss |

After the laptop runs of December (sections 19 to 29). Each row is a rule from the
[paper plan](../research_ideas/paper-plan.md), written down before its run. The rules and
their thresholds were proposals when these runs were read; the advisor agreed to them on
10 December 2026 ([analysis plan](ANALYSIS_PLAN.md)). The runs are smaller than the
plan's: 50 to 500 captions and one seed. The rules of the December run, those of its new
studies 53 to 62 among them, are in the analysis plan. That run took place from 14 to 19
December 2026; `s52_rules.py` read every rule on its files, and the table it printed is
`results/study/s52_rules.json`. The table below is the earlier one, of the laptop runs.

| Rule in the paper plan | Outcome |
|---|---|
| 0.1: two constants are within a margin of the full adapter on four methods | Holds with a margin of 0.1 PickScore points on four methods; Flash Diffusion is outside it, and one constant is outside it on LCM-LoRA (section 19) |
| 0.9a: the adapter without its bias keeps at most 25% of the gain, and the controls at most 10% | Holds: 0% to 12%, and 2% to 19% with the means read from COCO captions; controls below 8%. The bias alone keeps 97% to 101% (section 20, 500 captions, a second seed on 200) |
| 0.9b: the base model's best arm at 8 network evaluations is at least 0.4 points below the adapters | Holds: 0.69 to 1.29 points, and 0.64 to 1.20 on captions not used for the choice. At 16 evaluations the base model reaches LCM-LoRA and TCD (section 22) |
| A method held back until the tests were fixed | YOSO behaves as the other five: 99% of its energy is one direction per layer, its bias alone keeps 96% to 100% of the gain and the LoRA without its bias 1% to 3% (section 21) |
| 0.9c: a style LoRA's bias alone keeps clearly less than a few-step adapter's | Holds on two of three style LoRAs and fails on Monet A. The families differ by degree in what is left without the bias: 17% to 38% against 3% to 12% (section 24, 50 captions) |
| 0.5: all ten pairs of methods are above the 99th percentile of an activation null in the layers that hold 90% of the weight | Fails. Layer by layer only the pairs among LCM-LoRA, TCD and PCM are above it in most of those layers. As a mean over layers all ten pairs are above the null, and three style LoRAs are below it (section 26) |
| 0.7: at the network's output the bias explains at least 70% of the adapter's change at every step, and a random control is near zero | Holds on all five methods: at least 87% at every step, random −14% to +10% (section 27, 100 captions) |
| 2.6: at 2 steps the bias keeps at least 85% of the gain on three of four methods | Holds on the three methods that were run: 92% to 103%; 86% on Hyper-SD's 1-step adapter (section 28, 200 captions) |

## Reproduce

Sections 1 to 16 at their first sizes, on the laptop:

```bash
.venv/bin/python scripts/study/s1_weights.py         # sections 1 and 2; no image generation
.venv/bin/python scripts/study/fig_agreement.py      # the agreement figure
.venv/bin/python scripts/study/s5_lineage.py         # starting-point check
.venv/bin/python scripts/study/s4_base_alignment.py  # relation to the base weights
.venv/bin/python scripts/study/s2_function.py        # section 1 function table and swaps
.venv/bin/python scripts/study/s6_strength.py        # scale factors
.venv/bin/python scripts/study/s3_mechanism.py       # section 4
.venv/bin/python scripts/study/s8_other_models.py    # section 5; adapters only, about 11 GB
.venv/bin/python scripts/study/fig_models.py         # the four-model figure
.venv/bin/python scripts/study/s9_full_models.py     # section 6; about 14 GB of checkpoints
.venv/bin/python scripts/study/s7_quality.py 500 50 --skip '*_const2'  # section 7 images; needs COCO val2014 captions and photos
.venv/bin/python scripts/study/s10_train_shift.py    # section 8
.venv/bin/python scripts/study/s7_score.py                      # scores section 7
.venv/bin/python scripts/study/s7_score.py --no-fid --trained   # scores section 8
.venv/bin/python scripts/study/s11_sdxl.py 100 25    # section 9 images; SDXL base, about 7 GB
.venv/bin/python scripts/study/s7_score.py --sdxl    # scores section 9
.venv/bin/python scripts/study/s12_ablation.py 50    # section 10 images
.venv/bin/python scripts/study/s7_score.py --no-fid --ablation  # scores section 10
.venv/bin/python scripts/study/s13_transfer.py 100 50           # section 11 images
.venv/bin/python scripts/study/s7_score.py --no-fid --transfer  # scores section 11
.venv/bin/python scripts/study/s14_gradient.py                  # section 12; no image generation
.venv/bin/python scripts/study/s10_train_shift.py gradient gradrank1  # section 12 training; score with --trained
.venv/bin/python scripts/study/s15_loss_gradient.py 400 200     # section 13; needs the COCO photos
.venv/bin/python scripts/study/s10_train_shift.py strength_lr random_lr gradient_lr bias_adam bias_row bias_sgd  # sections 8 and 12 with searched learning rates
.venv/bin/python scripts/study/s16_steps.py 100 50              # section 14 images
.venv/bin/python scripts/study/s7_score.py --no-fid --steps     # scores section 14
.venv/bin/python scripts/study/s17_layer_types.py measure       # section 15: how the coefficient varies
.venv/bin/python scripts/study/s17_layer_types.py 100           # section 15 images
.venv/bin/python scripts/study/s7_score.py --no-fid --kinds     # scores section 15
.venv/bin/python scripts/study/s17_layer_types.py table         # section 15 tables
.venv/bin/python scripts/study/s17_layer_types.py tokens 100    # section 15: coefficient per token; text encoder only
.venv/bin/python scripts/study/s17_layer_types.py attention     # section 15: attention weight per token
.venv/bin/python scripts/study/s18_finetunes.py ds8 100 50      # section 16 images; rv51 likewise; about 3 GB per fine-tune
.venv/bin/python scripts/study/s7_score.py --no-fid --ft_ds8    # scores section 16; --ft_rv51 likewise
.venv/bin/python scripts/study/s18_finetunes.py distance ds8    # how far the fine-tune is from the base; rv51 likewise
.venv/bin/python scripts/study/s18_finetunes.py table           # section 16 table
.venv/bin/python scripts/study/fig_sheets.py                    # image sheets of sections 14 to 17
```

The larger runs of 29 and 30 November, on a machine with two CUDA GPUs. With `--share`
(or `WSP_SHARE=1` for the scripts other than `s7_quality.py`) several copies of one
command divide the work between them; three copies per 24 GB card for SD 1.5, two for
SDXL. [`research_ideas/gpu-plan.md`](../research_ideas/gpu-plan.md) has the order, the
settings and the measured times.

```bash
python scripts/study/s7_quality.py 5000 50 --seed 0 --share      # section 7 at scale; seeds 1 and 2 with --skip '*_const_step'
python scripts/study/s7_score.py --seed 0                        # one table per seed, with FID and KID
python scripts/study/s7_seeds.py                                 # mean over the seeds, and the fresh-caption table
S10_TRAIN=2000 S10_EPOCHS=4 S10_EVAL=500 S10_DECAY=cosine S10_SEED=0 \
  python scripts/study/s10_train_shift.py strength_lr            # section 8, longer runs; likewise random_lr gradient_lr strength_block bias_adam bias_row, seeds 0 to 2
python scripts/study/s7_score.py --no-fid --long                 # scores them
python scripts/study/s11_sdxl.py 500 25                          # section 9 at 500 captions
python scripts/study/s11_sdxl.py 200 25 jug9                     # an SDXL fine-tune; anim31 likewise
python scripts/study/s7_score.py --no-fid --sdxl                 # --sdxlft_jug9 and --sdxlft_anim31 for the fine-tunes
python scripts/study/s13_transfer.py 1000 50                     # section 11 at 1,000 captions; score with --transfer
python scripts/study/s19_steps_transfer.py 0                     # section 14: choose the factors at 2 and 8 steps
python scripts/study/s19_steps_transfer.py 500 50                # its images
python scripts/study/s7_score.py --no-fid --steptransfer
python scripts/study/s19_steps_transfer.py table
python scripts/study/s18_finetunes.py base 500 50                # section 16 at 500 captions; ds8 rv51 epic oj4 cf25 likewise
python scripts/study/s7_score.py --no-fid --ft_base              # likewise per model, then s18_finetunes.py table
python scripts/study/s20_transformers.py sd3 0                   # section 17: fit the constants; needs access to the gated model
python scripts/study/s20_transformers.py sd3 100 50              # its images; flux likewise, on two GPUs
python scripts/study/s7_score.py --no-fid --sd3                  # --flux likewise
python scripts/study/s21_other_losses.py 400                     # section 18; needs the COCO photos
```

The laptop runs from 5 December (sections 19 onwards). Sections 19, 23 and 25 need the
per-image scores and embeddings of the run at scale under `runs/pod/`. The others need the
images and scores of section 7's first 500 captions, which they link, and section 15's
constants. With `--pruned` the scorer keeps its per-image scores, so the images of a
finished block can be deleted; the runs were made in blocks of 50 captions for that
reason.

```bash
.venv/bin/python scripts/study/s29_margins.py                     # section 19; no image generation
.venv/bin/python scripts/study/s22_necessity.py fit               # section 20: the bias and the remainder's mean per method
.venv/bin/python scripts/study/s22_necessity.py images 200 50     # its images
.venv/bin/python scripts/study/s7_score.py --no-fid --necessity --pruned
.venv/bin/python scripts/study/s22_necessity.py more 500 50       # three arms up to caption 499, the remainder with a settled mean
.venv/bin/python scripts/study/s7_score.py --no-fid --necessity500 --pruned
.venv/bin/python scripts/study/s22_necessity.py seed 200 50       # the same three arms with a second noise seed
.venv/bin/python scripts/study/s7_score.py --no-fid --necessityseed1 --pruned
.venv/bin/python scripts/study/s22_necessity.py table
.venv/bin/python scripts/study/s40_caption_means.py fit           # both means from 64 COCO captions (items 10,000 on)
.venv/bin/python scripts/study/s40_caption_means.py images 500 50
.venv/bin/python scripts/study/s7_score.py --no-fid --captionmeans --pruned
.venv/bin/python scripts/study/s40_caption_means.py perimage 200 50   # the mean over positions, per image
.venv/bin/python scripts/study/s7_score.py --no-fid --perimage --pruned
.venv/bin/python scripts/study/s40_caption_means.py table
.venv/bin/python scripts/study/s40_caption_means.py compare       # no network: the two sets of means against each other
.venv/bin/python scripts/study/s36_yoso.py images 200 50          # section 21; fetches the YOSO LoRA, 257 MB
.venv/bin/python scripts/study/s7_score.py --no-fid --yoso --pruned
.venv/bin/python scripts/study/s36_yoso.py table                  # then `weights` for the weight table
.venv/bin/python scripts/study/s23_solvers.py images 200 50       # section 22: the grid of the base model
.venv/bin/python scripts/study/s7_score.py --no-fid --solvers --pruned
.venv/bin/python scripts/study/s23_solvers.py best 500 50         # the chosen arms on captions 200 to 499
.venv/bin/python scripts/study/s7_score.py --no-fid --solvers500 --pruned
.venv/bin/python scripts/study/s23_solvers.py table
.venv/bin/python scripts/study/fig_parts.py                       # the chart of section 22
.venv/bin/python scripts/study/fig_sheets.py s22 s23 s36 s40      # the image sheets of sections 20 to 22
.venv/bin/python scripts/study/s38_by_caption.py                  # section 23; no image generation
.venv/bin/python scripts/study/s24_specificity.py fit             # section 24: the means of the pixel-art LoRA and Monet A
.venv/bin/python scripts/study/s24_specificity.py images 50 50    # its images, 25 guided steps
.venv/bin/python scripts/study/s7_score.py --no-fid --specific --pruned
.venv/bin/python scripts/study/s24_specificity.py perimage 50 50  # another seed, and the mean per image and pass; no fit
.venv/bin/python scripts/study/s24_specificity.py perpass 50 50   # one fixed mean per pass
.venv/bin/python scripts/study/s24_specificity.py pershared 50 50 # a mean per image that the passes share
.venv/bin/python scripts/study/s24_specificity.py percoco 50 50   # the fixed mean per pass, read from COCO captions
.venv/bin/python scripts/study/s7_score.py --no-fid --specificimg --pruned
.venv/bin/python scripts/study/s24_specificity.py unguided 50 50  # the same two LoRAs without guidance
.venv/bin/python scripts/study/s7_score.py --no-fid --specificg1 --pruned
.venv/bin/python scripts/study/s24_specificity.py unguidedmore 50 50   # the bias from COCO captions, the mean per image, another seed
.venv/bin/python scripts/study/s7_score.py --no-fid --specificg1more --pruned
.venv/bin/python scripts/study/s24_specificity.py stacked 50 50 --loras pixel,moneta,monetb   # on top of LCM-LoRA, 4 steps
.venv/bin/python scripts/study/s7_score.py --no-fid --specificlcm --pruned
.venv/bin/python scripts/study/s24_specificity.py spread 16       # the sizes of the parts; no image is kept
.venv/bin/python scripts/study/s24_specificity.py table           # then fig_sheets.py s24
.venv/bin/python scripts/study/s41_diversity.py                   # section 25; no image generation
.venv/bin/python scripts/study/s27_nulls.py                       # section 26; needs section 20's fit; no image is kept
.venv/bin/python scripts/study/s37_block_shift.py fit             # the shift at the block outputs, one of section 27's forms
.venv/bin/python scripts/study/s26_fidelity.py 100                # section 27; needs the fits of sections 15 and 20; no image is kept
.venv/bin/python scripts/study/s25_step_counts.py images 200 50   # section 28: the bias at 1, 2 and 8 steps; needs section 14's scores
.venv/bin/python scripts/study/s7_score.py --no-fid --stepcounts --pruned
.venv/bin/python scripts/study/s25_step_counts.py table
.venv/bin/python scripts/study/s39_with_guidance.py images 100 50 # section 29: LCM-LoRA and PCM with guidance 1.5 and 2
.venv/bin/python scripts/study/s7_score.py --no-fid --guided --pruned
.venv/bin/python scripts/study/s39_with_guidance.py table
.venv/bin/python scripts/study/s42_devices.py                     # section 30; no image generation; needs the laptop's and the rented machine's scores
.venv/bin/python scripts/study/s52_rules.py                       # the table of plan rules above; no image generation; reads the result files
```

The December GPU run (studies 43 to 62, with changes to several earlier studies) took
place from 14 to 19 December 2026. Its queue is in `runs/pod/queue_dec/`, outside git,
with `pipeline.sh` as the entry point; the
[GPU plan](../research_ideas/gpu-plan.md#a-second-run-the-december-studies)
lists its jobs, the downloads and the order.

The first run downloads about 2 GB of adapters from Hugging Face. Install with
`pip install -e '.[dev,study]'`; the `study` extra adds clean-fid for FID and KID. On the
laptop above, the image-generating scripts of sections 1 to 4 take about two hours in
total. From the run logs, section 9 takes about 2.6 hours, section 10 about 0.8, section
11 about 1.3 including the search on the development prompts, section 8 about 16 minutes per
variant (more with the learning-rate search) and section 12's gradient 11 minutes. Section
14 takes about 1.5 hours, section 15 about 1.3 and section 16 about 1.4 per fine-tune.
On the two RTX 4090 cards the larger runs took 41 hours: 16.6 hours for the images of
section 7 at scale and 5 to 7 hours to score each seed beside them, 10.5 hours for the 22
training runs, 9 hours for sections 9, 11, 14 and 16, 3.6 hours for section 17 and 7
minutes for section 18's adversarial part. Outputs are in `results/study/`.
