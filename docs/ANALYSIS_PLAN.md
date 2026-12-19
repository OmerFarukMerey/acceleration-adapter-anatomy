# Analysis plan

Dated 10 December 2026, and agreed with the advisor on that day. It fixes how the tests
of the December GPU run are read: before that run starts, and before any image is made
for COCO captions 5,000 to 9,999. The rules are the proposals of the
[paper plan](../research_ideas/paper-plan.md), section "Koşulardan önce yazılıp
tarihlenecekler", with the choices that section left open now made. The date of the
commit that adds this file is the evidence that it came first. The section "Added on 12
December 2026" was written after that meeting and before the commit, for the studies
added to the run since; it changes how two rules of the table are read, and says why.

`scripts/study/s52_rules.py` reads every rule below against the result files and prints
one table. A change to a rule after this date is a deviation and is recorded as one (last
section).

## What had been seen when this was written

- **The run at scale** (results sections 7 to 18): 5,000 captions, three seeds, on
  captions 0 to 4,999. Its thresholds were proposed on 29 November, before its scores
  were read, and were not agreed in time. That stays recorded as it is; this plan does
  not make those thresholds retrospectively agreed. It replaces them as the way the
  tests are read from here on.
- **The laptop pilots of 5 to 9 December** (results sections 19 to 30), on the first 50
  to 500 captions. Where a rule below concerns a study that had a pilot, the rule was
  written knowing the pilot's numbers. The table of rules says so, rule by rule.
- **Not seen:** nothing has been generated or scored for captions 5,000 to 9,999, for
  the prompts that are not photo captions, for GenEval, or for Stable Diffusion 3.5
  Medium, and studies 43 to 51 have no result. Some of their scripts were tried on one
  to four items to see that the code runs; no number from those passes is used, and
  none of them touched captions 5,000 to 9,999.

## The data

| COCO val2014 items, in the fixed order of study 7 | Use |
|---|---|
| 0 to 4,999 | Development. Every form, constant and threshold was looked at on these |
| 5,000 to 9,999 | Held out. Used once, by study 45, after this plan is committed |
| 10,000 and later | What the December studies fit or train on: trained constants and LoRAs, fitted constants, gradients, the checks of how much mean is left |

The constants of the reduced forms are read from 16 development prompts that are not
COCO captions. The bias and the remainder of the tests of necessity are read from COCO
items 10,000 to 10,063 in every December study, as study 40 reads them; study 22's means
from the development prompts are printed beside them. The training studies of November
(10, 14, 15 and 21) drew their captions from items 500 to 2,999. Nothing that was fitted
or trained has used an item from 5,000 to 9,999.

The scripts refuse the held-out items unless `WSP_HELDOUT=1` is set, and the queue sets it
only in the job of study 45. Noise seeds are those of study 7: the seed of an image is
fixed by its caption's position and the seed number, so arms are paired by construction.

## The main test

- **Measure.** PickScore per image. For a reduced form and the same adapter's full
  version, the difference per caption, with the same noise; seeds are averaged within a
  caption where there are several.
- **Interval.** A 95% percentile bootstrap interval over captions.
- **Reading.** A form is *not worse* than the full adapter when the lower end of the
  interval is above −0.1 points. The same reading at −0.2 is printed beside it as a
  sensitivity reading and decides nothing.
- **Why 0.1.** PickScore is a logit; 0.2 points is roughly a 55 to 45 preference. Two
  published adapters, LCM-LoRA and TCD, differ by 0.13 points, so a margin of 0.2 would
  call them equivalent. 0.1 does not.
- **The form that is tested.** Two constants per layer (`const2`). It is named here
  because it is the form the held-out captions test. One constant, one constant per
  step and the top direction are secondary and are reported with the same reading.
- **Methods.** LCM-LoRA, TCD, PCM, Hyper-SD and Flash Diffusion, each at 4 steps. The
  rule holds when the form is not worse on at least four of the five. Flash Diffusion
  has been the exception since results section 15; it is counted, not left out.
- **Where.** The test that counts is the one on the held-out captions (study 45: 5,000
  captions, one seed). The same test on captions 0 to 4,999 (study 29, three seeds) is
  reported beside it as the development result.

## References and shares

- **One reference without an adapter for every method:** the base model at 4 DDIM steps
  without guidance (18.71 on the first 5,000 captions). Study 7 used each method's own
  sampler, which gave LCM-LoRA and Flash Diffusion a lower floor (17.85) and made their
  gains 0.86 points larger.
- **A second reference at equal cost:** the base model with guidance and the best
  solver at 8 network evaluations, and at 16, as study 23 chose them on the first 200
  captions. Every table has a column with the number of network evaluations.
- **Shares** ("the form keeps 97% of the gain") are secondary. A share is not written
  when its denominator is within 10 standard errors of zero.

## Other scores

- **HPS v2.1 and ImageReward.** The margin of a score is one sixth of the range, highest
  minus lowest, of the five full adapters' means on the same captions. It is computed
  from the full adapters alone, so it is fixed before any reduced form is scored. The
  reading is the main test's. Over the two scores, within a method, the one-sided
  bootstrap p-values are corrected by Holm's method.
- **GenEval.** The overall score of a constant form is at most 0.03 below the full
  adapter's (553 prompts, 4 seeds; 8 seeds for the full adapter, its two constants and
  its bias of all ranks). Results per task are descriptive.
- **The image set.** The distance (CMMD) of a form's image set to the full adapter's is
  at most 1.5 times the distance between two seeds of the full adapter. The Fréchet
  distance in DINOv2's embedding, saturation and contrast are descriptive.
- **If GenEval or the non-photo prompts show a loss,** the claim is limited to "overall
  quality on photo prompts", and the loss is reported as what the prompt-dependent
  remainder carries.

## Is the constant needed?

Read from the adapter with its constant taken out (study 22), as the share of the full
adapter's gain it keeps:

| Share kept without the constant | Verb the paper may use |
|---|---|
| At most 25%, upper end of the interval at most 35% | "act as" |
| 25% to 50% | "the main route" |
| Above 50% | only "suffices" |

The controls (a random constant of equal norm, shuffled layers, flipped sign) keep at
most 10%. The stronger verb "are" needs three more things together: the constant per
step produces at least 70% of the adapter's change at the network's output at every step
(study 26); the guidance reading below is not "mostly guidance"; and other LoRA families
reduce to a constant clearly less (study 24).

## Guidance or fewer steps?

- **"Mostly guidance"** when a constant trained for guidance alone gives at least 70% of
  the adapter's gain at 4 steps, or when the adapters that leave guidance outside keep
  less than 70% as constants.
- **"Small"** when constants trained for fewer steps alone gain at least 0.6 points at
  fixed guidance, and the adapters that leave guidance outside keep at least 90%.
- **"Mixed"** otherwise; the ratio then goes into the abstract.
- A setting of study 44 counts only where the adapter gains at least 0.5 points over the
  base model at the same solver, steps and guidance scale. Guidance scales are those of
  the model cards.

## The rules, study by study

"Seen" says whether numbers of that study had been seen when this plan was written. Rows
0.9a and 0.9b are read as the section "Added on 12 December 2026" says.

| Plan | Study | Rule | Seen |
|---|---|---|---|
| 2.1 | 45 | On the held-out captions the two-constant form is not worse by 0.1 on at least four of five methods; its image set is within 1.5 seed distances of the full adapter's | No |
| 0.1 | 29 | The same on captions 0 to 4,999, three seeds | Yes: holds on four of five |
| 0.9a, 1.1 | 22 | The adapter without its constant keeps at most 25% of the gain; the controls at most 10% | Yes, 500 captions: 0 to 12% |
| 0.9b, 1.2 | 23 | The base model's best arm at 8 network evaluations is at least 0.4 points below the adapters, on four methods. Within 0.2 points, the paper becomes "the bias stands in for the unprompted pass" | Yes, 200 to 500 captions |
| 0.5 | 27 | All ten pairs of methods are above the 99th percentile of an activation null in the layers that hold 90% of the weight | Yes: fails |
| 0.7 | 26 | At the network's output the constant per step explains at least 70% of the adapter's change at every step; a random control within 20% of zero | Yes: 87 to 95% |
| 2.6 | 25 | At 2 steps the constant keeps at least 85% of the gain on three of four methods | Yes: holds |
| 0.3 | 43 | Adapters that leave guidance outside agree with their twins at 0.5 or more | No |
| 1.3 | 44 | Where the adapter has room, two constants keep at least 90% of the gain, lower end at least 80% | No |
| 1.4 | 28 | Fewer steps alone gains at least 0.6 points with and without guidance outside; the guidance-only constant gives under 40% of the gain at 4 steps | A pilot of 50 to 200 captions |
| 1.5 | 24 | Reported, not passed or failed: the share left without the constant, per LoRA family. "Specific" when the few-step adapters' range lies below every other family's range | Yes, three style LoRAs: 17 to 38% against 3 to 12% |
| 1.6 | 30 | On top of 25 guided steps the constants add less than 0.3 points | No |
| 1.8, 2.1 | 47 | On GenEval the constants are at most 0.03 below the full adapter | No |
| 1.9 | 20 | On SD3 Medium with T5 the adapters gain at least 1.5 points and one constant keeps at least 85% | No |
| 1.10 | 35 | A LoRA trained with the same recipe is within 0.2 points of the free vector | No |
| 2.7 | 35 | Two training seeds of one recipe agree at 0.8 or more; the centred LoRA is clearly worse, or builds the same shift another way | No |
| 2.4 | 34 | A fitted constant lifts Flash Diffusion to at least 95% of its gain | No |
| 2.5 | 11 | On SDXL two constants are not worse by 0.1 on at least three methods; if not on DMD2 or Lightning, the claim is limited to the consistency family | Yes, 500 captions, four methods without Lightning |
| 0.4 | 48 | Models trained for preference alone agree with the shared direction at 0.10 at most | No |
| 1.7 | 49 | Losses that have nothing to do with few steps stay at 0.15 or below with the shared direction | No |
| 2.2 | 20 | On SD3.5 Medium the constant keeps at least 90% for few-step LoRAs and at most 80% for a LoRA trained with a reward; at 85% or more for the reward LoRA the paper becomes a joint statement with arXiv 2611.26627 | No |
| 2.3 | 50 | A constant trained with the consistency loss is within 0.15 points of a LoRA trained the same way | No |

## What the outcomes decide

The title and the venue are chosen after the run, from the table "Sonuca göre çerçeve"
of the paper plan. Two things are fixed here:

- **Main track or not.** Three outcomes count against the main track: the guidance
  reading is "mostly guidance"; study 24 finds the few-step adapters not specific (their
  range overlaps the other families'); a guided solver comes within 0.2 points at 8
  network evaluations. If two of the three come out together, the paper goes to a
  workshop and a later venue.
- **What the abstract says in every case.** One constant gives the same quality with a
  different sampler, not the same images. Flash Diffusion is an exception. The form of
  the claim comes from arXiv 2611.26627 and 2611.32991. Nothing is said about the images
  being indistinguishable, or about diversity.

## Added on 12 December 2026

Written after the meeting of 10 December and before this file was committed, for the
studies and readings added to the run since then. No number of a study in this section
had been seen unless it says so. `s52_rules.py` reads these rules too.

### Two rows of the table, read differently

- **0.9a, 1.1: is the constant needed?** Read on study 40's remainder, whose mean comes
  from COCO items 10,000 to 10,063, in place of study 22's, whose mean comes from the 16
  development prompts. Those prompts understate what an adapter keeps without its bias,
  so the COCO reading is the stricter one. Each of the five methods keeps at most 25%,
  upper end at most 35%; study 22's reading is printed beside it, and the controls stay
  study 22's. A remainder whose mean still moved by 1% or more of its size in the last
  round of its fit is named and not read. Study 40's pilot on 500 captions had been
  seen: 2 to 19%.
- **0.9b, 1.2: a guided solver at equal cost.** The base model's best arm at 8 network
  evaluations is taken from study 23 and from study 53, which tries more samplers and
  schedules; for each method the smaller of the two leads counts.
- **The verb.** The table "Is the constant needed?" is read on four of the five methods,
  as the main test is: each method gets the band that its share and its upper end reach
  together, the verb is the band that at least four methods reach, and a method outside it
  is named as the exception. A control above 10% leaves the verb undetermined.

### Necessity in every study that splits an adapter

Rule 1.1 is read in the same way in studies 25 (the top direction at 1, 2 and 8 steps),
33 (SDXL), 35 (the LoRAs trained with study 28's recipe, the centred one left out), 36
(YOSO), 39 (guidance 1.5 and 2) and 44 (only the settings that count): each remainder
keeps at most 25% of the gain, upper end at most 35%, with its mean read from COCO items
10,000 to 10,063. A result file whose means were read elsewhere counts as not run. Where
a remainder passes on the development prompts' means and fails on the COCO means, the
COCO number is the one reported. Rule 2.6 keeps its verdict on the top direction; the
bias of all ranks is reported beside it.

### Secondary readings

They are reported with their reading and decide nothing in the main test.

- **Held-out captions (study 45).** The bias of all ranks alone is not worse than the
  full adapter by 0.1 on at least four of five methods (0.2 as sensitivity), and its
  image set is within 1.5 seed distances of the full adapter's where two seeds were made
  (LCM-LoRA and Hyper-SD). The adapter without its bias keeps at most 25% of the gain,
  upper end at most 35%, on at least four of five; a method whose gain is within 10
  standard errors of zero is not read.
- **Prompts that are not photo captions (study 45, 800 prompts).** The same two
  readings, without the seed distance. If the bias alone is worse by 0.1 on two or more
  methods, the claim is limited to photo prompts, as for the two constants.
- **The trained vector.** Study 28's vector, trained on 2,000 captions, run with DDIM on
  the held-out captions and the non-photo prompts: its gain over the base model and its
  difference to Hyper-SD's full adapter, with intervals. Reported, no verdict.
- **GenEval (study 47).** The bias of all ranks alone is at most 0.03 below the full
  adapter on every method (8 seeds). Coverage: pass@k at k = 8 of the two constants and
  of the bias alone is at most 0.03 below the full adapter's on at least four of five
  methods; per prompt, pass@k is 1 − C(m − c, k) / C(m, k) for c correct images of m.
- **HPS v2.1 and ImageReward** are read for every form with the margins and Holm's
  correction of "Other scores", and printed beside the PickScore verdicts, which they do
  not change.

### The new studies

| Study | Rule | Seen |
|---|---|---|
| 53 | On captions 200 to 999, against the better of studies 23's and 53's best arms at 8 network evaluations (chosen on captions 0 to 199), each adapter leads by 0.4 points or more with the lower end above 0.2, on at least four of five methods. A lead of 0.2 or less on two or more methods fails it, and the outcome then counts against the main track. Read only when every one of those arms is scored on all of captions 200 to 999 | No |
| 54 | The gain is not global colour, tone or sharpness: the base model's image given the adapter image's colour statistics and spectrum keeps at most 20% of the gain, and the adapter's image given the base image's keeps at least 85%, each on four of five methods. Over 20% on two or more methods fails it, and every share in the paper is then given net of this null. The fixed transforms are fitted on COCO items 10,000 to 10,499; a sham arm must stay within 0.02 points of the base model | No |
| 55 (a) | Every correction of the base model outside its layers that does not depend on the prompt (the caption-averaged guidance difference or a fitted offset at the output, a fitted timestep or scale, a moved start latent) gives under 30% of each adapter's gain on four of five methods. One that reaches 50% on three methods, or comes within 0.3 points of two full adapters, fails it | No |
| 55 (b) | The bias is the base model's caption-averaged guidance vector if, on four of five methods, the share of its energy along that vector is 0.5 or more and three times that of exchanged layers; it is not that vector at 0.15 or below, or under twice the exchanged layers'. Read only if study 28's guidance-only vector scores at least 0.2 points above its fewer-steps-only vector | No |
| 55 (c) | Reported: the cosine of the bias's change of the output with its own caption's guidance direction, against the next caption's | No |
| 55 (text) | A constant shift of the text embedding, trained as study 28's vector is, gives at most 30% of that vector's gain; at 70% or more the bias can be moved into the text input | No |
| 56 | The part of a bias that lies in the span of the other methods' biases, at the bias's size, keeps at least 70% of the gain and the rest at most 35%, and the adapter keeps at most 50% without that part and at least 80% without the rest, on three of four methods (Flash Diffusion is reported). The rest within 15 points of the shared part, or no gap between the two removals, on three methods fails it | No |
| 56 | Controls: a bias turned by 90 degrees, flipped, or replaced by a style LoRA's bias at its size keeps at most 10% on all four methods; over 25% on two methods means the direction is not what matters at that size | No |
| 56 | Reported: the angle at which half of what the bias keeps is lost, and the first step's bias alone | No |
| 58 | The median pair of few-step adapters lies above the 95th percentile of the pairs of 29 unrelated public LoRAs of SD 1.5, in top output directions and in the signed cosine of the biases, and projecting out the pool's four most shared directions keeps at least 80% of the methods' median cosine. The pool's pairs of one kind at 0.29 or more at their 75th percentile fail it. The pool was chosen by a fixed rule from the hub's listing of 12 December 2026, before any cosine was computed | No |
| 58 | A new few-step group (SLAM, TLCM, TDM, TLCM for FLUX.1-dev) extends the agreement if each of its pairs with study 8's files of other families is at least 0.10 and three times its mismatched-layer control | No |
| 58 | Reported: WaDi's direction and norm changes of the five adapters; "direction, not norm" if their ratio is 5 or more on all five | No |
| 59 (a) | The bias alone is at most 0.5 seed-to-seed distances (DINOv2) from the full adapter's image on four of five methods: the paper may then say that it gives the adapter's images. At 1.0 or more on four, it says "the same score, not the same images" for the bias as well | No |
| 59 (b) | The bias alone is within 0.02 of the full adapter in mean luminance and within 10% in high-frequency share, on four of five methods | No |
| 35 | Rank 256: "the task's bias" if the bias alone keeps at least 90% of that LoRA's gain, the remainder at most 25%, and the biases of rank 1 and rank 256 agree at 0.8 or more; "the parameterisation's" if the remainder keeps over 35%, the bias under 75%, or PickScore rises by over 0.2 points from rank 64 to 256 while the bias's share falls | No |
| 35 | Rank 1 is not worse than rank 64 by 0.1 points: sufficient in training as well as at inference, for this recipe | No |
| 35 | Reported: two LoRAs trained on the two halves of the training captions, beside two seeds trained on all of them | No |
| 20 (SD3 split) | On SD3 Medium with T5 (captions 0 to 299), on at least two of Hyper-SD, PCM and Flash Diffusion: the adapter without its bias keeps at most 25% of the gain (upper end at most 35%), the bias of all ranks alone at least 85% (lower end at least 75%), and a random direction at the bias's size at most 10%. The adapter without its bias keeping over 50% on two methods fails it, and "act as" is then written for UNets only. A method counts only if its adapter gains at least 0.5 points and its remainder's mean settled | No |
| 57 | The adapter's branch output exchanged between the two images of a pair in every layer and step (another caption, another noise) keeps at least 90% of the gain on four of five methods: the bias works without any averaging. Under 75% on two or more methods fails it, and "independent of the prompt" then holds only in the mean. The exchange without the 32 layers that read the prompt, and each image's own output moved by half the map, are read beside it | No |
| 57 | Reported: the same exchange for two style LoRAs on LCM-LoRA; it is specific to few-step adapters only if every style LoRA keeps at least 15 points less | No |

Rule 2.3 (study 50) is read as study 50's table reads it: it holds if one of the two kinds
of trained bias, one vector per layer or one per range of the timestep, is within 0.15
points of the LoRA trained the same way. Their learning rate is the one of 1e-4, 3e-4
and 1e-3 with the lowest loss after a 200-update search; the biases kept after 300 and
1,000 updates are reported beside the rule.

### Data of the new studies

- Study 35 trains on study 28's teacher paths from COCO item 10,064 on: no variant trains
  on items 10,000 to 10,063, where its means are read, so that each trained LoRA's bias
  is read on inputs it never saw, as the public adapters' are. The halves are items
  10,064 to 11,031 and 11,032 to 11,999.
- Study 53 chooses its arms on captions 0 to 199 and is read on captions 200 to 999.
- Studies 55, 56 and 58 read or fit only items from 10,000 on. Study 20's split reads its
  means from items 10,000 to 10,031, 32 captions, since SD3 Medium is slower.
- Study 50 trains on COCO photos from item 10,000 on and reads no mean; study 57 reads
  no mean and fits nothing.

### How the verdict is printed

After the rule table, `s52_rules.py` prints the three outcomes of "What the outcomes
decide" as flags, with the numbers that set each; the guidance reading; the verb and
whether "are" is allowed; and the rows of the paper plan's table "Sonuca göre çerçeve"
whose conditions the numbers meet. A flag whose study has not run is undetermined, and
the job that would run it is named. The script prints; the decision is taken by the
author and the advisor.

## Added on 13 December 2026

Written after the section above was committed and before the run, for three optional
studies added to the run on 13 December. Like that section, it was written after the
meeting of 10 December. It adds rules and changes none of the rules above, so it is not a
deviation. No number of these studies had been seen. `s52_rules.py` reads these rules too.

### The studies

| Study | Rule | Seen |
|---|---|---|
| 60 | Two fully fine-tuned 4-step SDXL students, the UNets of SDXL-Lightning and DMD2, each under its LoRA twin's sampler, on captions 0 to 499. A student acts as its mean shift if the mean shift of every changed module, alone on the base weights, keeps at least 85% of the student's PickScore gain over the 4-step base model (lower end at least 75%), the student without it at most 25% (upper end at most 35%), and the shifts turned to random directions at the same size at most 10%. On both students, the claim is written for few-step distillation, not only for LoRAs. The shifts under 50% or the student without them over 50% on both: a property of the LoRA, and "LoRAs" stays in the title with this number. Otherwise a difference of degree, reported beside the LoRA twins of study 33. A student whose remainder had not settled after 6 rounds, or whose gain has a lower end at or below zero, is not read | No |
| 61 | The split calibrated on a known answer: LoRAs of rank 64 on LCM-LoRA's 278 layers, distilled from the base model plus a constant planted per layer and step, LCM-LoRA's bias (a) or a constant of its size turned by 90 degrees (b). Calibrated if, for a and b, the student's bias has a signed cosine of at least 0.9 with the planted vector, explains at least 90% of the student's change at the network's output (study 26's measure), and the student holds at least 93% of its energy in its top direction; and if, for a teacher whose change has no mean (c: LCM-LoRA at three times its strength without its mean per image), the student's bias explains at most 25% | No |
| 61 | If c's student holds 80% or more of its energy in its top direction and its bias explains over 50%, the split over-reports, and the paper states c's share as a floor beside every bias share. c is not read if its teacher's change at the output is under a tenth of a's | No |
| 62 | On DreamShaper 8 and Counterfeit V2.5 (study 18's fine-tunes), 4 steps, captions 0 to 499: the base model's bias carries over if it keeps at least 85% of the adapter's PickScore gain on that model and its difference to the full adapter there is at most 0.2 points worse than the same difference on the base model (study 40, paired per caption), on four of five methods on both models. Read only when both models, the three arms of all five methods and study 40's side cover 500 captions | No |
| 62 | If on a model the base model's bias keeps under 70% on two or more methods on which the bias read again on that model keeps at least 85%, the bias belongs to the checkpoint, and the paper says so. Any other outcome fails the rule | No |

### Data of these studies

- Study 60 reads each student's mean shifts on the student's own path from COCO items
  10,000 to 10,063 and makes its images on captions 0 to 499, seed 0. The rows of the
  4-step base model and of the LoRA twins are study 33's (job b/06), on the same captions
  and seed.
- Study 61 trains on study 28's unguided teacher paths from COCO item 10,064 on (1,000
  captions, two passes), reads each student's bias from items 10,000 to 10,063, and
  measures it at the output on items 11,064 to 11,263, which it did not train on.
- Study 62 reads the base model's means as study 40 does and each fine-tune's own means
  from the same items. It makes its own reference arms on each fine-tune, the fine-tune
  alone and the full adapters, since study 18's scores come from the November run.

### How they enter the verdict

None of the three changes the three flags of "What the outcomes decide". `s52_rules.py`
prints their rules with the others, and three rows after those of the paper plan's table
"Sonuca göre çerçeve": study 60 says whether "LoRAs" can leave the title, study 61
whether c's share is stated as a floor, and study 62 whether the bias is said to belong
to the checkpoint. If a or b of study 61 is not calibrated, the rule table says so, and
what the paper then says is decided by the author and the advisor.

## Added on 14 December 2026

Written before the run, after the code was read against this plan on 13 December. No
rule above is changed. The first part lists corrections to the code that reads the rules,
so that a rule cannot hold on less than it asks for. The second adds one arm, which is
reported. The third records two readings that are not settled, and what the code does
until they are.

### Corrections to the code

- **A whole table.** A rule holds only on what it names: all five methods, the captions
  of the run at scale (5,000 held-out captions, 800 prompts that are not photos), the
  controls of rule 0.9a, the random control of rule 0.7, and study 53 beside study 23 in
  rule 0.9b. A table that falls short is "incomplete", and a rule read on a pilot is
  marked as one. Two methods outside a margin fail a four-of-five rule on any table.
- **The set distance.** The CMMD estimator leaves each set's diagonal out, so between two
  samples of one distribution it scatters around zero and can be negative. A distance is
  written in seed distances only where the two seeds are a positive distance apart.
  Otherwise that part of rule 2.1 is "indeterminate" and cannot hold. Both distances are
  stored with and without the diagonal.
- **Shares.** The rules on a remainder do not read a share whose gain is within 10
  standard errors of zero, as "References and shares" says.
- **The held-out captions** open only when `WSP_HELDOUT` is exactly 1.
- **The trained vector** of study 28 is taken by the record that its training writes
  beside it, not by the dates of other files. A vector file without a fitting record is
  not reused.
- **Study 57** resamples pairs of captions: the two captions of a pair are drawn together
  and exchange their outputs, so their scores are not independent.

### One more arm, reported

Study 40 also runs the adapter with the very vector of its bias-alone arm taken out,
without measuring the mean again (`nc64o`). The bias-alone arm puts in the mean on the
adapter's own path; the remainder of rule 0.9a takes out the mean on its own changed
path. In the pilot the two means differ by 43% to 66% of the bias's size. The new arm
asks whether taking out exactly what was put in does the same. It is reported beside rule
0.9a and decides nothing. Seen: study 22's arm of the same kind, with the development
prompts' means on 200 captions, keeps 6%, 7%, 12%, −42% and −8% of the gain.

### Two readings that are not settled

Both were found on 13 December. They are to be settled with the advisor, as a dated
deviation in the section below, before the held-out job runs. Until then:

- **What a share divides by.** "References and shares" names one reference for every
  method, the base model at 4 DDIM steps. The studies divide by the gain over the base
  model with the method's own sampler, and the pilots quoted in this plan (0 to 12%, 2 to
  19%) were computed that way. The two differ for LCM-LoRA, TCD and Flash Diffusion. In
  the pilot of study 40 their remainders keep 2%, 8% and 2% by the own sampler and −32%,
  −7% and −29% by the DDIM base; the bias alone keeps 99%, 98% and 95% against 99%, 97%
  and 93%. The own sampler is the stricter reading of a rule that says "at most", the
  DDIM base of one that says "at least". The rule reader decides by the own sampler and
  prints the other beside rule 0.9a. The PickScore margins of the main test do not depend
  on this.
- **The image set in rule 2.1.** Between two seeds of one adapter on the same captions
  the estimator's expected value is zero, so "1.5 seed distances" has no stable size at
  5,000 captions. The PickScore part of the rule is read as written. The set-distance
  part is reported, and is "indeterminate" where the seed distance is not positive.

## Deviations

### 14 December 2026 · Pre-run changes proposed for review

**Pending discussion with the advisor.** This entry records what the revised code
computes. The December 10 agreement and its subsequent additions remain above for
comparison. The evidence that prompted these changes comes from development data and
synthetic checks. No held-out result informed the changes. Record the final decision
and commit this file before opening COCO items 5,000–9,999.

1. **Rule 2.1.** S52 reports PickScore as the proposed primary outcome. Keep the
   original five methods, margin, caption count, paired bootstrap and four-of-five
   requirement. Report the original intersection of PickScore and the 1.5× image-set
   criterion as `numbers.original_joint`, with the image-set reading in
   `numbers.set_distance`. Preserve that reading for LCM-LoRA and Hyper-SD even if
   additional methods get second seeds. Apply the same separation to the secondary
   bias-alone reading. A PickScore pass supports a claim about that score only.
2. **Image-set estimates.** On the same captions, use distinct caption indices in
   all three Gaussian kernel averages for paired CMMD. Keep the original estimate
   (all cross pairs) and the empirical estimate (all diagonals included) beside it.
   Two seeds from the same distribution have population MMD zero. The paired
   estimate therefore has no seed-normalized threshold. Keep the old ratio and the
   all-diagonal sensitivity only for a positive finite denominator and a finite
   numerator. Use S59's per-caption CLIP and DINOv2 distances for fidelity, with
   same-caption second seeds where available. See [development sensitivity](RESULTS.md#development-cmmd-sensitivity).
3. **References and cost.** In S40 and S45 report the share against both the
   adapter's sampler and four-step DDIM, with paired intervals. The host sampler is
   the provisional reference for the removal rule. Suppress shares when full gain
   is nonpositive, has no usable standard error, or is below ten standard errors.
   Four steps without guidance cost four denoiser evaluations. Include S23's winner
   at that budget, chosen on the first 200 development captions. Keep the 8 and 16
   evaluation comparisons at 2× and 4× cost. The original 8-evaluation threshold
   remains unchanged. These counts and weight sizes do not measure elapsed time.
4. **Specificity.** The original S24 tables cover different sampling conditions.
   Retain them as descriptive. The proposed S52 flag uses the same consistent CLIP
   shift for all families, on unmodified captions 0–199, with four unguided DDIM
   steps on SD 1.5. Compare the five accelerators with pixel, both Monet adapters,
   SPO, and the dog and backpack LoRAs trained by S51. Use the same 64-caption
   calibration and require convergence below 1%. A missing or weak comparison
   leaves the flag open. This measures the effect on ordinary captions. Triggered
   style and subject fidelity require separate evidence.

### Pairing and completeness checks

- The [development table](RESULTS.md#19-the-main-test-read-as-a-non-inferiority-test-with-two-references)
  was corrected on 14 December. S29 requires every planned image seed on both
  sides. The per-step, transfer and trained comparisons use image seed 0. Training
  seeds are averaged separately. The primary development decisions did not change.
- To prevent noise reuse between adjacent prompts, fresh SD 1.5 evaluations use
  `initial = source_id + 1_000_000 × replicate` and
  `scheduler = initial + 100_000_000`. Prompt files use zero-based row IDs. COCO
  uses image IDs. S7 and S45 share the streams. Comparisons to cached development
  images retain their original streams, including S45's reproduction check.
- S45 requires the S40 calibration record from items 10,000–10,063 and a final
  movement below 1% before interpreting a recentered removal. HPS and ImageReward
  margins require all five full means and the Holm decision requires both scores.
  S44 needs both named settings at 1,000 captions, with eligibility measured on
  the first 200. GenEval requires 553 prompts and exact matched seed IDs, 0–3 for
  one constant and 0–7 for full, two constants and bias alone. Pass@8 requires
  all eight. Missing data cannot establish a pass.
- S40 adds equal-norm stepwise rotation, fixed removal, independent rescue and exact
  static removal controls. S26 replays matched stepwise interventions on the full
  trajectory. The extra controls and the optional S17 and S28 experiments are
  exploratory. The [run notes](EVALUATION.md) give commands and scope.

### 14 December 2026 · Decisions at the start of the run

Recorded on 14 December 2026 at 21:20 UTC. The two lanes had started at 20:05 UTC. Only
jobs a/01 (study 7's reference images) and b/02 (study 28's teacher paths and training)
were running. No job that reads a bias split had finished, study 35 had not started, and
no held-out caption had been opened.

1. **Study 50 runs whatever study 35 shows.** The paper plan and the queue ran study 50
   (job wait/14) only if study 35's outcome was in favour. The owner lifted that
   condition before study 35 (job b/03) started.
2. **Study 58 keeps its 29 LoRAs.** Two entries of `lora_pool_default.json` could not be
   fetched as listed. The hub no longer serves the listed revision of
   `neonforestmist/sd15-storybook-anime-lora`; its current revision holds a file of the
   same name and size. The file of `Saitun/catconcept` has a name that begins with a
   space. The approved list `runs/study/lora_pool.json` corrects these two fields and
   says so. No file of the pool had been opened and no cosine seen.
3. **The second held-out seed stays as agreed**: LCM-LoRA and Hyper-SD only. The option
   `S45_ALL_SEEDS` is not used.
4. **The self-check of studies 22 and 33 runs in full float32** (commit f74e92c). On the
   run's CUDA card PyTorch computes convolutions in TF32, whose rounding alone put the
   check over its limit of 0.01 for a small mean (rank 1 of PCM and Hyper-SD, a style
   LoRA). The check now computes its two sides again without TF32. No recorded mean and
   no rule changes.
5. **The held-out job runs under this plan as it stands.** The entry "Pre-run changes
   proposed for review" above asks for the final decision to be recorded and committed
   before COCO items 5,000–9,999 are opened. The owner decided on 14 December to run
   the held-out job (wait/06) before that discussion with the advisor. What the advisor
   decides about those changes is recorded here afterwards. Until then both readings
   that the entry names are reported: the proposed PickScore outcome beside
   `numbers.original_joint`, and the shares against both references.

### 19 December 2026 · Two corrections to the code during the run

Recorded on 19 December 2026, after the run had ended (02:23 UTC, 51 of 51 jobs done).
Each correction was made while the run was going, after a job had stopped on an error, and
the tables named below were made with it. The two files that ran on the machine are the
committed ones, byte for byte. No threshold and no rule changes.

1. **Study 50's table leaves out the layers that the centred LoRA cannot change** (commit
   d5a4505). The centred LoRA cannot change a layer whose input has no positions, so its
   22 time-embedding projections, of 278 layers, are exactly zero, and the reading of the
   weights divides by a layer's energy. On 17 December the table of the quick pass of job
   wait/14 stopped on that division; the training went on. `table()` now leaves such
   layers out of that reading and counts them (`layers`, `layers_without_change`). It
   also stores the median layer's share with them counted as zero, as study 35 counts
   them (`top1_share_median_all_layers`), so the table holds both medians for the centred
   LoRA. The plain LoRA's numbers are the same as before. Rule 2.3 reads the image
   comparisons, which this change does not touch.
2. **`adapters.factorize` takes the thin SVD** (commit b179b99). It took the full SVD of
   the product of its two QR factors. For a LoRA whose rank is above a layer's size that
   gives factors of unequal sizes. The case in the run is the rank-192 few-step file
   `stepx4` of SD3.5 Medium on `proj_out`, which has 64 outputs: on 18 December the SD3.5
   jobs of studies 8 and 20 (wait/15 and wait/16) stopped on it. Where the rank is at or
   below the layer's size nothing changes: random factorizations of the usual shapes and
   the 391 other layers of that file are the same bit for bit, and `proj_out` keeps its
   singular values and its rebuilt change. The caches of `stepx4` from before the change
   were set aside and made again, and both jobs then ran to the end. The run's SD3.5
   tables of studies 8 and 20 were made with this change.
