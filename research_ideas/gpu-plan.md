# GPU plan

What to run once a GPU is available, in order, with what has to be set up and written
first. Written on 24 November 2026, when every laptop item of the
[proposal](proposal.md) was done ([results](../docs/RESULTS.md), sections 1 to 16).

The items are the proposal's: A1 and A2 (universality), B2 (mechanism), C1 and C2 (use).
A1 comes first because it is the test that can end the main claim.

Update, 27 November: the code for step 1 is written and checked on the laptop (see step 1).
The planned machine is two RTX 4090 (24 GB each) rented by the hour, one process per GPU.
That covers steps 1, 3 and 5. FLUX.1-dev in step 2 does not fit on one 24 GB card.

Update, 29 November: the pod is rented (two RTX 4090) and step 1 is running on it. The code
for every other step is written, and the steps are queued on the pod in the order given
under "The queue on the pod" at the end. FLUX.1-dev is planned on the same pod, with its
transformer spread over the two GPUs. The Hugging Face login that step 2 needs is on the
pod, and both gated models can be downloaded there (checked on 29 November).

Update, 30 November: all five steps ran on the pod, from 29 November 01:06 to 30 November
18:31 UTC (41 hours), and no job failed. The results are in
[`docs/RESULTS.md`](../docs/RESULTS.md), sections 7 to 18. The text below is the plan as
written; each step ends with an "Outcome" line, and the queue table has the measured
times.

Update, 6 December: the laptop runs of the [paper plan](paper-plan.md) (results, sections
19 to 30) were stopped, and what they did not reach is left for a second rented machine.
Its queue is written and is described under "A second run" at the end. Nothing has been
rented yet.

Update, 12 December: the [analysis plan](../docs/ANALYSIS_PLAN.md) that reads the second
run's tests was agreed with the advisor on 10 December. Studies 53 to 59 and changes to
earlier studies were added to the second run's queue, which now has 46 job files. They are
prepared, not run: the second run has no result yet.

Update, 13 December: three optional studies, 60 to 62, were added as waiting jobs (49 job
files), with their rules in the analysis plan's section "Added on 13 December 2026".

Update, 14 December: the code was read against the analysis plan, and what that found is
corrected (the plan's section "Added on 14 December 2026"): a rule now holds only on a
whole table, the held-out captions open only with `WSP_HELDOUT=1`, and study 28's trained
vector carries a record of its training. Job a/03 makes one more arm per method, about
0.4 GPU hours. Two readings are still to be settled before job wait/06 (the held-out
captions) runs: what a share divides by, and the image-set part of rule 2.1.

Update, 19 December: the second run took place on a rented machine with two RTX 4090
cards, from 14 December 20:05 UTC to 19 December 02:23 UTC. All 51 jobs of its queue
finished, the three optional studies among them. The decisions taken at its start, the
one on the held-out job among them, and the corrections to the code made on the way are
in the analysis plan under "Deviations". The result tables are in `results/study/`; they
are not written into the results document yet. The section "A second run" below is the
plan as written, with an "Outcome" paragraph at its top.

## Before the first run

1. **Code.** Clone the repository and install with `pip install -e '.[dev,study]'`. Run
   `pytest` (11 tests, no model download). The scripts pick CUDA on their own when there is
   no Apple GPU; `WSP_DEVICE` overrides the choice and `WSP_RUNS_DIR` moves `runs/` to
   another disk.
2. **Gated models.** SD3 Medium and FLUX.1-dev need their licences accepted on Hugging
   Face and a login on the machine (`huggingface-cli login`). SD 1.5, SDXL and every
   adapter are open.
3. **COCO.** The scripts expect `runs/study/coco/annotations/captions_val2014.json` and
   the photos in `runs/study/coco/val2014/`. The laptop holds only the first 1,000 photos
   of the fixed order. For 5,000 captions take the whole set:
   `http://images.cocodataset.org/annotations/annotations_trainval2014.zip` and
   `http://images.cocodataset.org/zips/val2014.zip` (about 6 GB).
4. **Small files from the laptop.** `runs/` is not in git. Everything in it can be
   rebuilt, but copying these keeps the GPU runs on the same objects as the laptop
   results: `runs/study/constants_*.pt` (the fitted constants), `trained_*.pt` (the trained
   strengths and vectors) and `factors_gradient.pt` (the loss-gradient direction), about
   0.2 GB together. The adapters' factor files are rebuilt from the downloaded adapters on
   first use.
5. **Check against the laptop.** Run section 7 on the first 100 captions and compare with
   the laptop's scores. Initial noise is drawn on the CPU, so the images should be close
   to identical.

   ```bash
   python scripts/study/s7_quality.py 100 50 --seed 0
   python scripts/study/s7_score.py --no-fid --seed 0
   ```

   With `--seed` the scores go to `results/study/s7_scale_seed0.json`, so the 500-caption
   table in `results/study/s7_quality.json` stays as it is. Compare per image with the
   laptop's cached scores (`runs/study/quality_features/pick__<arm>.npy`, first 100 rows).
6. **Disk.** One 512 px PNG is about 0.42 MB. The run in step 1 below writes about 130,000
   images per seed, about 55 GB. Score each seed, keep the cached per-image features under
   `runs/study/quality_features/`, then delete its images.

## Decide before step 1

The proposal leaves the thresholds open ("What would end the main claim"): how far rank 1
and the constant may fall from the full adapter on FID and PickScore at 5,000 captions
before H1 and H3 count as failed. Fix them with the advisor and write them into the
proposal before the run, not after.

Outcome: this was not done in time. On 29 November, while seed 0 was being generated and
before any score existed, these values were proposed: a reduced form holds if it keeps at
least 90% of the full adapter's PickScore gain and raises FID by at most 2 points. The
results are read against them. They were not agreed in time; the tests of the December
run are read by the [analysis plan](../docs/ANALYSIS_PLAN.md) instead, which the advisor
agreed to on 10 December 2026.

## Work, in order

### 1. SD 1.5 at 5,000 captions and 3 seeds (A1)

The arms of `s7_quality.py`, at ten times the captions, with FID that can be read against
published 5,000-image numbers.

Code, written on 27 November:

- **Seeds.** `s7_quality.py --seed K` adds 1,000,000 × K to the COCO image id that seeds
  each image. Seed 0 is the seed of every other study and keeps `runs/study/quality/`;
  seed K > 0 writes to `runs/study/quality_seed<K>/`. `s7_score.py --seed K` scores that
  folder into `results/study/s7_scale_seed<K>.json` with its own feature cache, so nothing
  overwrites the 500-caption results.
- **Arms per process.** `--arms` and `--skip` take patterns, so one process per GPU takes
  a share of the arms. The device lock is now one per value of `CUDA_VISIBLE_DEVICES`.
- **The two-constant arm.** Section 15's `<host>_const2` is now an arm of `s7_quality.py`.
  On the laptop its images are identical, pixel for pixel, to those of
  `s17_layer_types.py`. At 5,000 captions this repeats that test on captions that played
  no part in designing it (all but the first 100), which section 15 lists as open.
- **FID.** `s7_score.py` now passes each image through the Inception network once, caches
  the features and computes FID and KID from them, on the GPU when there is a CUDA one.
- **Table over the seeds.** `s7_seeds.py` reads the per-seed tables and the cached
  per-image scores and writes `results/study/s7_scale.json`: each score's mean over the
  seeds with the lowest and highest seed, the differences to the full adapter (for
  PickScore and CLIP averaged over the seeds per caption, with a paired bootstrap over
  captions), and the same on captions 100 onward, which played no part in designing the
  two-constant arm. Run on the stored 500-caption results it gives the numbers of section 7,
  and its own FID formula agrees with clean-fid.
- Batching was not needed: three copies per GPU use the card fully.

- **Work sharing.** With `--share`, copies of the same `s7_quality.py` command divide the
  blocks between them, so the run needs no hand-made split of the arms.
  `s7_score.py --only PATTERNS` caches the features of some arms and stops, so several
  scoring runs can share a GPU.

The run, per seed. Three copies per GPU, because one copy leaves an RTX 4090 partly idle:

```bash
for gpu in 0 0 0 1 1 1; do
  CUDA_VISIBLE_DEVICES=$gpu python scripts/study/s7_quality.py 5000 50 --seed 0 --share &
done
wait
python scripts/study/s7_score.py --seed 0
```

For seeds 1 and 2 add `--skip '*_const_step'`: that arm can be left at one seed. Score
each seed, keep the cached features, then delete its images.

Measured on the pod (two RTX 4090, 29 November):

- The first 100 captions reproduce the laptop: over the 30 arms the mean PickScore differs
  by at most 0.006, and the per-image scores correlate at 0.999 or more.
- One copy makes 3.5 four-step images a second on one GPU; three copies on the same GPU
  make 4.8 together. A block of 50 captions over all 30 arms takes about 200 seconds on
  the two GPUs, so one seed takes about 5.5 hours.
- Unpacking all of `val2014.zip` onto the network volume is slow. Unpack only the photos
  of the captions in use (the first entries of `coco_items`).

- A copy that dies leaves the block it had claimed unfinished. `/workspace/sweep.sh` on the
  pod waits until every worker has left a seed, deletes that seed's claim files if an arm is
  short of 5,000 images and runs one more copy.

Output: section 7 of the results at scale; the state of H1 and H3 against the thresholds.

Outcome (30 November): 400,000 images in 16.6 hours, then 4.6 to 6.8 hours to score each
seed beside the next seed's images. Rank 1 keeps 95% to 101% of the gain on all five
methods, with FID 2.0 points higher on Hyper-SD (on the limit) and unchanged on the others.
One constant per layer holds on four methods and keeps 80% on Flash Diffusion; two
constants keep 89% there. Results section 7, "At 5,000 captions and three seeds".

### 2. Function tests on SD3 Medium and FLUX.1-dev (A2)

So far these two models are compared in weights only (section 5).

- A new script on the pattern of `s11_sdxl.py`: no adapter, full adapter, rank 1, one
  constant per layer, 100 COCO captions first. The adapter files are listed in
  `s8_other_models.py` (SD3: Hyper-SD, PCM, Flash Diffusion; FLUX: Hyper-SD, Turbo-Alpha,
  TDD). The work is mapping adapter keys onto the transformer's layers and choosing each
  release's sampler settings.
- Use section 15's two constants wherever a layer reads the prompt. On a transformer the
  text tokens pass through every block, so check first which layers that means.
- Style-adapter controls on these two models, in weights (`s8_other_models.py`).
- FLUX.1-dev does not fit in 24 GB at full precision without offloading.

Code, written on 29 November: `s20_transformers.py`. It ran on 30 November as written,
without a change.

- **Keys.** All six adapter files name their layers by the transformer's own module names,
  so no mapping table is needed. Checked against empty transformers of the right shape:
  every layer is found and its shape matches.
- **Arms per adapter:** no adapter, full, rank 1, one constant per layer and step, one
  constant per layer; and the base model at 28 steps as reference. 100 COCO captions at
  1024 px, saved at 512 px.
- **Settings, from each release's instructions:**

  | Model | Adapter | LoRA scale | Steps | Guidance | Sampler |
  |---|---|---:|---:|---:|---|
  | SD3 Medium | Hyper-SD | 0.125 | 4 | 3.0 | Euler, shift 3 |
  | | PCM | 1 | 4 | 1.2 | Euler on PCM's four time points, shift 3 |
  | | Flash Diffusion | 0.125 | 4 | 0 | Re-noising after every step |
  | FLUX.1-dev | Hyper-SD | 0.125 | 8 | 3.5 | Euler |
  | | Turbo-Alpha | 1 | 8 | 3.5 | Euler |
  | | TDD | 0.125 | 8 | 2.0 | Euler, 256 prompt tokens |

  Flash Diffusion's file is a PEFT adapter with alpha 8 and rank 64, which is the scale
  0.125. Its sampler lives in a fork of diffusers; `FlowMatchLCMScheduler` of the installed
  diffusers takes the same step.
- **Precision.** SD3 Medium runs in float32 without its T5 encoder, as Flash Diffusion's
  release does. FLUX.1-dev runs in bfloat16. Its transformer needs 22 GiB, so it is spread
  over both GPUs, and the prompts are encoded before it is loaded.
- **Not in this first pass:** the two constants of section 15. In SD3 the text tokens have
  their own stream through every block (`add_*_proj`, `ff_context`); in FLUX.1-dev's single
  blocks text and image tokens share the layers, and its T5 prompt has no start token. If
  one constant per layer fails, the split to try is text stream against image stream.
- Turbo-Alpha has 37% of its energy in the top direction per layer, against 85% to 99% for
  the other five, so rank 1 is expected to fail on it.

Output: H1 and H3 in function on a transformer model; section 9 extended.

Outcome (30 November): SD3 Medium took 48 minutes for 16 arms on 100 captions (one copy
per GPU), FLUX.1-dev 2.7 hours on both GPUs. On SD3 Medium rank 1 keeps 98% to 101% of the
gain and one constant per layer 90% to 103%. On FLUX.1-dev the base model at 8 steps is
only 0.4 PickScore points below the adapters, so the test decides nothing; a setting with
fewer steps is needed. As expected, rank 1 loses most on Turbo-Alpha (71% of that small
gain). Results section 17.

### 3. Longer training (C1, C2)

`s10_train_shift.py` trains on 200 captions for 2 epochs with one seed, and the strengths
end 0.2 to 0.8 PickScore points below the public adapters.

- More training captions (`N_TRAIN`), more epochs (`S10_EPOCHS`), 3 seeds (the script
  fixes `torch.manual_seed(0)`).
- The same variants as section 8, each with its learning rate searched: `strength_lr`,
  `random_lr`, `gradient_lr`, `bias_adam`, `bias_row`.
- One strength per block, in place of one per layer.
- Score on more than 100 captions.

Code, written on 29 November: `S10_TRAIN`, `S10_EVAL`, `S10_SEED` and `S10_DECAY=cosine`
in `s10_train_shift.py`, and the variant `strength_block` (9 blocks × 4 steps, 36
numbers). The seed changes the order of the training captions; the learning-rate search
is the same for every seed. Runs evaluated on other than 100 captions write to
`runs/study/quality_long/` and are scored by `s7_score.py --no-fid --long`.

The shared direction is now read from `runs/study/factors_consensus.pt`. Trained strengths
belong to one sign of the direction, and the sign is not fixed by the direction's
definition, so every machine has to use the same file. (The pod rebuilt the direction with
the same sign on all 278 layers.)

The runs queued after step 1, each evaluated on 500 captions:

- Main setting: 2,000 training captions × 4 epochs (32,000 updates, 20 times the pilot),
  cosine decay, for `strength_lr`, `bias_adam`, `strength_block`, `gradient_lr`,
  `bias_row` and `random_lr`, with seeds 0, 1 and 2.
- Two shorter budgets with seed 0, for `strength_lr` and `bias_adam`: 200 captions × 2
  epochs and 500 captions × 4 epochs, to see how the gap moves with training length.

```bash
S10_TRAIN=2000 S10_EPOCHS=4 S10_EVAL=500 S10_DECAY=cosine S10_SEED=0 \
  python scripts/study/s10_train_shift.py strength_lr
python scripts/study/s7_score.py --no-fid --long
```

The queue on the pod starts a job on a GPU when that GPU has 11 GB free and fewer than two
jobs, and puts a failed job back on the list, at most twice.

Question to answer: does the gap to the public adapters close with more training, and do
the 1,112 strengths stay level with the free vector?

Outcome (30 November): 22 of 22 runs succeeded at the first try, in 10.5 hours after 1.2
hours for the teacher images. A run of the main setting takes 75 to 125 minutes with two
on one GPU. The gap does not close: the strengths reach 21.02 at 2,000 captions against
20.99 at 200, and the public adapters score 21.21 to 21.79. The free vector is now 0.08
higher than the strengths. One strength per block reaches 20.10. Results section 8,
"Longer runs".

### 4. Gradients of other losses (B2)

Sections 12 and 13 take the gradient at the base weights for a plain teacher-matching
loss and for LCM's consistency loss. Hyper-SD, Flash Diffusion and DMD2 differ from these
in their adversarial and distribution-matching terms.

- New code on the pattern of `s15_loss_gradient.py`. Both losses need a second network (a
  discriminator, or a model of the student's own outputs), and at the base weights that
  network is untrained, so the first decision is what "the gradient at the start" means
  for them. This is the least defined item; do it last and read the methods' papers first.

Code, written on 29 November: `s21_other_losses.py`. The distribution-matching part ran on
the laptop (400 photos). The laptop ran short of memory during the adversarial part, so that
part ran on the pod. The two definitions below are choices, to be checked against the
methods' papers.

- **Student.** The base model as a one-step denoiser of a noised COCO photo, at one of the
  timesteps 999, 749, 499, 249. Its prediction is noised again to a random timestep before
  either loss sees it, as in DMD2.
- **Distribution matching** in DMD2's form. Training starts the "fake" model as a copy of
  the base model, and the gradient is taken there. The loss's gradient on the student's
  output is then the base model's own guidance term, so the guidance scale of the "real"
  model only weights the images.
- **Adversarial.** The discriminator is a small head on the frozen base UNet's bottleneck
  features, the design DMD2, SDXL-Lightning and Flash Diffusion share. A head is trained to
  tell photo latents from the student's predictions on half of the images, and the student's
  gradient is taken on the other half; then the halves swap. The head is much smaller than
  the methods' own, because it sees a few hundred images, and it stops at the pass where
  its loss on a fifth of its training images, kept aside, is lowest. Without that stop a
  first run reached 100% on its training images and 76% on the other half (86% at timestep
  999, 62% at 249).

Outcome (30 November): the adversarial part took 7 minutes on one GPU. With the stop the
two heads are right on 75% and 84% of their training images and 72% of the other half.
Both gradients agree with the shared direction at about 0.3 (0.33 and 0.30) and with the
plain and consistency gradients at 0.50 to 0.72. Results section 18.

### 5. Small repeats

Cheap on a GPU, listed as open in the results:

- The two constants of section 15 on the two fine-tunes (`s18_finetunes.py`) and on SDXL
  (`s11_sdxl.py`).
- The direction that independent methods share, at 2 and 8 steps (`s13_transfer.py` with
  the step counts of `s16_steps.py`).
- The transfer test of section 11 on more than 100 captions.
- More fine-tunes in section 16, and fine-tunes of SDXL.

Code, written on 29 November and checked on the laptop:

- **`s18_finetunes.py`** has the arm `<host>_const2`, with both constants from the base
  model and its text encoder (`runs/study/constants2.pt`). The model `base` runs the same
  arms on the base model, and the table then takes the base-model side from that run. On
  the laptop this reproduces the images of sections 7, 8, 11 and 15 pixel for pixel. Three
  more fine-tunes: epiCRealism, Openjourney v4 and Counterfeit V2.5 (an anime model).
- **`s11_sdxl.py`** has the arm `<host>_const2` and takes a model: Juggernaut XL v9 or
  Animagine XL 3.1, with the constants fitted on base SDXL. In SDXL too the start token's
  coefficient is far larger than the other tokens' (46 to 70 against 4, mean absolute
  value over the 140 prompt-reading layers).
- **`s19_steps_transfer.py`** (new) runs section 11's leave-one-out adapter at 2 and 8
  steps on four hosts. LCM-LoRA and TCD use one adapter at every step count; PCM and
  Hyper-SD use their release for that step count. The factor is chosen on the development
  prompts at that step count, and the factor chosen at 4 steps is a second arm.
- **`s13_transfer.py`** is unchanged apart from sharing blocks between copies.
- With `WSP_SHARE=1`, copies of any of these commands divide the blocks between them.

Captions on the pod: 500 for the fine-tunes, SDXL and the step counts, 1,000 for the
transfer test, 200 for the fine-tunes of SDXL.

Outcome (30 November): 9.1 hours in all. About 39 minutes per SD 1.5 model at 500 captions
and 32 arms, and about 15 minutes per SDXL fine-tune at 200 captions. The
results are in sections 9, 11, 14 and 16, each under its "at larger scale" heading. One
thing to know when reading them: Openjourney v4's UNet is within 0.2% of the base model in
the layers compared, so it is close to a repeat of the base model.

## The queue on the pod

Each part waits for the one before it. Sessions are `tmux` sessions on the pod; progress
lines go to `/workspace/logs/<part>/progress.log`.

| Order | Session | Script | What | Estimate | Measured |
|---:|---|---|---|---|---|
| 1 | `gen` | `run_scale.sh` | Step 1: images for seeds 0, 1, 2 | 17 hours | 16.6 hours |
| | `lane` | `lane.sh` | Scores each seed when its images are complete, then deletes all but the first 1,000 (seed 0) or 200 images per arm | 4 hours per seed | 6.8, 4.9 and 4.6 hours, beside the next seed's images or the training runs |
| | `sweep` | `sweep.sh` | Fills blocks a dead worker left | | Not needed: no worker died |
| | `prefetch` | `prefetch.sh` | Downloads the two gated models for step 2 ahead of time: SD3 Medium at once, FLUX.1-dev after seed 1 is scored and its images deleted | minutes | minutes |
| 2 | `train` | `train_queue2.sh` | Step 3: 22 training runs, then their scores | 8 to 10 hours | 11.9 hours with the teacher images and the scoring |
| 3 | `step5` | `step5.sh` | Step 5: fine-tunes, SDXL, step counts, transfer | 7 hours | 9.1 hours |
| 4 | `a2` | `a2.sh` | Step 2: SD3 Medium, then FLUX.1-dev; skipped without access to the models | 5 hours | 3.6 hours |
| 5 | `b2` | `b2.sh` | Step 4: the adversarial part of the other losses, and the comparisons | 15 minutes | 7 minutes |

The queue scripts and their logs are kept outside git, in `runs/pod/queue/` and
`runs/pod/logs/` on the laptop.

## What came back from the pod

- **In the repository:** every result table and image sheet, in `results/study/`. The
  larger runs replaced the files of sections 9, 11 and 16 (`s11_sdxl_quality.json`,
  `s13_transfer_quality.json`, `s18_*`) and added to `s10_train.json`; the earlier,
  smaller versions quoted in those sections are in the git history.
- **On the laptop, outside git, under `runs/pod/`:** the per-image scores and CLIP
  embeddings of every arm (`study/quality_features/`, 1.8 GB), the first six images of
  every arm, the trained strengths and vectors, the fitted constants of SD3 and FLUX, and
  the adversarial gradient's directions. `WSP_RUNS_DIR=runs/pod` points a script at them.
  `fig_sheets.py` runs from there. `s7_seeds.py` prints the same PickScore tables from
  there, but without the Inception features it leaves the FID of the fresh captions out of
  the file it writes, so restore `results/study/s7_scale.json` afterwards.
- **Left on the pod's volume:** the other images kept after scoring (1,000 per arm for
  seed 0, 100 or 200 elsewhere), the Inception features behind FID and KID (3.4 GB), and
  the model caches. FID on another subset of the captions needs the Inception features.

## A second run: the December studies

**Outcome.** The run took place from 14 December 20:05 UTC to 19 December 02:23 UTC on
one rented machine with two RTX 4090 cards, one lane per card. All 51 jobs finished: 48
of the plan and the 3 optional ones. Jobs that stopped on an error were put back after a
correction to the code; the corrections are dated entries in the analysis plan's section
"Deviations". The result tables are in `results/study/` and are not written into the
results document yet. The rest of this section is the plan as it was written before the
run.

What came back from it:

- **In the repository:** the result tables, in `results/study/`: 62 new files, and 33
  that replace earlier versions (those are in the git history).
- **On the laptop, outside git, under `runs/pod2/`:** the per-image scores and features
  of every arm, the trained weights and teacher files, the first six images of every arm,
  the logs and the queue as it ran (24 GB).
- **On the author's Google Drive, in the folder `aaa_december_run_2026` (173 GB):** every
  generated image, one tar file per image folder (85 files, 102 GB); the scores and
  features, the COCO photos that were used, the result tables, the logs and the queue
  once more (19 GB); and the 489 files that lie directly in `runs/study` on the machine,
  trained weights, caches and teacher files, in eight tar parts (51 GB). `README.txt`
  there says what is where. Every file was compared with the machine's by checksum.
- **Not kept:** the model downloads, and the caches set aside when a correction to the
  code made them stale.

The laptop ran parts of the paper plan on 5 and 6 December, with 50 to 500 captions and
one seed (results, sections 19 to 29). A second rented machine is to repeat those studies
at larger sizes, to run the ones the laptop did not reach, and to run studies 53 to 59,
written on 10 to 12 December, and the optional studies 60 to 62, written on 13 December.
The laptop's runs stand as
pilots: the same arms on the laptop and on the first rented machine differ by at most
0.003 PickScore points on 500 captions (results, section 30). The run's tests are read
by the [analysis plan](../docs/ANALYSIS_PLAN.md), agreed on 10 December, with its sections
"Added on 12 December 2026" and "Added on 13 December 2026".

The queue is in `runs/pod/queue_dec/`, outside git like the first one. Every job is the
laptop queue's command with the caption counts as variables at its top. There are 49 job
files (13 December): 14 in lane `a`, 11 in lane `b` and 24 waiting.

| File | What it does |
|---|---|
| `pipeline.sh` | On the machine: one command per step (`install`, `check`, `fetch`, `start`, `status`, `waiting`, `approve`, `rules`, `stop`, `resume`; after a yes each, `coco`, `more`, `geneval`, `geneval-eval`, `prompts`, `subjects`); its first lines give the order of a whole run |
| `push.sh` | From the laptop: copies the code, the queue, the fitted constants, the trained vectors, the captions, and the scores of the run at scale. The laptop's December scores are not sent, so those studies are made again on the rented machine. It also records the analysis plan's commit (see "Before it starts"). `DRY=1` prints the commands and sends nothing; `ADAPTERS=1` also sends the adapter files the laptop already has |
| `install.sh` | On the machine: the Python environment of the studies, on the machine's own disk |
| `setup.sh` | On the machine (`pipeline.sh check`): links the scores of the run at scale to where the scripts look for them, and lists what is missing, the hub files among it. It downloads nothing |
| `lane.sh` | Runs the jobs of one lane on one GPU, one at a time. Two lanes, `a` and `b`, for two GPUs; with one GPU, lane `b` after lane `a` |
| `common.sh` | The generate, score and prune loop of the laptop queue; `COPIES=3` lets three copies of a study divide its blocks on one GPU |
| `make_jobs.py` | Writes the job files and checks that every script and mode they name exists |
| `fetch.py` | Lists every file the studies read from Hugging Face, by group, whether it is on the machine and how large it is; `get GROUP` fetches a group once a person has said yes; `prompts` and `subjects` turn two data groups into what studies 45 and 51 read |
| `coco.sh` | On the machine, after a yes: the COCO photos, one zip of 6.2 GB |
| `install_more.sh` | On the machine, after a yes: a second environment for the scorers of study 46 |
| `geneval_setup.sh`, `geneval_eval.sh` | On the machine, after a yes: GenEval with its detector in an environment of its own; then its evaluator for every arm that study 47 laid out, and study 47's table |
| `pull.sh` | From the laptop: brings back results, scores, the first six images of every arm, GenEval's verdicts and the logs, into `runs/pod2/`. `DRY=1` as in `push.sh` |

| Lane | Job | Study and plan item | Captions by default |
|---|---|---|---:|
| a | `01_references` | Study 7's arms, where their images are not on the machine; the others link them | 1,000 |
| a | `02_necessity` | 22 (plan 1.1, first tier): bias alone, adapter without it, controls; a second seed | 1,000; 500 for the second seed |
| a | `03_caption_means` | 40: means from COCO captions (items 10,000 to 10,063), with the bias-alone vector itself taken out as a third arm; the mean per image | 1,000; 500 |
| a | `04_yoso` | 36: the sixth method, its means from COCO items 10,000 to 10,063; its bias against the five methods' biases of job 03 | 500 |
| a | `05_solvers` | 23 (plan 1.2): the base model with guidance and three solvers; its best arms; the guidance curve at 25 steps | 500; 1,000; 200 |
| a | `06_guided` | 39: LCM-LoRA and PCM with guidance 1.5 and 2, means from COCO items 10,000 to 10,063; the bias without guidance is job 03's | 500 |
| a | `07_stepcounts` | 25 (plan 2.6): the bias at 1, 2 and 8 steps, means from COCO items 10,000 to 10,063, the bias of all ranks as a new arm; a quick pass first | 500 (100 for Hyper-SD at 1 step) |
| a | `08_dose` | 32 (plan 1.1, second tier): strengths and other readings of the bias | 200 |
| a | `09_blockshift` | 37: the shift at the block outputs | 500 |
| a | `10_manysteps` | 30 (plan 1.6): constants on top of 25 steps | 200 |
| a | `11_fidelity`, `12_nulls` | 26 (plan 0.7) and 27 (plan 0.5); no image is kept | 200; none |
| a | `13_tone_null` | 54: the base model's images given the adapter images' colour, tone and sharpness, and the reverse; six arms for five methods, made on the CPU from job 01's images; the fixed transforms fitted on COCO items 10,000 to 10,499 | 1,000 |
| a | `14_base_samplers` | 53 (plan 1.2, second part): the base model with the Align Your Steps schedule, guidance on part of the steps and rescaled guidance, at 8 and 16 network evaluations; 29 arms, the best chosen on captions 0 to 199 and read on 200 to 999 | 200; 1,000 |
| b | `01_specificity` | 24 (plan 0.9c, part of 1.5): three style LoRAs in every setting of section 24 | 200 |
| b | `02_factorial` | 28 (plan 1.4; 0.8 was its pilot): separate trained biases for guidance and for fewer steps, as free vectors and as strengths on the shared direction, with a random direction as control | 500; trained on 2,000, 500 and 1,000 |
| b | `03_same_recipe` | 35 (plan 1.10 and 2.7): LoRAs trained with the same recipe (plain, a second seed, centred, teacher without guidance, and two on the two halves of the training captions; none trains on items 10,000 to 10,063), study 22's split on them with means from those items, their weights during training, and what each does to the block means | 500; trained on 2,000 |
| b | `04_fitted` | 34 (plan 2.4): a bias fitted to the adapter's output | 500 |
| b | `05_mean_term` | 31 (plan 0.2): the mean term of the first gradient; no image is kept | none |
| b | `06_sdxl_necessity` | 33 (part of plan 2.5): bias and remainder on SDXL for five adapters, SDXL-Lightning the fifth; means from COCO items 10,000 to 10,063 | 500 |
| b | `07_rereads` | 29, 38 and 41: stored scores read again; 59: each arm's image distance to the full adapter's in DINOv2 and CLIP against the seed-to-seed floor, brightness and high-frequency share | none |
| b | `08_style_lora` | 51 (the rest of plan 1.5): a style LoRA trained on LCM-LoRA's 278 layers at rank 64, on pictures made with study 24's pixel-art LoRA unless others are given; then study 24's split on it | 200; trained on 1,000 pictures |
| b | `09_guidance_time` | 55: the bias against the base model's own guidance, timestep and trajectory responses; corrections outside the layers that do not depend on the prompt, fitted without training; their images beside each bias split into its part along the guidance direction and the rest | 500 |
| b | `10_bias_geometry` | 56: the bias split into the part it shares with the other methods' biases and the rest; turned by 0 to 90 degrees, flipped, or replaced by a style LoRA's bias as controls; the first step's bias alone; study 28's vector split the same way; 74 arms | 500 |
| b | `11_resample` | 57: the adapter's branch output exchanged between the two images of a pair in every layer and step, moved by half the map, or exchanged outside the 32 layers that read the prompt; the same for two style LoRAs on LCM-LoRA | 500; 200 for the style LoRAs |

The lanes run with `HF_HUB_OFFLINE=1`. No job fetches a file by itself: a job that
needs one that is not on the machine stops with an error. The jobs below are written but
lie in a third folder, `jobs_wait/`, which no lane reads. Each waits for something a
person has to give, and is moved into a lane's folder by hand once that is there.

| Job in `jobs_wait/` | Study and plan item | Waits for |
|---|---|---|
| `01_guidance_weights` | 43 (plan 0.3): the adapters that leave guidance outside against their twins, weights only | five small adapter files (`fetch.py get twins`) |
| `02_guidance_outside` | 44 (plan 1.3, SD 1.5): those adapters taken apart, with one bias for both passes and one per pass, means from COCO items 10,000 to 10,063; a quick pass first, then the first 200 captions, then 1,000 | job 01 (the same files) |
| `03_sd3_t5` | 20 with SD3 Medium's T5 encoder (plan 1.9 and the SD3 part of 1.3): three adapters, rank 1 and the constants, the base model at 4 steps with guidance 5 and 7; a constant per pass last; 500 captions, none pruned (job 19 links them) | the half-precision text encoders, 11 GB, of a gated model (`fetch.py get sd3_t5`) and the login |
| `04_more_scores` | 46 (plan 1.8): HPS v2.1, ImageReward, DINOv2 embeddings, colour statistics, brightness and high-frequency share; `MORE=hps,ir,dino,stats` adds them to any job before its images are pruned | two packages and their model files, about 9 GB |
| `05_geneval` | 47 (plan 1.8 and 2.1): GenEval's 553 prompts; 4 seeds for every arm, 8 for the full adapters, their two constants and the bias of all ranks alone (study 45's `bias` mode); pass@k | GenEval's repository, its detector and an environment for its evaluator; job a/03 |
| `06_heldout` | 45 (plan 2.1): the named forms on captions 5,000 to 9,999, a second seed of LCM-LoRA and Hyper-SD, the base model's best arms of studies 23 and 53 at 8 and 16 network evaluations, and the secondary forms (per method the bias of all ranks alone and the adapter without it; study 28's trained vector) | the analysis plan committed and its commit recorded by `push.sh`; the photos of those captions; jobs a/03, a/14, b/02 and b/03; job 08 run first; about 75 GB of free disk until the images are scored |
| `07_weight_map` | 48 (plan 0.4, SD 1.5): two models trained for preference alone against the shared direction, weights only | SPO's LoRA and Diffusion-DPO's UNet, 3.4 GB |
| `08_nonphoto` | 45 on prompts that are not photo captions (plan 2.1): 800 prompts of the HPS v2 benchmark, the first 267, 267 and 266 of its anime, concept-art and paintings files; the same arms, with the secondary forms | a yes to those three files, 0.2 MB (`pipeline.sh prompts` fetches them and writes the prompt file); jobs a/03, a/14, b/02 and b/03 |
| `09_stepcounts_pcm` | 25 for PCM at 2 and 8 steps (the rest of plan 2.6), means from COCO items 10,000 to 10,063, with the bias of all ranks; 1,000 captions | the files of job 01; job a/07 first (the same image folder) |
| `10_sdxl_panel` | 11 as the SDXL panel (plan 2.5): SDXL-Lightning as a fifth host, the base model with guidance at 4 and 30 steps; with `--solvers` six arms of study 23's grid on SDXL, which no rule reads (2 to 3 GPU hours by estimate); 1,000 captions | nothing, if `fetch.py` shows the group `lanes` complete; a long job the lanes do not need |
| `11_sdxl_geneval` | 47 on SDXL for DMD2 and SDXL-Lightning (plan 2.5); 4 seeds, 8 for the full adapters and their two constants | jobs 05 and 10 |
| `12_specificity_other` | 24 for SPO's LoRA and for any LoRA listed in `runs/study/extra_loras.json` (the rest of plan 1.5); 200 captions | job 07; for another LoRA the choice of the file and a yes to it |
| `13_control_gradients` | 49 (plan 1.7, the gradients): three control losses, and three earlier losses again; 1,600 photos | the COCO photos from item 10,000 on |
| `14_consistency_training` | 50 (plan 2.3): a LoRA, a centred LoRA and two kinds of bias trained with LCM's consistency loss, 3,000 updates of 12 photos; the biases' learning rate searched first (1e-4, 3e-4, 1e-3); every variant kept along the way, the biases after 300 and 1,000 updates sampled too; 1,000 captions; 10 to 12 GPU hours by estimate | study 35's outcome, job b/03 (the plan runs it only if that is in favour; lifting the condition is the owner's decision); the COCO photos |
| `15_sd35_weights` | 8 on Stable Diffusion 3.5 Medium (plan 0.4, second half): thirteen LoRAs of three families, weights only | a word on the list of adapters (`scripts/study/sd35_default.json` is a proposal) and their files, about 3 GB |
| `16_sd35` | 20 on Stable Diffusion 3.5 Medium with T5 (plan 1.7's pilot and 2.2): four adapters at their cards' settings, then a constant per pass and the mean difference at the block outputs; 500 captions | the model's licence and the login; the list; about 18 GB |
| `17_subject_loras` | 51, then 24, for two subjects (plan 1.5's panel): LoRAs trained here on LCM-LoRA's 278 layers at rank 64 from the DreamBooth data set's dog (5 photos) and backpack (6 photos), `trained-dog` and `trained-backpack` in study 24; 200 captions | a yes to the 11 photos, 1.7 MB, CC-BY-4.0 (`pipeline.sh subjects` fetches them and writes their folders); job b/01 |
| `18_lora_pool` | 58: agreement among 29 unrelated public LoRAs of SD 1.5, chosen by a fixed rule from the hub's listing of 12 December 2026, as the reference for the few-step adapters; four more few-step groups (SLAM, TLCM, TDM, TLCM for FLUX.1-dev); WaDi's direction and norm statistics. Weights only, apart from a few GPU minutes | a yes to the list, file by file and licence by licence, and to the downloads: 1.66 GB for the pool, 1.65 GB for the four groups, study 8's files where the volume lacks them, 1.98 GB optional (`pipeline.sh fetch lora_pool`) |
| `19_sd3_split` | 20 with `--split` on SD3 Medium with T5: the bias of all ranks, the adapter without it and a random control, means from COCO items 10,000 to 10,031; 300 captions; about 3 GPU hours | job 03 (the model, its text encoders and the reference arms) |
| `20_full_students` | 60 (optional): the mean shift of two fully fine-tuned 4-step SDXL students, the UNets of SDXL-Lightning and DMD2, alone on the base weights and taken out of the student, with a random control; their LoRA twins' rows from study 33; 500 captions; about 2 GPU hours | a yes to two UNet files of 5.14 GB each (DMD2's is non-commercial; `pipeline.sh fetch full_twins`); job b/06 |
| `21_rank_ladder` | 35 at rank 1 and rank 256, the learning rate searched per rank, with study 22's split on each and means from COCO items 10,000 to 10,063; 500 captions | job b/03 and a yes to about 3 GPU hours |
| `22_planted` | 61 (optional): LoRAs of LCM-LoRA's shape distilled from the base model plus a planted constant (LCM-LoRA's bias, or one of its size turned by 90 degrees) and from a teacher whose change has no mean; the split read on each; no image; about 2.5 GPU hours | jobs a/03 and b/02 and a yes to the hours |
| `23_bias_transfer` | 62 (optional): the base model's bias, the adapter without it and the bias read again on DreamShaper 8 and Counterfeit V2.5, with the fine-tunes' own reference arms; 500 captions; about 2.5 GPU hours | job a/03, a yes to the two checkpoints (about 6.4 GB; `pipeline.sh fetch finetunes`) and to the hours |
| `24_text_shift` | 55, one more arm: a constant shift of the 77 by 768 text embedding, trained as study 28's vector is | job b/09 and a yes to about 1.5 GPU hours |

- **Order.** A lane runs its jobs one at a time in name order; with one GPU, lane `b`
  runs after lane `a`. A job that reads another's files comes after it: in lane `a`, 11
  needs 02, 03 and 09, 13 needs 01, and 14 needs 05; in lane `b`, 09 needs a/03 and b/02,
  10 needs a/01, a/03 and b/02, and 11 needs a/01; 10 and 11 use b/08's trained style
  LoRA if it is there. `pipeline.sh approve NUMBER LANE` moves a waiting job to the end
  of a lane. Among the waiting jobs: 01 before 02 and 09; 03 before 19; 05 and 10 before
  11; 07 before 12; 08 before 06, since it is the first use of study 45's code for the
  secondary forms; 06 and 08 after a/14, which chooses study 53's arms; 14 and 21 after
  b/03; 24 after b/09; 20 after b/06; 22 after a/03 and b/02; 23 after a/03.
- **Downloads.** `fetch.py` lists every hub file by group, with its size, and
  `pipeline.sh fetch GROUP` fetches a group after a yes. The groups: `lanes` (every
  adapter and base model of lanes `a` and `b`, SDXL-Lightning's 4-step LoRA among them),
  `twins` (waiting jobs 01, 02 and 09), `preference` (07), `sd3_t5` (03 and 19),
  `sd35_weights` and `sd35` (15 and 16), `prompts` (08, through `pipeline.sh prompts`),
  `subjects` (17, through `pipeline.sh subjects`), `lora_pool` (18: 58 files, 29 of them
  the pool, whose list and licences the owner approves), `lora_pool_optional`,
  `full_twins` (20: two UNet files of 5.14 GB) and `finetunes` (23: DreamShaper 8 and
  Counterfeit V2.5, the files study 18 loaded in November). Not
  from the hub, each after a yes: the COCO photos (`pipeline.sh coco`, 6.2 GB; jobs 06,
  13 and 14), the scorers of study 46 (`pipeline.sh more`) and GenEval
  (`pipeline.sh geneval`).

- **Cost, roughly.** Counted in network evaluations at the first run's measured speed (3.5
  four-step images a second for one copy on one RTX 4090), the two lanes come to about 45
  GPU hours at these counts, a little over a day on two cards. The estimate is rough,
  within a factor of 1.5. Three copies per card made the first run 1.4 times as fast.
  At the laptop's counts the whole queue would be 5 to 8 GPU hours. With the waiting
  jobs the plan's own estimate is 115 to 150 GPU hours, and about 130 to 170 with the
  studies that were added by 9 December. The studies and changes of 10 to 12
  December add, by estimate, about 35 GPU hours (from the first run's speeds, scoring
  included, good to a factor of 1.5): 14.6 for the ones the run must have (remainder
  means 0.5, study 59's readings 0.3, colour null 0.8, base samplers 2.5, held-out bias
  arms 7.5, guidance time 3.0), 7.6 for those it should have (bias geometry 2.8,
  resample 1.5, LoRA pool 0.3, SD3 split 3.0), 4.5 for two optional jobs (rank ladder
  3.0, text shift 1.5), about 4.5 for the changes to existing jobs and about 3.5 for
  GenEval's extra seeds. That puts the two lanes near 56 to 61 GPU hours and the whole
  queue near 165 to 205. The three optional studies of 13 December add about 7 more, all
  in waiting jobs (full students 2, planted teachers 2.5, the bias on fine-tunes 2.5):
  near 170 to 210 for the whole queue. None of these numbers is measured.
- **What was tried, and where.** Everything on Stable Diffusion 1.5 and SDXL was run
  once on the laptop with one or two captions, or on made-up scores where only a table
  changed. The two training loops written last (studies 50 and 51) were run on a small
  stand-in network on the CPU, which found one error in the first; on the real model
  they have not run, so their jobs begin with a quick pass of a few updates that stops
  the job before the long run if something is wrong. Not run anywhere: the scorers of
  study 46 other than the colour statistics, GenEval's evaluator and its setup, SD3
  Medium with T5 and its constant per pass, everything on SD3.5 Medium (its list, file
  lookup, scales and hooks were tried without the model), the two downloads of study
  48 (its arithmetic was checked against study 9's numbers on a stored model), the
  prompt file option of study 11, and the three repeated losses of study 49. The two
  copy scripts were run dry, which showed that as first written they would not have
  connected; that is fixed. A first failure on the machine costs a minute, not a run:
  each of these stops before its first image. The jobs added on 10 to 13 December
  (a/13, a/14, b/09 to b/11, and waiting jobs 18 to 24) have no result. Each
  begins with a quick pass that stops it before the long run if something is wrong, and
  five of them (a/14, b/09, b/10, b/11, wait/19) first draw an image of an earlier study
  again and stop if it does not come back.
- **Choices.** Taken for now, in the scripts as defaults that can be changed before
  their job starts: the trained style LoRA learns from pictures made with the
  pixel-art LoRA (`S51_IMAGES` names other pictures); the SDXL references use guidance
  5; the SD3.5 Medium adapters are those of `sd35_default.json`, where one file has no
  settings on its card and is run at 4 steps without guidance. Decided on 10 December:
  the prompts that are not photo captions are the HPS v2 benchmark's anime, concept-art
  and paintings prompts (800, job wait/08); the subject LoRAs are trained here on the
  DreamBooth data set's dog and backpack (job wait/17); the extra held-out seed is for
  LCM-LoRA and Hyper-SD; and FLUX.1-dev, which one RTX 4090 cannot hold for these tests,
  is covered in this run by its weights only (study 58).
- **Needs a person.** Renting and ending the machine, the SSH key, a Hugging Face login
  and the licences of the gated models, and a yes to every download, with the files and
  sizes that `fetch.py` prints; for study 58 also a yes to its list of 29 LoRAs, file by
  file and licence by licence. Lanes `a` and `b` use no gated model; `jobs_wait/03`,
  `16` and `19` do. Whether jobs 21 and 24 run, and whether job 14's condition on study
  35 is lifted, is the owner's decision.
- **Before it starts.** Commit the analysis plan, then run `push.sh` from the laptop. It
  writes the commit that last changed `docs/ANALYSIS_PLAN.md`, with its date, to
  `runs/study/analysis_plan_commit.txt`, and only when the file on disk is that
  commit's; otherwise it removes the record on both sides. The held-out job (wait/06)
  stops without the record, sets `WSP_HELDOUT=1` only after that check, and study 45
  copies the record into its result. On the machine, with `pipeline.sh`: `install`,
  then `check`, then `fetch` and what it lists, then `start a 0` (and `start b 1` on a
  second GPU).
  The first machine's volume still exists (7 December). It holds the models, the scores
  and 1,000 images per arm of study 7, so job `a/01` finds its images there and the new
  machine has to be in the volume's data center.
- **After the lanes, and after each waiting job.** `pipeline.sh rules` runs
  `s52_rules.py` (study 52). It reads every rule of the analysis plan, its section of 12
  December included, against the result files and prints one table: holds, fails or not
  run, a file below the run's caption count named as a pilot. Then the plan's readings,
  each with the numbers that set it: the three flags that count against the main track,
  the guidance reading, the verb and whether "are" is allowed, and the rows of the paper
  plan's framing table. A flag whose study has not run is undetermined, and the job
  that would run it is named. The script decides nothing; the decision is the author's
  and the advisor's. Study 59 (`s59_readings.py`, in job b/07) is run again by hand
  after the waiting jobs, before the last `pipeline.sh rules`. On the laptop's pilots
  it gives the outcomes of the table in the results document.

## After each step

Update the results and every document that quotes them in the same pass: `docs/RESULTS.md`,
`proposal.md`, `plan-explained.md`, the two READMEs and the literature review's table of
the gap. The results of the second run are read by the
[analysis plan](../docs/ANALYSIS_PLAN.md), whose rules were agreed before it.
