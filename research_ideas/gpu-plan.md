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
results are read against them, and the advisor has still to confirm or change them.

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

## After each step

Update the results and every document that quotes them in the same pass: `docs/RESULTS.md`,
`proposal.md`, `plan-explained.md`, the two READMEs and the literature review's table of
the gap. The decision point in the proposal is 6 December.
