# Studies 63–67 · Paired corrections and storage

**Status** — Implemented and checked offline. A development pilot of every stage ran on
29 December 2026 on real checkpoints: see the
[development results](STUDIES_63_67_RESULTS.md), which also hold the measured CUDA
timings and the record of the run. No human judgments, no reviewed lock and no frozen
confirmation yet. Begin with the [draft protocol](STUDIES_63_67_PROTOCOL.md). The earlier
[analysis plan](ANALYSIS_PLAN.md), paper, figures and results through S62 are
independent of this work.

The question is how much matching a fixed LoRA's input-dependent output to the current recipient changes preference, attribute accuracy and same-stream fidelity. S57 exchanged updates repeatedly. A recipient could influence the donor and receive a changed signal back. S63 runs a live, self-corrected donor alongside the recipient. Only the additive branch output crosses streams. A fixed internal shift can still have input-dependent consequences downstream.

## First commands

For automatic execution on one machine with one, two or four GPUs, see the [Vast.ai runbook](VAST.md). The launcher benchmarks the visible devices before dispatching study work and keeps confirmation separate.

Run from the project root in the existing project Python environment. The plan works with the standard library alone, without a runs directory. Smoke uses the project dependencies on CPU. The following sequence was tested locally with a fresh temporary root. No downloads are needed.

```sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MPLBACKEND=Agg OMP_NUM_THREADS=1
python3 -B -S scripts/study/s63.py plan
python3 -B -S scripts/study/s63.py plan --pairs 8
python3 -B -S scripts/study/s63.py plan --stage s66 --split confirmation
python3 -B -S scripts/study/s63.py diagnostic
python3 -B -S scripts/study/s67_transformers.py plan
python3 -B -S scripts/study/s67_transformers.py plan --donor
.venv/bin/python -B -m pytest -q -p no:cacheprovider

root=$(mktemp -d)
study_cli() { .venv/bin/python -B scripts/study/s63.py "$@" --root "$root" --toy --block 64; }
study_cli smoke
study_cli smoke --stage s65
study_cli select --stage s65
study_cli smoke --stage s66
study_cli smoke --stage knockout
.venv/bin/python -B scripts/study/s67_transformers.py smoke --root "$root"
.venv/bin/python -B scripts/study/s67_transformers.py smoke --root "$root" --donor
.venv/bin/python -B scripts/study/s67_transformers.py smoke --root "$root" --setting matched-stepx
study_cli audit
study_cli analyze --stage s66
study_cli blind
study_cli review
```

Smoke defaults to eight pairs. The S63 smoke has 672 outputs on three host IDs. A single host (`--hosts lcm`) works for S63 and S65 checks but cannot select the shared rule. Synthetic images, labels, energy, scores and shape catalogs exercise plumbing. The toy SVD arm uses the toy base as a placeholder. Separate nonlinear PyTorch tests exercise actual factor truncation, numeric parity and on-disk safetensors. A blank review reports zero ratings. Never cite these outputs as empirical evidence.

## Design and implementation

| Stage | Unit of work | Implementation |
|---|---|---|
| S63 | One saved recipient per case and arm, including each direction separately | [Engine](../scripts/study/s63_engine.py), [runner](../scripts/study/s63_run.py) |
| S64 | Reuse S63 images for recipient scores, attributes, audit and inference | [Manifest](../scripts/study/s64_manifest.py), [scoring guide](S64_SCORING.md), [statistics](../scripts/study/s64_stats.py) |
| S65 | Restore one of three module groups at one of four steps from the mean | [Localization](../scripts/study/s65_localize.py) |
| S66 | Select, export and measure compact masks against controlled alternatives | [Selection](../scripts/study/s66.py), [artifact and benchmark](S66_COMPACT.md) |
| S67 | Independent within-checkpoint live/fixed by full/rank-one experiment | [SD3.5 run guide](S67.md), [entry point](../scripts/study/s67_transformers.py) |

S63 uses SD1.5 in FP32 at 512 × 512, four conditional denoiser calls and no CFG packing. LCM-LoRA and Flash use LCM, Hyper-SD four-step and PCM use trailing DDIM, and TCD uses TCD. Pinned releases, factorization, checkpoint alpha/rank scaling and the base loader follow [adapters.py](../scripts/study/adapters.py). Flash has 128 sites of rank 128. Each other release has 278 sites of rank 64. The mean is Study 40's full-trajectory b64c with separate start and remaining-token means for text K/V. A new private cache recomputes this from the verified COCO val2014 slice [10000,10064). It stores source IDs, model identities, means, residual moments and checksums. Legacy factors or unauthenticated means are never imported.

| Arm | Correction received |
|---|---|
| base | None, same adapter-specific schedule |
| full | Recipient's live branch |
| mean | Fixed per-site, per-step shift |
| reciprocal | Partner with alternate stream, both branches swapped at every site |
| prompt_only | Self-corrected partner with the recipient's random stream |
| noise_only | Self-corrected donor with recipient text and alternate stream |
| both | Self-corrected partner with alternate stream |

The generator owns independent schedulers and CPU generators for each slot, even for matching seeds. The latent and scheduler seeds are explicit. Seed indices map by XOR with one. Each paired batch has the donor or partner first and the recipient last. Both reciprocal directions are drawn afresh. This avoids assumptions about reciprocal reuse. Auxiliary outputs are unscored. `diagnostic` prints the original S57 Hyper-SD bus/food captions and RNG identities outside the manifest. The new red/blue bus is a separate minimal pair.

## Workload forecast

These are **assumptions**, in USD at $0.89 per active GPU-hour for one RTX 4090 24 GB. Single and dual four-step runs use 3 and 5 seconds for SD1.5 and 12 and 22 seconds for SD3.5. Allow 0.35 seconds per scored recipient, 0.35 seconds per detector question, 900 seconds of setup per worker, additional scorer and evaluator setup, calibration, sanity and 10% reserve. Each group of eight pairs generates 20 detector questions per direction, seed, host and arm. All times include the automatic checks for a cold launch. Optional standalone timing, repeated launches, a separate export or benchmark, human work, provider idle time and model downloads cost extra.

The run of 29 December 2026 measured far shorter times on RTX 4090 cards, 0.31 and 0.50
seconds for the SD1.5 single and dual runs and 0.8 to 3.2 seconds for one SD3.5 image:
see [measured timings and cost](STUDIES_63_67_RESULTS.md#measured-timings-and-cost).
The table below still shows the assumptions.

| Phase | Cases | Scored | Independent donors | Calls / sample evaluations | Cold calls | Disk GB | GPU h | USD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| S63–64, 8 pairs | 96 | 672 | 288 | 2,688 / 4,224 | 3,540 | 2.91 | 1.69 | 1.51 |
| S63–64, 64 pairs | 768 | 5,376 | 2,304 | 21,504 / 33,792 | 22,356 | 7.49 | 9.55 | 8.50 |
| S65 | 768 | 9,216 | 0 | 36,864 / 36,864 | 37,764 | 11.24 | 12.87 | 11.45 |
| Optional complementary knockout | 768 | 768 | 0 | 3,072 / 3,072 | 3,972 | 3.00 | 1.73 | 1.54 |
| S66, three development budgets | 768 | 11,520 | 0 | 46,080 / 46,080 | 47,052 | 38.23 | 15.95 | 14.19 |
| S63–64, confirmation | 10,240 | 71,680 | 30,720 | 286,720 / 450,560 | 288,140 | 73.64 | 120.26 | 107.03 |
| S66, confirmation | 10,240 | 51,200 | 0 | 204,800 / 204,800 | 206,340 | 67.42 | 68.50 | 60.96 |
| S67, native | 512 | 2,560 | 0 | 10,240 / 10,240 | 10,560 | 10.50 | 11.09 | 9.87 |
| S67, donor extension | 64 | 64 | 64 | 256 / 512 | 576 | 8.06 | 1.16 | 1.03 |

Calls count four steps per image in the experimental grid. A dual call counts two sample evaluations. S63 also has one additional reciprocal partner trajectory per case. Cold calls add calibration and preflight. The JSON plan includes cold sample counts, setup, stage estimates, detector queries, assumptions and ideal elapsed time. Disk excludes model checkpoints, includes estimated PNGs, records, staging links and allowances for artifacts. Provide space for file count, caches and transient files too. Each extra card adds setup. The cold plan budgets for a full calibration per worker even when a shared cache can be reused. Detector blocks are planned in waves of up to four concurrent processes. Ideal elapsed time divides total GPU hours by active cards. Barriers, idle cards, filesystem traffic and uneven runtime can make it longer.

**The default cold pilot exceeds $5.** First time a sanity sample and replan, or choose eight pairs as a separate small development run. Never pool overlapping pilot prefixes from different roots. A small pilot has little precision. Before a larger run, count all spending against the original allowance. A fresh root does not carry over the old ledger automatically.

## Real SD1.5 pilot

These commands are for a CUDA machine with the project and study dependencies already installed. They were not run on real weights in the coding session.
The pilot of 29 December 2026 ran the same stages through the [launcher](VAST.md); its
record is in the [development results](STUDIES_63_67_RESULTS.md#record-of-the-run).
Use a single visible 4090. Pre-provision the exact SD1.5 base, selected adapters, PickScore and DINOv2 snapshots in the local Hugging Face cache, COCO val2014 captions, and GenEval in its own environment. The default captions path is `$WSP_RUNS_DIR/study/coco/annotations/captions_val2014.json`, normally under `runs/`. Pass `--captions /absolute/path/captions_val2014.json` if needed. The output `--root` is independent. Forbid downloads during a run by setting the offline flags.

```sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MPLBACKEND=Agg WSP_DEVICE=cuda
unset WSP_HELDOUT
out=runs/paired-development
study63() { .venv/bin/python -B scripts/study/s63.py "$@" --root "$out"; }
study63 plan --pairs 8
study63 manifest --pairs 8
study63 timing --repeats 3
timed="$out/s63-67/real/pilot/s63/timings.json"
study63 plan --pairs 8 --timings "$timed"
```

Use `--pairs 64` instead in all three design commands for the standard pilot. Pair counts must be positive multiples of eight within the inventory (200 pilot and 400 confirmation). Use `--seeds 2` or `--seeds 4`. Specify a comma-separated `--hosts lcm,hyper4,flash` at manifest creation. The immutable manifest supplies the dimensions in later commands. The default plan command describes a new default grid, so repeat custom dimensions when replanning.

`timing` runs preflight and one warm-up per arm on disjoint sanity inputs, synchronizes CUDA, includes sampling hooks and decoding, and times scoring separately. New single/dual and score assumptions are 1.2 times the slowest observed values. Read `remaining_usd` and `fits_remaining`. Setup, retries and external GenEval costs still use assumptions. Check the detector separately on the same machine. Override seconds with `--single`, `--dual`, `--score`, `--query`, `--setup`, reserve fraction with `--retry` and price with `--rate`. A standalone `study63 sanity` repeats the setup and checks, so it is optional.

Every real engine setup checks merged against unmerged full, an identity donor, a standalone donor, a recorded donor replay and recipient-to-donor isolation at all four steps. It rejects an undetectable recipient response to a changed donor. Per-step prediction and latent relative L2 errors must be at most 0.03, decoded RGB MAE at most 2/255. Changing only the recipient at fixed batch layout must leave donor errors within 0.00001 and 0.05/255. S65 and S66 verify mask extremes. S66 additionally compares the selected model before and after serialization. Investigate failures before continuing.

After the timing check, with adequate remaining allowance, generate and score the pilot. All commands reuse the same root.

```sh
study63 pilot --timings "$timed"
study63 score --timings "$timed"
study63 audit
study63 analyze
```

`audit` verifies images and PickScore/DINO receipts. Check for `complete: true`. The first analysis is preliminary until detector labels are present. Set the following paths to the local GenEval installation. See [scoring and blind review](S64_SCORING.md) for evaluator details, the manual export/import bridge and response labels.

```sh
geneval_script=/path/to/geneval/evaluation/evaluate_images.py
geneval_weights=/path/to/detector
geneval_python=/path/to/geneval-env/bin/python
paired_eval() {
    study63 "$@" --evaluator "$geneval_script" --weights "$geneval_weights" \
        --detector-python "$geneval_python"
}
paired_eval detect
paired_eval import-detector
paired_eval analyze
paired_eval blind
# After independent ratings are filled in
paired_eval review
```

A missing object and a failed scorer are distinct. Keep the full denominator. Resolve missing or invalid evaluator records under the identical configuration. Review `analysis/report.json` for pair requirements, uncertainty and per-release behavior before deciding how to proceed.

## Localization, selection and deployment

S65 and S66 use the S63 reference cases. Set `S65_USD`, `S66_USD` and optional `KNOCKOUT_USD` to separately authorized workload allowances. Reuse the preceding functions. Model, stage, split, root and detector inputs must agree. Each stage defaults to a $5 guard.

```sh
study63 plan --stage s65 --pairs 8 --usd "$S65_USD"
study63 restore --stage s65 --usd "$S65_USD"
study63 score --stage s65 --usd "$S65_USD"
paired_eval detect --stage s65 --usd "$S65_USD"
paired_eval analyze --stage s65
paired_eval select --stage s65 --budgets .25,.50,.75 --budget .50

study63 plan --stage s66 --pairs 8 --usd "$S66_USD"
study63 export --stage s66 --usd "$S66_USD"
study63 hybrid --stage s66 --usd "$S66_USD"
study63 score --stage s66 --usd "$S66_USD"
paired_eval detect --stage s66 --usd "$S66_USD"
paired_eval analyze --stage s66
```

The explicit export is optional. `hybrid` also creates missing artifacts. Review `routing/<host>/layers.json` for the exact map, including empty cells, and `storage.json` for the full inventory. Selection requires all three development releases and complete semantic results. It writes a single immutable `rule.json`. The locked rule optimizes predicted summed recovery under a byte cap, pricing shared weights once. It uses development estimates for all releases and each release's own tensor dimensions. A chosen all-off mask, duplicated random masks, poor predictor or negative recovery are valid findings. Report byte mismatches alongside the paired comparisons. If even rank one cannot fit, the baseline stops with the minimum required size.

Optional operations have additional cost. Benchmarking on a fresh single-device process measures merged full, unmerged full, mean and compact hybrid at batch one with two warm-ups and five measured repeats. It excludes donor passes. See [compact loading and timing](S66_COMPACT.md). Complementary knockout fixes the selected cells at their means with the other cells live.

```sh
study63 benchmark --stage s66 --repeats 5 --usd "$S66_USD"
study63 restore --stage knockout --usd "$KNOCKOUT_USD"
study63 score --stage knockout --usd "$KNOCKOUT_USD"
paired_eval detect --stage knockout --usd "$KNOCKOUT_USD"
paired_eval analyze --stage knockout
```

## Separate confirmation launch

Stop and review the pilot, precision calculation, transfer algorithm and amendments first. Set `amendments` to a nonempty reviewed file with dated changes and rationale or an explicit statement of no changes. No prepared lock ships with the code. Create the fresh manifest only when the sample size is chosen. The exact program, protocol, version pins, development data and detector hashes have to match. The commands below illustrate the default, with the same root and shell functions. They are deliberately separate from the pilot.

```sh
study63 plan --split confirmation
study63 plan --split confirmation --stage s66
study63 manifest --split confirmation --pairs 256 --seeds 4
paired_eval freeze --split confirmation --reviewed --amendments "$amendments"
```

Archive the printed digest and reviewed inputs. Set `lock_digest` to that digest. Set `S63_CONFIRM_USD` and `S66_CONFIRM_USD` to reviewed, separate ceilings. Launch each phase explicitly. Running a plan, creating a manifest or freezing it runs no models.

```sh
locked_study() {
    paired_eval "$@" --split confirmation --amendments "$amendments" --lock "$lock_digest"
}
locked_study confirm --usd "$S63_CONFIRM_USD"
locked_study score --usd "$S63_CONFIRM_USD"
locked_study detect --usd "$S63_CONFIRM_USD"
locked_study audit
locked_study analyze
locked_study blind
# Run review after human ratings, then report coverage and disagreements
locked_study review

locked_study confirm --stage s66 --usd "$S66_CONFIRM_USD"
locked_study score --stage s66 --usd "$S66_CONFIRM_USD"
locked_study detect --stage s66 --usd "$S66_CONFIRM_USD"
locked_study audit --stage s66
locked_study analyze --stage s66
```

S66 confirmation adds five arms at one frozen fraction. It reuses S63 base, mean and full. Never select on confirmation images, including TCD and PCM. Those releases were studied earlier and are held out only from mask selection. Treat [S67](S67.md) as a separate development workload with its own native, matched-setting and donor timing commands.

## Recovery, ledger and outputs

- For automatic assignment, restart and benchmarking, use the [multi-GPU launcher](VAST.md). The low-level study commands accept `--cards 1`, `--cards 2` or `--cards 4`. Share one POSIX volume with working file locks and hard links. The low-level `--rate` is USD per **GPU-hour**. For a four-card machine billed at $1.266 per hour, use `--rate 0.3165` on every worker. Check `machine_usd_per_hour` in the plan. The workload ledger charges active work. Rental charges can include all four GPUs even when some are idle.
- Each worker owns complete prompt pairs, including every stream, direction, release and arm. For zero-based pair number i, its shard is `(i + i // 8) % cards`. The offset rotates the eight task positions across workers. With four cards, every 32 consecutive pairs starting at a block boundary give each worker four color, two count, one spatial and one unrelated pair. Overlapping producer processes are rejected even if they use different card counts.
- When running manually, set `WSP_DEVICE=cuda` and pin each timing, generation and score worker to one visible card. For example, run `CUDA_VISIBLE_DEVICES=2 study63 timing --cards 4 --shard 2 --rate 0.3165` on worker 2 alongside the analogous workers 0, 1 and 3. The worker probes write separate `timings-shard-K.json` files. The launcher validates the full set of timings and uses the slowest observed rates. Generation commands include `pilot`, `restore`, `hybrid`, `confirm` and S67 `generate`. Finish all generation shards before scoring, then finish all score shards before detection.
- Run `detect` **once** with all cards visible. An example is `CUDA_VISIBLE_DEVICES=0,1,2,3 paired_eval detect --cards 4 --rate 0.3165 --detector-retries 1`. The coordinator dynamically distributes whole groups of image predicates and merges verified outputs in deterministic order. Reuse the same block size and card count when recovering detector work. Run audit, analysis, mask selection, export and the separate deployment benchmark once each. Use the default single process for selection, export and deployment timing.
- The [workload ledger](../scripts/study/s63_plan.py) reserves estimated block cost before work and records actual elapsed time, PID, cards, shard, rate, retry fraction, successes and failures. S63 timing, generation, scoring and detector share the same pilot ledger. S65, knockout and S66 have separate ledgers per split. S67 has its own shared envelope. Use identical prices and allowances across processes. A rejected block leaves completed receipts intact. A crashed process leaves its reservation charged conservatively. Reconcile orphaned reservations with job records before considering any change. Avoid deleting ledgers.
- The default pilot grid is checked before loading weights. A deliberately limited run can use `--block 16 --max-blocks 1` for generation or scoring. This requests a partial workload. Repeat without the limit to resume eligible records. Repeated setups still count. `--batch` controls scoring, while `--queries` bounds the separate evaluator. Neither command promises completion at a guessed price. Actual runtime can exceed a reservation. **A local process cannot stop the provider's bill while a pod remains allocated.** Monitor deployment, idle time, disk and charges independently. These scripts manage no infrastructure.
- SD1.5 outputs live under `<root>/s63-67/{synthetic,real}/<split>/<stage>/`. Each run has immutable configuration, per-host identity and per-case PNG, receipt and score files. Caches bind the code, protocol, sampler, scaling, calibration, scorer revisions, complete recipient and donor design, direction, step mask and reference hashes. Stale or corrupt receipts are errors. Use a separate root for incompatible revisions. Keep the source checkout unchanged throughout a run.
- Rerun `analyze` with the original stage, detector and lock options to regenerate tables and plots from records. Use only the matching `analysis/complete.json` and `binding.json` with a successful current audit for reporting. A preliminary directory has no semantic inference. S63 writes `report.json`, `arm_means.csv`, `contrasts.csv`, `semantic_rates.csv`, `reciprocal.png`, `semantic_rates.png` and `color_hits.png`. Each example sheet uses the lexicographically first pair per task at direction zero and stream zero, with IDs in `examples.json`. The blind sample is independent.
- S65 and S66 write `summary.json` and `estimates.csv`. S65 includes rank errors and `heatmap.png`. S66 includes `paired_controls.csv` and `storage.png`. Review S66 output sizes and any duplicate controls before interpreting a comparison. The deployable artifacts are in `exports/<host>/`. Development uses zero-based budget indices in the given order. Confirmation always uses index zero for its only fraction.
- This design identifies changes induced by a correction-routing intervention in these systems. It cannot by itself identify a unique feedback mechanism, demonstrate human preference, guarantee real-time speedups, establish similarity from an unresolved difference or generalize to a population of checkpoints.

