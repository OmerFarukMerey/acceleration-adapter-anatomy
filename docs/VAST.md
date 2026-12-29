# Run Studies 63–67 on a four-GPU machine

Use [scripts/vast.sh](../scripts/vast.sh) in the checkout on an **already allocated Linux host**. Run one launcher per study root. The launcher starts local processes only. It cannot rent, stop or release the machine. **Check the provider's meter and stop the instance yourself when finished or blocked.**

The defaults assume four RTX 4090s and the quoted **$1.266 per hour for the entire box**, plus separate bandwidth charges. Verify the current rate on the instance. Set `--hourly` on every command if the machine price changes. The direct Python study CLIs instead take the per-card rate, which is $0.3165 for this offer.

## Check the checkout locally

```bash
scripts/vast.sh plan
scripts/vast.sh smoke --root "$(mktemp -d)"
```

The plan needs only Python 3.10+ and the checkout. The smoke uses four concurrent CPU workers with project dependencies. It exercises the pilot, restoration, selection, hybrid, knockout, SD3.5 native and donor stages on eight synthetic pairs. The smoke uses toy labels. The parallel evaluator tests in [test_s64_metrics.py](../tests/test_s64_metrics.py) launch independent CPU stand-ins for GenEval. Neither test measures GPU performance.

## Prepare the host once

- Keep the same source tree and Python environments across retries. Install the project with its study dependencies and a CUDA-enabled PyTorch build. Use a persistent POSIX volume with locks, hard links, symbolic links, sufficient free space and inodes for the run directory.
- Stage the exact local SD1.5 and adapter snapshots, PickScore, DINOv2 and COCO val2014 captions from the [study guide](STUDIES_63_67.md). Keep TCD and PCM ready for confirmation. Set `HF_HOME` if using a nondefault cache. The launcher enables Hugging Face offline mode.
- Stage the [GenEval environment](S64_SCORING.md) including the evaluator, config, Mask2Former checkpoint, color classifier and auxiliary assets. The separate Python must be able to run its evaluator on each CUDA device. External scripts may have their own cache requirements. Keep a record of that environment.
- Prepare authorized [SD3.5 assets and effective configuration](S67.md) only for S67. Each model must fit on a single device. Four 24 GB devices do not provide a single 96 GB allocation.

Run from the repository root. Substitute the actual absolute paths on the machine. Keep any existing CUDA device restrictions. Without `CUDA_VISIBLE_DEVICES` the launcher selects devices 0 through 3. With it, the first four distinct visible identifiers are used in their listed order. For a smaller machine use `--cards 1` or `--cards 2` and its actual whole-machine price.

```bash
export VAST_STUDY_ROOT=/workspace/paired
export STUDY_PYTHON="$PWD/.venv/bin/python"
export GENEVAL_PYTHON=/workspace/geneval-env/bin/python
export GENEVAL_SCRIPT=/workspace/GenEval/evaluation/evaluate_images.py
export GENEVAL_WEIGHTS=/workspace/geneval-weights
export COCO_CAPTIONS=/workspace/coco/annotations/captions_val2014.json
unset WSP_HELDOUT
```

## Benchmark first

```bash
scripts/vast.sh benchmark
```

This is also the default when no action is given. It creates the pilot manifest, checks the visible CUDA device count, UUIDs, arithmetic and at least 22 GiB per card, then runs the real model checks on reserved sanity prompts. It exercises branch parity and donor invariance, calibration, warmed and synchronized sampling across all seven arms, and separate PickScore and DINOv2 batches. Four GenEval processes run a short grid and a longer repeated grid of the disposable images. No pilot or confirmation images are scored as study observations by this command.

Inspect the printed device list, `measured_families`, `profiles`, `cold_pilot_usd` and `cold_pilot_fits`. Check `$VAST_STUDY_ROOT/coordinator/real/forecast.json` and the corresponding `probes/*/*/*/` directory. The latter contains `benchmark.json`, `timings.json` with worker samples and `genEval.json` with per-device counts and times. A failed or incomplete probe blocks generation. Reuse requires a verified matching profile and model records. Pass `--refresh` to remeasure after a performance change. Changed code, models or study settings may require a fresh root.

The price forecast uses the slowest warmed per-item measurements with a 20% allowance. The detector uses the largest incremental seconds per predicate from the two trials with the same allowance and a floor of 0.35 seconds. Initialization, retries and unmeasured families retain planning assumptions. S63 timings approximate S65, S66 and confirmation, including the two transfer hosts. S67 native, matched and donor each benchmark independently at the start of their own command. An SD1.5 probe cannot establish SD3.5 throughput. Read `measured_families` before interpreting a total.

## One-command runs

```bash
scripts/vast.sh pilot
```

This runs the benchmark automatically if needed, then S63 generation, S64 scoring, completeness checks, parallel GenEval, analysis and blinded export. A normal pilot uses 64 pairs, two streams and three adapters for 5,376 outputs. For a smaller initial run use `scripts/vast.sh pilot --pairs 8 --root /workspace/paired-small`. Use the same design arguments for later commands on that root. Keep a different root for a different manifest.

Set `TOTAL_USD` to a **cumulative** allowance you have chosen after reviewing the forecast. These commands are alternatives for different stages. Run only the desired command. `development` includes the pilot and can resume its completed work. `restore` and `hybrid` run the later parts individually.

```bash
scripts/vast.sh development --usd "$TOTAL_USD"
scripts/vast.sh restore --usd "$TOTAL_USD"
scripts/vast.sh hybrid --usd "$TOTAL_USD"
scripts/vast.sh knockout --usd "$TOTAL_USD"
```

S65 selects the shared rule after verified S63 results. S66 exports and evaluates the compact artifacts. Knockout requires the selected rule. The [optional deployment benchmark](S66_COMPACT.md) measures a different workload and remains separate. Review the [blinded sample](S64_SCORING.md) independently. The software cannot supply human ratings.

For S67, run the native setting before the donor extension. The matched setting is a separate sensitivity analysis. Pass `--sd35 /absolute/path/sd35.json` consistently if overriding the effective configuration.

```bash
scripts/vast.sh s67 --usd "$TOTAL_USD"
scripts/vast.sh s67-donor --usd "$TOTAL_USD"
scripts/vast.sh s67-matched --usd "$TOTAL_USD"
```

### Confirmation requires an explicit lock

No development command launches confirmation. Review the [protocol](STUDIES_63_67_PROTOCOL.md), pilot precision, mask selection and amendments before choosing the confirmation size. Set `amendments` to the path of a nonempty reviewed file. The following uses the default 256 fresh pairs and four streams.

```bash
"$STUDY_PYTHON" scripts/study/s63.py manifest --split confirmation --root "$VAST_STUDY_ROOT"
"$STUDY_PYTHON" scripts/study/s63.py freeze --reviewed --split confirmation \
    --root "$VAST_STUDY_ROOT" --amendments "$amendments" \
    --evaluator "$GENEVAL_SCRIPT" --weights "$GENEVAL_WEIGHTS"
```

Archive the returned digest as `lock_digest` with the reviewed inputs. The following command validates it and runs S63/S64 confirmation followed by S66 transfer on the same locked cases. It will not accept toy outputs.

```bash
scripts/vast.sh confirm --lock "$lock_digest" --amendments "$amendments" --usd "$TOTAL_USD"
```

## Distribution and recovery

1. A single coordinator pins generation and scoring workers to distinct devices. A deterministic assignment rotates task positions across blocks of eight pairs, keeping both directions, seeds, releases and arms of each pair together. It waits for all workers before starting the next stage.
2. The GenEval coordinator assigns intact image predicate groups to a queue of bounded blocks. Each device starts with a block when enough images are available. Available devices then pull remaining blocks. Results merge in canonical order only after all bindings and checksums validate.
3. Each failed generation or scoring shard gets one retry by default, preferably on a different free card. Completed records are reused. GenEval retries failed blocks separately. `--retries 0` disables retries. Invalid inputs, worker timing failures and budget refusals stop the run. An optional `--timeout` applies in seconds to each child process, including long-running whole shards.
4. After interruption, check `$VAST_STUDY_ROOT/coordinator/real/events.jsonl` and `logs/`. Ensure the previous workers have stopped. Rerun the same command with the same volume, paths, card count, `--queries`, batch, software and design. No manual shard choice is needed. Failed receipts cannot count as complete. A hard crash may leave a conservative open ledger reservation. Reconcile against recorded jobs before changing any ledger.
5. A GPU or host loss can require a new benchmark. Recovery depends on the run files surviving. The launcher does not back them up or provision a replacement. Use a persistent volume or external backup. An interrupted SSH session can stop foreground work.

Real stage files reside under `s63-67/real/<split>/<stage>/` and `s67/real/<setting>/<stage>/` within the root. Inspect `analysis/complete.json` and current audits before using any report. Synthetic data stay under separate `synthetic` directories.

## Cost controls

With the default parameters, the unmeasured plan estimates the following. Elapsed hours assume balanced work on four devices. These are workload estimates, with no claim of measured speedup.

| Stage | Scored outputs | Ideal hours | Machine USD |
|---|---:|---:|---:|
| S63/S64 pilot | 5,376 | 2.79 | 3.54 |
| S65 | 9,216 | 3.76 | 4.76 |
| S66 development | 11,520 | 4.52 | 5.72 |
| Optional knockout | 768 | 0.99 | 1.25 |
| S63/S64 confirmation | 71,680 | 30.57 | 38.71 |
| S66 confirmation | 51,200 | 17.83 | 22.57 |
| S67 native | 2,560 | 3.29 | 4.16 |
| S67 donor | 64 | 0.81 | 1.03 |
| S67 matched | 2,560 | 3.29 | 4.16 |

Summing the unrounded plans gives **67.85 ideal hours and $85.90**. The summed disk allowance is about 352 GB before checkpoints, environments, probe data and backups. Additional benchmarks, uneven load, serial analysis, transfers, storage, downtime and retries can increase the bill. Check actual free space and available inodes before each major phase.

The first real run on this kind of machine (29 December 2026: the pilot, S65, S66, the
knockout and the three S67 stages, no confirmation) took 3 h 8 min of supervised work and
$4.01 on the meter at $1.28 per hour. The measured seconds per image were far below the
assumptions of the table. See
[measured timings and cost](STUDIES_63_67_RESULTS.md#measured-timings-and-cost).

`--usd` defaults to $5 across commands under the same root. The coordinator estimates whole-machine spend during supervised work, including idle devices, records it in `coordinator/real/wall.json` and stops local workers at the time allowance. It checks cold stage cost and disk demand before dispatch. Individual study ledgers independently reserve forecast work per block. S63 pilot work including its timing is capped at $5 even when later stages have a larger allowance. S67 stages share their own study ledger. Changing roots resets local accounting. The meter cannot see charges between commands, after a crash, in another root, or from other processes. It cannot enforce a provider billing limit.
