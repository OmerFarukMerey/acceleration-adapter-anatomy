# S64 scoring and review

S64 measures how changing a donor affects the recipient images generated in S63. Read the [prospective protocol](STUDIES_63_67_PROTOCOL.md) for the hypotheses and [study runner](../scripts/study/s63_run.py) for the run and lock checks. A successful synthetic smoke test exercises the pipeline only. Its scores and labels are artificial.

## Run the pilot scorers

Start from the repository root after the real pilot has generated every image. Use the same run root, split, timing assumptions and cost limit as generation. For a sharded run, finish `score` on each shard with the matching `--cards` and `--shard` options. Run the remaining commands once on the complete set.

```sh
python scripts/study/s63.py score --split pilot
python scripts/study/s63.py audit --split pilot
python scripts/study/s63.py analyze --split pilot
```

Before detector results exist, `analyze` saves a descriptive report in `runs/s63-67/real/pilot/s63/preliminary/`. The run root changes with `--root` or `WSP_RUNS_DIR`. The `audit` command checks file completion. Human review uses `blind` and `review` below.

The real scorer requires CUDA and the exact snapshots pinned in [s64_metrics.py](../scripts/study/s64_metrics.py). It loads one reusable scorer per process. PickScore v1 uses the recipient caption, the S45 processor, normalized features and the model's learned logit scale. Scoring stops if the caption would exceed 77 tokens. DINOv2-large uses the S46 pooled feature. The same-stream distance is one minus cosine similarity to the full-adapter image for that recipient. Diversity averages the same distance over all unordered pairs of streams for each prompt, arm and release. The two directions of a pair are separate prompts. Neither metric uses an auxiliary donor as a reference. No substitute score is used when a scorer fails.

## Run GenEval in its own environment

Use the original GenEval checkout, its working detector environment including the color classifier, and a local Mask2Former checkpoint directory. The repository environment alone does not install this evaluator. Supply the path to `evaluation/evaluate_images.py`, the directory containing the checkpoint, and the Python executable in the detector environment. The original [S47 evaluation record](../results/study/s47_geneval.json) gives these reference SHA-256 values.

| File | SHA-256 |
| --- | --- |
| `evaluation/evaluate_images.py` | `c0fdeb8315f7d3ed72b56f466652afba5216f854109c6eeea339f9982474ea46` |
| `mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco.pth` | `743b7d99015f1224c6d57fd4b14d04b15cc8ec72ae7ee7831e7c71d8873b7a54` |

S64 records the supplied script and all `.pth`, `.pt`, `.pkl`, `.safetensors` and `.bin` files below the supplied weights directory. It checks them on import and in the confirmation lock. It does not force the S47 hashes or fingerprint every external dependency. Archive the detector environment, auxiliary model versions and configuration alongside the run. Ensure the evaluator can find its config and color-classification assets before reserving GPU time.

The following shell function passes the same detector settings to every pilot command. Replace the three paths with absolute paths on the machine running GenEval.

```sh
geneval_script=/path/to/geneval/evaluation/evaluate_images.py
geneval_weights=/path/to/detector
geneval_python=/path/to/geneval-env/bin/python
run_s64_pilot() {
    python scripts/study/s63.py "$@" --split pilot \
        --evaluator "$geneval_script" --weights "$geneval_weights" \
        --detector-python "$geneval_python"
}
run_s64_pilot export-detector
run_s64_pilot detect --queries 4096
run_s64_pilot import-detector
run_s64_pilot analyze
```

For a locked confirmation, use `--split confirmation`, the original `--lock` digest, the reviewed `--amendments` file and the frozen detector paths for **every** command, including `score`. Confirmation requires complete labels. This page does not authorize starting that run.

The pilot directory contains `detector/input/00000/metadata.jsonl` and `samples/*.png` symlinks in each numbered folder. Keep the image files accessible. Each GenEval question contains the original recipient caption and an extra `s64_binding` field tying the verdict to the input identities, images and detector. The evaluator must echo its metadata, including that field. This is a custom test set using GenEval predicates. It does not estimate the original 553-prompt benchmark score.

The `detect` wrapper uses the S47 command form below on each block. It records the block charge, log, raw output, checksum and timing. Running the underlying command directly bypasses the cost ledger.

```sh
"$geneval_python" "$geneval_script" "$block_input" --outfile "$block_results" --model-path "$geneval_weights"
```

### Parallel detection and restart

The [Vast.ai launcher](../scripts/study/vast.py) coordinates detection after all generation and scoring workers finish. For a manual run, choose the following command **in place of the single-card detect step** above. Run it once on the shared POSIX volume, with access to every requested GPU. The example assumes the visible GPU identifiers are 0–3. Preserve any device restrictions assigned by your machine administrator.

```sh
CUDA_VISIBLE_DEVICES=0,1,2,3 run_s64_pilot detect --cards 4 --queries 4096 --detector-retries 1
run_s64_pilot import-detector
run_s64_pilot analyze
```

One coordinator starts at most one GenEval process per card and sets the child's `CUDA_VISIBLE_DEVICES` to its assigned identifier. Each child sees a single GPU. Omit `--shard` for this command. The same scheduling applies to S65, S66 and S67. For other rates and per-stage allowances, pass the same `--rate` per GPU-hour and `--usd` as for generation. Keep using the launcher if it is tracking whole-machine costs.

`--queries` caps predicates per subprocess and must be at least four. Each recipient's questions stay together. The multi-card planner rounds up to complete waves of blocks, with one block per GPU in the first wave whenever there are at least as many eligible images as devices. Available workers then claim queued blocks. A 13,440-query pilot at the default limit on four cards uses four blocks. The corresponding 179,200-query confirmation uses 44. Startup and processing time contribute to each reservation.

Each attempt gets a separate directory in `detector/blocks/` with its input symlinks, log and raw output. A nonzero evaluator exit or incomplete block can be retried up to `--detector-retries` additional times per block per invocation, default zero. Every retry requests a fresh budget reservation. A refused reservation stops dispatch. On interruption, rerun the same command with the same card count, query limit, Python executable, evaluator and weights. A directory lock prevents concurrent coordinators, including while orphaned evaluator processes are still active. Verified completed blocks are reused. Preserve failed outputs for diagnosis.

The coordinator validates block membership, metadata, boolean verdicts and detection details before checkpointing. It merges in deterministic image and predicate order, replacing temporary attempt paths in the merged verdicts with stable paths relative to the detector directory. `detector/complete.json` binds the merged checksum to the manifest. Its `timings` list gives the successful attempt's block number, device, shard, predicates and seconds including process startup and validation. The top-level `seconds` sums those block durations. Concurrent elapsed time will differ. The workload ledger also accounts for failed attempts. An interrupted merge can be rebuilt by rerunning detection.

Import checks filenames, metadata, booleans, required detections and image bindings. Missing queries in manual imports go to `detector/failures.json` and block inference. Managed runs require the complete merge receipt. Duplicate or stale verdicts cause an error. Avoid combining outputs from different runs.

| Task | Predicates per image | Decision |
| --- | ---: | --- |
| Color | 3 | Test recipient, donor and preassigned foil colors on the same object. |
| Count | 2 | Test exact recipient and donor counts by requiring at least *n* and excluding *n* + 1. |
| Spatial | 4 | Test the object's left, right, above and below relations to the reference object. |
| Unrelated | 0 | Keep these images for PickScore and DINOv2. They have no semantic label. |

The default pilot has 5,376 images, 4,704 eligible for 13,440 predicates. The planned confirmation has 71,680 images, 62,720 eligible for 179,200 predicates. Repeated evaluation and program startup both cost time. Check estimated cost and measured throughput before launch.

The detector's labels are not bit-reproducible. On 29 December 2026 two passes over
byte-identical images differed in one of 5,376 labels in S63 and in two of 9,216 in S65
([record of the run](STUDIES_63_67_RESULTS.md#record-of-the-run)). Read a rate from
GenEval as reproducible to about one image.

Each compatible image is classified as `target`, `donor`, `other`, `ambiguous` or `missing`. A foil hit is an `other` with `foil_hit=true`. Multiple positive predicates or an unresolved spatial relation are ambiguous. An undetected required object is missing. With objects present, a color or count matching neither candidate belongs to other. A missing or ambiguous detection contributes zero recipient and donor hits. Every image remains in its denominator, including unsuccessful full-adapter images. Detection errors can reflect occlusion, color ambiguity or object-class errors. A failed model call or incomplete verdict is a technical failure, never a semantic miss.

## Blind review

```sh
run_s64_pilot blind --audit-n 100
# After the independent reviewer has returned the completed ratings.csv
run_s64_pilot review
```

The sample is drawn uniformly without replacement from compatible images using seed 63064 and randomized IDs. This samples images, so several can come from one scene. Give the reviewer only `audit/blind/`, containing anonymized PNGs, `instructions.txt` and `ratings.csv`. Keep `audit/key.json` private. The reviewer enters a visible color, digit, relation, `other`, `missing` or `ambiguous`, leaving unreviewed rows blank. Return the CSV to its original location with IDs, object names, tasks and references intact.

`audit/audit_report.json` distinguishes eligible, sampled, reviewed and comparable counts. Coverage equals reviewed divided by sampled. The population fraction uses all eligible images. Disagreement among comparable images includes changes in foil status. The report retains individual disagreements and task summaries. Human review diagnoses evaluator errors and never changes the primary labels. The sample can be too small to assess individual releases or rare categories.

## Read the analysis

The final output directory is `analysis/` next to `detector/`. `labels.jsonl` and `binding.json` identify every scored image and its semantic result. Check `complete.json` and the coverage in `report.json` before using the tables.

| Output | Meaning |
| --- | --- |
| `arm_means.csv` | Absolute PickScore, same-stream DINOv2 distance and within-prompt diversity, with intervals |
| `contrasts.csv`, `reciprocal.png` | Paired differences and the four-arm interaction, by release and pooled |
| `semantic_rates.csv`, `semantic_rates.png` | Absolute recipient, donor and error rates by eligible task. The CSV also gives color foil rates. |
| `report.json` | Tables, coverage, sampling details, statistical tests and approximate planning requirements |

The [analysis code](../scripts/study/s64_stats.py) averages streams and both directions within each pair. Pooled estimates weight releases equally. Each of 10,000 bootstrap draws with seed 63064 samples whole scene pairs with replacement within task, reusing those weights for all arms and releases. The 4:2:1:1 design weights apply to all-task scores. The color endpoint uses color pairs only. The intervals are marginal 95% percentile intervals. Per-release estimates, secondary comparisons and all pilot results are descriptive.

The three pooled primary contrasts are PickScore for `both − reciprocal`, PickScore for `both − full` and the change in donor hits minus foil hits from `full` to `prompt_only` on color pairs. The interaction is `full − prompt_only − noise_only + both`. The two-sided test compares the absolute observed effect with absolute bootstrap deviations from the estimate, adding one to both tail count and draw count. Holm adjustment covers only the three pooled tests. The adjustment is withheld while semantic labels are pending. With no bootstrap variation the test conservatively assigns *p* = 1 and declines to estimate sample size.

Pilot planning reports half the 95% interval width and a normal approximation for 80% power at two-sided 0.05/3. The illustrative effect sizes are 0.10 PickScore units and 0.05 donor-minus-foil units. `required_pairs` counts pairs for that endpoint. `required_design_pairs` converts color pairs to the full mixture and rounds up to a block of eight. These estimates assume stable variation and the same within-pair design. Additional streams and releases, sparse detector hits and small strata can change precision substantially. The calculation does not establish equivalence, determine the final sample size automatically or modify a frozen run.
