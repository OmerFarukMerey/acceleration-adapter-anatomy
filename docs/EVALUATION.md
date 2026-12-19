# Evaluation before the GPU run

Note of 19 December 2026: the December GPU run took place from 14 to 19 December. This
page is the note written before it and is kept as written.

The corrected development analysis and the synthetic tests can run offline with the
existing environment. The image experiments below still need model execution. The
[proposed amendments](ANALYSIS_PLAN.md#deviations) record what changed and why.

## Check locally

```sh
HF_HUB_OFFLINE=1 .venv/bin/python -B -m pytest -q -p no:cacheprovider
```

S29 reads the original development features in `runs/pod/study/quality_features`.
Rebuilding it with `python scripts/study/s29_margins.py` replaces only its development
table. S52 reads result files, including pilots. Run it with
`python scripts/study/s52_rules.py --results FOLDER` on a directory of results to
write a separate `s52_rules.json` there. Check the pilot markers and missing rows
before interpreting the flags.

## Development experiments

**S17 is the first optional run I would prioritize for a workshop.** Use 500
development captions starting at index 100. Include Flash, LCM-LoRA and Hyper-SD.
The default two seeds and nine arms per host make 27,000 images. Use the same
arguments for all three commands.

```sh
python scripts/study/s17_token_controls.py images 500 --seeds 0,1
python scripts/study/s17_token_controls.py score 500 --seeds 0,1
python scripts/study/s17_token_controls.py table 500 --seeds 0,1
```

Compare the start token to an equally sized split at position 1, with keys only,
values only and both. Every other layer keeps its uniform shift. Report the loss
from full to rank one separately. A positive difference for the start token in
PickScore and a smaller LPIPS distance to full give different kinds of evidence.
These captions were part of earlier development work.

**For a removal claim**, run S40 fit before S40 images and S26 replay. The existing
queue orders these as a/03 then a/11. Keep S7 and S22 references available. S40
now generates four additional arms per host, or 20,000 more images at 1,000 captions.
The standard generation and scoring loop still applies.

| Arm | What changes |
|---|---|
| `b64c` / `nc64o` | Insert the full-path mean on base / subtract exactly that mean from full |
| `nc64c` | Refit the mean on the changed trajectory, preserving the original rule |
| `rot64c` / `nrot64c` | Insert / remove the same orthogonal shift at matched norm per layer, step and token group |
| `rescue64c` | Remove the original mean and add a second one fitted on COCO indices 10,128–10,191 |
| `nconst2` | Subtract S7's static two-constant intervention from full |

Report S40's paired contrasts to `nc64o`. If rotated removal causes a comparable
loss, generic disruption remains plausible. If rescue fails, report that too.
S26 holds the full model's inputs fixed. S40 generation lets each trajectory evolve.
A high replay score alone cannot establish image fidelity.

**For specificity**, the optional common-sampler panel requires S48's SPO factors and
S51's trained dog and backpack factors. Every arm sees the same unmodified captions.
Keep the original S24 tables for context. The proposed specificity flag remains
undetermined until the matched comparison is usable.

```sh
python scripts/study/s24_matched.py images
python scripts/study/s7_score.py --no-fid --specificmatched
python scripts/study/s24_matched.py table
```

**For guidance**, the original S28 ratio measures transfer of a 20-step vector to
four steps relative to the trained `g_to_4` gain. The optional matched experiment
restarts every local target at the same guided teacher state. It crosses one coarse
hop versus five fine hops with conditional versus guided prediction. All three
learned cells share the four input timesteps, training data, seed, optimizer and
budget. The base already implements the fourth cell. The extra arm adds the two
single-task vectors. Keep the setting of `S28_TRAIN` identical throughout.

```sh
export S28_TRAIN=2000
python scripts/study/s28_matched.py train
python scripts/study/s28_matched.py images 500
python scripts/study/s28_matched.py score
python scripts/study/s28_matched.py table
```

Report both paired interactions and joint minus sum. These are local targets on
a guided training history, evaluated in four-step unguided generation with one
training seed. They cannot assign a percentage of a public LoRA to guidance.

## Fresh evaluations

1. Review the plan with the advisor. Decide whether to collect a second seed of all
   five full adapters for image fidelity and record the choice before generation.
   Commit the agreed plan. The existing queue's push step writes its hash and date
   into `runs/study/analysis_plan_commit.txt` only for a clean plan.
2. Run the 800 non-photo prompts first. Keep S45's quick reproduction check. Verify
   the S40 means and first development images, S23 and S53 solver selection and the
   S28 training record for the vector. Run GenEval separately. After S47 layout,
   fingerprint the evaluator using the command in [S47](../scripts/study/s47_geneval.py)
   before judging the images. The local queue wrapper does this automatically.
3. Use the commands in [S45](../scripts/study/s45_heldout.py) for the reserved run.
   Set `WSP_HELDOUT=1` only for the authorized generation and scoring commands.
   Include `*_rank1` at seed 0. S45 guided adds the four-evaluation S23 winner.
   Together those changes add 30,000 images on 5,000 captions. The default second
   seed covers LCM-LoRA and Hyper-SD. Using `--arms '*_full'` for seed 1 adds
   15,000 more images. The local wait/06 job accepts `S45_ALL_SEEDS=1` for that
   option. These queue files live under ignored `runs/pod/queue_dec`.
4. Run S46 with DINOv2 for both seeds before pruning images, plus HPS and ImageReward
   for the main arms. Then run the S45 table, `python scripts/study/s59_readings.py`
   and S52. S59's held-out distances appear under `hosts.<host>.heldout`. Its
   original S22 bias rule stays separate. Report incomplete rows and
   `numbers.original_joint` alongside the proposed PickScore outcome.

Each fresh S45 image folder has a manifest with ordered IDs, a prompt digest, both
seed lists, model revisions, generation package versions and the plan record.
The feature directory stores the matching manifest, scorer revisions and S40 fit
records. Copy the JSON files alongside the arrays. Changed inputs or a missing
manifest on a populated cache stop reuse. Preserve the original files for audit.
A table rerun reads features only and needs no reserved caption access.
