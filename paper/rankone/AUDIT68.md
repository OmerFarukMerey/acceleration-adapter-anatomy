# S68 evidence audit · internal

The manuscript uses the second native execution. The code was committed at
`7de2570`, with the evidence at `818f06a`. Commit `93e512b` added the ten
incident logs initially ignored by the repository. Paths below are relative to
`results/study/s68/` unless specified. Keep this file, the lock and all
private data out of the anonymous packet.

## Read-only checks from the repository root

```sh
.venv/bin/python -B paper/rankone/check68.py
.venv/bin/python -B paper/rankone/check68.py --receipts
.venv/bin/python -B paper/rankone/check68.py --raw
```

The first command verifies the tracked archive and reproduces the entire
summary from the 10,240 records. The second adds the five private historical
files under `runs/`, both execution trees under `runs/pod4/`, the QA proofs
including actual means and tables, all 1,280 score batches, detector output
hashes, ledgers and the incident comparison. The third verifies all 10,240
retained PNGs and sidecars, compares the first execution's PNG hashes and
rejoins each metric, label and embedding-based diversity measurement.
All three passed. No command regenerates images or runs a GPU scorer.
No first-execution measurement enters any estimate.

## What the records establish

- `lock.json` binds `candidate.json`, `qa-plan.json`, `design.json`, code and
  `docs/S68_PROTOCOL.md` (SHA-256 prefix `8d309d82`). The canonical lock digest
  is `398a88b6bf160ba201ac5a66f15295d8baa0b3879d72159fe3dcb72589519d74`.
  Local lock metadata and `runs/pod4/logs/freeze.log` are consistent with
  freezing at 11:03 UTC on 30 Dec 2026 before the 11:03:27 generation start
  in `incident/confirm.log`. There is no independent timestamp or public registration.
- `design.json → confirmation.cases` contains 128 new authored pairs
  (64 color, 32 count, 16 spatial, 16 unrelated), two directions and two
  shared streams per pair. The lexical and stream screen in
  `scripts/study/s68/s68_manifest.py` reproduced `s68_history.json` including
  202,654 historical COCO captions. Related objects or settings can recur.
  Pair independence within task remains an assumption.
- For each host, `qa/<host>/parity.json` and `confirmation/<host>/checks/000000.json`
  pass numerical, mapping, scale, schedule, calibration and table checks.
  Each generation receipt binds 640 batches of eight images. The same 32
  S67 calibration prompts and mean tensor hashes were used. Both axes have
  zero undefined or near-zero projections across all 1,564 StepX and 1,280
  Turbo site-steps in `qa/<host>/geometry.json → body.axes`. The private
  check also refits the calibration direction by direct thin SVD of the four
  means at each site, checks the natural projections and independently verifies
  the signed FP32 lengths within the protocol's relative tolerance of 0.000002.
  StepX concerns the combined file only. No component, matched Turbo or
  human panel ran.
- `results/records.jsonl.gz` unpacks to SHA-256
  `6cded406c929d03232097c63a80182e2437a83c5d19e46229fccd6b815c2caa8`.
  Each host has 512 finite observations per arm and 448 eligible detector
  outcomes per arm. `results/summary.json → results.main.primary` gives the
  sole primary, native StepX AN minus WN PickScore +2.9644 [2.7795, 3.1510].
  `scripts/study/s68/s68_stats.py::summarize` reproduces all entries with
  10,000 aligned task-stratified whole-pair draws, seed 68001. Other intervals
  are exploratory, pointwise 95%. Under `results.main.by_host.<host>.all`
  use `estimates.<arm_or_contrast>.<metric>`, `F_between_seed`,
  `labels.<arm>.counts` and `transitions.<contrast>.counts`. For example
  StepX WF minus M is −2.8616 [−3.0359, −2.6906]. Turbo AN minus WN
  is +0.0133 [−0.0074, +0.0334]. A zero-spanning interval leaves the sign unresolved.

## Manuscript checks

`paper/rankone/derive.py::stepx_counts` aligns every StepX row to its
manifest case, verifies the ten-arm grid and averages the four paired score
differences within each scene. AN exceeded WN in 128/128 pair averages and
510/512 prompt-stream cases. AL exceeded WL and R exceeded WL in 128/128 pair
averages each. These post-hoc descriptions have no additional test. The same
check counts target hits and paired transitions directly on all 448 eligible
cases. WN, AN and F had 111, 340 and 355 hits. WN to AN gained 239 and lost
10, while F to AN gained 36 and lost 51. The corresponding exploratory
percentage-point differences and intervals come from the locked analysis.

## Departures

`docs/S68_RESULTS.md` reports conditional advance authorization in place
of personal inspection at both gates and GPU diagnostics outside the stage
ledger. A name in the lock cannot attest to personal review. The first analysis
stopped on a Turbo F self-distance error (`incident/confirm_analyze.log`).
After CPU faults on threads 6 and 134, both panels reran from scratch under
the same lock with those threads excluded (`incident/coretest_*.log`,
`incident/confirm2.log`). The two `machine/md5_*_execution.txt.gz` inventories
and `incident/compare_scores.json` show zero differing StepX images, score
rows or verdicts. Turbo differs on 60 images, 219 score rows and three
verdicts. Each release has 4,480 detector decisions. The other 640 label
rows are null placeholders for unrelated scenes, excluded from the detector
denominator. The ledger verifies all changed verdicts were eligible.
The rerun is a repair within one study. The evidence does not
establish an independent replication.

`paper/rankone/ledger.py --check` compares the five execution and processor
logs with the stored extract and audits the JSON from all five scoring replays.
It checks batch offsets, embedding matches and both sets of absolute score
errors row by row. Each first-execution Turbo replay showed 14 differing
batches out of 640. Thirteen differed on embeddings or PickScore. The
additional batch at offset 3352 differed only in DINOv2 distance. Both
first-execution StepX replays and the second-execution Turbo replay had zero
differences across all three checks. The ledger retains the original results
account by its historical digest and separately binds the corrected account.
