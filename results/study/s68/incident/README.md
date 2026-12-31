# Study 68 · Records of the hardware incident

See [departure 1](../../../../docs/S68_RESULTS.md#departures-from-the-protocol) of the
results. Times are UTC on 30 December 2026.

| File | Content |
|---|---|
| `confirm.log`, `confirm_analyze.log` | First execution: step exits and the message that stopped the analysis |
| `coretest.py`, `coretest.sh` | The per-processor test: one deterministic computation pinned to each processor |
| `coretest_a.log`, `coretest_b.log` | Its output for 45 and 300 seconds. Processors 6 and 134 differ, 253 agree |
| `rescore_compare.py` | Scores a panel again and compares with the stored values, read-only |
| `rescore_compare_*_a`, `_b` | Two passes over the first execution's images, on healthy processors |
| `rescore_compare_turbo4_c` | One pass over the second execution's Turbo images |
| `run_confirm_pinned.sh`, `confirm2.log` | Second execution: the command chain kept off the faulty core, and its step exits |
| `compare_runs.py`, `compare_runs.txt` | Images of the two executions compared byte by byte; the 60 that differ |
| `diff_pixels.py`, `diff_pixels.txt` | Size of the pixel differences in those 60 images |
| `compare_scores.py`, `compare_scores.json` | Stored scores and detector labels of the two executions compared row by row |

The MD5 inventories of both executions are in [`../machine/`](../machine/).
