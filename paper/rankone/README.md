# Weight-Space Truncation Can Miss Effective Directions in Diffusion Acceleration LoRAs

**Internal revision guide.** This directory includes private material. Use only the anonymous PDF or the explicitly packaged source for anonymous review after the author checks the target call. No workshop was selected and nothing has been submitted.

## Reading copies

| File | Contents |
|---|---|
| [Full review PDF](../../output/pdf/rankone.pdf) | Four main pages, three pages of disclosure and references, nine pages of appendices |
| [Short review PDF](../../output/pdf/rankone-short.pdf) | Same four main pages, two pages of disclosure and references |
| [Anonymous LaTeX](../../output/pdf/rankone-source.zip) | Self-contained sources, all cited figures, template, bibliography, full and short entry points |
| [Private proof](../../output/pdf/rankone-private.pdf) | Named author, institution and correspondence address, excluded from the ZIP and ignored by Git |

Edit [main.tex](main.tex) and [appendix.tex](appendix.tex). [preprint.tex](preprint.tex) supplies the original private byline. The ZIP builds independently with XeLaTeX and BibTeX or Tectonic. For example, in a fresh extracted directory run `tectonic --only-cached main.tex` with a populated bundle. Within this checkout use the build below, which stages template files and bus images from the earlier paper. A private directory is never used as the input to the ZIP.

For advisor review, use the private proof, [review notes](ADVISOR_REVIEW.md) and [unsent email draft](ADVISOR_EMAIL.md). Only the anonymous builds belong in a double-blind review process.

## Which draft and what changed

At review HEAD `818f06a` on `main` the seven-page paper at `8085ac5` was already superseded. The newest local **exact-title** source for *What Do Fixed Shifts Preserve in Four-Step Diffusion LoRAs?* is `runs/workshop-icml/bundle-test.tdDyzzAk/source/`. Its 14-page proof was generated on 30 December 2026 at 01:15:42 local time, later than the `f3u7gHsR` copy. The SHA-256 of `main.tex` is `e569ed1d99d3bd0c45435b2aba983a61f81d815f2dada5c9c06190576c1fc592`. The archive gives TeX files a fixed 1980 timestamp. The proof and build log distinguish the edits. This local source can be absent on other machines.

The [historical workshop version](../workshop/main.tex) and the earlier edited draft used identical pilot images and calibration, Gram and pair data. The first rank-one manuscript at `9716055` incorporated S68. The present revision uses its locked StepX endpoint, adds descriptive signs derived from the same records, and reports both gains and losses on detector outcomes. S67 remains exploratory. The S1–67 index describes analyses, many on shared observations.

The full paper shows all ten StepX images from the first S68 color case in Appendix A and the paired S67 bus in Appendix D. Appendix E separates calibration geometry from sampled performance. No experimental record, original analysis, lock or protocol changed. The [S68 results narrative](../../docs/S68_RESULTS.md) now distinguishes 14 differing Turbo batches in first-execution rescoring from 13 with embedding or PickScore changes.

## Reproduce from the repository root

Use the project environment with the package installed, NumPy, Pillow and Matplotlib. The tested setup used Python 3.13, NumPy 2.5.4, Matplotlib 3.11.2, Tectonic 0.16.9, Poppler 26.03.0 and Times New Roman. The ICML-style template falls back to TeX Gyre Termes. Different font or graphics versions can change line breaks or PDF bytes. The checks intentionally flag layout drift.

```sh
.venv/bin/python -B paper/rankone/build.py --history --render
.venv/bin/python -B -m pytest -q -p no:cacheprovider tests/test_rankone.py tests/test_workshop*.py tests/test_s6*.py
```

The build uses `--only-cached`. It accepts an existing local TeX bundle path via `TECTONIC_BUNDLE`, tries the checkout's `runs/workshop-icml/cached`, then uses the local Tectonic cache. No model, network call or GPU is needed. Omit `--history` for a shallow clone without the historical Git objects. The normal checks verify all source hashes locally. The optional history check also compares 76 distinct source versions to the recorded Git objects. Six current files, including the corrected narrative, are identified by content hashes. The preview and TeX logs live under `runs/rankone/`.

```sh
# Rebuild derived tables, plot, index and ledger after an intentional edit
.venv/bin/python -B paper/rankone/build.py --regenerate --history --render

# Check the evidence without TeX
.venv/bin/python -B paper/workshop/render.py --check
.venv/bin/python -B paper/rankone/legacy.py --check
.venv/bin/python -B paper/rankone/index67.py --check
.venv/bin/python -B paper/rankone/derive.py --check
.venv/bin/python -B paper/rankone/ledger.py --check
.venv/bin/python -B paper/rankone/check68.py

# Optional local raw evidence checks, requiring the original private run trees
.venv/bin/python -B paper/rankone/ledger.py --raw-early --check
.venv/bin/python -B paper/rankone/check68.py --raw
```

`build.py` stages exactly the files inside the anonymous ZIP, compiles both anonymous versions, then adds the private byline only for the named proof. It checks float references, citations, headings, page boundaries, fonts, physical text bounds, URL domains, identity strings and metadata. A byte-identical anonymous source ZIP is reproducible given identical inputs. The TeX PDFs include creation dates. Font substitution can affect pagination. Regenerate the plot under a different Matplotlib version if the byte check detects a change, then compare the rendered result. Do not replace the evidence or the archived locks to make a check pass.

## Evidence map

- [claims.csv](claims.csv) is the internal ledger. Filter by `study` and `key_or_formula`. Each row binds the path, key or formula, full-precision value, comparator, split, statistical unit, source revision, source and analysis hashes, replay command and status. Nested values are JSON. One row may cover several metrics. The 2,111 rows include checks and controls. [legacy.csv](legacy.csv) is its early-study prefix. The [original study source map](../workshop/data/studies.csv) links qualitative index entries to reports.
- [derive.py](derive.py) generates [generated.tex](generated.tex) and the StepX comparison plot. [legacy.py](legacy.py) generates [legacy.tex](legacy.tex). [index67.py](index67.py) generates [index.tex](index.tex). Figure 4 uses [the pilot image receipts](../workshop/data/examples.json). Figures 1 and 3 use `stepx4-s68-confirmation-p0000-d0-s0`, verified against `image_hash` for each arm in [the retained records](../../results/study/s68/results/records.jsonl.gz).
- [AUDIT68.md](AUDIT68.md) records what the lock, parity checks, QA tensors, PNGs, per-image scores and rerun establish. Commit `93e512b` added all ten [incident logs](../../results/study/s68/incident/) despite the general `*.log` exclusion. [incident.json](data/incident.json) stores their original hashes, stage events and the two anomalous lines from each processor test. The standard ledger check verifies the extract against these five original logs and audits all five scoring replay JSONs, including row-level errors for both PickScore and DINOv2.
- [SOURCES.md](SOURCES.md) documents the bibliography, publication statuses, primary passages and the model metadata that could be checked. It is excluded from the anonymous packet, along with the ledger, private data and byline.

## Questions a skeptical reviewer could ask

| Objection | Evidence and remaining limit |
|---|---|
| Did the paper select a favorable result from many pilots? | The StepX focus came from inspecting S67. The [separate protocol](../../docs/S68_PROTOCOL.md), [design](../../results/study/s68/design.json), [lock](../../results/study/s68/lock.json) and [retained summary](../../results/study/s68/results/summary.json) fix `results.main.primary` to native StepX AN minus WN in PickScore. Gates were delegated and there is no independent timestamp. |
| Did shortening the shift cause the whole loss? | Table 6 compares WF to WN and WN to AN. The former change was adverse for StepX. The [geometry receipt](../../results/study/s68/qa/stepx4/geometry.json) checks `body.equal_norm_all`. Only the two tested axes at the specified lengths are compared. |
| Did the change preserve the actual image? | Table 7 and `results.main.by_host.stepx4.all.transitions.AN_minus_F` give 51 losses and 36 gains over 448 cases. DINOv2 and detection are automatic proxies. There are no blinded ratings. |
| Is the result about the learned StepX residual alone? | The [parity receipt](../../results/study/s68/qa/stepx4/parity.json) gives `body.component_audit` as unavailable. The intervention acts on the combined release. No attribution to the residual is possible. |
| Could the machine fault explain the primary result? | [Image comparison](../../results/study/s68/incident/compare_runs.txt) and [score comparison](../../results/study/s68/incident/compare_scores.json) agree on identical StepX outcomes. Sixty Turbo images changed. The second execution was rescored but never generated a third time. |
| Is direct rank one better than truncation after training? | [S35 summary](../../results/study/s35_same_recipe.json) provides the original contrasts. Four archived local arrays from `runs/pod2/study/quality_features` are copied in [data](data/). Their scores reproduce all three original comparisons. The added post-hoc interval resamples `ownr1_full − own_rank1` per caption. It contains no training-seed uncertainty. |
| Do the older controls establish a general rule? | [S45](../../results/study/s45_heldout.json), the [original plan](../../docs/ANALYSIS_PLAN.md), [S47 task counts](data/tcd.csv), [S60](../../results/study/s60_full_students.json) and [S66 controls](../../results/study/s63_67/pilot/s66/paired_controls.csv) document the Flash loss, unresolved joint criterion, detector churn, failed student transfer and inferior hybrid fidelity. |

## Before choosing a venue

The current [ICML 2027 AI policy](https://icml.cc/Conferences/2027/UseOfGenerativeAIByAuthors) requires disclosure of substantive assistance and verification. The [author instructions](https://icml.cc/Conferences/2027/AuthorInstructions) specify an unnumbered statement before references. Both anonymous builds and the named proof use this placement. Authors remain responsible for checking the paper before any submission.

Check the workshop's actual page accounting, appendix and supplement policy, style year, anonymity rules, AI disclosure wording, image permissions, PDF size limit and archival status. The named proof is for private review. The source ZIP contains no private byline, private logs or ledger. The illustrations also exist in this research project, which could allow recognition if prior drafts or images are public. The records establish no human preference, speed improvement or independent replication.
