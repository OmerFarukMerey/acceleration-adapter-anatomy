# How Much Input Dependence Do Four-Step Diffusion LoRAs Need?

This directory preserves the IEEE course paper. The [current workshop manuscript](../output/pdf/rankone.pdf),
*Weight-Space Truncation Can Miss Effective Directions in Diffusion Acceleration LoRAs*, includes Study 68.
See [rankone](rankone/README.md) for its source, evidence and build instructions.
The [S1–67 workshop draft](workshop/main.pdf) is historical.

[Read the paper](main.pdf) · [Edit the manuscript](main.tex) · [References](references.bib)

This is a named IEEE conference draft for Ömer Faruk Merey, Middle East Technical University. It uses the completed results at [`9ac421f`](https://github.com/OmerFarukMerey/acceleration-adapter-anatomy/tree/9ac421f4b3bb63810e6c4fad347b2140cefd76fd) and distinguishes development experiments from held-out tests.

## Compile

From the repository root, run either of the following commands with a suitable TeX installation.

```sh
cd paper
tectonic main.tex
```

```sh
cd paper
latexmk -pdf main.tex
```

The supplied PDF was compiled with Tectonic 0.16.9 and Times New Roman. The [IEEEtran conference class](https://ctan.org/pkg/ieeetran) is available in standard TeX Live installations. The unmodified [IEEEtran BibTeX style](https://mirrors.ctan.org/macros/latex/contrib/IEEEtran/bibtex/IEEEtran.bst) is included under its original LPPL terms. Different engines and fonts can change pagination.

For Overleaf, upload `main.tex`, `results.tex`, `references.bib`, `IEEEtran.bst` and the complete `figures/` directory. Set `main.tex` as the main document. The saved tables and figures are sufficient to compile. No GPU, Python environment or model downloads are required.

## Evidence and regeneration

The [analysis plan](../docs/ANALYSIS_PLAN.md#deviations) records the proposed change to the primary analysis before the held-out evaluation. The original joint test remains indeterminate. The separate PickScore criterion holds on four releases. The manuscript reports both readings. The run manifest identifies [`4343df3`](https://github.com/OmerFarukMerey/acceleration-adapter-anatomy/blob/4343df344833b13fce8fb831bc6668d1cd5813df/docs/ANALYSIS_PLAN.md) as the plan revision.

| Material | Source |
|---|---|
| Table I | [Development scores](../results/study/s29_margins.json) and [held-out scores](../results/study/s45_heldout.json) |
| Table II | [Held-out gain ratios](../results/study/s45_heldout.json) and [paired exchange](../results/study/s57_resample.json) |
| Table III | [Held-out image distances](../results/study/s59_readings.json), [GenEval](../results/study/s47_geneval.json) and [paired changes](geneval.csv) |
| Figure 1 | Unedited outputs at index 2 in `quality_heldout/{hyper4,flash}_{full,rank1,const2,b64}`, COCO image 528875 |
| Figure 2 | [Stepwise replacement, subtraction, rotation and restoration](../results/study/s40_caption_means.json) |
| Figure 3 | [Saved Hyper-SD examples](../first_presentation/assets/december/) at development index 3, COCO image 324383. The columns are `full`, `nc64o`, `nrot64c` and `rescue64c`. |
| Other results | [Decision rules](../results/study/s52_rules.json), [replay](../results/study/s26_fidelity.json), [art prompts](../results/study/s45_nonphoto.json), [token controls](../results/study/s17_token_controls.json), [SD3](../results/study/s20_sd3split.json), [SD3.5](../results/study/s20_sd35_quality.json), [guidance transfer](../results/study/s28_factorial.json), [matched targets](../results/study/s28_matched.json), [specificity](../results/study/s24_matched.json) and [teacher controls](../results/study/s61_planted.json) |

Run these commands from the repository root using the project's Python environment. The first uses tracked data and regenerates `results.tex` and `figures/interventions.pdf`. The second is optional and requires the original local GenEval logs, which are excluded from Git.

```sh
python paper/render.py
python paper/paired.py runs/pod2/study/geneval
```

If the paired summaries change, rerun `render.py` and recheck the numbers in the prose. The paired analysis checks all 553 prompts and eight seeds against the saved scores before it writes `geneval.csv`. Rates are task-balanced percentages. The gap is the static disagreement rate minus the stepwise rate in percentage points.

## Before submission

Confirm the target venue's page limit, anonymity rules and author details. The title block, acknowledgments, repository link and PDF metadata currently identify the author or project. The acknowledgment describes the drafting and analysis assistance under the [IEEE author guidance](https://conferences.ieeeauthorcenter.ieee.org/author-ethics/guidelines-and-policies/submission-policies/). Review the text and references, and preserve the chronology of the analysis decisions when revising the paper.
