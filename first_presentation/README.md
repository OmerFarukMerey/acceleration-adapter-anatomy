# What do four-step diffusion LoRAs learn?

Ömer Faruk Merey · Generative Models for Multimedia · METU · December 2026

The deck has 15 slides for the talk and one closing slide with contact details. Aim to finish in **14:30**, leaving 30 seconds before the 15-minute cutoff. The schedule assumes questions follow the talk.

| File | Use |
|---|---|
| [PowerPoint](slides.pptx) | Present with slide timings, speaking cues and sources in Presenter View. |
| [PDF](slides.pdf) | Present the same slides without speaker notes. |
| [Script](script.md) | Rehearse the 1,547 spoken words. Short versions on slides 10, 14 and 15 help recover time. |
| [Questions](questions.md) | Prepare for 33 questions. Start with the first six. Questions 31–33 cover the proposed follow-up experiments. |

## Timing and coverage

| Time | Slides | Topic |
|---|---|---|
| 0:00–1:30 | 1–2 | Research question and cost of four-step generation |
| 1:30–3:25 | 3–4 | Related work, five public adapters and matched baselines |
| 3:25–4:25 | 5 | COCO splits, GenEval and non-photo prompts |
| 4:25–7:55 | 6–8 | Replacements, experimental controls, metrics and decision rules |
| 7:55–10:55 | 9–11 | Held-out scores, image fidelity, removal and recovery |
| 10:55–13:35 | 12–14 | Exchange experiment, other benchmarks and limits |
| 13:35–14:25 | 15 | Conclusion and future work |
| 14:25–14:30 | 16 | Invite questions and leave the email and repository link on screen |

## Sources

The [analysis plan](../docs/ANALYSIS_PLAN.md#deviations) records both readings of the main test. The slides distinguish the proposed PickScore reading from the inconclusive joint test that also required a usable CMMD ratio.

The deck reads the [held-out scores](../results/study/s45_heldout.json), [image distances](../results/study/s59_readings.json), [removal controls](../results/study/s40_caption_means.json) and [swap results](../results/study/s57_resample.json) directly from the study tables. Additional references appear in the relevant speaker notes.

The [December images](assets/december/) are unchanged copies of the experimental outputs. Each filename records the run folder, model or intervention, and zero-based image index. For example, `quality_heldout_hyper4_const2_2.png` comes from `runs/pod2/study/quality_heldout/hyper4_const2/00002.png`. The selected examples illustrate particular effects. The numerical claims use all observations in the stated comparisons.

## Rebuild

Run these commands from the repository root. No model weights, GPU or private run cache are needed.

```bash
python3 first_presentation/build_slides.py
python3 first_presentation/export_pdf.py
```

The Python entry point runs [the JavaScript deck builder](build_slides.mjs). It reads the Markdown script and uses the current deck's master and layout. Edits made only inside PowerPoint will be replaced on rebuild. Use `--output` on either command to write elsewhere and `--input` on the PDF exporter to choose another deck.

The default Mac setup uses the installed Codex runtime under `~/.cache/codex-runtimes/codex-primary-runtime/dependencies`. Set `CODEX_RUNTIME` if it lives elsewhere. The alternative is Node.js with `@oai/artifact-tool` in this folder's `node_modules` and LibreOffice on the host. The original fonts are Georgia and Arial.

The distributed PowerPoint includes an embedded worksheet for the chart on slide 11. To regenerate the worksheet too, set `PRESENTATION_TOOLS` to the installed presentations skill's `container_tools` directory before building. Otherwise the chart stores the plotted values directly in PowerPoint.
