# First presentation

A talk of about 15 minutes on the project: what was found so far and what the December
GPU run will test.

| File | What it is |
|---|---|
| `slides.pptx` | The deck, 13 slides, with the spoken text in the speaker notes |
| `slides.pdf` | The same deck as a PDF, for presenting from any machine |
| `script.md` | The spoken text, slide by slide, with timings |
| `questions.md` | Questions the audience may ask, with answers and a table of key numbers |
| `build_slides.py`, `export_pdf.py`, `assets/` | How the deck and the PDF are made |

To make them again (python-pptx and Pillow are needed; the system `python3` has them here,
the project's `.venv` does not):

```bash
python3 first_presentation/build_slides.py   # slides.pptx, notes from script.md
python3 first_presentation/export_pdf.py     # slides.pdf, through headless Google Chrome
```

Every number on the slides comes from `docs/RESULTS.md`, `docs/ANALYSIS_PLAN.md` and the
plans in `research_ideas/`; the pictures are the studies' own figures and images.
