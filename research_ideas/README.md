# Research direction: what acceleration adapters have in common

The term project follows one idea. This folder holds the plan; the results are in
[`../docs/RESULTS.md`](../docs/RESULTS.md); how the next tests are read is in the
[analysis plan](../docs/ANALYSIS_PLAN.md). Last updated 13 December 2026.

| File | What it is |
|---|---|
| [proposal-one-page.pdf](proposal-one-page.pdf) | The one-page course proposal, due 22 November 2026. Source: [proposal-one-page.md](proposal-one-page.md) |
| [proposal.md](proposal.md) | The long proposal (fourth version, updated 30 November; results table extended on 5 December; evaluation, plan of runs and timeline brought to 13 December): questions, hypotheses with their current state, plan, timeline, risks |
| [plan-explained.md](plan-explained.md) | The same plan and findings in plain language, for a newcomer to generative AI |
| [study-guide.md](study-guide.md) | A route through everything that was done, stage by stage; then what to read, in what order, and what to look for |
| [gpu-plan.md](gpu-plan.md) | The GPU runs of 29 and 30 November: setup, order, the code of each step, and how long each took; and the queue and scripts prepared from 6 to 13 December for a second run (studies 43 to 62), which took place from 14 to 19 December, with its outcome in one paragraph |
| [../docs/ANALYSIS_PLAN.md](../docs/ANALYSIS_PLAN.md) | How the tests of the December GPU run are read, agreed with the advisor on 10 December 2026, with sections added on 12, 13 and 14 December for the newer studies and the code, and dated deviations up to 19 December |
| [paper-plan.md](paper-plan.md) | A proposed plan for a paper at ICML 2027, written 3 December and revised 4 December after a search for the closest work, with status notes up to 19 December (the new studies, the queue's jobs, and that the run took place), in Turkish: the thesis, the closest papers, the experiments still needed in order of priority, a timetable and the open decisions. It quotes quick checks of 3 and 4 December that are not yet in the results |
| [workshop-ideas.md](workshop-ideas.md) | Side results that could be short workshop papers beside the main paper, with what each has and needs (a note of 14 December) |
| [../docs/LITERATURE_REVIEW.md](../docs/LITERATURE_REVIEW.md) | Background and related work |
| [pilots.md](pilots.md) | The LCM-LoRA pilot that started the project, and its controls |
| [01-anatomy-of-acceleration-adapters.md](01-anatomy-of-acceleration-adapters.md) | The idea as first written on 11 November, kept as a record |

## The idea in one paragraph

Few-step distillation is shipped as a low-rank weight change on a base model, such as
LCM-LoRA. In public adapters from independent methods, one direction per layer carries
the effect, the methods partly agree on that direction on four base models, and the
direction acts almost like a constant added to each layer's output. An adapter built only
from other methods works, a thousand trained strengths on the shared direction give
few-step sampling, and the direction can be read from a loss gradient on the base model
alone. These reduced forms also work on fine-tuned versions of the base model. On 29 and 30
November the main results were repeated at 5,000 COCO captions with three seeds and held,
with one known exception (Flash Diffusion and the constant). On 5 and 6 December the
laptop tests of the paper plan were run; they were then stopped, and the rest of the plan
was left for a rented GPU (its scripts, studies 43 to 62, were written by 13 December;
how they are read was agreed on 10 December in the analysis plan). That run took place
from 14 to 19 December; its results are in the repository's [README](../README.md) and
in the paper draft ([`paper/`](../paper/)). What follows is the state before it. The
first of the laptop tests split each adapter into its bias
(the mean of what it adds, per layer and step) and the rest: the bias alone keeps 97% to
101% of the gain on all five methods at 500 captions, and as much on a sixth method that
was held back; the adapter without its bias keeps 0% to 12% (2% to 19% when its mean is
read from COCO captions and not from the 16 development prompts). Against the base model
with guidance and a better solver the adapters lead by 0.69 to 1.29 PickScore points at
twice their cost, and the base model reaches two of them at four times their cost. Read
caption by caption, one or two constants per layer lose 0.07 to 0.18 points on captions
that mention people, on all five methods; the bias alone shows no such gap in PickScore.
Three style LoRAs split the same way, to a lesser degree: their bias alone gives most of
what the LoRA does to every image (70% to 108%), and the LoRA without its bias still
gives 17% to 38%, where a few-step adapter gives 3% to 12% (50 captions). The gap stays
without guidance and at 4 steps on top of LCM-LoRA; it is large on a pixel-art LoRA and
small on two Monet LoRAs. Read from the stored
embeddings of the 5,000-caption run, the constants give more varied images than the
adapter they were read from, at equal score. Held against directions that follow the
base model's activations instead of random ones, the agreement between methods is
smaller than it looked: all ten pairs are above that reference as a mean over layers,
and only the three closest methods layer by layer. Compared at the network's output
on the adapter's own path, the bias makes 91% to 96% of the adapter's change over the
four steps, and the adapter without its bias makes none of it. Read and run at 2 and
at 8 steps the bias keeps 92% to 103% of the gain on three methods, and 86% on
Hyper-SD's 1-step adapter. With guidance 1.5 and 2, LCM-LoRA and PCM are still carried
by their bias, and score lower than without guidance. The same arms sampled on the
laptop and on the rented GPU score alike to 0.003 points, so the two can be compared.
The project asks whether few-step ability is one shared, simple change to the model,
what that change is, and whether it can be obtained without full distillation.

## Deadlines

Checked by web search on 24 November 2026. Confirm each on the conference's own site
before planning around it.

| Venue | Full paper | Source |
|---|---|---|
| ICML 2027 (Rio de Janeiro, 31 July to 6 August) | 22 January 2027; abstracts 14 January | icml.cc, read on 3 and 4 December 2026 |
| SIGGRAPH 2027 (Anaheim, 8-12 August) | Not announced. In 2026 it was 22 January | An earlier note here gave 28 January 2027 as official; this search could not confirm it |
| ICCV 2027 (Hong Kong, 2-8 October) | Not announced. In 2025 it was 7 March | Estimate from the previous cycle |
| NeurIPS 2027 (Europe) | Not announced. In 2026 it was 6 May | Estimate from the previous cycle |

## Caveats

- No paper had been read in full by the author on 24 November. Several were read by an
  automated reader, the rest are known from abstracts and searches. The reading plan is
  in the study guide.
- Sample sizes differ by study: 16 prompts for the first one, 50 to 500 COCO captions and
  one seed for the others on the laptop, 5,000 captions and three seeds for the main test
  on the GPU, 100 to 1,000 captions and one seed for the other GPU runs. The laptop runs
  from 5 December use 50 to 500 captions and one seed; the bias alone and the adapter
  without it also have a second seed on 200 captions.
- The thresholds for reading the 5,000-caption run were meant to be agreed with the advisor
  before it. They were proposed on 29 November, before any score was read, and were not
  agreed in time. The margins and rules that the paper plan proposes, and that results
  sections 19 onwards quote, were agreed with the advisor on 10 December 2026 and are
  now the [analysis plan](../docs/ANALYSIS_PLAN.md): a margin of 0.1 PickScore points
  decides, and the main test is the one on captions 5,000 to 9,999, which nothing has
  used. The pilots of sections 19 to 30 had been seen when it was agreed. Its section
  "Added on 12 December 2026" sets the rules of studies 53 to 59 before any of them ran,
  and its section of 13 December those of three optional studies, 60 to 62. The plan
  does not make the November thresholds agreed; they stay "proposed".
- The function test on FLUX.1-dev decided nothing: at 8 steps the base model is already
  0.4 PickScore points from the adapters.
- The project's first experiment, on LLM-driven weight editing, and the pilots of four
  directions dropped on 2026-11-11 were removed from the repository on 24 November 2026.
  They remain in its git history.
