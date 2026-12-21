# Study guide: what distillation adapters agree on

What to study to understand the project, in what order, and what to look for in each
paper. Written 11 November 2026 and rewritten 24 November 2026 for the current plan
([proposal.md](proposal.md)). Extended on 1 December 2026, after the GPU runs: a route
through everything that was done, and the reading those runs call for. The lines that
quote results follow [`docs/RESULTS.md`](../docs/RESULTS.md) as of 30 November, and as of
5 December for its sections 19 to 23. The same
papers are discussed in context in
[`docs/LITERATURE_REVIEW.md`](../docs/LITERATURE_REVIEW.md). On 4 December 2026 a pass of
seven readings was added for the [paper plan](paper-plan.md). On 10 December 2026 a pass
for the studies of the December run (run from 14 to 19 December) followed, with the few
statistical ideas their [analysis plan](../docs/ANALYSIS_PLAN.md) uses (under
"Background").

**How far to trust the citations.** Every arXiv number here was checked against the arXiv
listing, on 24 November 2026 or, for those added later, on 1 or 4 December 2026, and opens
the paper named. Those added on 10 December were checked on their arXiv pages (title,
authors, date and abstract) by an automated reader on 10 to 12 December 2026. The
descriptions are less certain: most come from abstracts, search summaries or memory, and a
few from an automated reader. The "Known from" columns say which. No
paper had been read in full by the author when this was written.

**Two jobs, two parts.** "A route through everything that was done" is for understanding
the project's own work, and needs the repository more than papers. The reading passes
after it are for placing the work: what is already known, and how each adapter was
trained.

## The project in five lines

1. **Rank 1.** Each few-step adapter is close to one direction per layer (results,
   sections 1 and 7; at 5,000 captions and on SDXL and SD3 Medium in sections 7, 9, 17).
2. **Agreement.** Independent methods partly agree on that direction, on four base models
   and in function (sections 2, 5, 6 and 11). Against directions that follow the base
   model's activations the margin is smaller, and clear layer by layer only for the
   three closest methods (section 26).
3. **A constant.** The direction acts almost like one fixed vector added to each layer's
   output, for four of five methods (sections 4, 7, 9, 15 and 17). With one vector per
   layer and step it holds for all five and for a sixth method held back, and the adapter
   without that vector keeps almost none of its gain (sections 20 and 21). A style LoRA
   is mostly such a vector too. Without it a style LoRA keeps 17% to 38% of its effect
   and a few-step adapter 3% to 12%, with guidance, without it and at 4 steps on top of
   LCM-LoRA: a difference of degree, large on one style LoRA of three (section 24).
4. **Use.** With the direction fixed, about a thousand trained strengths give few-step
   sampling, 0.2 to 0.8 PickScore points below the public adapters (section 8).
5. **Origin.** The gradients of four few-step losses at the base weights already point
   along the shared direction (sections 12, 13 and 18).

Reading has two jobs: to find out which of these is already known, and to learn how each
adapter was trained.

## A route through everything that was done

Twelve stages, about one sitting each. Start every stage with the matching part of
[plan-explained.md](plan-explained.md), which uses no jargon, then the results section,
then the script. A stage is done when its questions can be answered without looking.

| # | Stage | Results sections | Code in `scripts/study/` | Questions to be able to answer |
|---|---|---|---|---|
| 1 | What an adapter's change is: LoRA, the singular value decomposition, rank 1 | 1; plan-explained 3 to 5 | `adapters.py` (`factorize`, `rank1`, `bench`) | What are `u`, `v` and `s` of one direction? Why is the top direction the best rank-1 copy of a layer's change? What does "93% to 98% of the energy" count? |
| 2 | Agreement between methods, and its controls | 2, 5, 6, 26 | `s1_weights.py`, `s5_lineage.py`, `s8_other_models.py`, `s9_full_models.py`, `s27_nulls.py` (`null`, `against_null`, `signed`) | Why do two unrelated directions give a cosine of about 0.02 and not 0? What would it mean if style adapters agreed at 0.5? How is "one adapter was trained from another" ruled out? Why is a random vector a weak reference when a layer's outputs have an effective rank of 27? Why is one layer a hard test for a number that is a mean over a hundred layers? What does it say that style LoRAs agree with the methods less than directions drawn from the activations do? |
| 3 | Testing a reduced adapter by its images | 1, 3 | `s2_function.py`, `s6_strength.py` | What does recovery measure, and what can it not see? Which single number is tuned when a direction is borrowed, and on which prompts? |
| 4 | The constant: from `s · u · (v · x)` to a fixed vector | 4, 15 | `s3_mechanism.py`, `s17_layer_types.py` | Why can `v · x` be replaced by its mean? In which layers does that fail, and why does the start token matter there? What do "two constants" add, and are they still the same for every prompt? |
| 5 | Measuring quality at scale | 7, both parts | `s7_quality.py`, `s7_score.py`, `s7_seeds.py` | What do PickScore, CMMD, FID and KID each measure? Why are differences paired by caption, and what does the bootstrap interval say? What is "gain kept" divided by? Why is FID at 500 images not comparable with FID at 5,000? Why must a threshold be fixed before the results are read? |
| 6 | Where in the network the effect sits | 10 | `s12_ablation.py` | What is removed in an ablation, and what is the difference between "removing the up blocks loses it" and "keeping only them keeps it"? |
| 7 | An adapter built from other methods, and other step counts | 11, 14, 28 | `s13_transfer.py`, `s16_steps.py`, `s19_steps_transfer.py`, `s25_step_counts.py` | What exactly comes from the other four methods and what from the host? Why do PCM and Hyper-SD keep less? What does section 14 show about Hyper-SD alone, and what about independent methods? Why is the bias read again at each step count and not carried over from 4 steps, and why does one step leave nothing to average? |
| 8 | Training the strengths | 8, both parts | `s10_train_shift.py` (`teacher_data`, `stepper`, `optimizer`) | What is the teacher, what is the loss, and which numbers are trained? Why is a random direction the control? Why did the comparison with the free vector change twice (learning rate, then training length)? |
| 9 | Where the direction comes from: four loss gradients | 12, 13, 18 | `s14_gradient.py`, `s15_loss_gradient.py`, `s21_other_losses.py` (`distribution_matching`, `adversarial`, `fit_head`) | What is a gradient "at the base weights", and why is no adapter involved? What is the second network of a distribution-matching loss and of an adversarial loss, and what does "in its starting state" mean for each? Why does the distribution-matching gradient at the start equal the guidance term? |
| 10 | Other models: SDXL, fine-tunes, SD3 Medium, FLUX.1-dev | 9, 16, 17 | `s11_sdxl.py`, `s18_finetunes.py`, `s20_transformers.py` (`HOSTS`, `load_factors`) | Why is "constants fitted on the base model, used on a fine-tune" a harder test than fitting them again? What differs between a flow-matching model's sampler and DDIM? Why does the FLUX.1-dev test decide nothing, and what test would? |
| 11 | How the GPU run was organised | [gpu-plan.md](gpu-plan.md) | `src/wspd/store.py` (`claim`); the queue scripts in `runs/pod/queue/` | How do several copies of one command share the work? What is deleted after scoring and what is kept? Which files came back to the laptop, and what can no longer be recomputed without the pod's volume? |
| 12 | The two parts of an adapter, and what the gain is measured from | 19, 20, 21, 22, 23, 24, 25, 27, 29; plan-explained 9 | `s29_margins.py`, `s22_necessity.py` (`measure`, `bias_hooks`, `fit`), `s36_yoso.py`, `s23_solvers.py` (`guided`, `table`), `s38_by_caption.py` (`repeatable`, `by_kind`), `s24_specificity.py` (`consistent`, `along`, `fit_stacked`, `moments`), `s41_diversity.py` (`between_seeds`, `set_measures`), `s26_fidelity.py` (`path_of`, `replay`), `s39_with_guidance.py` | What is the bias of an adapter, and why is it one vector per layer and step? Why must the mean of the remainder be measured again on its own sampling path? What do the sign-flipped, random and layer-shuffled controls each rule out? What changes when the gain is measured from the base model with guidance? Why is the cost counted in network evaluations, and what does the base model reach at 4, 8 and 16 of them? Why is a method that was held back worth more than a sixth method that was not? Why does a correlation between two seeds tell whether a loss belongs to the caption? Why does an image that has nothing to do with a LoRA score about 50% when its move is projected on the LoRA's move of the same caption, and zero on the mean move of the other captions? Why does a style LoRA have to be split without guidance and on top of LCM-LoRA at 4 steps before its rest can be compared with a few-step adapter's, and what does a mean taken per image settle that a fitted bias cannot? Why can two forms score the same and still be different functions, and what does replaying the adapter's own inputs settle? Why does a fixed offset at the network's output explain nothing when a fixed vector at every layer explains over 90%? With guidance, why is the gain measured from the base model at the same guidance, and why can the remainder's share rise while its points stay the same? |

Three things to keep apart while going through it:

- **What was measured and what is our reading of it.** "Flash Diffusion keeps 80% with one
  constant" is measured. "Because attention looks mostly at the start token" is an
  explanation, supported by section 15's test and its repeat on fresh captions.
- **Which definitions are our own.** The teacher-matching loss of section 8 and the two
  second networks of section 18 are choices made here, not any method's training.
- **Where the claim stops.** One constant per layer is a result for four of five methods;
  one bias per layer and step is a result for all five, at 500 captions and one seed
  (two seeds on 200 of them).
  The transfer is full on three hosts and partial on two. Trained strengths stay 0.2 to
  0.8 points below the public adapters. FLUX.1-dev is undecided. With guidance and a
  better solver the base model reaches LCM-LoRA and TCD at four times their cost (section
  22).

## First pass: eight readings

About two days. For each paper write three lines: what it claims, what it leaves open,
and which sentence of the proposal it affects. Statements of the form "this paper does
not do X" matter most for positioning and are the least reliable in our notes, so check
those first.

| # | Read | Question to answer | Affects |
|---|---|---|---|
| 1 | LoRA, [2106.09685](https://arxiv.org/abs/2106.09685), section 7 only | How do they compare the subspaces of two adapters? Our cosine measure descends from it | H1, H2 |
| 2 | LCM, [2310.04378](https://arxiv.org/abs/2310.04378), the loss; then LCM-LoRA, [2311.05556](https://arxiv.org/abs/2311.05556) | How exactly are the consistency loss and the guidance scale `w` set up? Section 13 takes the gradient of this loss | H4, section 13 |
| 3 | WaDi, [2603.08258](https://arxiv.org/abs/2603.08258), in full | Does it compare two distillation methods anywhere? What is the lowest rank it tries? Does it mention a per-layer constant? | Positioning of H1 and H2 |
| 4 | Intruder dimensions, [2410.21228](https://arxiv.org/abs/2410.21228) | Could our top direction be an intruder dimension? What does it say about full fine-tuning (compare section 6)? | H1 |
| 5 | LoRA-GA, [2407.05000](https://arxiv.org/abs/2407.05000), and LoRA-One, [2502.01235](https://arxiv.org/abs/2502.01235) | Do they show that a trained adapter's direction equals the first gradient's, and for which models? Anything on diffusion, or on several losses sharing a direction? | H4, sections 12 and 13 |
| 6 | MTEO, [2603.22375](https://arxiv.org/abs/2603.22375) | What exactly is trained, how many numbers, and what does it score at 4 steps on SD 1.5? It is the baseline named in experiment E4 | H3, H4 |
| 7 | BitFit, [2106.10199](https://arxiv.org/abs/2106.10199), and DiffFit, [2304.06648](https://arxiv.org/abs/2304.06648), skim | How is "one fixed vector per layer" different from bias tuning? | H3 |
| 8 | Method sections of TCD, [2402.19159](https://arxiv.org/abs/2402.19159); PCM, [2405.18407](https://arxiv.org/abs/2405.18407); Hyper-SD, [2404.13686](https://arxiv.org/abs/2404.13686); Flash Diffusion, [2406.02347](https://arxiv.org/abs/2406.02347) | For each: teacher, training data, LoRA rank, target layers, guidance scale, losses. Fill one table | H2, and the shared-training-data risk |

- **Reading 5 carries the most risk.** Both papers are known from abstracts only, and the
  one-page proposal already states that the direction can be read from the base model.
  "This is what LoRA theory predicts" is the most likely objection.
- **Reading 8 gives the first answer to the shared-data question.** The results list
  "shared training data is not ruled out" as a limit. The papers say what each method
  trained on.

## Added on 4 December 2026: seven readings for the paper plan

A search on 3 and 4 December found the work closest to a paper built on these results
(section 11 of the literature review). These decide how the paper is placed, so they come
before the rest of the list below. The first two were read by an automated reader and
their main figures were checked against the papers' text; the others were read by the
automated reader only.

| # | Read | Question to answer | Affects |
|---|---|---|---|
| 1 | RL post-training is activation steering, [2611.26627](https://arxiv.org/abs/2611.26627), in full | What are its training-free vectors, and why do they recover only 12% to 79% when fitted ones recover 90% to 96%? What does its limitations section decline to claim? How does it compute intervals for a share? | The contrast the paper plan rests on; the evaluation format |
| 2 | On Potentiality and Actuality of Foundation Models, [2611.32991](https://arxiv.org/abs/2611.32991), sections 2 and 3 | How is the shared part of a LoRA's output defined? What do the "remove the shared part" arm (61% kept) and the random-LoRA control (cosine 0.66) show? | Whether "an adapter is a bias" is specific to few-step adapters |
| 3 | Decoupled DMD, [2511.22677](https://arxiv.org/abs/2511.22677) | Which term of the distribution-matching gradient is called the engine? Is it the guidance direction that section 18 measured at the base weights? | The objection "this is distilled guidance" |
| 4 | Guidance Matters, [2602.22570](https://arxiv.org/abs/2602.22570) | How is the effective guidance scale of a method computed, and which scorers rise with guidance? | How section 7's gains have to be compared with a guided base |
| 5 | ReSeed, [2610.37110](https://arxiv.org/abs/2610.37110), again, and ReDiverse, [2611.18550](https://arxiv.org/abs/2611.18550) | How is same-prompt diversity measured (prompts, seeds, features)? Where do they place the loss? | The diversity observation in the paper plan |
| 6 | LoRA-One, [2502.01235](https://arxiv.org/abs/2502.01235), the assumptions; then section 2 of [2512.04299](https://arxiv.org/abs/2512.04299) | Are the inputs assumed centred? What exactly is proved about a mean-induced spike, and for which matrix (activations or gradient)? | The mechanism: a LoRA writes a bias through the mean input |
| 7 | The ICLR 2027 review threads of ReSeed and of 2611.32991 on OpenReview | What do reviewers ask of a paper whose claim is "it is a bias"? The pages ask for a browser check, so the automated reader could not open them | Which experiments a reviewer will expect |

## Added on 10 December 2026: seven readings for the December run

A search on 10 December looked for the work that the new studies answer to (section 12 of
the literature review). These come before the second pass, after the readings of 4
December. All seven are known only from their arXiv pages, and for WaDi's journal version
also from its appendix B-B, read by an automated reader on 12 December.

| # | Read | Question to answer | Affects |
|---|---|---|---|
| 1 | One Offset, Many Models, [2611.39674](https://arxiv.org/abs/2611.39674) | How is its offset read from a weight update, and what is left of the gain without it? Is its "shared offset" the same across groups? | Study 22's and study 40's split; whether the design is still the project's own (concurrent work) |
| 2 | Towards Understanding the Mechanisms of Classifier-Free Guidance, [2505.19210](https://arxiv.org/abs/2505.19210) | What is its mean-shift term, does it depend on the sample, and at which noise levels does the linear picture hold? | Study 55 (b); the reading "mostly guidance" |
| 3 | WaDi's journal version, [2612.12549](https://arxiv.org/abs/2612.12549), appendix B-B | How are the norm change and the direction change of a layer defined, and how are layers averaged? | Study 58's WaDi reading |
| 4 | Visualizing Distribution Coverage, [2609.38853](https://arxiv.org/abs/2609.38853) | How is pass@k computed from many images of one prompt, and which distillation objectives lose coverage? | Study 47's coverage reading |
| 5 | Crowded in B-Space, [2604.16826](https://arxiv.org/abs/2604.16826); LoRASpace, [2610.27444](https://arxiv.org/abs/2610.27444) | How much do unrelated LoRAs on one base share output directions, and against what reference? | Study 58's pool of 29 LoRAs; "agreement is specific to distillation" |
| 6 | Align Your Steps, [2404.14507](https://arxiv.org/abs/2404.14507); guidance in a limited interval, [2404.07724](https://arxiv.org/abs/2404.07724) | Which timesteps and which guidance interval do they give for Stable Diffusion at few steps? | Study 53 and rule 1.2: the base model at its best without training |
| 7 | Optimal ablation, [2409.09951](https://arxiv.org/abs/2409.09951) | How do zero, mean, optimal and resample ablation differ, and why can a mean put back be off-distribution? | The names of studies 22, 40 and 57's arms |

## Background

Read these first only if a point is shaky.

- **Sampling.** DDPM ([2006.11239](https://arxiv.org/abs/2006.11239)), then DDIM
  ([2010.02502](https://arxiv.org/abs/2010.02502)), the sampler used for PCM, Hyper-SD
  and the training pilot.
- **Latent diffusion and guidance.** Stable Diffusion denoises in a compressed latent
  space ([2112.10752](https://arxiv.org/abs/2112.10752)). Classifier-free guidance runs
  the network twice per step ([2207.12598](https://arxiv.org/abs/2207.12598)); the
  adapters are run without it.
- **The metrics the results use.** CLIP ([2103.00020](https://arxiv.org/abs/2103.00020)),
  LPIPS ([1801.03924](https://arxiv.org/abs/1801.03924)), FID
  ([1706.08500](https://arxiv.org/abs/1706.08500)) in its clean-FID form
  ([2104.11222](https://arxiv.org/abs/2104.11222)), KID
  ([1801.01401](https://arxiv.org/abs/1801.01401)), CMMD
  ([2401.09603](https://arxiv.org/abs/2401.09603)) and PickScore
  ([2305.01569](https://arxiv.org/abs/2305.01569)). Know what each one cannot see. The
  captions and photos are MS-COCO ([1405.0312](https://arxiv.org/abs/1405.0312)).
- **Statistics.** The paired bootstrap: the same captions under two versions, the
  difference per caption, and an interval from resampling the captions. Any introductory
  text covers it. It is behind every interval in the results.
- **Statistics of the December run** (the [analysis plan](../docs/ANALYSIS_PLAN.md)).
  *Non-inferiority:* a form is "not worse" than the full adapter when the lower end of the
  95% bootstrap interval of the paired difference (form minus adapter, over captions) is
  above −0.1 PickScore points. It does not show that the two are equal: a form that
  passes may be worse by less than the margin, or better. *Holm's correction:* with
  several one-sided p-values in one family (here HPS v2.1 and ImageReward within a
  method), sort them, test the smallest at the level α divided by their number, the next
  at α divided by one fewer, and stop at the first that fails; the chance of any false
  claim in the family stays at most α. *pass@k:* for a prompt with m images of which c
  are correct, 1 − C(m − c, k) / C(m, k), the chance that at least one of k images drawn
  from them is correct; at k = 1 it is the plain share, and a larger k asks how much of
  what the prompt allows a model covers. *A distance against a seed-to-seed floor:* the
  cosine distance in DINOv2's image embedding between a form's image and the full
  adapter's image of the same caption and noise, its median over captions divided by the
  median distance between the adapter's own images of two seeds. 0 is the same image, 1 is
  as far as another seed; study 59's rule asks for 0.5 or less.
- **Flow matching.** SD3 Medium and FLUX.1-dev are trained with it
  ([2210.02747](https://arxiv.org/abs/2210.02747); rectified flow,
  [2209.03003](https://arxiv.org/abs/2209.03003)) and sampled with Euler steps on a shifted
  time grid, not with DDIM. Needed for section 17.
- **Training.** Adam ([1412.6980](https://arxiv.org/abs/1412.6980)) and the cosine decay
  of the learning rate ([1608.03983](https://arxiv.org/abs/1608.03983)), both used in
  section 8.
- **Linear algebra.** The Eckart-Young theorem (why keeping the top singular directions
  is the best low-rank approximation) and principal angles between subspaces.

## Second pass, by topic

"Known from": **reader** = read in full or in main text by an automated reader,
**search** = abstract, summary or snippet from a web search, **memory** = description
written from memory, **arXiv page** = title, authors, date and abstract checked on the
arXiv page by an automated reader on 10 to 12 December 2026.

### The methods behind the adapters

| Paper | Why | Known from |
|---|---|---|
| Progressive distillation, [2202.00512](https://arxiv.org/abs/2202.00512); consistency models, [2303.01469](https://arxiv.org/abs/2303.01469) | How a student learns to skip steps | memory |
| Guidance distillation, Meng et al., [2210.03142](https://arxiv.org/abs/2210.03142) | Guidance built into the student; needed for the guidance question | memory |
| DMD, [2311.18828](https://arxiv.org/abs/2311.18828); DMD2, [2405.14867](https://arxiv.org/abs/2405.14867) | Distribution matching. DMD2 is a method in the SDXL test and a full fine-tune in section 6, and section 18 takes its loss's gradient | memory |
| ADD / SDXL-Turbo, [2311.17042](https://arxiv.org/abs/2311.17042); SDXL-Lightning, [2402.13929](https://arxiv.org/abs/2402.13929); LADD, [2403.12015](https://arxiv.org/abs/2403.12015) | Adversarial losses and their discriminators. Section 18 takes the gradient of one, with a small discriminator of our own | memory |
| TDD, [2409.01347](https://arxiv.org/abs/2409.01347) | A method in the SDXL and FLUX comparisons. In section 17 its FLUX.1-dev adapter adds nothing measurable at 8 steps, so check the settings its release recommends | memory |
| Rectified flow, [2209.03003](https://arxiv.org/abs/2209.03003); InstaFlow, [2309.06380](https://arxiv.org/abs/2309.06380); PeRFlow, [2405.07510](https://arxiv.org/abs/2405.07510) | Flow straightening. The 2-rectified-flow model is the weakest match in section 6 | memory; PeRFlow search |
| SDXL, [2307.01952](https://arxiv.org/abs/2307.01952); SD3, [2403.03206](https://arxiv.org/abs/2403.03206) | The other base models. For section 17, from the SD3 paper: the rectified-flow training, the shift of the time grid, and the separate streams for text and image tokens | memory |
| The model cards of [FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev) and [FLUX.1-Turbo-Alpha](https://huggingface.co/alimama-creative/FLUX.1-Turbo-Alpha) | Neither has a paper cited here. FLUX.1-dev is described as guidance-distilled; whether that is why it is already close to its adapters at 8 steps is a question section 17 leaves open | memory |

### LoRA and what its spectra mean

| Paper | Why | Known from |
|---|---|---|
| Intrinsic dimension, Aghajanyan et al., [2012.13255](https://arxiv.org/abs/2012.13255) | The general claim that fine-tuning moves in few directions | memory |
| Task arithmetic, Ilharco et al., [2212.04089](https://arxiv.org/abs/2212.04089) | The vocabulary of weight changes as vectors; LCM-LoRA's "acceleration vector" comes from it | memory |
| Weight-space geometry of offline reasoning training, [2606.23740](https://arxiv.org/abs/2606.23740) | Reports that the output side of a LoRA agrees across seeds and the input side does not. Compare our output and input sides | search |
| Compress then Serve, [2407.00066](https://arxiv.org/abs/2407.00066); 1LoRA (Quercia et al., WACV 2026) | Truncating adapters and rank-one adapters are prior art; cite them as such | search |

### Weights of distilled models

| Paper | Why | Known from |
|---|---|---|
| CASA, [2605.01929](https://arxiv.org/abs/2605.01929) | Distillation and LoRA rotate singular subspaces and leave singular values nearly unchanged | search |
| DART, [2609.20051](https://arxiv.org/abs/2609.20051) | Singular values and subspace rotation when reusing LoRAs on few-step video models | reader |
| Gandikota and Bau, [2503.10637](https://arxiv.org/abs/2503.10637) | What distillation changes in a model's behaviour | search |
| Zheng and Yang, [2405.20750](https://arxiv.org/abs/2405.20750) | One-step distillation with most convolutions frozen. Compare with section 10, where convolutions matter most | search |
| B-LoRA, [2403.14572](https://arxiv.org/abs/2403.14572) | The precedent for block-level analysis | search |
| FreeU, [2309.11497](https://arxiv.org/abs/2309.11497) | Backbone against skip features; context for "the up blocks carry it" | memory |
| StudentProbe, [2612.10628](https://arxiv.org/abs/2612.10628) | Distilled video students keep their teachers' attention and features; concurrent | arXiv page |

### Constants and few trained numbers

| Paper | Why | Known from |
|---|---|---|
| ReSeed, [2610.37110](https://arxiv.org/abs/2610.37110) | Adds a constant bias per block to a distilled student, for diversity | reader |
| Epsilon Scaling, [2308.15321](https://arxiv.org/abs/2308.15321); Time-Shift Sampler, [2305.15583](https://arxiv.org/abs/2305.15583) | Step-dependent corrections in the sampler; related to a constant per step | search |
| Bias-only adaptation, [2505.18706](https://arxiv.org/abs/2505.18706); RED, [2402.15179](https://arxiv.org/abs/2402.15179); ReFT, [2404.03592](https://arxiv.org/abs/2404.03592) | A trained vector per layer, or a trained edit of the hidden states, stands in for a fine-tune of a language model. The form of studies 28 and 50 is known | arXiv page |
| Prefix-tuning theory, [2310.19698](https://arxiv.org/abs/2310.19698); learned biases on random weights, [2407.00957](https://arxiv.org/abs/2407.00957) | What a fixed bias at a layer's output can do, and why a trained bias that works proves little alone | arXiv page |
| Subliminal learning, [2606.00995](https://arxiv.org/abs/2606.00995) | A student of a steered teacher learns the steering vector: a reason a distilled LoRA could write a bias | arXiv page |
| Bespoke solvers, [2310.19075](https://arxiv.org/abs/2310.19075), and their non-stationary form, [2403.01329](https://arxiv.org/abs/2403.01329); DPM-Solver-v3, [2310.13268](https://arxiv.org/abs/2310.13268); the timestep tuner, [2310.09469](https://arxiv.org/abs/2310.09469) | A few numbers shared by all inputs, on the sampler side; what studies 53 and 55 (a) set the bias against | arXiv page |
| DICE, [2502.03726](https://arxiv.org/abs/2502.03726); A Noise is Worth Diffusion Guidance, [2412.03895](https://arxiv.org/abs/2412.03895) | Guidance moved into the text embedding or the start noise; study 55's text shift and moved start latent | arXiv page |
| Common noise schedules are flawed, [2305.08891](https://arxiv.org/abs/2305.08891); One More Step, [2311.15744](https://arxiv.org/abs/2311.15744) | Brightness fixed by prompt-independent changes; why study 54 asks whether the gain is colour and tone | arXiv page |

### Shared structure across separately trained networks

| Paper | Why | Known from |
|---|---|---|
| EigenLoRAx, [2502.04700](https://arxiv.org/abs/2502.04700); the Universal Weight Subspace Hypothesis, [2512.05117](https://arxiv.org/abs/2512.05117); Share, [2602.06043](https://arxiv.org/abs/2602.06043) | The competing general claim that LoRAs share a subspace (see below) | search; the second reader |
| SVCCA, [1706.05806](https://arxiv.org/abs/1706.05806); CKA, [1905.00414](https://arxiv.org/abs/1905.00414) | Similarity measures and how they mislead without baselines | memory |
| Platonic Representation Hypothesis, [2405.07987](https://arxiv.org/abs/2405.07987); Git Re-Basin, [2209.04836](https://arxiv.org/abs/2209.04836) | Convergence of separately trained models; why a shared frozen base makes our comparison easier | memory |
| Backbone-specific LoRA geometry, [2611.27201](https://arxiv.org/abs/2611.27201); emergent misalignment, [2506.11618](https://arxiv.org/abs/2506.11618) | LoRA directions carry their backbone's signature; different fine-tunes for one behaviour share a direction. What agreement between methods has to exceed | arXiv page |
| On Task Vectors and Gradients, [2508.16082](https://arxiv.org/abs/2508.16082); LoRA-Squeeze, [2602.10993](https://arxiv.org/abs/2602.10993) | A weight change follows the first gradient; a LoRA cut to a low rank can beat one trained there. Sections 12 and 8, and study 35's rank ladder | arXiv page |

### Evaluation

| Paper | Why | Known from |
|---|---|---|
| HPSv2, [2306.09341](https://arxiv.org/abs/2306.09341); ImageReward, [2304.05977](https://arxiv.org/abs/2304.05977) | Other preference scores; a second one would back up PickScore | memory |
| Guidance Matters, [2602.22570](https://arxiv.org/abs/2602.22570); AGD, [2503.07274](https://arxiv.org/abs/2503.07274) | Few-step evaluation is confounded by built-in guidance | search |
| Effectively unbiased FID, [1911.07023](https://arxiv.org/abs/1911.07023) | How FID depends on the number of images; why section 7's 500-image and 5,000-image values differ so much | memory |
| Improved precision and recall, [1904.06991](https://arxiv.org/abs/1904.06991) | Separates fidelity from diversity. A way to ask why a constant gives a lower FID than the full adapter on three methods (section 7) | memory |
| Exposing flaws of evaluation metrics, [2306.04675](https://arxiv.org/abs/2306.04675) | FID misses diffusion models' quality; DINOv2's embedding instead. Studies 46 and 59 | arXiv page |
| GenEval 2, [2512.16853](https://arxiv.org/abs/2512.16853); HPSv3, [2508.03789](https://arxiv.org/abs/2508.03789) | GenEval has drifted and saturated; a newer preference score. Neither is in the December run | arXiv page |
| Follow-Your-Preference++, nine reward models compared, [2606.03216](https://arxiv.org/abs/2606.03216); Inconsistencies in consistency models, [2411.08954](https://arxiv.org/abs/2411.08954) | Preference scores have biases of their own; closeness to a teacher is not quality. Why study 59 reads images apart from scores | arXiv page |

### How the shared-subspace papers relate to this project

EigenLoRAx takes many trained LoRAs for one base model, runs a principal-component
analysis across them, and finds a small subspace they share. The Universal Weight Subspace
Hypothesis turns that into a general claim.

- **"Adapters share a subspace" is therefore not a headline on its own.** The project's
  claim is narrower: adapters that differ by distillation objective share a direction that
  style adapters do not.
- **Their prediction for our control held only in part.** Style adapters are concentrated
  too (90% to 95% of the energy in the top direction), but they do not share output
  directions with each other or with the acceleration adapters (0.02 to 0.07).
- **It offers a method.** Its extraction of shared directions is an alternative to our
  consensus direction, and training only coefficients on shared directions is close to the
  pilot of section 8.

## Reading the GPU runs call for

Three checks, each against a claim the results now make. Do them after the first pass.

| # | Read | Question to answer | Affects |
|---|---|---|---|
| A | DMD2, [2405.14867](https://arxiv.org/abs/2405.14867), the method section; Flash Diffusion's losses, [2406.02347](https://arxiv.org/abs/2406.02347); the discriminator of SDXL-Lightning, [2402.13929](https://arxiv.org/abs/2402.13929) | How does each start and update the "fake" model and the discriminator? Is "the fake model starts as a copy of the base model" true for them? Does a small head on bottleneck features, trained on a few hundred images, resemble their discriminator enough to speak of "an adversarial loss"? | Section 18, and the sentence "four losses point the same way" |
| B | The release notes of the six adapters of section 17 (Hyper-SD, PCM and Flash Diffusion for SD3 Medium; Hyper-SD, Turbo-Alpha and TDD for FLUX.1-dev), and the sampling part of the SD3 paper, [2403.03206](https://arxiv.org/abs/2403.03206) | Are the steps, guidance, LoRA scale and sampler we used the recommended ones? At how many steps does FLUX.1-dev without an adapter fail, so that a test there would have room? | Section 17, and the plan for a second FLUX.1-dev test |
| C | Effectively unbiased FID, [1911.07023](https://arxiv.org/abs/1911.07023); precision and recall, [1904.06991](https://arxiv.org/abs/1904.06991) | Can our FID at 5,000 images be put beside published numbers at all? Would a constant per layer lower FID by losing diversity, and how would that show? | Section 7, and the open question about the constant's FID |

- **Check A carries the most risk of the three.** Section 18's definitions are our own,
  and a reader who knows these methods will ask first whether they are faithful.

## What reading cannot supply

- **Scale.** Done on 29 and 30 November on a rented GPU machine: FID on 5,000 captions
  with three seeds, function tests on SD3 and FLUX, and the gradients of adversarial and
  distribution-matching losses (results sections 7, 17 and 18).
- **The thresholds.** What counts as "holds" at 5,000 captions was proposed before the run
  and was not agreed in time. For the December run it is settled: the advisor agreed on
  10 December 2026 to the [analysis plan](../docs/ANALYSIS_PLAN.md), with a margin of
  0.1 PickScore points and a test on captions that nothing has used.
- **The shared-data question in full.** The papers say what each method trained on. Only
  training our own adapters on separate data would settle it.
- **Writing.** Read two recent analysis papers from the target venue for structure. The
  intruder-dimensions paper is a good model.

## Getting to know the code

Every script starts with a description of what it asks and how to run it. Read that first.

1. Run `.venv/bin/python scripts/study/s1_weights.py`. It compares weights only and
   generates no image. Read `scripts/study/adapters.py` until `factorize` and the
   bench's `install` are clear.
2. Read `scripts/study/s14_gradient.py` next to section 12 of the results. It is the
   shortest route from the base model to the shared direction.
3. Follow one number from image to table: `s7_quality.py` writes one image per caption and
   arm, `s7_score.py` turns each folder into per-image scores and a table, and
   `s7_seeds.py` combines the seeds. The arms are listed at the top of `s7_quality.py`,
   and `fit_constants` and `token_constants` there are the whole of "one constant" and
   "two constants".
4. Read `s10_train_shift.py` from `teacher_data` to `main` next to section 8: the teacher,
   the loss at each of the four steps, and the few lines that decide what is trained.
5. Read `s21_other_losses.py` next to section 18. `distribution_matching` is short;
   `adversarial` and `fit_head` show what "a discriminator in its starting state" had to
   mean in practice.
6. `s20_transformers.py` has the settings of each SD3 and FLUX adapter in one table
   (`HOSTS`), which is the quickest way to see what section 17 ran.
7. Without a GPU, the image sheets can be made again from the images copied back from the
   GPU run: `WSP_RUNS_DIR=runs/pod .venv/bin/python scripts/study/fig_sheets.py`. The
   per-image scores behind every table are in `runs/pod/study/quality_features/`.
8. `.venv/bin/pytest` runs the eleven fast checks in `tests/`, with no model download.
9. The other scripts and their order are listed at the end of
   [`docs/RESULTS.md`](../docs/RESULTS.md).

## How the idea got here

- **11 November.** A pilot on LCM-LoRA alone said: effectively rank 4, mostly in the
  decoder, time path idle. That version of the idea is kept in
  [01-anatomy-of-acceleration-adapters.md](01-anatomy-of-acceleration-adapters.md).
- **15 and 16 November.** The first study on nine adapters sharpened rank 4 to rank 1 and
  found the agreement between methods and the constant.
- **19 to 21 November.** Other base models, full fine-tunes, quality metrics, the transfer
  test, the training pilot and the gradient direction (sections 5 to 13).
- **24 November.** Step counts, the constant by layer type with the reason Flash Diffusion
  was the exception, fine-tuned models, and the training pilot with searched learning
  rates (sections 14 to 16, and 8 and 12 revised).
- **29 and 30 November.** The runs at scale on a rented GPU machine: the main test at
  5,000 captions and three seeds, longer training, SDXL and the fine-tunes at 500
  captions, the transfer test at 1,000, SD3 Medium and FLUX.1-dev in function, and two
  more loss gradients (sections 7 to 18). The main results held; the constant stays a
  claim about four of five methods, and trained strengths stay below the public adapters.
- **3 and 4 December.** A plan for a paper ([paper-plan.md](paper-plan.md)) and a search
  for the closest work. Two papers of November 2026 make the same kind of claim for RL
  post-training and for language-model LoRAs, so the plan now rests on what they do not
  have: agreement between independent methods, a constant read off without training, the
  gradient account, and tests of necessity, of guidance and of other kinds of LoRA.
- **From 5 December.** The laptop tests of that plan, stopped on 6 December; the rest is
  left for a rented GPU, and its scripts (studies 43 to 52) were written by 9 December
  without results so far. The first results: the scores of
  the run at scale read against a margin and against the base model with guidance; the
  bias alone and the adapter without it, where the bias keeps 97% to 101% of the gain and
  the rest 0% to 12% (500 captions; 2% to 19% once the mean is read from COCO captions);
  a sixth method, YOSO, that behaves the same; the base model with guidance and three
  solvers at equal cost, which is 0.69 to 1.29 points below the adapters at twice their
  cost and level with two of them at four times; and the scores read caption by caption,
  where the constants lose a little on captions with people and the bias does not in
  PickScore (sections 19 to 23). On 6 December the same split was made for two style
  LoRAs: the bias alone keeps 77% and 81% of the shift they give every image, and the
  LoRA without it still 43% and 67%, where a few-step adapter keeps 0% to 5% (section
  24). The stored embeddings of the run at scale were read for how varied each form's
  images are: the constants give more varied images than the adapter they came from, at
  equal score (section 25).
- **14 December.** The code was read against the analysis plan. What that found is
  corrected, with no rule changed: the rule reader holds a rule only on a whole table, the
  held-out captions open only on an exact switch, and a trained vector carries a record
  of its training. Two readings are open and go to the advisor before the held-out
  captions are used: what a share divides by, and the image-set part of the main rule
  (analysis plan, section of 14 December). Side results that could be short papers are
  noted in [workshop-ideas.md](workshop-ideas.md).
- **10 to 13 December.** The advisor agreed to the
  [analysis plan](../docs/ANALYSIS_PLAN.md) on 10 December. Studies 53 to 59 were written
  for the December run: the base model under more samplers, a colour and tone null,
  guidance and timestep readings of the bias, its geometry, an exchange of the adapter's
  output between images, a pool of 29 unrelated LoRAs, and image-level readings. On 13
  December three optional studies followed: two fully fine-tuned students against their
  LoRA twins (60), teachers with a planted constant (61), and the bias on fine-tuned
  checkpoints (62). All of them ran from 14 to 19 December 2026 on a rented machine;
  their results are in the [README](../README.md) and the paper draft
  ([`paper/`](../paper/)), not in this guide. A search of 10 December placed the
  work they answer to (section 12 of the literature review, and the seven readings of 10
  December above).
