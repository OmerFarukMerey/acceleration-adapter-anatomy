# Source checks for the rank-one revision

Internal editorial record, excluded from the submission. Checked 31 December 2026. On 1 January 2027 the first ten comparisons below were checked against the authors' manuscripts and publication records, including the bylines, titles and the passages listed. The keys refer to [references.bib](references.bib). A preprint citation records the public manuscript, without asserting anything about later peer review. The checks concern what the papers and model cards say. They do not reproduce the cited experiments.

## Closest comparisons

| Key and source | Status | What to compare and where |
|---|---|---|
| [meral](https://arxiv.org/html/2611.26627v1) | 2026 preprint | §§3.2–3.3 interpret rank one as a direction with an input-dependent coefficient and fit block shifts to model velocities. §4.3 rescales mean shifts and tests an orthogonal component. §4.5 and Appendix D, Table S5 compare fitted shifts with size-matched LoRAs. S5 and the following text also report rank-one truncation of reward-tuned LoRAs. Appendix D separately tests average block changes against velocity error and norm-matched random directions against fitted steering. S68 compares two specified fixed axes at matched lengths at every site and step in released accelerators. |
| [wadicvpr](https://arxiv.org/html/2603.08258v1) | [CVPR 2026](https://cvpr.thecvf.com/Downloads/2026), [author record](https://arxiv.org/abs/2603.08258) | Fig. 2 and §§3.2–3.3 compare teacher and student weights and learn norm-preserving rotations of weight columns with low-rank angle matrices during distillation. Eq. 4 specifies the rotated weight. S68 changes the direction of the adapter output after training. |
| [wadiext](https://arxiv.org/html/2612.12549v1) | December 2026 preprint | Figs. 3–5 and §III-B extend the weight-rotation analysis to four-step video. Eq. 4 still acts on the weight columns. The author list differs from the CVPR version. |
| [squeeze](https://arxiv.org/html/2602.10993v2) | 2026 preprint | §3.1 and Fig. 4(b), discussion on performance collapse. In language models, post-training compression often works and can fail at an extreme reduction from rank 128 to one. Further training and direct low-rank training answer separate questions. |
| [xsp](https://arxiv.org/html/2611.40797v1) | 2026 preprint | §3.2 and Appendix A.1 use a regularized covariance-weighted truncated SVD on modulation layers. A biased projection adds the discarded operator applied to the calibration input mean, $(W-\widehat W)\mu$. Bias-free layers use uncentered second moments and retain zero bias. R applies the compensation principle to an adapter with a weight-derived projector and a separate output mean per step. |
| [chavan](https://aclanthology.org/2024.acl-long.130.pdf#page=4) | [ACL 2024, long paper](https://aclanthology.org/2024.acl-long.130/) | §3.2, Eqs. 4–5 replace the discarded feature eigenspace contribution by its calibration mean in a language model. This precedes the omitted-mean term in R. Their projector comes from feature covariance. R uses the leading left singular direction of the released update. |
| [elasticrank](https://arxiv.org/html/2612.36351v1) | December 2026 preprint | §3.1, Eqs. 4–8 factor an operator weighted by a regularized input second moment. ElasticRank selects nested rank prefixes per module and step under a latency budget (§4). S68 fixes one axis per adapter site by fitting four output means and tests generation. |
| [slimdiff](https://arxiv.org/html/2509.21498v2) | [2025 preprint, revised January 2026](https://arxiv.org/abs/2509.21498) | §§2.3–2.4, Eqs. 3–4 pool regularized input second moments across steps to guide structural compression. SlimDiff uses whitened SVD in attention and a Nyström approximation in feed-forward layers. S68 measures the effect of replacing adapter corrections. |
| [rediverse](https://arxiv.org/html/2611.18550v1) | 2026 preprint | §4.2, Eq. 2 and the following perturbation rule. ReDiverse-TF adds random variation at the first step along teacher principal directions estimated from centered activations across seeds for each prompt. S68 uses one uncentered axis fitted across calibration step means, shared across evaluation prompts. |
| [reseed](https://arxiv.org/html/2610.37110v1) | 2026 preprint | §4, Fig. 3 and Eqs. 5–6 fit constant first-step block biases against the teacher's interval-average velocity to recover diversity. The biases themselves contain no prompt or seed information. S68 extracts four step-specific corrections from an existing accelerator without optimizing a new adapter. |
| [groger](https://arxiv.org/html/2611.32991v1) | 2026 preprint | The shared component and input-dependent remainder are tested through retention and removal. §3 and Appendix E also train shift adapters. This is a precedent for both the decomposition and the constrained-training question. |
| [dang](https://arxiv.org/html/2611.39674v1) | 2026 preprint | §3 and Appendix H.1 isolate mean effects at changed matrices of language models for decisions and test the residual. This supports separating replacement from removal. |
| [mteo](https://arxiv.org/html/2603.22375v1) | 2026 preprint | Abstract and §3. Multi-layer time embedding optimization distills step- and layer-specific time embeddings while freezing the backbone. Here the fixed offsets come from evaluating a trained update. |
| [sinks](https://proceedings.mlr.press/v306/wu26ax.html) | ICML 2026 | The [paper](https://arxiv.org/abs/2605.09313) pairs interventions on attention score and value paths. The abstract distinguishes image changes from proxy metrics under weak suppression. |
| [sameseed](https://arxiv.org/html/2611.30728v1) | 2026 preprint | Abstract and Appendix E.3–4. Few-step flow sampling is compared to a 50-step reference, with a 100-step sensitivity check. Our anchor is the same four-step model with the full update. |
| [defaultshift](https://arxiv.org/abs/2608.21784) | 2026 preprint, authors report AAAI 2027 acceptance | [§3](https://arxiv.org/html/2608.21784v1) audits the distribution of unspecified attributes under acceleration. Our detector checks specified targets and cannot evaluate this distributional question. |

## Model provenance and practice

- [stepx](https://arxiv.org/abs/2611.04386) is the 2026 paper on multi-teacher on-policy distillation. The [stepxcard](https://huggingface.co/ShimaRinC/StepX-OPD-SD3.5) **Files**, **Training initialization** and **Usage** sections are the source for the released artifact. The root file already includes the rank-160 initialization and the rank-32 training update. Its total factor rank is 192. Applying the initialization again would double count it. The example uses 512 square pixels, four input sigmas equally spaced from 1 to 0.25 and guidance 1. The scheduler maps these inputs to its effective times. None of these records isolates the trained residual's effect.
- [turbo](https://huggingface.co/tensorart/stable-diffusion-3.5-medium-turbo) is dated to the card's 16 January 2025 four-step LoRA update. The [linked workflow](https://huggingface.co/tensorart/stable-diffusion-3.5-medium-turbo/blob/main/sd3.5m-4steps-nonstop.json) shows four steps, guidance 1, Euler with beta schedule and 768 by 1248 pixels. Its loader references a differently named LoRA. Four unguided steps at 1024 square pixels on the default scheduler grid for the selected file remain a study assumption.
- [rankexample](https://huggingface.co/Linaqruf/lcm-lora-sdxl-rank1) reports resizing the SDXL LCM LoRA to rank one. The [model list](https://huggingface.co/Linaqruf/models) dates the update to 22 November 2023. This documents public practice. It supplies neither a paired quality estimate nor evidence about a directly trained rank-one adapter.

### Local file checks

The `model.source` values in the archived [StepX](../../results/study/s63_67/s67/native/models/stepx4.json) and [Turbo](../../results/study/s63_67/s67/native/models/turbo4.json) receipts agree with `candidate.spec.panels.<host>.source` in the [S68 lock](../../results/study/s68/lock.json). Both use scale 1 and base revision `176701ef482b98425535f17ec987630f110c313c`. Filenames come from the corresponding `config.hosts.<host>.file` entries.

| Host and file | Revision | SHA-256 in both local receipts |
|---|---|---|
| [StepX root](https://huggingface.co/ShimaRinC/StepX-OPD-SD3.5/blob/7649d9370beed27a0b61a7c850eb763cc7b3e1f6/pytorch_lora_weights.safetensors) | `7649d9370beed27a0b61a7c850eb763cc7b3e1f6` | `eb3bb19b804467f566911c8103da2d793bacf2745543b0fc7f79541a27fcb58b` |
| [Four-step Turbo](https://huggingface.co/tensorart/stable-diffusion-3.5-medium-turbo/blob/e89195b004b3fb37c1ca7c6be91ff0114b7ccf38/lora_sd3.5m_4steps.safetensors) | `e89195b004b3fb37c1ca7c6be91ff0114b7ccf38` | `bdcbdfa3ec8ed838b77b1020eea3bc7917a2d42573688a034feb921fde8b1858` |

The exact revision-specific public file pages were unavailable to the web reader. [Turbo's current file metadata](https://huggingface.co/tensorart/stable-diffusion-3.5-medium-turbo/blob/main/lora_sd3.5m_4steps.safetensors) also shows the recorded SHA-256. Public StepX file metadata and the independent initialization weights were unavailable for byte verification. No model weights were downloaded or rehashed. The local checks establish agreement of recorded identities. They cannot establish a direction for the isolated rank-32 component.

## Additional reference checks

The table covers the remaining retained keys, including study-index references. Byline order, title, year and publication status were checked against the linked paper records. Some OpenReview and conference PDF hosts presented a browser challenge or declined direct retrieval. For those the byline was checked using the authors' preprint and the publication venue against the indexed primary proceedings title page or the preprint's publication comment. DINOv2 follows the TMLR paper byline, including the middle initial of Huy V. Vo. No technical claim depends on an inaccessible passage.

| Key | Record | Role |
|---|---|---|
| [lora](https://openreview.net/pdf?id=nZeVKeeFYf9) | ICLR 2022 ([author manuscript](https://arxiv.org/abs/2106.09685)) | Low-rank adaptation |
| [sd3](https://proceedings.mlr.press/v235/esser24a.html) | ICML 2024 | Rectified-flow transformer architecture |
| [ldm](https://openaccess.thecvf.com/content/CVPR2022/papers/Rombach_High-Resolution_Image_Synthesis_With_Latent_Diffusion_Models_CVPR_2022_paper.pdf) | CVPR 2022 ([author manuscript](https://arxiv.org/abs/2112.10752)) | Latent diffusion |
| [sdxl](https://openreview.net/pdf/13e7093b32d96bdf98f6af87ef27a4f89585f067.pdf) | ICLR 2024 ([author manuscript](https://arxiv.org/abs/2307.01952)) | SDXL |
| [lcmlora](https://arxiv.org/abs/2311.05556) | 2023 technical report | LCM acceleration module |
| [hypersd](https://proceedings.neurips.cc/paper_files/paper/2024/hash/d4e1c24ac41ff0b82ca1b171731f0b23-Abstract-Conference.html) | NeurIPS 2024 | Hyper-SD |
| [flash](https://ojs.aaai.org/index.php/AAAI/article/download/33722/35877) | AAAI 2025 ([author manuscript](https://arxiv.org/abs/2406.02347)) | Flash Diffusion |
| [pcm](https://proceedings.neurips.cc/paper_files/paper/2024/hash/98a29475083c502c34949f9baa1aa2ef-Abstract-Conference.html) | NeurIPS 2024 | Phased consistency |
| [tcd](https://arxiv.org/abs/2402.19159) | 2024 preprint | Trajectory consistency |
| [lightning](https://arxiv.org/abs/2402.13929) | 2024 preprint | SDXL-Lightning |
| [dmd2](https://proceedings.neurips.cc/paper_files/paper/2024/hash/54dcf25318f9de5a7a01f0a4125c541e-Abstract-Conference.html) | NeurIPS 2024 | Distribution matching distillation |
| [spo](https://openaccess.thecvf.com/content/CVPR2025/papers/Liang_Aesthetic_Post-Training_Diffusion_Models_from_Generic_Preferences_with_Step-by-step_Preference_CVPR_2025_paper.pdf) | CVPR 2025 ([author manuscript](https://arxiv.org/abs/2406.04314)) | Step-by-step preference optimization |
| [coco](https://link.springer.com/chapter/10.1007/978-3-319-10602-1_48) | ECCV 2014 | MS COCO |
| [pickscore](https://proceedings.neurips.cc/paper_files/paper/2023/hash/73aacd8b3b05b4b503d58310b523553c-Abstract-Conference.html) | NeurIPS 2023 | Pick-a-Pic and the learned preference model |
| [geneval](https://proceedings.neurips.cc/paper_files/paper/2023/hash/a3bf71c7c63f0c3bcb7ff67c67b1e7b1-Abstract-Datasets_and_Benchmarks.html) | NeurIPS 2023 | Object-based automated evaluation |
| [dinov2](https://openreview.net/pdf/e00d5b694b7463511c0c840099de47596874ff2d.pdf) | TMLR 2024 ([author manuscript](https://arxiv.org/abs/2304.07193)) | DINOv2 features |
| [cmmd](https://openaccess.thecvf.com/content/CVPR2024/papers/Jayasumana_Rethinking_FID_Towards_a_Better_Evaluation_Metric_for_Image_Generation_CVPR_2024_paper.pdf) | CVPR 2024 ([author manuscript](https://arxiv.org/abs/2401.09603)) | CLIP maximum mean discrepancy |
| [clip](https://proceedings.mlr.press/v139/radford21a.html) | ICML 2021 | CLIP representations |
| [hpsv2](https://arxiv.org/abs/2306.09341) | 2023 preprint | Human Preference Score v2. The implementation in `scripts/study/s46_more_scores.py` pins `HPS_v2.1_compressed.pt` for S46. |
| [imagereward](https://proceedings.neurips.cc/paper_files/paper/2023/hash/33646ef0ed554145eab65f6250fab0c9-Abstract-Conference.html) | NeurIPS 2023 | ImageReward |
| [dgq](https://openreview.net/pdf/24e16630e735138aa00583e9d6d1f0f1adb6b60c.pdf) | ICLR 2025 ([author manuscript](https://arxiv.org/abs/2501.04304)) | Group quantization |
| [unipc](https://proceedings.neurips.cc/paper_files/paper/2023/hash/9c2aa1e456ea543997f6927295196381-Abstract.html) | NeurIPS 2023 | UniPC solver |
| [ddim](https://openreview.net/pdf/d01650b6472e18084dcf272952f04a11ffbd6065.pdf) | ICLR 2021 ([author manuscript](https://arxiv.org/abs/2010.02502)) | DDIM |
| [dpm](https://link.springer.com/article/10.1007/s11633-025-1562-4) | Machine Intelligence Research 2025 | DPM-Solver++ |
| [ays](https://proceedings.mlr.press/v235/sabour24a.html) | ICML 2024 | Sampling schedule optimization |
| [yoso](https://proceedings.iclr.cc/paper_files/paper/2025/hash/ddb0a18cc21b98fffb4b69c43f9b56f5-Abstract-Conference.html) | ICLR 2025 | Additional method in the S58 alignment pool |
