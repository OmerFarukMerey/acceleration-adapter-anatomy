"""Build the optional qualitative index. Run with --check to verify it.

paper/workshop/data/studies.csv is the internal source map. Its study
numbers and links stay unchanged. The editorial summaries below are
specific to this revision. The earlier paper's validation code checks
the source paths and study coverage without writing to the old paper.
"""
from argparse import ArgumentParser
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent / "workshop"
PAGES = (
    (1, 22, "Weight structure and early sampling tests",
     "The same captions, adapters and training families recur across these studies. "
     "Each entry describes one analysis. Several analyses reuse the same outputs."),
    (23, 44, "Controls and generalization",
     "These development studies varied the sampling schedule, calibration path and training target. "
     "They informed the choices evaluated on held-out captions in S45."),
    (45, 67, "Held-out tests and later diagnostics",
     "S45 tested earlier SD1.5 comparisons on reserved captions. S63--S67 used a separate development "
     "set. The later locked evaluation has its own protocol and is outside this index."),
)
GROUPS = {
    1: "Weight geometry and initial controls",
    7: "Prompted generation and transfer",
    14: "Training signals and schedules",
    23: "Baselines and training targets",
    30: "Intervention strength and location",
    38: "Prompt, noise and guidance controls",
    45: "Evaluation and specificity",
    53: "Alternative explanations and negative controls",
    63: "Paired development experiments",
}

FINDINGS = {
    1: "Keeping one singular component per site retained most update energy across SD1.5 releases.",
    2: "In a small prompt screen, mean CLIP similarity changed little after truncating each site to rank one.",
    3: "Alignment with guidance weakened during sampling. Uniform shifts hurt Flash on CLIP.",
    4: r"The expected squared projection of an isotropic unit vector onto \(k\) dimensions is \(k/d_{\rm out}\) for outputs and \(k/d_{\rm in}\) for inputs. The archived common reference fails for rectangular layers.",
    5: "After removing leading components, Hyper-SD variants shared more input subspace than LCM and TCD did.",
    6: "Reducing the scale of borrowed directions improved PCM's development CLIP score.",
    7: "With a separate start-token shift, static variants outscored full on most releases. Flash scored lower.",
    8: "Leading output directions aligned to varying degrees across methods on SDXL, SD3 and FLUX.",
    9: "Leading components captured much less update energy in the fully fine-tuned students than in the adapters.",
    10: "Fitting strengths on shared directions scored higher than fitting them on random directions.",
    11: "Both truncation and fixed shifts produced small average PickScore changes on the sampled SDXL releases.",
    12: "Removing up-block updates hurt PickScore more than retaining only those updates.",
    13: "Borrowing other releases' directions helped LCM slightly and hurt Hyper-SD.",
    14: "At the base weights, gradients aligned more with shared directions than with random ones.",
    15: "Consistency gradients aligned more closely with teacher-matching gradients than with shared directions.",
    16: "Sharing layer strengths across schedules hurt one-step Hyper-SD more than four-step Hyper-SD.",
    17: "For Flash, isolating the start token helped more than isolating the next token in text keys and values.",
    18: "Across fine-tuned SD1.5 backbones, truncation cost more PickScore for Flash than for LCM.",
    19: "Retuning scales left a Hyper-SD deficit when transferring other methods' four-step directions to shorter and longer schedules.",
    20: "Truncation hurt StepX much more than Turbo. The fixed arm used calibration paths from the truncated adapter.",
    21: "Distribution-matching and adversarial gradients both aligned partly with shared directions.",
    22: "The stepwise mean alone scored closer to full than the update after subtracting a recentered mean.",
    23: "Four-call adapters outscored the selected eight-call guided UniPC baseline on development captions.",
    24: "Recentering left a larger fraction of the consistent CLIP shift for subject adapters than for accelerators.",
    25: "At two steps, Hyper-SD lost more score from truncation than from using full stepwise means.",
    26: "Mean shifts reproduced much of the denoiser change on full trajectories. Replay holds the inputs fixed.",
    27: "The fraction of layers exceeding the covariance-based alignment reference varied widely by method pair.",
    28: "Shifts trained to match guidance and shorten sampling together gained more score than either target alone.",
    29: "Flash missed the development PickScore threshold for static shifts with token grouping.",
    30: "Adding four-step static shifts to a longer guided sampler hurt PickScore for LCM and Hyper-SD.",
    31: "Group means accounted for more consistency-gradient energy than ordinary denoising-gradient energy.",
    32: "Halving the stepwise means left a PickScore deficit relative to full on each tested release.",
    33: "SDXL stepwise means changed average scores little. Lightning's recentering fit failed to converge.",
    34: "Fitting shifts to Flash denoiser outputs narrowed its observed PickScore gap.",
    35: "Direct rank-one training outscored truncation. Freezing the resulting corrections lowered PickScore.",
    36: "YOSO stepwise means trailed full under both the guided and unguided settings tested.",
    37: "Flash lost more score when shifts replaced whole block updates than when they replaced layer updates.",
    38: "Flash captions with large static-shift losses on earlier seeds also lost more on another seed.",
    39: "Recalibrated means outscored full LCM and PCM under weak guidance.",
    40: "Subtracting the full mean hurt. Adding back a mean from separate captions restored much of the score.",
    41: "Static shifts increased mean squared CLIP distance across seeds for every tested release.",
    42: "The two device runs gave similar mean scores. The check concerned aggregate PickScore.",
    43: "Leading directions aligned more across guidance variants than across shuffled layers.",
    44: "With external guidance, separate means per pass left small deficits on PCM and Hyper-SD.",
    45: "Flash missed the proposed static-shift PickScore margin. The original joint rule remained indeterminate.",
    46: "Static Hyper-SD gained PickScore and lost ground on both HPS and ImageReward.",
    47: "TCD's small net change masked flips in both directions. Static shifts lowered Flash's aggregate score.",
    48: "Preference-tuned adapters showed weak alignment with the shared acceleration direction.",
    49: "Plain denoising and unguided teacher gradients exceeded the proposed alignment ceiling.",
    50: "A learned constant scored near the in-house LoRA. Truncation hurt the LoRA. Only vector models received a learning-rate search.",
    51: "Matched style and subject adapters showed weaker weight concentration than the released accelerators.",
    52: "Several planned rules failed. The proposed score-only reading left the original joint result unresolved.",
    53: "The alternative timestep schedule and guided UniPC gave close development PickScores at equal call counts.",
    54: "Matching tone and sharpness to adapter outputs reduced the base model's PickScore.",
    55: "Timing and guidance changes recovered little gain. A learned text shift trailed layer shifts.",
    56: "At equal length, shared projections beat orthogonal ones. They use the host's own shift. A control failed.",
    57: "Repeated correction swaps lowered PickScore and allowed a signal to return to its source.",
    58: "Accelerators including YOSO aligned more closely than comparison pairs. PCM missed the fivefold direction-to-norm threshold in the WaDi-style analysis.",
    59: "Stepwise means moved paired images relative to full. Mean DINOv2 distances exceeded medians.",
    60: "DMD2 retained some gain after mean removal. Lightning's recentering fit failed to converge.",
    61: "Student means failed to identify either planted direction under the recovery criterion.",
    62: "Base-model means met the transfer rule on DreamShaper and Counterfeit for every tested adapter.",
    63: "An independent donor trailed full. Its PickScore difference from reciprocal exchange remained uncertain.",
    64: "The donor-minus-foil change under a prompt swap was unresolved.",
    65: "First-step self-attention led fidelity recovery per byte. Calibration energy ranked it poorly.",
    66: "At similar storage, truncated models stayed closer to full in DINOv2 than the selected hybrids did.",
    67: "Projecting already fixed means hurt StepX much more than Turbo. This contrast motivated the follow-up.",
}


def render():
    original = runpy.run_path(str(ARCHIVE / "study_index.py"))
    records = original["rows"](original["INDEX"].read_text())
    if [int(r["study"]) for r in records] != list(FINDINGS):
        raise ValueError("Missing or reordered study summaries")
    tex = ["% Generated by index67.py. Internal sources are indexed separately by study number."]
    for start, end, title, note in PAGES:
        tex.extend([r"\clearpage", rf"\section{{Studies {start}--{end}. {title}}}",
                    note + r"\par", r"\begingroup\normalsize\raggedright", r"\setlength{\parskip}{3pt}"])
        for record in records[start - 1:end]:
            i = int(record["study"])
            topic = original["tex"](record["topic"])
            if i in GROUPS:
                tex.append(r"\smallskip\noindent\textbf{\large " + GROUPS[i] + r"}\par")
            if any(mark in topic + FINDINGS[i] for mark in (";", ":")):
                raise ValueError(f"Check S{i} wording")
            tex.append(rf"\noindent\textbf{{S{i}. {topic}.}} {FINDINGS[i]}\par")
        tex.append(r"\endgroup")
    return "\n".join(tex) + "\n"


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    data = render()
    path = HERE / "index.tex"
    if parser.parse_args().check:
        if path.read_text() != data:
            raise SystemExit("Rebuild stale index.tex with python3 paper/rankone/index67.py")
    else:
        path.write_text(data)
    print("Verified qualitative index and source links for S1–S67")
