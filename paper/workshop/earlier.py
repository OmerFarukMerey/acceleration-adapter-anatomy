"""Regenerate the SD1.5, SDXL and transformer tables from archived pre-pilot results."""

import argparse
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "reports/earlier"
if not SOURCE.is_dir():
    SOURCE = HERE.parents[1] / "results/study"

NAMES = {"lcm": "LCM", "tcd": "TCD", "pcm": "PCM", "hyper4": "Hyper", "flash": "Flash"}
PANELS = (
    ("SDXL", "s11_sdxl_quality", 1000, ("lcm", "tcd", "hyper4", "dmd2", "lightning4")),
    ("SD3 Medium", "s20_sd3t5_quality", 500, ("hyper4", "pcm4", "flash")),
    ("SD3.5 Medium", "s20_sd35_quality", 500, ("stepx4", "turbo4", "turbo8")),
    ("FLUX.1-dev", "s20_flux_quality", 100, ("hyper8", "turbo", "tdd")),
)
REPORTS = (
    "s1_weights",
    "s26_fidelity",
    "s40_caption_means",
    "s45_heldout",
    "s47_geneval",
    "s59_readings",
    "s57_resample",
    "s20_sd3split_quality",
    "s60_full_students_quality",
    "s28_matched",
    "s35_same_recipe",
    "s50_consistency_training",
    "s61_planted",
    *(panel[1] for panel in PANELS),
)
EXAMPLES = ("cat-full.png", "cat-nc64o.png", "cat-nrot64c.png", "cat-rescue64c.png")


def read(study):
    return json.loads((SOURCE / (study + ".json")).read_bytes())


def interval(est):
    return f"${est['mean']:+.3f}\\;[{est['lo']:.3f}, {est['hi']:.3f}]$"


def tex_rows(name, data):
    lines = [r"\newcommand{\%s}{%%" % name]
    lines.extend("  " + " & ".join(row) + r" \\" for row in data)
    return "\n".join(lines + ["}"])


def training_rows(path, consistency):
    """Keep S35 and S50 separate. Their rank-64 references differ."""
    if (path["n_captions"], consistency["captions"]) != (500, 1000):
        raise ValueError("Unexpected training-control evaluation sizes")
    for name, rank in (("lora", 64), ("lora_r1", 1)):
        cfg = path["training"][name]
        if (cfg["rank"], cfg["layers"], cfg["train_items"], cfg["epochs"]) != (
            rank,
            278,
            [10064, 12000],
            2,
        ):
            raise ValueError("Unexpected S35 training design")
    for name in ("lora", "centred", "bias"):
        cfg = consistency["training"][name]
        if (cfg["updates"], cfg["batch"], cfg["photos"]) != (3000, 12, 4000):
            raise ValueError("Unexpected S50 training design")
    rows = []
    for study, report, ref, arms in (
        (
            "S35",
            path,
            "own_full",
            (
                ("Truncate", "own_rank1", path["arms"]["own_rank1"]["minus_full"]),
                ("Train rank one", "ownr1_full", path["rank_ladder"]["rank1_minus_rank64"]),
                ("Train centered", "ctr_full", path["comparisons"]["ctr_full_minus_own_full"]),
            ),
        ),
        (
            "S50",
            consistency,
            "lcdlora_full",
            (
                ("Truncate", "lcdlora_rank1", None),
                ("Train fixed", "lcdbias_full", None),
                ("Train centered", "lcdctr_full", None),
            ),
        ),
    ):
        full = report["arms"][ref]["pick"]
        prefix = r"\midrule " if rows else ""
        rows.append([prefix + study, "Rank 64", f"{full:.3f}", "Reference"])
        for label, arm, delta in arms:
            if delta is None:
                delta = report["comparisons"][arm + "_minus_" + ref]
            value = report["arms"][arm]["pick"]
            if abs(value - full - delta["mean"]) > 1e-5:
                raise ValueError(f"Wrong reference for {arm}")
            rows.append(["", label, f"{value:.3f}", interval(delta)])
    return rows


def static_comparisons(held, host):
    """Descriptive S45 score gaps. Paired solver intervals concern full only."""
    row = held["methods"][host]
    counts = held["network_evaluations"]
    refs = (("unipc_s4_g5", 8), ("dpm_s8_g7.5_ays_r0.7", 16), ("ref_base25", 50))
    own = "none_" + row["sampler"]
    if abs(row["none"] - held["base_model"][own]) > 1e-5:
        raise ValueError(f"Wrong matched sampler for {host}")
    for arm, calls in ((own, 4), (host + "_const2", 4), (host + "_full", 4), *refs):
        if counts[arm] != calls:
            raise ValueError(f"Unexpected number of denoiser evaluations for {arm}")
    for arm, calls in refs[:2]:
        candidates = [score for key, score in held["base_model"].items() if counts[key] == calls]
        if held["base_model"][arm] != max(candidates) or len(candidates) != 2:
            raise ValueError(f"Expected best of two reported solvers at {calls} evaluations")
    static = row["full"] + row["forms"]["const2"]["pick_minus_full"]["mean"]
    gaps = [static - row["none"]]
    for arm, _ in refs:
        ref = held["base_model"][arm]
        if abs(row["full"] - ref - row["against_the_base_model"][arm]["mean"]) > 1e-5:
            raise ValueError(f"Wrong solver reference for {host}, {arm}")
        gaps.append(static - ref)
    return static, gaps


def tables():
    held = read("s45_heldout")
    weights = read("s1_weights")["profiles"]
    replay = read("s26_fidelity")
    controls = read("s40_caption_means")
    distances = read("s59_readings")["hosts"]
    evaluation = read("s47_geneval")["arms"]
    if (
        held["first_caption"],
        held["n_captions"],
        replay["n_captions"],
        controls["n_captions"],
    ) != (5000, 5000, 200, 1000):
        raise ValueError("Unexpected split or sample size")
    geneval = (
        SOURCE / "geneval.csv" if SOURCE.parent.name == "reports" else HERE.parent / "geneval.csv"
    )
    pairs = {r["adapter"]: r for r in csv.DictReader(geneval.read_text().splitlines())}
    swap = read("s57_resample")["hosts"]
    coco, decisions, remove, transfer, references = [], [], [], [], []
    for h, tag in NAMES.items():
        row = held["methods"][h]
        rank, static, mean = (
            row["forms"][a]["pick_minus_full"] for a in ("rank1", "const2", "b64")
        )
        coco.append(
            [
                tag,
                f"{100 * weights[h]['top1_energy_share']:.1f}",
                f"{row['none']:.3f}",
                f"{row['full']:.3f}",
                interval(rank),
                interval(static),
                interval(mean),
            ]
        )
        r = pairs[h]
        flips = []
        for arm in ("const2", "b64"):
            data = evaluation[h + "_" + arm]
            loss = float(r[arm + "_loss"])
            gain = float(r[arm + "_gain"])
            if (data["prompts"], data["seeds"]) != (553, 8) or abs(
                data["overall_minus_full"]["mean"] * 100 - gain + loss
            ) > 1e-6:
                raise ValueError(f"Inconsistent GenEval rates for {h}, {arm}")
            flips.append(loss + gain)
        if abs(flips[0] - flips[1] - float(r["gap"])) > 1e-6:
            raise ValueError("Inconsistent paired difference")
        dino = [
            distances[h]["heldout"][h + "_" + a]["dino"]["to_full"]["median"]
            for a in ("rank1", "const2", "b64")
        ]
        decisions.append([tag, *(f"{v:.3f}" for v in dino), *(f"{v:.2f}" for v in flips)])
        effects = controls["hosts"][h]["arms"]
        score, gaps = static_comparisons(held, h)
        distance = distances[h]["heldout"][h + "_b64"]["dino"]["to_full"]["mean"]
        gaps_dev = [
            swap[h]["arms"]["swap"]["minus_full"]["mean"],
            effects[h + "_rot64c"]["pick"] - effects[h + "_b64c"]["pick"],
            effects[h + "_rescue64c"]["minus_full"]["mean"],
        ]
        references.append(
            [
                tag,
                f"{score:.3f}",
                *(f"${v:+.3f}$" for v in gaps),
                f"{distance:.3f}",
                *(f"${v:+.3f}$" for v in gaps_dev),
            ]
        )
        fidelity = replay["hosts"][h]
        remove.append(
            [
                tag,
                *(
                    f"${effects[h + '_' + a]['minus_full']['mean']:+.3f}$"
                    for a in ("b64c", "nc64o", "nrot64c", "rescue64c")
                ),
                *(f"${fidelity[a]['explained_all_steps']:.3f}$" for a in ("const2", "b64c", "out")),
            ]
        )
    names = dict(
        NAMES,
        pcm4="PCM",
        dmd2="DMD2",
        lightning4="Lightning",
        hyper8="Hyper",
        stepx4="StepX",
        turbo8="Turbo",
        turbo4="Turbo",
        tdd="TDD",
        turbo="Turbo-Alpha",
    )
    for backbone, report, count, hosts in PANELS:
        panel = read(report)
        if panel["n_captions"] != count:
            raise ValueError("Mismatched transfer cohort")
        for h in hosts:
            steps = 8 if backbone == "FLUX.1-dev" or h == "turbo8" else 4
            fixed = "const2" if backbone == "SDXL" else "const_step"
            f, r, c = (panel["arms"][h + "_" + a]["pick"] for a in ("full", "rank1", fixed))
            transfer.append(
                [
                    backbone,
                    names[h],
                    str(count),
                    str(steps),
                    f"{f:.3f}",
                    f"${r - f:+.3f}$",
                    f"${c - f:+.3f}$",
                ]
            )
    return (
        "\n".join(
            [
                "% Regenerate with earlier.py.",
                tex_rows("CocoRows", coco),
                tex_rows(
                    "TrainingRows",
                    training_rows(read("s35_same_recipe"), read("s50_consistency_training")),
                ),
                tex_rows("HistoricalRows", references),
                tex_rows("DecisionRows", decisions),
                tex_rows("RemovalRows", remove),
                tex_rows("TransferRows", transfer),
            ]
        )
        + "\n"
    )


def plot(path):
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt

    mpl.rcParams.update({"pdf.fonttype": 42, "font.size": 8, "font.family": "DejaVu Sans"})
    stats = read("s40_caption_means")["hosts"]
    fig, ax = plt.subplots(figsize=(3.22, 2.17))
    fig.subplots_adjust(left=0.195, right=0.95, bottom=0.22, top=0.78)
    ax.axvline(0, color="#607083", lw=0.75)
    for i, (arm, label, color, marker) in enumerate(
        (
            ("nc64o", "Remove mean", "#ae4922", "D"),
            ("nrot64c", "Remove orthogonal", "#405f85", "^"),
            ("rescue64c", "Restore", "#006862", "o"),
        )
    ):
        for j, h in enumerate(NAMES):
            d = stats[h]["arms"][h + "_" + arm]["minus_full"]
            y = 4 - j + (1 - i) * 0.235
            ax.plot([d["lo"], d["hi"]], [y, y], lw=1.2, color=color)
            ax.scatter(
                d["mean"],
                y,
                s=13,
                marker=marker,
                color=color,
                label=label if not j else None,
                zorder=3,
            )
    ax.set(
        yticks=range(5),
        yticklabels=list(NAMES.values())[::-1],
        xticks=[-4, -3, -2, -1, 0],
        xlim=(-4.3, 0.32),
        ylim=(-0.57, 4.57),
        xlabel="PickScore change from full",
    )
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#d6dce0", lw=0.5)
    for side in ("left", "right", "top"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0, pad=2)
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(-0.23, 1),
        ncol=2,
        columnspacing=1,
        handlelength=1.25,
        handletextpad=0.3,
        borderpad=0.12,
        frameon=False,
        fontsize=7.6,
    )
    fig.savefig(path, metadata=dict(CreationDate=None, ModDate=None, Creator="Matplotlib"))
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    expected = tables()
    if args.check:
        if (HERE / "earlier.tex").read_text() != expected:
            raise ValueError("Stale cross-study results")
        print("Verified COCO, solver references, training controls, replay, GenEval and transfer.")
    else:
        (HERE / "earlier.tex").write_text(expected)
        (HERE / "figures").mkdir(exist_ok=True)
        plot(HERE / "figures/removal.pdf")
