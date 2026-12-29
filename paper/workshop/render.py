"""Build data-bound workshop figures and LaTeX rows. No model inference is performed."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import calibration
import directions
import paired

HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1] / "results/study"
DATA = STUDY / "s63_67"
FIG = HERE / "figures"
NATIVE = ("stepx4", "turbo4")
SD15 = ("lcm", "hyper4", "flash")
TITLES = dict(
    stepx4="StepX",
    turbo4="Turbo",
    lcm="LCM",
    hyper4="Hyper",
    flash="Flash",
    pcm="PCM",
    tcd="TCD",
    pooled="Pooled",
)
ARMS = ("base", "full", "mean", "rank1", "rank1_mean")
LABELS = ("Base", "All, live", "All, fixed", "One, live", "One, fixed")
RUN = "f3838ad3f9cfde870b50ef052313d8c311e91ba99435a39f15752bb3883aecac"


def read(path):
    return json.loads(path.read_bytes())


def rows(name):
    return list(csv.DictReader((DATA / "pilot" / name).read_text().splitlines()))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate():
    for stage, n in (("s63", 5376), ("s65", 9216), ("s66", 11520), ("knockout", 768)):
        root = DATA / "pilot" / stage
        run, analysis = read(root / "run.json"), read(root / "complete.json")
        require(
            analysis == read(root / "binding.json")
            and run["config"]["code"] == RUN
            and run["stage"] == stage
            and run["manifest"] == calibration.digest(read(DATA / "pilot/manifest.json"))
            and analysis["run"] == calibration.digest(run)
            and analysis["records"] == n
            and not analysis["synthetic"]
            and analysis["coverage"] == analysis["eligible"] == 7 * n // 8
            and analysis["lock"] is None,
            f"Unverified development stage {stage}",
        )
    for setting in ("native", "matched-stepx", "donor"):
        root = DATA / "s67" / setting
        run, analysis = read(root / "run.json"), read(root / "complete.json")
        report = read(root / "summary.json")
        require(
            not analysis["synthetic"]
            and run["code"] == RUN
            and analysis["run"] == calibration.digest(run)
            and analysis["records"] == (128 if setting == "donor" else 2560)
            and analysis["coverage"] == analysis["eligible"] == 7 * analysis["records"] // 8
            and report["draws"] == 10000
            and report["bootstrap_seed"] == 67064
            and all(report[k] == v for k, v in analysis.items()),
            f"Invalid {setting} report",
        )
    require(
        read(STUDY / "s20_sd35_quality.json")["n_captions"] == 500
        and read(STUDY / "s45_heldout.json")["n_captions"] == 5000,
        "Unexpected COCO counts",
    )
    native = DATA / "s67/native"
    require(
        calibration.digest(read(native / "manifest.json")) == read(native / "run.json")["manifest"],
        "Inconsistent native manifest",
    )
    for (panel, host), (sites, expected) in calibration.SOURCES.items():
        model = read(DATA / "s67" / panel / "models" / (host + ".json"))
        require(
            not model["synthetic"]
            and model["host"] == host
            and model["run"] == paired.RUNS[panel]
            and model["model"]["sites"] == sites
            and model["model"]["means"] == expected,
            "Inconsistent model or calibration receipt",
        )
    pair_data = paired.CSV.read_text()
    require(sha256(pair_data.encode()).hexdigest() == paired.CSV_SHA256, "Changed pair data")
    paired.summarize(pair_data)
    return calibration.summary()


def photographs(root=None, check=False):
    """Use the first color pair, first direction and first seed for both native models."""
    manifest = read(DATA / "pilot/manifest.json")
    item = min((c for c in manifest["cases"] if c["task"] == "color"), key=lambda r: r["sample_id"])
    require(
        item["sample_id"] == "pilot-p0000-d0-s0"
        and item["target"] == "a photo of one red bus on a country road",
        "Example selection changed",
    )
    index = HERE / "data/examples.json"
    if root:
        stage = root / "s67/real/native/s67"
        cases = read(stage / "manifest.json")
        require(
            calibration.digest(cases) == read(DATA / "s67/native/run.json")["manifest"],
            "Manifest mismatch",
        )
        sources = {}
        for h in NATIVE:
            case = next(
                c for c in cases["cases"] if c["host"] == h and c["sample_id"] == item["sample_id"]
            )
            require(
                case["target"] == item["target"] and case["stream"] == item["stream"],
                "Prompt or seed mismatch",
            )
            location = stage / "records" / h / case["pair"] / case["id"]
            for arm in ARMS:
                file = f"{h}-{arm}.png"
                payload = (location / (arm + ".png")).read_bytes()
                checksum = sha256(payload).hexdigest()
                require(
                    read(location / (arm + ".json"))["sha256"] == checksum, "Broken image receipt"
                )
                sources[file] = checksum
                if not check:
                    (FIG / file).write_bytes(payload)
        provenance = dict(sample=item["sample_id"], prompt=item["target"], sha256=sources)
        if not check:
            index.write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n")
        require(read(index) == provenance, "Example source changed")
    info = read(index)
    require(
        info["prompt"] == item["target"] and info["sample"] == item["sample_id"],
        "Bad example record",
    )
    for h in NATIVE:
        for arm in ARMS:
            name = f"{h}-{arm}.png"
            require(
                sha256((FIG / name).read_bytes()).hexdigest() == info["sha256"][name],
                "Changed example " + name,
            )


def checkpoints(setting="native"):
    return read(DATA / "s67" / setting / "summary.json")["by_checkpoint"]


def tables(summary):
    from statistics import median

    folds = directions.summarize(directions.CSV.read_text())
    main = checkpoints()
    out = ["% Derived by render.py from the archived development run and earlier COCO tables."]

    def command(name, body):
        out.append(r"\newcommand{\%s}{%%" % name)
        out.extend("  " + " & ".join(r) + r" \\" for r in body)
        out.append("}")

    def both(arm, metric, task="all"):
        return [main[h][task]["estimates"][arm][metric]["mean"] for h in NATIVE]

    def fmt(x):
        return f"{float(x):.3f}"

    def ci(e):
        return "$" + fmt(e["mean"]) + r"\;[" + fmt(e["low"]) + ", " + fmt(e["high"]) + "]$"

    command(
        "GridRows",
        [
            [label, *map(fmt, both(arm, "pick")), *map(fmt, both(arm, "dino"))]
            for arm, label in zip(ARMS, LABELS)
        ],
    )
    command(
        "TaskRows",
        [
            [
                TITLES[h],
                task.title(),
                str(main[h][task]["pairs"]),
                *(f"{100 * main[h][task]['estimates'][a]['target']['mean']:.2f}" for a in ARMS[1:]),
            ]
            for h in NATIVE
            for task in ("color", "count", "spatial")
        ],
    )
    command(
        "GeometryRows",
        [
            [
                TITLES[h] + (" (matched)" if setting != "native" else ""),
                str(r["site_steps"]),
                f"{r['bytes_per_alternative'] / 1e6:.2f}",
                f"{100 * r['median']:.2f}",
                f"{100 * r['ratio_of_sums']:.5f}",
                f"{100 * median(folds[setting, h]):.2f}",
            ]
            for (setting, h), r in summary.items()
        ],
    )
    stats = rows("s63/contrasts.csv")

    def contrast(h, tag):
        rec = next(
            r for r in stats if r["host"] == h and r["contrast"] == tag and r["task"] == "all"
        )
        return ci(dict(mean=rec["estimate"], low=rec["low"], high=rec["high"]))

    command(
        "RouteRows",
        [
            [TITLES[h], contrast(h, "both_minus_full"), contrast(h, "both_minus_reciprocal")]
            for h in (*SD15, "pooled")
        ],
    )
    legacy = read(STUDY / "s45_heldout.json")["methods"]
    dino = read(STUDY / "s59_readings.json")["hosts"]
    swap = read(STUDY / "s57_resample.json")["hosts"]
    controls = read(STUDY / "s40_caption_means.json")["hosts"]
    table = []
    for h in ("lcm", "tcd", "pcm", "hyper4", "flash"):
        c = controls[h]
        table.append(
            [
                TITLES[h],
                fmt(legacy[h]["forms"]["b64"]["pick_minus_full"]["mean"]),
                fmt(dino[h]["heldout"][h + "_b64"]["dino"]["to_full"]["mean"]),
                fmt(swap[h]["arms"]["swap"]["minus_full"]["mean"]),
                fmt(c["arms"][h + "_rot64c"]["pick"] - c["arms"][h + "_b64c"]["pick"]),
                fmt(c["arms"][h + "_rescue64c"]["pick"] - c["full"]),
            ]
        )
    command("HistoricalRows", table)
    masks = rows("s66/paired_controls.csv")
    budgets = {(r["host"], r["arm"]): r for r in rows("s66/estimates.csv")}
    comparison = []
    for h in SD15:
        chosen, svd = (budgets[h, tag] for tag in ("chosen_1", "svd_1"))
        require(
            chosen["budget_fraction"] == "0.5"
            and abs(int(chosen["total_bytes"]) - int(svd["total_bytes"])) <= 1736,
            "Invalid storage comparison",
        )
        comparison.append(
            [
                TITLES[h],
                f"{int(chosen['total_bytes']) / 1e6:.2f}",
                *(fmt(budgets[h, tag]["dino"]) for tag in ("mean", "chosen_1", "svd_1")),
                "$" + fmt(chosen["pick_minus_svd"]) + "$",
            ]
        )
    command("BudgetRows", comparison)
    cells = rows("s65/estimates.csv")
    knockout = rows("knockout/estimates.csv")
    table = []
    for h in SD15:
        data = [
            r
            for r in masks
            if r["host"] == h and r["chosen"] == "chosen_1" and r["metric"] == "dino"
        ]
        svd = next(r for r in data if r["control"] == "svd")
        random = next(r for r in data if r["control"] == "random_mean")
        sa = next(r for r in cells if r["host"] == h and r["arm"] == "self_attn_0")
        require(float(sa["rank"]) == 1, "First-step attention was not first per byte")
        table.append(
            [
                TITLES[h],
                f"{int(svd['chosen_bytes']) / 1e6:.2f}",
                str(int(float(sa["predicted_rank"]))),
                f"{float(random['chosen_minus_control']):.4f}",
                ci(dict(mean=svd["chosen_minus_control"], low=svd["low"], high=svd["high"])),
                fmt(next(r for r in knockout if r["host"] == h and r["arm"] == "knockout")["dino"]),
            ]
        )
    command("StorageRows", table)
    return "\n".join(out) + "\n"


def plots():
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    mpl.rcParams.update(
        {
            "font.size": 8.1,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.edgecolor": "#74828c",
            "text.color": "#172d40",
            "axes.labelcolor": "#172d40",
            "xtick.color": "#364051",
            "ytick.color": "#172d40",
            "pdf.fonttype": 42,
        }
    )
    colors = ("#006862", "#ae4922")
    meta = dict(CreationDate=None, ModDate=None, Creator="Matplotlib")
    native = checkpoints()
    contrasts = [
        ("Rank loss, live", "rank1_minus_full"),
        ("Rank loss, fixed", "rank1_mean_minus_mean"),
        ("Freeze, all", "mean_minus_full"),
        ("Freeze, one", "rank1_mean_minus_rank1"),
    ]
    fig, ax = plt.subplots(figsize=(3.22, 1.95))
    fig.subplots_adjust(left=0.331, right=0.974, bottom=0.235, top=0.827)
    ax.axvline(0, color="#536274", lw=0.8)
    ax.axhline(1.5, color="#bbc6ca", lw=0.6)
    for j, h in enumerate(NATIVE):
        for i, (_, tag) in enumerate(contrasts):
            e = native[h]["all"]["estimates"][tag]["pick"]
            pos = 3 - i + 0.145 - 0.29 * j
            ax.plot([e["low"], e["high"]], [pos] * 2, lw=1.5, color=colors[j])
            ax.scatter(
                e["mean"],
                pos,
                color=colors[j],
                marker=("o", "D")[j],
                s=17,
                label=TITLES[h] if i == 0 else None,
                zorder=4,
            )
    ax.set(
        xlim=(-3.6, 0.36),
        ylim=(-0.5, 3.5),
        yticks=range(4),
        yticklabels=[t[0] for t in reversed(contrasts)],
        xticks=[-3, -2, -1, 0],
        xlabel="Change in PickScore (points)",
    )
    ax.tick_params(axis="y", length=0, pad=3)
    ax.tick_params(axis="x", length=2, pad=2)
    ax.grid(axis="x", lw=0.45, color="#d6dce0")
    ax.set_axisbelow(True)
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(-0.08, 0.98),
        ncol=2,
        frameon=False,
        columnspacing=1.1,
        handletextpad=0.3,
        handlelength=1.3,
        borderpad=0.15,
    )
    fig.savefig(FIG / "contrasts.pdf", metadata=meta)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(3.21, 1.94))
    fig.subplots_adjust(left=0.172, right=0.935, bottom=0.245, top=0.927)
    data = list(csv.DictReader((HERE / "data/calibration.csv").read_text().splitlines()))
    for j, h in enumerate(NATIVE):
        x = np.sort(
            [float(r["ratio"]) for r in data if r["setting"] == "native" and r["host"] == h]
        )
        y = np.arange(1, len(x) + 1) / len(x)
        ax.step(
            np.r_[0, 100 * x],
            np.r_[0, 100 * y],
            where="post",
            color=colors[j],
            ls=("-", "--")[j],
            label=TITLES[h],
            lw=1.6,
        )
    ax.set(
        xlim=(-1, 101),
        ylim=(-1, 102),
        xticks=[0, 25, 50, 75, 100],
        yticks=[0, 25, 50, 75, 100],
        xlabel="Squared norm retained (%)",
        ylabel="Site–step pairs (%)",
    )
    ax.grid(lw=0.45, color="#d6dce0")
    ax.set_axisbelow(True)
    ax.tick_params(length=2, pad=2)
    ax.legend(loc="center left", bbox_to_anchor=(0.27, 0.25), frameon=False, handlelength=1.9)
    fig.savefig(FIG / "projection.pdf", metadata=meta)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(3.22, 2.18))
    fig.subplots_adjust(left=0.175, right=0.977, bottom=0.233, top=0.96)
    ax.plot([0, 0.42], [0, 0.42], ls="--", color="#77808b", lw=0.9)
    for j, h in enumerate(NATIVE):
        x, y = np.asarray(paired.paired_distances(paired.CSV.read_text(), "native", h)).T
        require(int((y > x).sum()) == (41, 0)[j], "Changed pair comparison")
        require(x.max() < 0.65 and y.max() < 0.41, "Pair outside plot axes")
        ax.scatter(
            x,
            y,
            s=15,
            marker=("o", "D")[j],
            color=colors[j],
            edgecolor="white",
            linewidth=0.32,
            alpha=0.81,
            label=TITLES[h],
        )
    ax.set(
        xlim=(-0.012, 0.66),
        ylim=(-0.012, 0.42),
        xticks=[0, 0.2, 0.4, 0.6],
        yticks=[0, 0.1, 0.2, 0.3, 0.4],
        xlabel="Change seed",
        ylabel="Fix correction",
    )
    ax.grid(lw=0.45, color="#d6dce0")
    ax.set_axisbelow(True)
    ax.tick_params(length=2, pad=2)
    ax.legend(loc="upper right", frameon=False, handlelength=1.2, handletextpad=0.4)
    fig.savefig(FIG / "seeds.pdf", metadata=meta)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, help="Original paired2 root, only needed to re-extract images"
    )
    parser.add_argument(
        "--check", action="store_true", help="Validate source bindings, saved rows and examples"
    )
    args = parser.parse_args()
    summary = validate()
    photographs(args.root, args.check)
    results = HERE / "tables.tex"
    tex = tables(summary)
    if args.check:
        require(results.read_text() == tex, "Stale table rows")
        print("Verified study identities, calibrated vectors, examples and generated table rows.")
    else:
        results.write_text(tex)
        plots()


if __name__ == "__main__":
    main()
