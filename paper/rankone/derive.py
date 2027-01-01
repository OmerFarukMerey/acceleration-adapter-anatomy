"""Regenerate the tables, plot and internal S63–68 ledger from saved evidence."""

from __future__ import annotations
import argparse
import gzip
import io
from itertools import product
import json
import math
from pathlib import Path
from statistics import mean
import sys

import check68
import legacy
import numpy as np
from wspd.metrics import paired_bootstrap

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "scripts/study/s68"))
import s68_archive  # noqa: E402
import render as workshop  # noqa: E402

NEW = "results/study/s68"
EARLY = "results/study/s63_67"
ARCHIVE = "results/study/s68_archive/diagnostic.json"
SUMMARY = NEW + "/results/summary.json"
RECORDS = NEW + "/results/records.jsonl.gz"
HOSTS = ("stepx4", "turbo4")
NAMES = ("StepX", "Turbo")
KEYS = (
    "AN_minus_WN",
    "WF_minus_M",
    "WL_minus_F",
    "M_minus_F",
    "AF_minus_WF",
    "AL_minus_WL",
    "WN_minus_WF",
    "AN_minus_AF",
    "R_minus_WL",
    "R_minus_M",
    "AN_minus_F",
    "AN_minus_M",
    "WF_minus_WL",
    "F_minus_B",
    "interaction",
)


def num(x, n=3, plus=False):
    """Suppress negative zero after rounding."""
    if abs(x) < 0.5 * 10**-n:
        return f"{0:.{n}f}"
    return format(x, ("+" if plus else "") + f".{n}f")


def interval(d, n=3, signed=True, factor=1):
    m, lo, hi = (
        num(factor * d[k], n, signed and k == "mean") for k in ("mean", "low", "high")
    )
    return f"$ {m}\\,[{lo},{hi}]$"


def rows(name, body):
    return (
        r"\newcommand{\%s}{%%" % name
        + "\n"
        + "".join(" & ".join(row) + r" \\" + "\n" for row in body)
        + "}"
    )


def get(path):
    return json.loads((ROOT / path).read_bytes())


def figure(est):
    import matplotlib as mpl

    mpl.use("Agg")
    from matplotlib import pyplot as plt

    # Use marker shape as well as color. The axes are absolute scores, with
    # both the unadapted and full same-sampler values inside the scale.
    with mpl.rc_context(
        {"font.size": 9.5, "pdf.fonttype": 42, "font.family": "DejaVu Sans"}
    ):
        fig, ax = plt.subplots(figsize=(3.30, 2.18))
        fig.subplots_adjust(left=0.30, right=0.95, bottom=0.215, top=0.74)

        def value(arm):
            return est[arm]["pick"]["mean"]

        ax.set(xlim=(19, 23.05), ylim=(-0.48, 2.48))
        for arm, label in (("B", "Base"), ("F", "Full")):
            ax.axvline(value(arm), color="#596575", lw=0.9, ls=(0, (3, 2)))
            ax.text(value(arm), 2.63, label, ha="center", color="#304256")
        for i, (w, a) in enumerate([("WL", "AL"), ("WF", "AF"), ("WN", "AN")]):
            ax.plot([value(w), value(a)], [i, i], lw=1.6, color="#8192a1", zorder=1)
            gap = est[a + "_minus_" + w]["pick"]
            ax.text(
                (value(w) + value(a)) / 2,
                i,
                f"{gap['mean']:+.2f} [{gap['low']:.2f}, {gap['high']:.2f}]",
                ha="center",
                va="center",
                fontsize=9,
                weight="bold" if a == "AN" else "normal",
                color="#142635",
                bbox=dict(fc="white", ec="none", pad=1.2),
            )
            for arm, c, shape, lab in [
                (w, "#b44a00", "s", "Weight axis"),
                (a, "#0068a2", "o", "Calibration axis"),
            ]:
                ax.plot(
                    value(arm), i, shape, ms=6, color=c, label=lab if i == 0 else None
                )
        fig.legend(
            loc="upper center",
            ncol=2,
            frameon=False,
            borderaxespad=0,
            handlelength=1,
            handletextpad=0.4,
            columnspacing=1.2,
        )
        ax.set_xticks(range(19, 24))
        ax.set_xlabel("Mean PickScore", labelpad=2)
        ax.set_yticks(range(3), ["Live\nWL → AL", "Fixed\nWF → AF", "Matched\nWN → AN"])
        ax.get_yticklabels()[-1].set_fontweight("bold")
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
        out = io.BytesIO()
        fig.savefig(
            out, format="pdf", metadata={"CreationDate": None, "Creator": "Matplotlib"}
        )
        plt.close(fig)
        return out.getvalue()


def paired_direct():
    # Use S35's float32 per-caption scores in their original COCO order.
    legacy.verify_training(HERE / "data")

    def load(arm):
        return np.load(
            HERE / "data" / f"samerecipe_pick__{arm}.npy", allow_pickle=False
        )

    return paired_bootstrap(load("ownr1_full") - load("own_rank1"), n=10000, seed=0)


def stepx_counts(panel, rows=None):
    """Read-only post-hoc signs and a cross-check of detector counts on native StepX."""
    if rows is None:
        with gzip.open(ROOT / RECORDS, "rt") as f:
            rows = [r for r in map(json.loads, f) if r["host"] == "stepx4"]
    cases = {
        c["id"]: c
        for c in get(NEW + "/design.json")["confirmation"]["cases"]
        if c["host"] == "stepx4"
    }
    slots = {}
    for r in rows:
        case = cases.get(r["case_id"])
        legacy.require(
            case
            and all(r[k] == v for k, v in case.items())
            and r["synthetic"] is False
            and math.isfinite(r["pick"])
            and r["score_error"] is None
            and r["detector_error"] is None
            and r["label"] == r["semantic"],
            "StepX case alignment",
        )
        key = (r["pair"], r["direction"], r["seed"])
        arms = slots.setdefault(key, {})
        legacy.require(r["arm"] not in arms, "duplicate StepX arm")
        arms[r["arm"]] = r
    pairs = sorted({c["pair"] for c in cases.values()})
    legacy.require(
        len(pairs) == panel["pairs"] == 128
        and len(slots) == panel["images_per_arm"] == 512
        and slots.keys() == set(product(pairs, range(2), range(2)))
        and all(set(r) == set(check68.study.arms("stepx4")) for r in slots.values()),
        "incomplete StepX grid",
    )
    signs = {}
    for arm, ref in (("AN", "WN"), ("AL", "WL"), ("R", "WL")):
        differences = {k: r[arm]["pick"] - r[ref]["pick"] for k, r in slots.items()}
        # Collapse the two directions and the two streams before counting pair signs.
        means = [
            mean(differences[p, d, s] for d, s in product(range(2), repeat=2))
            for p in pairs
        ]
        key = f"{arm}_minus_{ref}"
        check68.compare(mean(means), panel["estimates"][key]["pick"]["mean"], key)
        signs[key] = dict(
            positive_pairs=sum(x > 0 for x in means),
            pairs=len(means),
            positive_cases=sum(x > 0 for x in differences.values()),
            cases=len(slots),
        )
    eligible = [r for r in slots.values() if r["F"]["task"] != "unrelated"]
    legacy.require(
        len(eligible) == panel["eligible_per_arm"] == 448, "StepX eligibility"
    )
    hits = {a: [r[a]["label"] == "target" for r in eligible] for a in ("WN", "AN", "F")}
    for arm, values in hits.items():
        check68.compare(sum(values), panel["labels"][arm]["counts"]["target"], arm)
    for ref in ("WN", "F"):
        key = f"AN_minus_{ref}"
        gains = sum(a and not b for a, b in zip(hits["AN"], hits[ref], strict=True))
        losses = sum(b and not a for a, b in zip(hits["AN"], hits[ref], strict=True))
        counts = panel["transitions"][key]["counts"]
        check68.compare(gains, counts["failure_to_success"], key)
        check68.compare(losses, counts["success_to_failure"], key)
        check68.compare(
            (gains - losses) / len(eligible),
            panel["estimates"][key]["target"]["mean"],
            key,
        )
    return signs


def data():
    summary = check68.load()
    s = summary["results"]["main"]
    pilot = workshop.validate()
    workshop.photographs(check=True)
    tables = workshop.tables(pilot)
    if tables != (workshop.HERE / "tables.tex").read_text():
        raise ValueError("Recheck development data")
    diag = get(ARCHIVE)
    check68.compare(s68_archive.diagnostic(), diag)
    a, b = [s["by_host"][h]["all"] for h in HOSTS]
    x, y = a["estimates"], b["estimates"]
    p = workshop.checkpoints()
    old = p["stepx4"]["all"]["estimates"]
    primary = s["primary"]
    macros = {
        "primary": num(primary["mean"], 2),
        "bounds": "$[" + ",".join(num(primary[k], 2) for k in ("low", "high")) + "]$",
        "pilotloss": num(-old["rank1_mean_minus_mean"]["pick"]["mean"]),
        "cost": num(-x["AN_minus_F"]["pick"]["mean"]),
        "ANdist": num(x["AN"]["dino"]["mean"]),
        "Fdiv": num(x["F"]["diversity"]["mean"]),
    }
    for key, counts in stepx_counts(a).items():
        arm = key.replace("_minus_", "")
        macros[arm + "pairs"] = f"{counts['positive_pairs']}/{counts['pairs']}"
        if arm == "ANWN":
            macros[arm + "cases"] = f"{counts['positive_cases']}/{counts['cases']}"
    for arm in ("WN", "AN", "F"):
        macros["hits" + arm] = (
            f"{a['labels'][arm]['counts']['target']}/{a['eligible_per_arm']}"
        )
    for ref in ("WN", "F"):
        counts = a["transitions"]["AN_minus_" + ref]["counts"]
        macros["gainsAN" + ref] = str(counts["failure_to_success"])
        macros["lossesAN" + ref] = str(counts["success_to_failure"])
    tex = [
        "% Derived by derive.py. No model inference.",
        *[r"\newcommand{\val%s}{%s}" % (k, v) for k, v in macros.items()],
        r"\newcommand{\cipilotMF}{%s}" % interval(old["mean_minus_full"]["pick"]),
    ]
    for ref in ("WN", "F"):
        tex.append(
            r"\newcommand{\ciTargetAN%s}{%s}"
            % (ref, interval(x["AN_minus_" + ref]["target"], 2, factor=100))
        )
    for key in KEYS:
        name = key.replace("_minus_", "")
        tex.append(
            r"\newcommand{\ci%s}{%s}"
            % (name, interval(x[key]["pick"], 4 if key == "AN_minus_WN" else 3))
        )

    tex.extend(
        [
            r"\newcommand{\ciTurbo}{%s}" % interval(y["AN_minus_WN"]["pick"], 4),
            r"\newcommand{\ciTargetANM}{%s}"
            % interval(x["AN_minus_M"]["target"], 2, factor=100),
            r"\newcommand{\ciMovement}{%s}" % interval(x["AN_minus_M"]["dino"], 3),
        ]
    )

    def pair(key, n):
        return [
            key.replace("_minus_", r"$-$").replace("interaction", "Interaction"),
            *(interval(d[key]["pick"], n) for d in (x, y)),
        ]

    tex.append(
        rows(
            "MainRows",
            [
                pair(k, 3)
                for k in (
                    "AN_minus_WN",
                    "WF_minus_M",
                    "WL_minus_F",
                    "AF_minus_WF",
                    "AL_minus_WL",
                )
            ],
        )
    )
    direct = paired_direct()
    tex.append(
        r"\newcommand{\cidirect}{%s}"
        % interval(dict(mean=direct["mean"], low=direct["lo"], high=direct["hi"]))
    )
    tex.append(rows("GapRows", [pair(k, 4) for k in KEYS]))
    absolute = []
    for arm in s["arms"]:
        line = [arm]
        for h in a, b:
            z = h["estimates"][arm]
            labels = h["labels"][arm]["counts"]
            line.extend([num(z[k]["mean"]) for k in ("pick", "dino", "diversity")])
            line.extend([str(labels[k]) for k in ("target", "missing", "ambiguous")])
        absolute.append(line)
    tex.append(rows("AbsoluteRows", absolute))
    details, flips = [], []
    for name, h in zip(NAMES, [a, b]):
        for key in ("AN_minus_M", "AN_minus_F", "AN_minus_WN"):
            vals = h["estimates"][key]
            lab = key.replace("_minus_", r"$-$")
            details.append(
                [
                    name,
                    lab,
                    interval(vals["dino"], 4),
                    interval(vals["diversity"], 4),
                    interval(vals["target"], 2, factor=100),
                ]
            )
            t = h["transitions"][key]
            flips.append(
                [
                    name,
                    lab,
                    *(
                        str(t["counts"][k])
                        + " ("
                        + num(100 * t["rates"][k], 2)
                        + r"\%)"
                        for k in ("success_to_failure", "failure_to_success")
                    ),
                ]
            )
    tex += [rows("DetailRows", details), rows("FlipRows", flips)]
    geo, grid = [], []
    for setting, h in workshop.paired.PANELS:
        name = workshop.TITLES[h] + (" matched" if setting != "native" else "")
        d = diag["panels"][setting + "/" + h]
        g = d["geometry"]

        def pct(a):
            return num(a * 100, 2)

        geo.append(
            [
                name,
                str(g["sites"] * 4),
                pct(g["weight"]["median"]),
                pct(g["other_three"]["median"]),
                pct(g["common"]["median"]),
                pct(g["largest_energy_fraction"]),
                *[
                    num(100 * t["pooled"], 5)
                    for k in ("weight", "common")
                    for t in (g[k], g[k]["excluding_largest"])
                ],
            ]
        )
        z = workshop.checkpoints(setting)[h]["all"]["estimates"]
        for label, key in [
            ("WL$-$F", "rank1_minus_full"),
            ("WF$-$M", "rank1_mean_minus_mean"),
            ("M$-$F", "mean_minus_full"),
            ("Interaction", "interaction"),
        ]:
            code = {
                "WL$-$F": "pick_WL_minus_F",
                "WF$-$M": "pick_WF_minus_M",
                "M$-$F": "pick_M_minus_F",
                "Interaction": "pick_interaction",
            }[label]
            grid.append(
                [
                    name,
                    label,
                    interval(z[key]["pick"]),
                    str(d["comparisons"][code]["negative"]),
                ]
            )
    removal = get("results/study/s40_caption_means.json")["hosts"]
    tex.append(
        rows(
            "Removal",
            [
                [
                    label,
                    *[
                        "$"
                        + num(
                            removal[h]["arms"][f"{h}_{k}"]["minus_full"]["mean"],
                            3,
                            True,
                        )
                        + "$"
                        for k in ("nc64o", "nrot64c", "rescue64c")
                    ],
                ]
                for h, label in legacy.HOSTS.items()
            ],
        )
    )
    tex += [rows("Geometry", geo), rows("PilotRows", grid)]
    # The pilot-level grid is unchanged between the edited 14-page source
    # and the later tracked draft. Recompute it with the verified bindings.
    tex.append(
        tables[
            tables.index(r"\newcommand{\GridRows}") : tables.index(
                r"\newcommand{\TaskRows}"
            )
        ]
    )
    tex.append(tables[tables.index(r"\newcommand{\RouteRows}") :])
    return "\n".join(tex) + "\n", figure(x), summary, diag


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    tex, pdf, summary, diag = data()
    files = {"generated.tex": tex.encode(), "axes.pdf": pdf}
    for name, payload in files.items():
        path = HERE / name
        if args.check:
            if path.read_bytes() != payload:
                raise ValueError("Stale artifact " + name)
        else:
            path.write_bytes(payload)
    print("Checked S63–68 and", ", ".join(files))


if __name__ == "__main__":
    main()
