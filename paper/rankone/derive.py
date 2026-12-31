"""Regenerate the tables, plot and internal S63–68 ledger from saved evidence."""

from __future__ import annotations
import argparse
import io
import json
from pathlib import Path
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

    with mpl.rc_context(
        {"font.size": 9.5, "pdf.fonttype": 42, "font.family": "DejaVu Sans"}
    ):
        fig, ax = plt.subplots(figsize=(3.33, 1.55))
        fig.subplots_adjust(left=0.275, right=0.93, bottom=0.20, top=0.82)

        def value(arm):
            return est[arm]["pick"]["mean"]

        ax.set(xlim=(19, 23.05), ylim=(-0.45, 2.45))
        for a, lab in [("B", "Base"), ("F", "Full")]:
            ax.axvline(value(a), color="#617181", lw=0.85, ls=(0, (3, 2)))
            ax.text(value(a), 2.60, lab, ha="center", color="#304256")
        for i, (w, a) in enumerate([("WL", "AL"), ("WF", "AF"), ("WN", "AN")]):
            x, y = value(w), value(a)
            ax.plot([x, y], [i, i], lw=1.3, color="#95a5b3", zorder=1)
            for arm, sign, c, shape in [
                (w, 1, "#964513", "s"),
                (a, -1, "#006863", "o"),
            ]:
                ax.plot(value(arm), i, shape, ms=5.3, color=c)
                ax.text(
                    value(arm) + 0.40 * sign,
                    i,
                    arm,
                    ha="center",
                    va="center",
                    color=c,
                    weight="bold",
                    fontsize=8.6,
                    bbox=dict(fc="white", ec="none", pad=1.2),
                )
        ax.set_xticks(range(19, 24))
        ax.set_yticks(range(3), ["Live", "Fixed", "Matched"])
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
        "primary": num(primary["mean"], 4),
        "bounds": "$[" + ",".join(num(primary[k], 4) for k in ("low", "high")) + "]$",
        "pilotloss": num(-old["rank1_mean_minus_mean"]["pick"]["mean"]),
        "cost": num(-x["AN_minus_F"]["pick"]["mean"]),
        "ANdist": num(x["AN"]["dino"]["mean"]),
        "Fdiv": num(x["F"]["diversity"]["mean"]),
    }
    tex = [
        "% Derived by derive.py. No model inference.",
        *[r"\newcommand{\val%s}{%s}" % (k, v) for k, v in macros.items()],
        r"\newcommand{\cipilotMF}{%s}" % interval(old["mean_minus_full"]["pick"]),
    ]
    for key in KEYS:
        name = key.replace("_minus_", "")
        tex.append(
            r"\newcommand{\ci%s}{%s}"
            % (name, interval(x[key]["pick"], 4 if key == "AN_minus_WN" else 3))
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
