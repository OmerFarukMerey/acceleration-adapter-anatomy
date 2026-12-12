"""Figure: each adapter against its two parts, and against the base model with guidance.

Per method, PickScore of the base model without an adapter, of the full adapter, of the adapter's
bias alone and of the adapter without its bias (study 22; study 36 for YOSO), with the base model's
best guided arm at 8 and at 16 network evaluations and its 25-step run as vertical lines (study 23).
Read from results/study/s22_necessity.json, s23_solvers.json and s36_yoso.json.
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from wspd import config

NAMES = {"lcm": "LCM-LoRA", "tcd": "TCD", "pcm": "PCM", "hyper4": "Hyper-SD", "flash": "Flash Diffusion"}
# Two hues of the validated palette for the two arms that work, gray for the two that do not.
BLUE, ORANGE, GRAY, INK, MUTED, GRID, RULE, SURFACE = "#2a78d6", "#eb6834", "#898781", "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7", "#fcfcfb"


def main() -> None:
    out = config.RESULTS / "study"
    nec = json.loads((out / "s22_necessity.json").read_text())
    block = nec.get("more_captions") or nec
    n = block["n_captions"]
    rows = []
    for h, v in block["hosts"].items():
        rest = next(v["arms"][f"{h}_{k}"]["pick"] for k in ("nc64s", "nc64") if f"{h}_{k}" in v["arms"])
        rows.append((NAMES[h], v["none"], v["full"], v["arms"][f"{h}_b64"]["pick"], rest))
    yoso = out / "s36_yoso.json"
    if yoso.exists() and "yoso4" in (y := json.loads(yoso.read_text())).get("settings", {}):
        s, m = y["settings"]["yoso4"], y["n_captions"]
        rows.append(("YOSO" + ("" if m == n else f" ({m} captions)"), s["none"], s["full"], s["arms"]["yoso4_b64"]["pick"], s["arms"]["yoso4_nc64"]["pick"]))

    solvers = json.loads((out / "s23_solvers.json").read_text())
    held = solvers.get("held_out", {})
    score = lambda k: held["arms"][k]["pick_all"] if held.get("captions") == n and k in held.get("arms", {}) else solvers["arms"][k]["pick"]  # noqa: E731
    lines = [(score(solvers["best"]["8"]), "8"), (score(solvers["best"]["16"]), "16"), (score("ddim_s25_g7.5"), "50")]

    plt.rcParams["font.family"] = ["Helvetica Neue", "Arial", "DejaVu Sans"]
    fig, ax = plt.subplots(figsize=(9.6, 4.3), dpi=160)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    top = len(rows) - 0.42
    for x, cost in lines:
        ax.plot([x, x], [-0.6, top], color=RULE, linewidth=1.0, zorder=1)
        ax.text(x, top + 0.1, cost, ha="center", va="bottom", fontsize=8.5, color=MUTED)
    ax.text(lines[0][0] - 0.1, top + 0.1, "base model with guidance, network evaluations:", ha="right", va="bottom", fontsize=8.5, color=MUTED)
    ring = dict(edgecolor=SURFACE, linewidth=1.4, zorder=3)
    for i, (name, none, full, bias, rest) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.plot([none, full], [y + 0.17, y + 0.17], color=GRID, linewidth=2, zorder=2, solid_capstyle="round")
        ax.scatter([none], [y + 0.17], s=62, color=GRAY, marker="o", **ring)
        ax.scatter([full], [y + 0.17], s=62, color=BLUE, marker="o", **ring)
        ax.scatter([rest], [y - 0.17], s=58, color=GRAY, marker="D", **ring)
        ax.scatter([bias], [y - 0.17], s=58, color=ORANGE, marker="D", **ring)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows][::-1], fontsize=10, color=INK)
    ax.set_ylim(-0.6, len(rows) - 0.1)
    lo = min(min(r[1], r[4]) for r in rows)
    ax.set_xlim(int(lo * 2) / 2 - 0.25, 22.25)
    ax.set_xlabel(f"PickScore on the first {n} COCO captions (the four arms of a method: 4 steps, no guidance)", fontsize=9, color=MUTED)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, labelsize=9, labelcolor=MUTED)
    ax.tick_params(axis="y", labelcolor=INK, labelsize=10)
    for side in ax.spines.values():
        side.set_visible(False)
    handles = [
        ax.scatter([], [], s=62, color=GRAY, marker="o", label="base model, no adapter"),
        ax.scatter([], [], s=62, color=BLUE, marker="o", label="full adapter"),
        ax.scatter([], [], s=58, color=GRAY, marker="D", label="adapter without its bias"),
        ax.scatter([], [], s=58, color=ORANGE, marker="D", label="bias alone, on the base weights"),
    ]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.005, 0.925), ncol=4, frameon=False, fontsize=8.5, labelcolor=INK, handletextpad=0.2, columnspacing=1.4)
    fig.suptitle("The bias alone reaches the full adapter; the adapter without its bias stays at the base model", x=0.012, ha="left", fontsize=11.5, color=INK, y=0.985)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(out / "s22_parts.png", facecolor=SURFACE)
    print(out / "s22_parts.png", f"| {n} captions |", ", ".join(f"{r[0]} {r[1]:.2f}/{r[4]:.2f}/{r[3]:.2f}/{r[2]:.2f}" for r in rows))


if __name__ == "__main__":
    main()
