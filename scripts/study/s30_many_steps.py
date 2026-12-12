"""Study 30: what do the 4-step constants do on top of a 25-step run?

If the constant vector per layer belonged to few-step sampling only, adding it to a normal
25-step run should not help. If it were a general "better image" or a built-in guidance vector,
it should lift a 25-step run without guidance toward the run with guidance, and add little on
top of guidance.

    python scripts/study/s30_many_steps.py images [n_captions] [block]
        First COCO captions of study 7, same seeds, 25 DDIM steps. Arms, for LCM-LoRA and Hyper-SD:
          <host>_const2_g1 / _g7.5   study 7's two-constant form, read at 4 steps, added at every one
                                     of the 25 steps (with guidance: in both passes)
          <host>_full_g1 / _g7.5     the full adapter
          base_g1                    the base model without guidance (with guidance: study 7's ref_base25)
    python scripts/study/s7_score.py --no-fid --manysteps --pruned
    python scripts/study/s30_many_steps.py table
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from adapters import bench, load_factors  # noqa: E402
from s3_mechanism import shaped  # noqa: E402
from s7_quality import coco_items, token_constants  # noqa: E402
from s22_necessity import FEATS, link_references, run_arms  # noqa: E402
from s23_solvers import guided  # noqa: E402

from wspd import config  # noqa: E402
from wspd.metrics import paired_bootstrap  # noqa: E402
from wspd.store import device_lock  # noqa: E402

STUDY = config.RUNS / "study"
ROOT = STUDY / "quality_manysteps"
TAG = "manysteps"
RESULT = config.RESULTS / "study" / "s30_many_steps.json"
HOSTS = ["lcm", "hyper4"]
STEPS = 25


def images(n: int, block: int) -> None:
    items = coco_items(n)
    b = bench()
    device = b.device
    arms = {"base_g1": (1.0, None, None)}
    for h in HOSTS:
        f = load_factors(h)
        const = {name: float(np.mean(v)) for name, v in torch.load(STUDY / f"constants_{h}.pt").items()}
        by_token = token_constants(b.conds, f, device)

        def hooks(f=f, const=const, by_token=by_token) -> list:
            handles = []
            for name in f:
                module = b.unet.get_submodule(name)
                size = float(f[name][1][0]) * (by_token[name][None, :, None] if name in by_token else const[name])
                shift = shaped(module, f[name][0][:, 0].to(device)) * size
                handles.append(module.register_forward_hook(lambda mod, a, out, shift=shift: out + shift))
            return handles

        for g in (1.0, 7.5):
            arms[f"{h}_const2_g{g:g}"] = (g, None, hooks)
            arms[f"{h}_full_g{g:g}"] = (g, f, None)
    link_references(ROOT, TAG, ["ref_base25", "base4_guided", "none_ddim"], n)

    def draw(item: dict, g: float) -> np.ndarray:
        return guided(b, item, "ddim", STEPS, g)

    draw.bench = b
    run_arms(ROOT, TAG, items, arms, block, draw)


def table() -> None:
    have = {p.stem.split("__")[1]: p for p in FEATS.glob(f"{TAG}_pick__*.npy")}
    new = [a for a in have if a == "base_g1" or a.split("_")[0] in HOSTS]
    n = min(len(np.load(have[a])) for a in new)
    pick = {a: np.load(p)[:n] for a, p in have.items()}
    clip = {a: np.load(FEATS / f"{TAG}_clip__{a}.npy")[:n] for a in have}
    floor = {"g1": pick["base_g1"], "g7.5": pick["ref_base25"]}
    results = {"n_captions": n, "steps": STEPS, "base": {"g1": float(floor["g1"].mean()), "g7.5": float(floor["g7.5"].mean())}, "guidance_gain": paired_bootstrap(floor["g7.5"] - floor["g1"]), "arms": {}}
    print(f"base model, 25 steps: without guidance {floor['g1'].mean():.2f}, with guidance 7.5 {floor['g7.5'].mean():.2f} ({n} captions)", flush=True)
    for a in sorted(new):
        if a == "base_g1":
            continue
        g = a.rsplit("_", 1)[1]
        d = paired_bootstrap(pick[a] - floor[g])
        results["arms"][a] = r = {"pick": float(pick[a].mean()), "clip": float(clip[a].mean()), "minus_base_same_guidance": d}
        if g == "g1":
            r["share_of_guidance_gain"] = float((pick[a].mean() - floor["g1"].mean()) / (floor["g7.5"].mean() - floor["g1"].mean()))
        print(f"  {a:18s} pick {r['pick']:.2f} | minus the base model at the same guidance {d['mean']:+.2f} [{d['lo']:+.2f}, {d['hi']:+.2f}]" + (f" | {100 * r['share_of_guidance_gain']:.0f}% of what guidance adds" if g == "g1" else ""), flush=True)
    RESULT.write_text(json.dumps(results, indent=1))


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "table"
    if mode == "table":
        table()
        return
    rest = [a for a in sys.argv[2:] if a.isdigit()]
    with device_lock():
        images(int(rest[0]) if rest else 100, int(rest[1]) if len(rest) > 1 else 50)


if __name__ == "__main__":
    main()
