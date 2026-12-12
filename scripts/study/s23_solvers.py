"""Study 23: what does the base model reach at the same cost, with guidance and a better solver?

The adapters use 4 network evaluations per image. Study 7 measured their gain against the base
model at 4 steps without guidance, which nobody would use. Here the base model, with no adapter,
gets guidance and three solvers, and the cost is counted in network evaluations (a guided step
is two: one with the prompt, one without).

    python scripts/study/s23_solvers.py images [n_captions] [block]
        First COCO captions of study 7, same seeds. Arms <solver>_s<steps>_g<guidance>:
          solver    ddim (as in study 7), dpm (DPM-Solver++ 2M), unipc (UniPC, order 2);
                    all with trailing timestep spacing
          steps     2, 4, 8
          guidance  3, 5, 7.5 (4, 8 and 16 evaluations), and 1 at 4 and 8 steps (4 and 8 evaluations)
        ddim_s4_g7.5 and ddim_s4_g1 are study 7's base4_guided and none_ddim and are linked.
        Guidance 10 at 8 steps was added on 5 December 2026, after the first table: at 8 steps the
        score was still rising with the guidance scale, and the base model should get its best setting.

    python scripts/study/s23_solvers.py best [n_captions] [block]
        The best arm at 4 evaluations and the best two at 8 and at 16, chosen by PickScore on the
        first 200 captions, on the captions after them (their own folder and feature tag,
        solvers500). The table reports them on the captions they were not chosen on.

    python scripts/study/s23_solvers.py sweep [n_captions] [block]
        ref25_g<guidance>: 25 DDIM steps with guidance 1, 2, 3, 5 and 10 (7.5 is study 7's
        ref_base25). The curve tells which guidance scale each adapter's score corresponds to.

    python scripts/study/s7_score.py --no-fid --solvers --pruned       # --solvers500 for the arms of `best`
    python scripts/study/s23_solvers.py table
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from diffusers import DDIMScheduler, DPMSolverMultistepScheduler, UniPCMultistepScheduler
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from adapters import ADAPTERS, bench  # noqa: E402
from s7_quality import ROOT as QUALITY  # noqa: E402
from s7_quality import coco_items  # noqa: E402
from s22_necessity import FEATS, link_references, run_arms  # noqa: E402

from wspd import config  # noqa: E402
from wspd.metrics import paired_bootstrap  # noqa: E402
from wspd.store import device_lock  # noqa: E402

HOSTS = ["lcm", "tcd", "pcm", "hyper4", "flash"]
ROOT = config.RUNS / "study" / "quality_solvers"
TAG = "solvers"
RESULT = config.RESULTS / "study" / "s23_solvers.json"
SOLVERS = {
    "ddim": lambda cfg: DDIMScheduler.from_config(cfg, timestep_spacing="trailing"),
    "dpm": lambda cfg: DPMSolverMultistepScheduler.from_config(cfg, algorithm_type="dpmsolver++", solver_order=2, timestep_spacing="trailing", final_sigmas_type="zero", lower_order_final=True, use_karras_sigmas=False),
    "unipc": lambda cfg: UniPCMultistepScheduler.from_config(cfg, solver_order=2, timestep_spacing="trailing", final_sigmas_type="zero", lower_order_final=True),
}
LINKED = {"ddim_s4_g7.5": "base4_guided", "ddim_s4_g1": "none_ddim", "ddim_s25_g7.5": "ref_base25"}  # study 7's arms
ROOT500 = config.RUNS / "study" / "quality_solvers500"
TAG500 = "solvers500"
CHOSEN_ON = 200  # the arms that go on to more captions are chosen on the first 200


def label(g: float) -> str:
    return f"g{g:g}"


def grid() -> dict:
    """name -> (solver, steps, guidance)."""
    arms = {}
    for solver in SOLVERS:
        for steps in (2, 4, 8):
            for g in (3.0, 5.0, 7.5):
                arms[f"{solver}_s{steps}_{label(g)}"] = (solver, steps, g)
        for steps in (4, 8):
            arms[f"{solver}_s{steps}_g1"] = (solver, steps, 1.0)
        arms[f"{solver}_s8_g10"] = (solver, 8, 10.0)
    return {k: v for k, v in arms.items() if k not in LINKED}


def sweep() -> dict:
    return {f"ref25_{label(g)}": ("ddim", 25, g) for g in (1.0, 2.0, 3.0, 5.0, 10.0)}


def evaluations(steps: int, guidance: float) -> int:
    return steps * (1 if guidance == 1.0 else 2)


def spec(name: str) -> tuple:
    solver, steps, g = name.split("_")
    return solver, int(steps[1:]), float(g[1:])


def chosen() -> dict:
    """The arms that go on to more captions: by PickScore on the first CHOSEN_ON captions, the
    best arm at 4 evaluations and the best two at 8 and at 16. name -> (solver, steps, guidance)."""
    arms = {**grid(), **{k: spec(k) for k in ("ddim_s4_g7.5", "ddim_s4_g1")}}
    pick = {}
    for k in arms:
        path = FEATS / f"{TAG}_pick__{LINKED.get(k, k)}.npy"
        if path.exists() and len(np.load(path, mmap_mode="r")) >= CHOSEN_ON:
            pick[k] = float(np.load(path)[:CHOSEN_ON].mean())
    out = {}
    for cost, keep in ((4, 1), (8, 2), (16, 2)):
        at = sorted((k for k in pick if evaluations(*arms[k][1:]) == cost), key=lambda k: -pick[k])
        out.update({k: arms[k] for k in at[:keep]})
    return out


def guided(b, item: dict, solver: str, steps: int, guidance: float) -> np.ndarray:
    """One image of the base model for a COCO caption with study 7's seed."""
    cond = b.encode(item["caption"])
    sched = SOLVERS[solver](b.sched_cfg)
    sched.set_timesteps(steps, device=b.device)
    z = torch.randn((1, 4, 64, 64), generator=torch.Generator("cpu").manual_seed(item["image_id"])).to(b.device) * sched.init_noise_sigma
    for t in sched.timesteps:
        zin = sched.scale_model_input(z, t)
        eps = b.unet(zin, t, encoder_hidden_states=cond).sample
        if guidance != 1.0:
            eps_un = b.unet(zin, t, encoder_hidden_states=b.empty).sample
            eps = eps_un + guidance * (eps - eps_un)
        z = sched.step(eps, t, z, return_dict=False)[0]
    x = b.vae.decode(z / b.vae.config.scaling_factor).sample
    return ((x.clamp(-1, 1) + 1) * 127.5).round().permute(0, 2, 3, 1).byte().cpu().numpy()[0]


def images(n: int, block: int, arms: dict, root: Path = ROOT, tag: str = TAG) -> None:
    items = coco_items(n)
    b = bench()
    # The new sampling function has to give study 7's image when asked for study 7's arm.
    old = np.asarray(Image.open(QUALITY / "base4_guided" / "00000.png").convert("RGB")).astype(int)
    gap = float(np.abs(guided(b, items[0], "ddim", 4, 7.5).astype(int) - old).mean())
    print(f"check against study 7's base4_guided image 0: mean pixel difference {gap:.3f}", flush=True)
    assert gap < 1.0, gap
    link_references(root, tag, ["base4_guided", "none_ddim", "ref_base25"], n)

    def draw(item: dict, key: tuple) -> np.ndarray:
        return guided(b, item, *key)

    draw.bench = b
    run_arms(root, tag, items, {name: (key, None, None) for name, key in arms.items()}, block, draw)


def images_best(n: int, block: int) -> None:
    arms = {k: v for k, v in chosen().items() if k not in LINKED}
    print("going on to more captions: " + ", ".join(chosen()), flush=True)
    for k in arms:  # the captions they were chosen on are scored already: the features move over and the images are not made again
        for kind in ("clip", "pick", "emb"):
            src, dst = FEATS / f"{TAG}_{kind}__{k}.npy", FEATS / f"{TAG500}_{kind}__{k}.npy"
            if not dst.exists():
                np.save(dst, np.load(src)[:CHOSEN_ON])
    images(n, block, arms, ROOT500, TAG500)


def scale_at(points: list, value: float):
    """The guidance scale at which a curve of (scale, score) points reaches `value`, by linear
    interpolation on the part of the curve up to its highest point. "below" if the value is under
    the first point, "above" if it is over the highest."""
    pts = sorted(points)
    pts = pts[: max(range(len(pts)), key=lambda i: pts[i][1]) + 1]
    if value < pts[0][1]:
        return "below"
    for (g0, y0), (g1, y1) in zip(pts, pts[1:]):
        if y0 <= value <= y1:
            return round(g0 + (g1 - g0) * (value - y0) / (y1 - y0), 2)
    return "above"


def table() -> None:
    arms = {**grid(), **{k: spec(k) for k in LINKED}}
    have = {k: FEATS / f"{TAG}_pick__{LINKED.get(k, k)}.npy" for k in arms}
    have = {k: p for k, p in have.items() if p.exists()}
    lengths = {k: len(np.load(have[k], mmap_mode="r")) for k in have if k not in LINKED}
    n = max(lengths.values())
    short = sorted(k for k, m in lengths.items() if m < n)
    if short:
        print(f"left out, fewer than {n} captions scored: {', '.join(short)}", flush=True)
    have = {k: p for k, p in have.items() if k not in short}
    pick = {k: np.load(p)[:n] for k, p in have.items()}
    clip = {k: np.load(FEATS / f"{TAG}_clip__{LINKED.get(k, k)}.npy")[:n] for k in have}
    study7 = lambda arm, m=n: np.load(FEATS / f"pick__{arm}.npy")[:m]  # noqa: E731  the adapters' images of study 7, same machine
    pod = config.ROOT / "runs" / "pod" / "study" / "quality_features"
    results = {"n_captions": n, "arms": {}, "best": {}, "hosts": {}}
    for k in sorted(have, key=lambda k: (evaluations(*arms[k][1:]), k)):
        solver, steps, g = arms[k]
        results["arms"][k] = {"solver": solver, "steps": steps, "guidance": g, "evaluations": evaluations(steps, g), "pick": float(pick[k].mean()), "clip": float(clip[k].mean())}
        print(f"{k:16s} {evaluations(steps, g):3d} evaluations | pick {pick[k].mean():.3f} | clip {clip[k].mean():.4f}", flush=True)
    # The best arm at each cost is chosen on the same captions it is reported on, which favours the base model.
    for cost in (4, 8, 16, 50):  # 50 is the 25-step reference, the only arm at that cost
        at = [k for k in have if evaluations(*arms[k][1:]) == cost]
        if at:
            results["best"][str(cost)] = max(at, key=lambda k: pick[k].mean())
    print("\nbest base-model arm per cost: " + ", ".join(f"{c} evaluations {k} ({pick[k].mean():.2f})" for c, k in results["best"].items()), flush=True)

    def forms(h: str, m: int) -> dict:
        out = {"full": study7(f"{h}_full", m), "const": study7(f"{h}_const", m)}
        if (pod / f"pick__{h}_const2.npy").exists():
            out["const2"] = np.load(pod / f"pick__{h}_const2.npy")[:m]  # scored on the GPU run only
        for tag in ("necessity500", "necessity"):  # study 22's bias alone, where it has that many captions
            path = FEATS / f"{tag}_pick__{h}_b64.npy"
            if "bias" not in out and path.exists() and len(np.load(path, mmap_mode="r")) >= m:
                out["bias"] = np.load(path)[:m]
        return out

    for h in HOSTS:
        f = forms(h, n)
        full, floor = f.pop("full"), study7(f"none_{ADAPTERS[h].sampler}")
        results["hosts"][h] = rows = {"full": float(full.mean()), "none": float(floor.mean()), "against": {}}
        for cost, k in results["best"].items():
            lead = paired_bootstrap(full - pick[k])
            rows["against"][cost] = r = {"arm": k, "full_minus_base": lead, "base_at_share_of_gain": float((pick[k].mean() - floor.mean()) / (full.mean() - floor.mean()))}
            for name, x in f.items():
                r[f"{name}_minus_base"] = paired_bootstrap(x - pick[k])
                r[f"{name}_share_of_lead"] = float((x.mean() - pick[k].mean()) / (full.mean() - pick[k].mean()))
            print(f"{h:7s} full {full.mean():.2f} | against the best base arm at {cost:>2s} evaluations ({k}): full leads by {lead['mean']:+.2f} [{lead['lo']:+.2f}, {lead['hi']:+.2f}]" + "".join(f" | {name} keeps {100 * r[f'{name}_share_of_lead']:.0f}% of the lead" for name in f), flush=True)

    # The same arms on captions they were not chosen on.
    held = {}
    for k in [*chosen(), "ddim_s25_g7.5"]:  # the 25-step reference rides along; it was not chosen
        path = FEATS / (f"pick__{LINKED[k]}.npy" if k in LINKED else f"{TAG500}_pick__{k}.npy")
        if path.exists():
            held[k] = np.load(path)
    m = min((len(x) for x in held.values()), default=0)
    if m > CHOSEN_ON:
        results["held_out"] = out = {"chosen_on_first": CHOSEN_ON, "captions": m, "arms": {}, "hosts": {}}
        print(f"\nthe arms chosen on the first {CHOSEN_ON} captions and the 25-step reference, on captions {CHOSEN_ON} to {m - 1} (in brackets: on all {m})", flush=True)
        for k, x in held.items():
            cost = evaluations(*spec(k)[1:])
            out["arms"][k] = {"evaluations": cost, "pick_chosen_on": float(x[:CHOSEN_ON].mean()), "pick_held_out": float(x[CHOSEN_ON:m].mean()), "pick_all": float(x[:m].mean())}
            print(f"  {k:16s} {cost:2d} evaluations | pick {x[CHOSEN_ON:m].mean():.3f} ({x[:m].mean():.3f}) | on the captions it was chosen on {x[:CHOSEN_ON].mean():.3f}", flush=True)
        for h in HOSTS:
            out["hosts"][h] = rows = {}
            for name, y in forms(h, m).items():
                for k, x in held.items():
                    d = y - x[:m]
                    rows[f"{name}_minus_{k}"] = r = {"held_out": paired_bootstrap(d[CHOSEN_ON:]), "all": paired_bootstrap(d)}
                    if name != "const":
                        print(f"  {h:7s} {name:6s} minus {k:14s} {r['held_out']['mean']:+.2f} [{r['held_out']['lo']:+.2f}, {r['held_out']['hi']:+.2f}] ({r['all']['mean']:+.2f} [{r['all']['lo']:+.2f}, {r['all']['hi']:+.2f}])", flush=True)

    # The base model at 25 steps over guidance scales, and the scale at which it reaches each adapter's score.
    curve = {k: FEATS / f"{TAG}_pick__{k}.npy" for k in sweep()}
    curve = {k: p for k, p in curve.items() if p.exists()}
    if curve:
        m = min(len(np.load(p, mmap_mode="r")) for p in curve.values())
        points = {g: (float(np.load(p)[:m].mean()), float(np.load(FEATS / f"{TAG}_clip__{k}.npy")[:m].mean())) for k, p in curve.items() for g in [sweep()[k][2]]}
        points[7.5] = (float(np.load(FEATS / f"{TAG}_pick__ref_base25.npy")[:m].mean()), float(np.load(FEATS / f"{TAG}_clip__ref_base25.npy")[:m].mean()))
        results["guidance_curve"] = out = {"n_captions": m, "steps": 25, "points": {f"{g:g}": {"pick": v[0], "clip": v[1]} for g, v in sorted(points.items())}, "hosts": {}}
        print(f"\nbase model, 25 DDIM steps, by guidance scale ({m} captions): " + " | ".join(f"{g:g}: pick {v[0]:.2f}, clip {v[1]:.4f}" for g, v in sorted(points.items())), flush=True)
        for h in HOSTS:
            out["hosts"][h] = rows = {}
            for name, x in forms(h, m).items():
                if name == "bias":  # study 22's arm, scored under its own tag
                    c = next(np.load(p)[:m] for p in (FEATS / f"{t}_clip__{h}_b64.npy" for t in ("necessity500", "necessity")) if p.exists() and len(np.load(p, mmap_mode="r")) >= m)
                else:
                    c = np.load((pod if name == "const2" else FEATS) / f"clip__{h}_{name}.npy")[:m]
                rows[name] = r = {"pick": float(x.mean()), "clip": float(c.mean()), "scale_with_equal_pick": scale_at([(g, v[0]) for g, v in points.items()], float(x.mean())), "scale_with_equal_clip": scale_at([(g, v[1]) for g, v in points.items()], float(c.mean()))}
                say = lambda v: f"{v} the curve" if isinstance(v, str) else f"the curve's value at guidance {v}"  # noqa: E731
                print(f"  {h:7s} {name:6s} pick {r['pick']:.2f}: {say(r['scale_with_equal_pick'])} | clip {r['clip']:.4f}: {say(r['scale_with_equal_clip'])}", flush=True)
    RESULT.write_text(json.dumps(results, indent=1))


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "table"
    if mode == "table":
        table()
        return
    rest = [a for a in sys.argv[2:] if a.isdigit()]
    n, block = int(rest[0]) if rest else 200, int(rest[1]) if len(rest) > 1 else 50
    with device_lock():
        if mode == "best":
            images_best(n, block)
        else:
            images(n, block, grid() if mode == "images" else sweep())


if __name__ == "__main__":
    main()
