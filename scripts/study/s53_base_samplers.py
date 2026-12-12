"""Study 53: does the base model, sampled the best way that needs no training, come within 0.2 PickScore points of the adapters at 8 network evaluations? (plan 1.2, second part)

Study 23 gave the base model guidance and three solvers at library settings: trailing timestep
spacing, guidance on every step. That leaves three things open that cost nothing to train and
that a reader will ask for. Here the base model, with no adapter and study 7's seeds, gets them
at the same cost, counted in network evaluations (a guided step is two, an unguided step one):

  schedule   the Align Your Steps timesteps for Stable Diffusion 1.5 (arXiv 2404.14507). The ten
             timesteps are the list diffusers ships; for another step count the eleven noise
             levels (the ten and the lowest level of training) are interpolated log-linearly in
             sigma. A list of 4, 5, 6 or 8 timesteps is therefore an interpolation, not a
             published list.
  interval   guidance on a part of the steps (arXiv 2404.07724): the unprompted pass is run only
             on the named steps, the others take the prompted prediction as it is. A multistep
             solver then has guided and unguided predictions in its history.
  rescale    rescaled guidance (arXiv 2305.08891) at 0.7: the guided prediction is brought back
             to the standard deviation of the prompted one, per image, and mixed 0.7 to 0.3 with
             the guided prediction as it was.

Arms <solver>_s<steps>_g<guidance>_<schedule>[_i<first>-<last>][_r0.7]: solver dpm (DPM-Solver++
2M) or unipc (UniPC, order 2), both as in study 23; schedule tr (trailing) or ays (dpm only:
UniPC in diffusers takes no list of timesteps); i1-3 means guidance on steps 1 to 3, counted
from 0. "The three" are dpm with tr, unipc with tr and dpm with ays.
  8 evaluations (18 arms)
    dpm_s4_g{3,5,7.5}_ays              the schedule alone, every step guided
    <three>_s5_g{5,7.5}_i1-3           5 steps, guidance on the three in the middle
    <three>_s6_g{5,7.5}_i1-2           6 steps, guidance on the second and third
    <three>_s4_g7.5_r0.7               4 steps, every step guided, rescaled
  16 evaluations (11 arms)
    dpm_s8_g{5,7.5}_ays
    <three>_s10_g{5,7.5}_i2-7          10 steps, guidance on the six in the middle
    <three>_s8_g7.5_r0.7

    python scripts/study/s53_base_samplers.py images [n_captions] [block]
        First COCO captions of study 7, same seeds, all 29 arms. Before any image is made the
        new sampling function is checked on caption 0: with trailing spacing, every step guided
        and no rescaling it must give study 23's image (mean pixel difference under 1, against
        study 23's function and against its stored image where that is still there), with no
        guided step it must give study 23's image without guidance, and the schedule, the
        interval and the rescaling must each change the image. The job stops otherwise.
    python scripts/study/s7_score.py --no-fid --basesamplers --pruned
    python scripts/study/s53_base_samplers.py table
    python scripts/study/s53_base_samplers.py best [n_captions] [block]
        The best two arms at 8 evaluations and the best one at 16, chosen by PickScore on the
        first 200 captions (the table records the choice), on the captions after them, in a
        folder and under a feature tag of their own (basesamplers500).
    python scripts/study/s7_score.py --no-fid --basesamplers500 --pruned
    python scripts/study/s53_base_samplers.py table
        Per arm the scores; the choice; each adapter's lead over this study's best arm (study
        23's shape); and, on captions 200 to 999, which nothing was chosen on, each adapter's
        lead over the best arm at 8 evaluations of this study and study 23 together, with the
        rule's outcome. The rule: it holds if four adapters lead by 0.4 points or more with the
        lower end of the interval above 0.2, it fails if the arm is within 0.2 points of two
        adapters, and it is in between otherwise. It counts as the rule's reading only once
        captions 200 to 999 are scored for every arm that either study chose at 8 evaluations;
        until then the table says what is missing.

No learned solver, no projected guidance and no fitted scale of the prediction is run: none of
them could be checked against its paper where this was written. WSP_SMOKE=1 is a quick pass
through the code (2 captions, every arm), with folders of its own. The sampling function, the
schedule and the table were tried on a small stand-in network and on made-up scores; nothing of
it has met the real model.
"""
from __future__ import annotations

import inspect
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from diffusers import DPMSolverMultistepScheduler
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import s23_solvers as S23  # noqa: E402
from adapters import ADAPTERS, bench  # noqa: E402
from s7_quality import HELD_OUT, coco_items  # noqa: E402
from s22_necessity import FEATS, link_references, run_arms  # noqa: E402

from wspd import config  # noqa: E402
from wspd.metrics import paired_bootstrap  # noqa: E402
from wspd.store import device_lock  # noqa: E402

STUDY = config.RUNS / "study"
SMOKE = "_smoke" if os.environ.get("WSP_SMOKE") else ""  # a quick pass through every code path, kept apart from the real run
ROOT = STUDY / f"quality_basesamplers{SMOKE}"  # the scorer looks for runs/study/quality_<tag>
TAG = "basesamplerssmoke" if SMOKE else "basesamplers"
ROOT500 = STUDY / f"quality_basesamplers500{SMOKE}"  # the chosen arms on more captions
TAG500 = "basesamplers500smoke" if SMOKE else "basesamplers500"
RESULT = (STUDY if SMOKE else config.RESULTS / "study") / f"s53_base_samplers{SMOKE}.json"
SOLVERS_ROOT = S23.ROOT  # study 23's images, for the check before any image is made
POD = config.ROOT / "runs" / "pod" / "study" / "quality_features"  # the scores of the run at scale, where they lie on the laptop
HOSTS = ["lcm", "tcd", "pcm", "hyper4", "flash"]
AYS = (999, 850, 736, 645, 545, 455, 343, 233, 124, 24)  # Align Your Steps for Stable Diffusion 1.5, the ten timesteps diffusers ships
BETAS = (0.00085, 0.012, 1000)  # Stable Diffusion 1.5's noise schedule (scaled linear): first beta, last beta, training timesteps
THREE = (("dpm", "tr"), ("unipc", "tr"), ("dpm", "ays"))  # the solver and schedule pairs that get the interval and the rescaling
RESCALE = 0.7  # the mixing weight of rescaled guidance, the value its paper recommends
CHOSEN_ON = 200  # the arms that go on to more captions are chosen on the first 200
READ_TO = 1_000  # the rule is read on the captions from CHOSEN_ON up to this one, and on no more
GO_ON = {8: 2, 16: 1}  # network evaluations -> how many arms go on to more captions
SAME = 1.0  # mean pixel difference (of 255) under which two images count as the same
LEAD, LOWER, METHODS = 0.4, 0.2, 4  # the rule holds if this many adapters lead by LEAD with the interval's lower end above LOWER
NEAR, NEAR_METHODS = 0.2, 2  # it fails if the arm is within NEAR points of this many adapters


def noise_levels() -> np.ndarray:
    """Sigma at each training timestep of Stable Diffusion 1.5."""
    kept = np.cumprod(1.0 - np.linspace(BETAS[0] ** 0.5, BETAS[1] ** 0.5, BETAS[2]) ** 2)
    return ((1.0 - kept) / kept) ** 0.5


def ays(steps: int) -> list:
    """The Align Your Steps timesteps for a number of steps, highest first. Ten steps give the
    shipped list. Otherwise the eleven noise levels (those of the ten timesteps and the lowest of
    training, where sampling ends) are interpolated log-linearly to steps + 1 levels; the last is
    the end of sampling and is dropped, the others are rounded to timesteps."""
    sigma = noise_levels()
    levels = np.log([*sigma[list(AYS)], sigma[0]])
    new = np.interp(np.linspace(0, 1, steps + 1), np.linspace(0, 1, len(levels)), levels)[:-1]
    return [int(t) for t in np.round(np.interp(new, np.log(sigma), np.arange(len(sigma))))]


def arm(solver: str, steps: int, guidance: float, schedule: str = "tr", on: list | None = None, rescale: float = 0.0) -> tuple:
    """(name, spec) of one arm. `on` lists the guided steps, counted from 0; None is every step."""
    name = f"{solver}_s{steps}_g{guidance:g}_{schedule}" + (f"_i{on[0]}-{on[-1]}" if on else "") + (f"_r{rescale:g}" if rescale else "")
    return name, {"solver": solver, "steps": steps, "guidance": guidance, "schedule": schedule, "on": on, "rescale": rescale}


def grid() -> dict:
    """name -> spec: 18 arms at 8 network evaluations, then 11 at 16."""
    arms = [arm("dpm", 4, g, "ays") for g in (3.0, 5.0, 7.5)]
    arms += [arm(solver, steps, g, schedule, on) for steps, on in ((5, [1, 2, 3]), (6, [1, 2])) for solver, schedule in THREE for g in (5.0, 7.5)]
    arms += [arm(solver, 4, 7.5, schedule, rescale=RESCALE) for solver, schedule in THREE]
    arms += [arm("dpm", 8, g, "ays") for g in (5.0, 7.5)]
    arms += [arm(solver, 10, g, schedule, [2, 3, 4, 5, 6, 7]) for solver, schedule in THREE for g in (5.0, 7.5)]
    arms += [arm(solver, 8, 7.5, schedule, rescale=RESCALE) for solver, schedule in THREE]
    return dict(arms)


def evaluations(spec: dict) -> int:
    """Network evaluations of one image: one per step, and one more per guided step."""
    if spec["guidance"] == 1.0:
        return spec["steps"]
    return spec["steps"] + (spec["steps"] if spec["on"] is None else len(spec["on"]))


def chosen() -> dict:
    """The arms that go on to more captions, name -> spec: the best two at 8 network evaluations
    and the best one at 16, as the table recorded them. Empty if there is no table yet."""
    return json.loads(RESULT.read_text()).get("chosen", {}) if RESULT.exists() else {}


def choose(pick: dict) -> dict:
    """name -> spec of the arms with the highest mean score per cost. pick: name -> mean PickScore
    on the first CHOSEN_ON captions."""
    arms, out = grid(), {}
    for cost, keep in GO_ON.items():
        at = sorted((k for k in pick if evaluations(arms[k]) == cost), key=lambda k: -pick[k])
        out.update({k: arms[k] for k in at[:keep]})
    return out


def guided(b, item: dict, solver: str, steps: int, guidance: float, schedule: str = "tr", on: list | None = None, rescale: float = 0.0) -> np.ndarray:
    """One image of the base model for a COCO caption with study 7's seed. With schedule "tr",
    on=None and rescale=0 this is study 23's `guided`."""
    assert schedule in ("tr", "ays"), schedule
    cond = b.encode(item["caption"])
    sched = S23.SOLVERS[solver](b.sched_cfg)
    if schedule == "ays":
        sched.set_timesteps(timesteps=ays(steps), device=b.device)
        assert sched.timesteps.tolist() == ays(steps), sched.timesteps.tolist()  # the scheduler took the list as it is
    else:
        sched.set_timesteps(steps, device=b.device)
    z = torch.randn((1, 4, 64, 64), generator=torch.Generator("cpu").manual_seed(item["image_id"])).to(b.device) * sched.init_noise_sigma
    for i, t in enumerate(sched.timesteps):
        zin = sched.scale_model_input(z, t)
        eps = b.unet(zin, t, encoder_hidden_states=cond).sample
        if guidance != 1.0 and (on is None or i in on):
            eps_un = b.unet(zin, t, encoder_hidden_states=b.empty).sample
            mixed = eps_un + guidance * (eps - eps_un)
            if rescale:  # as diffusers' rescale_noise_cfg: the standard deviation over everything but the batch
                dims = list(range(1, eps.ndim))
                mixed = rescale * mixed * (eps.std(dim=dims, keepdim=True) / mixed.std(dim=dims, keepdim=True)) + (1 - rescale) * mixed
            eps = mixed
        z = sched.step(eps, t, z, return_dict=False)[0]
    x = b.vae.decode(z / b.vae.config.scaling_factor).sample
    return ((x.clamp(-1, 1) + 1) * 127.5).round().permute(0, 2, 3, 1).byte().cpu().numpy()[0]


def sample(b, item: dict, spec: dict) -> np.ndarray:
    """One image of an arm, from its spec."""
    return guided(b, item, spec["solver"], spec["steps"], spec["guidance"], spec["schedule"], spec["on"], spec["rescale"])


def ready() -> None:
    """Stops unless the library takes a list of timesteps and the lists are in order."""
    assert "timesteps" in inspect.signature(DPMSolverMultistepScheduler.set_timesteps).parameters, "this diffusers takes no list of timesteps in DPMSolverMultistepScheduler.set_timesteps"
    for steps in sorted({s["steps"] for s in grid().values() if s["schedule"] == "ays"} | {len(AYS)}):
        t = ays(steps)
        assert len(t) == steps and t[0] == AYS[0] and all(a > c for a, c in zip(t, t[1:])), (steps, t)
        print(f"Align Your Steps, {steps:2d} steps: {t}", flush=True)
    assert ays(len(AYS)) == list(AYS)


def check(b, item: dict) -> None:
    """Stops the job unless the new sampling function gives study 23's images where it is asked
    for study 23's arms, and another image where it is asked for something new."""
    gap = lambda x, y: float(np.abs(np.asarray(x).astype(int) - np.asarray(y).astype(int)).mean())  # noqa: E731
    own = S23.SOLVERS["dpm"](b.sched_cfg).alphas_cumprod.double().numpy()  # the timesteps were interpolated on a noise schedule: it has to be the model's own
    assert np.allclose(((1 - own) / own) ** 0.5, noise_levels(), rtol=1e-3), "the model's noise schedule is not the one the timesteps were interpolated on"
    plain = {}
    for solver in ("dpm", "unipc"):
        plain[solver] = guided(b, item, solver, 4, 7.5)
        live = gap(plain[solver], S23.guided(b, item, solver, 4, 7.5))
        stored = SOLVERS_ROOT / f"{solver}_s4_g7.5" / "00000.png"
        old = gap(plain[solver], Image.open(stored).convert("RGB")) if stored.exists() else None
        print(f"check, {solver}_s4_g7.5 on caption 0: mean pixel difference to study 23's function {live:.3f}, to its stored image " + ("(not there)" if old is None else f"{old:.3f}"), flush=True)
        assert live < SAME and (old is None or old < SAME), (solver, live, old)
    off = gap(guided(b, item, "dpm", 4, 7.5, on=[]), S23.guided(b, item, "dpm", 4, 1.0))
    print(f"check, no guided step against study 23 without guidance: {off:.3f}", flush=True)
    assert off < SAME, off
    for what, how in (("schedule", {"schedule": "ays"}), ("interval", {"on": [1, 2]}), ("rescale", {"rescale": RESCALE})):
        moved = gap(guided(b, item, "dpm", 4, 7.5, **how), plain["dpm"])
        print(f"check, {what}: mean pixel difference to the plain arm {moved:.2f}", flush=True)
        assert moved >= SAME, (what, moved)


def images(n: int, block: int, arms: dict, root: Path = ROOT, tag: str = TAG) -> None:
    n = min(n, 2) if SMOKE else n
    assert n <= HELD_OUT[0], "captions 5,000 to 9,999 are held out; study 45 alone runs on them"
    ready()
    items = coco_items(n)
    b = bench()
    check(b, items[0])
    if not SMOKE:  # the photos' features under this tag, or the scorer opens the photos themselves
        link_references(root, tag, [], n)

    def draw(item: dict, spec: dict) -> np.ndarray:
        return sample(b, item, spec)

    draw.bench = b
    run_arms(root, tag, items, {name: (spec, None, None) for name, spec in arms.items()}, block, draw)


def images_best(n: int, block: int) -> None:
    arms = chosen()
    if SMOKE and not arms:  # a quick pass has no scores to choose by: the first arm of each cost stands in
        arms = dict([next((k, s) for k, s in grid().items() if evaluations(s) == cost) for cost in GO_ON])
    assert arms, f"nothing is chosen yet: score the first {CHOSEN_ON} captions of every arm and run the table"
    print("going on to more captions: " + ", ".join(arms), flush=True)
    for k in arms if not SMOKE else ():  # the captions they were chosen on are scored already: the features move over and the images are not made again
        moved = 0
        for src in FEATS.glob(f"{TAG}_*__{k}.npy"):
            dst = FEATS / f"{TAG500}_{src.name[len(TAG) + 1:]}"
            assert len(np.load(src, mmap_mode="r")) >= CHOSEN_ON, src
            if not dst.exists():
                part = dst.with_name(f"{dst.name}.part{os.getpid()}")  # written under another name first: a killed run leaves no half file
                with open(part, "wb") as f:
                    np.save(f, np.load(src)[:CHOSEN_ON])
                os.replace(part, dst)
            moved += 1
        assert moved, f"no features of {k} under the tag {TAG}"
    images(n, block, arms, ROOT500, TAG500)


def study7(arm_name: str, m: int = 0) -> Path | None:
    """The file with study 7's PickScore of one arm on at least m captions, or None."""
    for path in (FEATS / f"pick__{arm_name}.npy", POD / f"pick__{arm_name}.npy"):
        if path.exists() and len(np.load(path, mmap_mode="r")) >= m:
            return path
    return None


def forms(h: str, m: int) -> dict:
    """An adapter's per-caption PickScore in study 7's images: the full adapter, the base model
    with the adapter's sampler ("none"), and its constants where they are scored on m captions."""
    found = {name: study7(arm_name, m) for name, arm_name in (("full", f"{h}_full"), ("none", f"none_{ADAPTERS[h].sampler}"), ("const", f"{h}_const"), ("const2", f"{h}_const2"))}
    return {name: np.load(path)[:m] for name, path in found.items() if path}


def against(k: str, x: np.ndarray, f: dict) -> dict:
    """One adapter against one base-model arm, in the shape of study 23's table. x: the arm's
    scores, f: the adapter's forms, on the same captions."""
    full, floor = f["full"], f["none"]
    r = {"arm": k, "full_minus_base": paired_bootstrap(full - x), "base_at_share_of_gain": float((x.mean() - floor.mean()) / (full.mean() - floor.mean()))}
    for name in ("const", "const2"):
        if name in f:
            r[f"{name}_minus_base"] = paired_bootstrap(f[name] - x)
            r[f"{name}_share_of_lead"] = float((f[name].mean() - x.mean()) / (full.mean() - x.mean()))
    return r


def outcome(lead: dict) -> dict:
    """The rule, read on the adapters' leads over one arm (host -> mean and interval)."""
    ahead = [h for h, d in lead.items() if d["mean"] >= LEAD and d["lo"] > LOWER]
    near = [h for h, d in lead.items() if d["mean"] <= NEAR]
    return {"ahead": ahead, "near": near, "outcome": "holds" if len(ahead) >= METHODS else "fails" if len(near) >= NEAR_METHODS else "between"}


def table() -> None:
    arms = grid()
    have = {k: FEATS / f"{TAG}_pick__{k}.npy" for k in arms}
    have = {k: p for k, p in have.items() if p.exists()}
    if not have:
        print(f"no arm is scored under the tag {TAG}", flush=True)
        return
    lengths = {k: len(np.load(p, mmap_mode="r")) for k, p in have.items()}
    n = max(lengths.values())
    short = sorted(k for k, m in lengths.items() if m < n)
    if short:
        print(f"left out, fewer than {n} captions scored: {', '.join(short)}", flush=True)
    pick = {k: np.load(p)[:n] for k, p in have.items() if k not in short}
    clip = {k: np.load(FEATS / f"{TAG}_clip__{k}.npy")[:n] for k in pick}
    results = {"n_captions": n, "chosen_on_first": CHOSEN_ON, "arms": {}, "best": {}, "chosen": {}, "hosts": {}}
    for k in sorted(pick, key=lambda k: (evaluations(arms[k]), k)):
        results["arms"][k] = {**arms[k], "evaluations": evaluations(arms[k]), "pick": float(pick[k].mean()), "clip": float(clip[k].mean())}
        print(f"{k:22s} {evaluations(arms[k]):3d} evaluations | pick {pick[k].mean():.3f} | clip {clip[k].mean():.4f}", flush=True)
    # As in study 23, the best arm per cost is chosen on the captions it is reported on here, which favours the base model.
    for cost in GO_ON:
        at = [k for k in pick if evaluations(arms[k]) == cost]
        if at:
            results["best"][str(cost)] = max(at, key=lambda k: pick[k].mean())
    print("\nbest arm per cost: " + ", ".join(f"{c} evaluations {k} ({pick[k].mean():.2f})" for c, k in results["best"].items()), flush=True)

    # The choice is made once every arm has its first captions: an arm that is not scored yet could still be the best.
    first = {k: float(np.load(p)[:CHOSEN_ON].mean()) for k, p in have.items() if lengths[k] >= CHOSEN_ON}
    if len(first) == len(arms):
        results["chosen"] = choose(first)
        print(f"going on to more captions, by the first {CHOSEN_ON}: " + ", ".join(f"{k} ({first[k]:.2f})" for k in results["chosen"]), flush=True)
    else:
        print(f"nothing is chosen yet: {len(first)} of {len(arms)} arms have their first {CHOSEN_ON} captions scored", flush=True)
    # The choice goes on file before the comparisons with the adapters: `best` and study 45 read nothing else, and must not wait on them.
    RESULT.write_text(json.dumps(results, indent=1))

    for h in HOSTS:
        f = forms(h, n)
        if "full" not in f or "none" not in f:
            continue
        results["hosts"][h] = rows = {"full": float(f["full"].mean()), "none": float(f["none"].mean()), "against": {}}
        for cost, k in results["best"].items():
            rows["against"][cost] = r = against(k, pick[k], f)
            lead = r["full_minus_base"]
            print(f"{h:7s} full {rows['full']:.2f} | against this study's best arm at {cost:>2s} evaluations ({k}): full leads by {lead['mean']:+.2f} [{lead['lo']:+.2f}, {lead['hi']:+.2f}]", flush=True)

    # The arms that went on, of this study and of study 23, on the captions nothing was chosen on.
    went_on = {k: (53, evaluations(s), FEATS / f"{TAG500}_pick__{k}.npy") for k, s in results["chosen"].items()}
    for k, v in S23.chosen().items():
        if S23.evaluations(*v[1:]) in GO_ON:
            went_on[k] = (23, S23.evaluations(*v[1:]), study7(S23.LINKED[k]) if k in S23.LINKED else FEATS / f"{S23.TAG500}_pick__{k}.npy")
    held = {k: (study, cost, np.load(p)) for k, (study, cost, p) in went_on.items() if p and p.exists()}
    # An arm that either study chose and that has no score here could be the better one: the rule is not read without it.
    missing = {cost: sorted(k for k, v in went_on.items() if v[1] == cost and k not in held) for cost in GO_ON}
    m = min(READ_TO, min((len(x) for _, _, x in held.values()), default=0))
    if m > CHOSEN_ON and any(study == 53 for study, _, _ in held.values()):
        results["held_out"] = out = {"chosen_on_first": CHOSEN_ON, "captions": m, "arms": {}, "against": {}}
        print(f"\nthe arms chosen on the first {CHOSEN_ON} captions, of this study and of study 23, on captions {CHOSEN_ON} to {m - 1}", flush=True)
        for k, (study, cost, x) in held.items():
            out["arms"][k] = {"study": study, "evaluations": cost, "pick_chosen_on": float(x[:CHOSEN_ON].mean()), "pick_held_out": float(x[CHOSEN_ON:m].mean()), "pick_all": float(x[:m].mean())}
            print(f"  {k:22s} study {study} | {cost:2d} evaluations | pick {x[CHOSEN_ON:m].mean():.3f} | on the captions it was chosen on {x[:CHOSEN_ON].mean():.3f}", flush=True)
        every = {h: f for h in HOSTS for f in [forms(h, m)] if "full" in f and "none" in f}
        for cost in GO_ON:
            at = [k for k in held if held[k][1] == cost]
            if not at or not every:
                continue
            # The better arm is taken on the captions it is read on: that favours the base model once more.
            k = max(at, key=lambda k: held[k][2][CHOSEN_ON:m].mean())
            out["against"][str(cost)] = rows = {"arm": k, "study": held[k][0], "studies": sorted({held[a][0] for a in at}), "missing": missing[cost], "hosts": {}}
            for h, f in every.items():
                rows["hosts"][h] = r = against(k, held[k][2][CHOSEN_ON:m], {name: x[CHOSEN_ON:] for name, x in f.items()})
                r["full_minus_others"] = {a: paired_bootstrap((f["full"] - held[a][2][:m])[CHOSEN_ON:]) for a in at if a != k}
                lead = r["full_minus_base"]
                print(f"  {h:7s} against the best arm at {cost:2d} evaluations ({k}, study {held[k][0]}): full leads by {lead['mean']:+.2f} [{lead['lo']:+.2f}, {lead['hi']:+.2f}]", flush=True)
        if "8" in out["against"]:
            a = out["against"]["8"]
            lead = {h: r["full_minus_base"] for h, r in a["hosts"].items()}
            results["rule"] = rule = {"captions": [CHOSEN_ON, m], "complete": m == READ_TO, "arm": a["arm"], "study": a["study"], "both_studies": a["studies"] == [23, 53] and not a["missing"], "missing": a["missing"], "lead": lead, "margins": {"lead": LEAD, "lower_end": LOWER, "methods": METHODS, "near": NEAR, "near_methods": NEAR_METHODS}, **outcome(lead)}
            print(f"\nrule: the adapter leads by {LEAD} or more with the lower end above {LOWER} on {len(rule['ahead'])} of {len(lead)} methods; the arm is within {NEAR} of {len(rule['near'])}: {rule['outcome']}" + ("" if a["studies"] == [23, 53] else " (study 23's arms on these captions are not there: not the rule's reading yet)") + (f" (chosen, but without a score on these captions: {', '.join(a['missing'])}: not the rule's reading yet)" if a["missing"] else "") + ("" if rule["complete"] else f" (captions {CHOSEN_ON} to {m - 1} of {READ_TO}: not the rule's reading yet)"), flush=True)
    RESULT.write_text(json.dumps(results, indent=1))


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "table"
    if mode == "table":
        table()
        return
    rest = [a for a in sys.argv[2:] if a.isdigit()]
    n, block = int(rest[0]) if rest else CHOSEN_ON, int(rest[1]) if len(rest) > 1 else 50
    with device_lock():
        if mode == "best":
            images_best(n, block)
        else:
            assert mode == "images", mode
            images(n, block, grid())


if __name__ == "__main__":
    main()
