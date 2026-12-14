"""Study 28: transferring a trained guidance bias from twenty to four steps (pilot).

Moving g_to_20 to four steps measures cross-step transfer under a changed schedule and budget.
Its share uses the jointly trained g_to_4 vector and cannot partition a public adapter's gain.
The optional s28_matched.py control trains at the same four timesteps and input states.

Study 10 trains a bias per layer and step so that 4 steps without guidance land where 20 steps
of the base model with guidance 7.5 go. That bias has to do two jobs at once: stand in for the
unprompted pass of guidance, and take 4 steps in place of 20. Here each job gets its own bias,
with study 10's loss (at each student step, land on the teacher's state at the next student
timestep, from the teacher's own state) and the base model frozen:

  g_to_4    teacher with guidance, 20 steps -> student 4 steps, no guidance     both jobs (study 10)
  u_to_4    teacher without guidance        -> student 4 steps, no guidance     fewer steps only
  g_to_20   teacher with guidance           -> student on the same 20 steps,    guidance only
                                               no guidance
  g_to_4g   teacher with guidance           -> student 4 steps with guidance    fewer steps only,
                                               (the bias is added in both passes) guidance kept outside

What is trained is a free vector per layer and step, on the layers LCM-LoRA touches. The learning
rate is the one study 10's search chose for that vector; no search is repeated here.
Training captions are COCO items from 10,000 on, never used for evaluation.

A cell can also be trained in study 10's smaller form: one strength per layer and step on a fixed
direction per layer. <cell>_shared uses the direction the five methods' adapters share, and
<cell>_random a random direction, the control for it. Their learning rates are again study 10's.

    python scripts/study/s28_factorial.py train [cell ...]
        Without a name: the four cells as free vectors, the four on the shared direction, and
        u_to_4_random.
    python scripts/study/s28_factorial.py images [n_captions]
        Evaluation images for the first COCO captions of study 7, study 7's seeds:
          base4_g1, base4_g7.5, base20_g1, base20_g7.5   the base model on the two grids
          <cell>                                          each trained bias in its own setting
          x_g20_at4       the guidance-only bias at the 4 student steps, 4 steps without guidance
          x_u4_plus_g20   that bias plus the fewer-steps bias
          <cell>_shared, <cell>_random, x_g20_at4_shared, x_u4_plus_g20_shared
                          the same for the strengths on a fixed direction, where they were trained
    python scripts/study/s7_score.py --no-fid --factorial --pruned
    python scripts/study/s28_factorial.py table
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from adapters import SAMPLERS, bench, load_factors  # noqa: E402
from s2_function import HOSTS, random_direction, shared_direction  # noqa: E402
from s3_mechanism import shaped  # noqa: E402
from s7_quality import coco_items  # noqa: E402
from s22_necessity import FEATS, link_references, safe_kept, scored  # noqa: E402

from wspd import config  # noqa: E402
from wspd.metrics import paired_bootstrap  # noqa: E402
from wspd.store import device_lock  # noqa: E402

STUDY = config.RUNS / "study"
SMOKE = "_smoke" if os.environ.get("WSP_SMOKE") else ""  # a quick pass through every code path, kept apart from the real run
ROOT = STUDY / f"quality_factorial{SMOKE}"
TAG = "factorialsmoke" if SMOKE else "factorial"
RESULT = (STUDY if SMOKE else config.RESULTS / "study") / f"s28_factorial{SMOKE}.json"
GRID, GUIDANCE = 20, 7.5  # the teacher's steps and its guidance scale
FIRST = 10_000  # training captions start at this item of the fixed order
LR = 3e-4  # what study 10's search chose for the free vector with Adam
LR_STRENGTH = {"shared": 1e-2, "random": 1e-1}  # and for strengths on the shared and on a random direction
# cell -> (teacher guidance, student steps, student guidance, training captions, passes over them)
CELLS = {
    "g_to_4": (GUIDANCE, 4, 1.0, int(os.environ.get("S28_TRAIN", 200)), 2),
    "u_to_4": (1.0, 4, 1.0, int(os.environ.get("S28_TRAIN", 200)), 2),
    "g_to_20": (GUIDANCE, GRID, 1.0, int(os.environ.get("S28_TRAIN20", 50)), 4),
    "g_to_4g": (GUIDANCE, 4, GUIDANCE, int(os.environ.get("S28_TRAIN4G", 100)), 2),
}


def split(name: str) -> tuple[str, str]:
    """A trained object's cell and form: `u_to_4_shared` is cell u_to_4 as strengths on the shared direction."""
    for form in LR_STRENGTH:
        if name.endswith(f"_{form}"):
            return name[: -len(form) - 1], form
    return name, "free"


DEFAULT = [*CELLS, *(f"{cell}_shared" for cell in CELLS), "u_to_4_random"]  # what `train` makes without a name


def grid(b, steps: int):
    """Timesteps of a DDIM grid and the deterministic step from one to the next (or to the clean latent)."""
    sched = SAMPLERS["ddim"](b.sched_cfg)
    sched.set_timesteps(steps, device=b.device)
    timesteps, alphas = sched.timesteps, sched.alphas_cumprod.to(b.device)

    def move(z, eps, k):
        a_t = alphas[timesteps[k]]
        a_next = alphas[timesteps[k + 1]] if k + 1 < steps else torch.tensor(1.0, device=b.device)
        x0 = (z - (1 - a_t).sqrt() * eps) / a_t.sqrt()
        return a_next.sqrt() * x0 + (1 - a_next).sqrt() * eps

    return timesteps, move


def teacher(b, guidance: float, n: int) -> list:
    """The base model's 20-step path per training caption: all 20 states and the final latent.
    The guidance scale, the grid and the caption range are part of the file name."""
    cache = STUDY / f"teacher_g{guidance:g}_s{GRID}_from{FIRST}_n{n}.pt"
    if cache.exists():
        return torch.load(cache)
    items = coco_items(FIRST + n)[FIRST:]
    timesteps, move = grid(b, GRID)
    data, t0 = [], time.time()
    for it in items:
        cond = b.encode(it["caption"])
        z = torch.randn((1, 4, 64, 64), generator=torch.Generator("cpu").manual_seed(it["image_id"])).to(b.device)
        states = []
        for k, t in enumerate(timesteps):
            states.append(z.cpu().half())
            eps = b.unet(z, t, encoder_hidden_states=cond).sample
            if guidance != 1.0:
                eps_u = b.unet(z, t, encoder_hidden_states=b.empty).sample
                eps = eps_u + guidance * (eps - eps_u)
            z = move(z, eps, k)
        data.append({"cond": cond.cpu(), "states": torch.cat([*states, z.cpu().half()])})
        if len(data) % 25 == 0:
            print(f"teacher guidance {guidance:g}: {len(data)}/{n} | {time.time() - t0:5.0f} s", flush=True)
    part = cache.with_name(f"{cache.name}.part{os.getpid()}")
    torch.save(data, part)
    os.replace(part, cache)
    return data


class _Scaled:
    """Strengths on fixed unit directions, read as the vectors they stand for: [layer] is steps x width."""

    def __init__(self, strengths: dict, unit: dict) -> None:
        self.strengths, self.unit = strengths, unit

    def __getitem__(self, layer: str) -> torch.Tensor:
        return self.strengths[layer][:, None] * self.unit[layer][None, :]


def bias_hooks(b, layers: list, params, state: dict) -> list:
    mods = {n: b.unet.get_submodule(n) for n in layers}
    return [mods[n].register_forward_hook(lambda m, a, out, n=n: out + shaped(m, params[n][state["step"]])) for n in layers]


def record_of(path: Path) -> dict | None:
    """What a trained object was trained on, from the small file written beside it (same name, .json); None without one."""
    made = path.with_suffix(".json")
    return json.loads(made.read_text()) if made.exists() else None


def train(b, name: str, layers: list) -> None:
    path = STUDY / f"factorial_{name}{SMOKE}.pt"
    cell, form = split(name)
    t_guidance, steps, s_guidance, n, epochs = CELLS[cell]
    if path.exists():
        # A file of this name is reused only if it was trained as this run asks: a pilot's file has the same name.
        made = record_of(path)
        if made is None:
            raise SystemExit(f"{path} is there without a record of how it was trained ({path.with_suffix('.json').name}): move it away to train again")
        if (made.get("train_captions"), made.get("epochs")) != (n, epochs):
            raise SystemExit(f"{path.name} was trained on {made.get('train_captions')} captions in {made.get('epochs')} passes; this run asks for {n} in {epochs}. Move it away to train again")
        print(f"{name}: already trained ({n} captions, {epochs} passes)", flush=True)
        return
    data = teacher(b, t_guidance, max(c[3] for c in CELLS.values() if c[0] == t_guidance))[:n]
    learned, stats = fit_vector(b, name, layers, data, form, steps, s_guidance, epochs)
    part = path.with_name(f"{path.name}.part{os.getpid()}")
    torch.save(learned, part)
    # The record goes beside the vector, and first, so that a vector is never there without it.
    made = {"name": name, "form": form, "teacher_guidance": t_guidance, "student_steps": steps, "student_guidance": s_guidance,
            "train_captions": n, "first_item": FIRST, "epochs": epochs, "lr": stats["lr"]}
    path.with_suffix(".json").write_text(json.dumps(made))
    os.replace(part, path)
    results = json.loads(RESULT.read_text()) if RESULT.exists() else {}
    results.setdefault("training", {})[name] = {**made, **stats}
    RESULT.write_text(json.dumps(results, indent=1))


def fit_vector(b, name: str, layers: list, data: list, form: str, steps: int, s_guidance: float, epochs: int,
               *, target_key: str | None = None) -> tuple[dict, dict]:
    """The original optimizer. A matched target is indexed by student step on the same teacher inputs."""
    device = b.device
    timesteps, move = grid(b, steps)
    stride = GRID // steps  # the student's timesteps are every stride-th of the teacher's
    assert all(int(timesteps[k]) == int(grid(b, GRID)[0][k * stride]) for k in range(steps)), "the teacher's grid must contain the student's timesteps"
    if form == "free":
        params = {layer: torch.zeros(steps, b.unet.get_submodule(layer).weight.shape[0], device=device, requires_grad=True) for layer in layers}
        vectors, lr = params, LR
    else:  # one strength per layer and step on a fixed unit direction; the hooks see the vector it stands for
        source = shared_direction({h: load_factors(h) for h in HOSTS}) if form == "shared" else random_direction(load_factors("lcm"))
        unit = {layer: source[layer][0][:, 0].to(device) for layer in layers}
        params = {layer: torch.zeros(steps, device=device, requires_grad=True) for layer in layers}
        vectors, lr = _Scaled(params, unit), LR_STRENGTH[form]
    state = {"step": 0}
    handles = bias_hooks(b, layers, vectors, state)
    opt = torch.optim.Adam(params.values(), lr=lr)
    order, losses, t0 = np.random.default_rng(0), [], time.time()
    torch.manual_seed(0)
    try:
        for epoch in range(epochs):
            for count, j in enumerate(order.permutation(len(data))):
                ex = data[j]
                cond, total = ex["cond"].to(device), 0.0
                for k in range(steps):
                    state["step"] = k
                    z = ex["states"][k * stride][None].float().to(device)
                    target = ex["states"][(k + 1) * stride] if target_key is None else ex[target_key][k]
                    target = target[None].float().to(device)
                    opt.zero_grad()
                    if s_guidance == 1.0:
                        with torch.enable_grad():
                            loss = (move(z, b.unet(z, timesteps[k], encoder_hidden_states=cond).sample, k) - target).pow(2).mean()
                            loss.backward()
                    else:
                        # The loss depends on the bias through both passes. Its gradient at the combined
                        # output is found first; each pass is then back-propagated alone, which gives the
                        # same gradient with half the memory.
                        eps_c, eps_u = b.unet(z, timesteps[k], encoder_hidden_states=cond).sample, b.unet(z, timesteps[k], encoder_hidden_states=b.empty).sample
                        with torch.enable_grad():
                            eps = (eps_u + s_guidance * (eps_c - eps_u)).requires_grad_(True)
                            loss = (move(z, eps, k) - target).pow(2).mean()
                            (at_output,) = torch.autograd.grad(loss, eps)
                            for text, weight in ((cond, s_guidance), (b.empty, 1 - s_guidance)):
                                (b.unet(z, timesteps[k], encoder_hidden_states=text).sample * (weight * at_output)).sum().backward()
                    opt.step()
                    total += float(loss)
                losses.append(total / steps)
                if (count + 1) % 25 == 0:
                    print(f"{name:14s} epoch {epoch} {count + 1:4d}/{len(data)} | loss {np.mean(losses[-25:]):.5f} | {time.time() - t0:5.0f} s", flush=True)
    finally:
        for h in handles:
            h.remove()
    learned = {layer: vectors[layer].detach().cpu() for layer in layers}  # steps x width, whatever was trained
    stats = {
        "lr": lr,
        "parameters": int(sum(p.numel() for p in params.values())), "seconds": time.time() - t0,
        "loss_first_25": float(np.mean(losses[:25])), "loss_last_25": float(np.mean(losses[-25:])),
        "loss_curve": [float(np.mean(losses[i : i + 25])) for i in range(0, len(losses), 25)],
    }
    print(f"{name:14s} done | loss {np.mean(losses[:25]):.5f} -> {np.mean(losses[-25:]):.5f} | {time.time() - t0:5.0f} s", flush=True)
    return learned, stats


def images(b, n: int, layers: list) -> None:
    items = coco_items(n)
    load = lambda name: torch.load(STUDY / f"factorial_{name}{SMOKE}.pt") if (STUDY / f"factorial_{name}{SMOKE}.pt").exists() else None  # noqa: E731
    learned = {name: load(name) for name in [*CELLS, *(f"{cell}_{form}" for cell in CELLS for form in LR_STRENGTH)]}
    arms = {f"base{s}_g{g:g}": (s, g, None) for s in (4, GRID) for g in (1.0, GUIDANCE)}  # name -> (steps, guidance, bias)
    for name, bias in learned.items():
        if bias:
            arms[name] = (*CELLS[split(name)[0]][1:3], bias)
    for end in ("", *(f"_{form}" for form in LR_STRENGTH)):  # the crosses, for the free vectors and for each direction
        if learned[f"g_to_20{end}"]:
            at4 = {name: p[:: GRID // 4] for name, p in learned[f"g_to_20{end}"].items()}
            arms[f"x_g20_at4{end}"] = (4, 1.0, at4)
            if learned[f"u_to_4{end}"]:
                arms[f"x_u4_plus_g20{end}"] = (4, 1.0, {name: at4[name] + learned[f"u_to_4{end}"][name] for name in at4})
    link_references(ROOT, TAG, ["lcm_full", "hyper4_full", "none_ddim", "base4_guided", "ref_base25"], n)
    generate_arms(b, layers, items, arms, ROOT, TAG)


def generate_arms(b, layers: list, items: list, arms: dict, root: Path, tag: str | None) -> None:
    """Generate paired captions on the S28 grid. A standalone control has no shared feature tag."""
    device = b.device
    state = {"step": 0}
    for name, (steps, guidance, bias) in arms.items():
        folder = root / name
        folder.mkdir(parents=True, exist_ok=True)
        done = scored(tag, name) if tag else 0
        todo = [(i, it) for i, it in enumerate(items) if i >= done and not (folder / f"{i:05d}.png").exists()]
        if not todo:
            continue
        t0 = time.time()
        timesteps, move = grid(b, steps)
        handles = bias_hooks(b, layers, {k: v.to(device) for k, v in bias.items()}, state) if bias else []
        try:
            for i, it in todo:
                cond = b.encode(it["caption"])
                z = torch.randn((1, 4, 64, 64), generator=torch.Generator("cpu").manual_seed(it["image_id"])).to(device)
                for k, t in enumerate(timesteps):
                    state["step"] = k
                    eps = b.unet(z, t, encoder_hidden_states=cond).sample
                    if guidance != 1.0:
                        eps_u = b.unet(z, t, encoder_hidden_states=b.empty).sample
                        eps = eps_u + guidance * (eps - eps_u)
                    z = move(z, eps, k)
                x = b.vae.decode(z / b.vae.config.scaling_factor).sample
                part = folder / f"{i:05d}.part"
                Image.fromarray(((x.clamp(-1, 1) + 1) * 127.5).round().permute(0, 2, 3, 1).byte().cpu().numpy()[0]).save(part, format="PNG")
                os.replace(part, folder / f"{i:05d}.png")
        finally:
            for h in handles:
                h.remove()
        print(f"{name:20s} | {len(todo)} images | {time.time() - t0:5.0f} s", flush=True)


def table() -> None:
    results = json.loads(RESULT.read_text()) if RESULT.exists() else {}
    have = {p.stem.split("__")[1]: p for p in FEATS.glob(f"{TAG}_pick__*.npy")}
    new = [a for a in have if a.startswith(("base", "g_to", "u_to", "x_"))]
    n = min(len(np.load(have[a])) for a in new)
    pick = {a: np.load(p)[:n] for a, p in have.items()}
    results["n_captions"] = n
    results["arms"] = {a: float(x.mean()) for a, x in sorted(pick.items())}
    for a, x in sorted(pick.items()):
        print(f"{a:20s} pick {x.mean():.3f}", flush=True)
    results["readings"] = out = {}
    results["interpretation"] = "The g_to_20 bias at four steps measures cross-step transfer relative to g_to_4."
    print(results["interpretation"], flush=True)

    def gain(name: str, arm: str, floor: str, top: str | None = None) -> None:
        if arm not in pick or floor not in pick or (top and top not in pick):
            return
        d = paired_bootstrap(pick[arm] - pick[floor])
        out[name] = r = {"arm": arm, "floor": floor, "gain": d}
        line = f"{name}: {arm} minus {floor} = {d['mean']:+.2f} [{d['lo']:+.2f}, {d['hi']:+.2f}]"
        if top:
            r["of"] = top
            g = safe_kept(pick[arm], pick[floor], pick[top])
            if g is None:
                r["not_read"] = "weak or invalid reference gain"
                line += f" | no usable gain for {top} minus {floor}"
            else:
                r["share"], r["gain_kept"] = g["share"], g
                line += f" | {100 * g['share']:.0f}% of {top} minus {floor} ({pick[top].mean() - pick[floor].mean():+.2f})"
        print(line, flush=True)

    print(flush=True)
    gain("both jobs, 4 steps", "g_to_4", "base4_g1", "lcm_full")
    gain("fewer steps only, no guidance", "u_to_4", "base4_g1", "base20_g1")
    gain("guidance only, 20 steps", "g_to_20", "base20_g1", "base20_g7.5")
    gain("fewer steps only, guidance outside", "g_to_4g", "base4_g7.5", "base20_g7.5")
    gain("guidance-only bias moved to 4 steps", "x_g20_at4", "base4_g1", "g_to_4")
    gain("guidance-only plus fewer-steps bias", "x_u4_plus_g20", "base4_g1", "g_to_4")
    gain("guidance-only bias at 4 steps, against LCM-LoRA", "x_g20_at4", "base4_g1", "lcm_full")
    gain("guidance-only bias at 4 steps, against Hyper-SD", "x_g20_at4", "base4_g1", "hyper4_full")
    # The same readings for strengths on the shared direction, and the random direction as its control.
    gain("shared direction: both jobs, 4 steps", "g_to_4_shared", "base4_g1", "lcm_full")
    gain("shared direction: fewer steps only, no guidance", "u_to_4_shared", "base4_g1", "base20_g1")
    gain("random direction: fewer steps only, no guidance", "u_to_4_random", "base4_g1", "base20_g1")
    gain("shared direction: guidance only, 20 steps", "g_to_20_shared", "base20_g1", "base20_g7.5")
    gain("shared direction: fewer steps only, guidance outside", "g_to_4g_shared", "base4_g7.5", "base20_g7.5")
    gain("shared direction: guidance-only strengths moved to 4 steps", "x_g20_at4_shared", "base4_g1", "g_to_4_shared")
    gain("shared direction: guidance-only plus fewer-steps strengths", "x_u4_plus_g20_shared", "base4_g1", "g_to_4_shared")
    gain("shared direction: guidance-only strengths at 4 steps, against LCM-LoRA", "x_g20_at4_shared", "base4_g1", "lcm_full")
    for cell in CELLS:  # what the direction costs against the free vector of the same cell
        if cell in pick and f"{cell}_shared" in pick:
            d = paired_bootstrap(pick[f"{cell}_shared"] - pick[cell])
            out[f"shared direction minus free vector, {cell}"] = {"arm": f"{cell}_shared", "floor": cell, "gain": d}
            print(f"shared direction minus free vector, {cell}: {d['mean']:+.2f} [{d['lo']:+.2f}, {d['hi']:+.2f}]", flush=True)
    RESULT.write_text(json.dumps(results, indent=1))


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "table"
    if mode == "table":
        table()
        return
    with device_lock():
        b = bench()
        b.unet.requires_grad_(False)
        layers = sorted(load_factors("lcm"))
        if mode == "train":
            # With checkpointing a block is run again on the way back instead of being kept: the same
            # gradients (identical in a check at a 32 x 32 latent) with 3 GB less GPU memory per update.
            b.unet.enable_gradient_checkpointing()
            for name in sys.argv[2:] or DEFAULT:
                train(b, name, layers)
        else:
            rest = [a for a in sys.argv[2:] if a.isdigit()]
            images(b, int(rest[0]) if rest else 100, layers)


if __name__ == "__main__":
    main()
