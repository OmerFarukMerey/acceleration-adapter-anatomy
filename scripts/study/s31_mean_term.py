"""Study 31: is the first gradient step of a few-step loss a bias?

For a layer y = W x, the loss gradient for W is the sum, over examples and positions, of
(error at the layer's output) (input)^T. Writing both as their mean plus what varies around it,

    gradient = (summed error) (mean input)^T  +  (their co-variation)

The first term has rank 1. Its output side is the gradient for a vector added to the layer's
output, and its input side is the layer's mean input, so on any input near the mean it adds
the same vector: a bias. If that term carries most of the gradient, a low-rank adapter trained
with this loss starts out as a bias written in weights. This script measures how much of the
gradient the term carries, per layer, at the base weights, for four losses:

  plain     study 14's: 4 DDIM steps without guidance matched to the guided 20-step teacher
  lcd       study 15's: latent consistency distillation as in the LCM-LoRA training script
  denoise   the ordinary denoising loss on COCO photos, which has nothing to do with few steps
  unguided  the plain loss with a teacher that uses no guidance (study 28's; skipped until that
            teacher's file exists)

The means are taken within four groups (the four student steps; for lcd and denoise, four ranges
of the timestep), which gives a term of rank at most 4, and once over everything (rank 1).
Every loss is run on the even and on the odd examples separately; both halves are reported.

For the same mean inputs, the share of each adapter's weight change that reads the mean input
is computed from its factors alone, for the five few-step adapters and three style LoRAs.

    python scripts/study/s31_mean_term.py [loss ...]     # writes results/study/s31_mean_term.json
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from adapters import ACCEL, KINDS, STYLE, bench, kind, load_factors  # noqa: E402
from s1_weights import compare  # noqa: E402
from s2_function import HOSTS, consensus  # noqa: E402
from s3_mechanism import shaped  # noqa: E402
from s14_gradient import top_factors, unit  # noqa: E402

from wspd import config  # noqa: E402
from wspd.store import device_lock  # noqa: E402

STUDY = config.RUNS / "study"
LIMIT = int(os.environ.get("S31_LIMIT", 0))  # a quick pass on the first examples only, kept apart from the real run
RESULT = STUDY / "s31_smoke.json" if LIMIT else config.RESULTS / "study" / "s31_mean_term.json"
MEAN_INPUT = STUDY / ("mean_input_plain_smoke.pt" if LIMIT else "mean_input_plain.pt")
GROUPS = 4


def mean_patch(x: torch.Tensor, m: torch.nn.Conv2d) -> torch.Tensor:
    """Mean over output positions of the input patch a convolution reads, in the order of the weight's
    flatten(1). Built from strided views, one per kernel offset: unfolding the patches would take
    hundreds of megabytes per layer, and the Apple GPU's allocator keeps such blocks."""
    (kh, kw), (sh, sw), (ph, pw) = m.kernel_size, m.stride, m.padding
    xp = F.pad(x, (pw, pw, ph, ph))
    h, w = (x.shape[2] + 2 * ph - kh) // sh + 1, (x.shape[3] + 2 * pw - kw) // sw + 1
    cols = [xp[:, :, i : i + (h - 1) * sh + 1 : sh, j : j + (w - 1) * sw + 1 : sw].mean((0, 2, 3)) for i in range(kh) for j in range(kw)]
    return torch.stack(cols, 1).flatten()


def plain_examples(b, teacher_file: Path, every: int):
    """Study 14's loss. `every` is the spacing of the student's timesteps in the stored teacher states."""
    from s10_train_shift import STEPS, stepper

    data = torch.load(teacher_file)
    timesteps, move = stepper(b)

    def step(i: int, state: dict) -> None:
        ex, k = data[i // STEPS], i % STEPS
        states = ex["states"]
        z, target = states[k * every].float().to(b.device), states[(k + 1) * every].float().to(b.device)
        z, target = z.view(1, 4, 64, 64), target.view(1, 4, 64, 64)
        state.update(group=k, record=True)
        with torch.enable_grad():
            (move(z, b.unet(z, timesteps[k], encoder_hidden_states=ex["cond"].to(b.device)).sample, k) - target).pow(2).mean().backward()
        state["record"] = False

    return len(data) * STEPS, step, lambda i: (i // STEPS) % 2  # the half an example belongs to goes by caption


def photo_examples(b, loss: str, n: int = 400):
    """Study 15's consistency loss, or the ordinary denoising loss, on the same photos, timesteps and noise."""
    from s15_loss_gradient import N_SOLVER, Data, clean

    d = Data(n)

    def step(i: int, state: dict) -> None:
        z, t_start, t, a_start, a = d.start(i)
        cond, guidance = b.encode(d.items[i]["caption"]), d.draws[i][2]
        state.update(group=d.draws[i][0] * GROUPS // N_SOLVER, record=True)
        with torch.enable_grad():
            eps = b.unet(z, t_start, encoder_hidden_states=cond).sample
        state["record"] = False
        if loss == "denoise":
            with torch.enable_grad():
                F.mse_loss(eps, d.draws[i][1].to(b.device)).backward()
            return
        eps_c, eps_u = eps.detach(), b.unet(z, t_start, encoder_hidden_states=b.empty).sample
        x0 = clean(eps_c, z, a_start) + guidance * (clean(eps_c, z, a_start) - clean(eps_u, z, a_start))
        z_prev = a.sqrt() * x0 + (1 - a).sqrt() * (eps_c + guidance * (eps_c - eps_u))
        target = d.predict(z_prev, t, a, cond)
        with torch.enable_grad():
            F.mse_loss(d.predict(z, t_start, a_start, cond, eps), target).backward()

    return n, step, lambda i: i % 2


def run(b, layers: list, n: int, step, half_of, shared: dict, weight: dict) -> list:
    """Accumulates the gradient on each half of the examples and returns the per-layer measurements."""
    device = b.device
    mods = {name: b.unet.get_submodule(name) for name in layers}
    state = {"group": 0, "record": False, "done": set()}
    params = {name: torch.zeros(GROUPS, m.weight.shape[0], device=device, requires_grad=True) for name, m in mods.items()}
    seen = {name: torch.zeros(GROUPS, m.weight[0].numel(), device=device) for name, m in mods.items()}
    count = torch.zeros(GROUPS)

    def hook(name):
        def call(m, args, out):
            if state["record"] and name not in state["done"]:  # once per example: with gradient checkpointing a block runs twice
                state["done"].add(name)
                with torch.no_grad():
                    x = args[0].detach()
                    seen[name][state["group"]] += mean_patch(x, m) if isinstance(m, torch.nn.Conv2d) else x.reshape(-1, x.shape[-1]).mean(0)
            return out + shaped(m, params[name][state["group"]])
        return call

    handles = [m.register_forward_hook(hook(name)) for name, m in mods.items()]
    b.unet.requires_grad_(False)
    for m in mods.values():
        m.weight.requires_grad_(True)
    halves, t0 = [], time.time()
    try:
        for half in (0, 1):
            for v in seen.values():
                v.zero_()
            count.zero_()
            for i in range(n):
                if half_of(i) != half:
                    continue
                state["done"].clear()
                step(i, state)
                count[state["group"]] += 1
            rows, factors = {}, {}
            for name, m in mods.items():
                g = m.weight.grad.detach().flatten(1).cpu().double()
                gb = params[name].grad.detach().cpu().double()  # groups x width: the summed error per group
                xm = (seen[name].cpu().double() / count.clamp_min(1)[:, None].double())  # groups x input size
                m.weight.grad, params[name].grad = None, None
                e = float(g.pow(2).sum())
                gx = g @ xm.T  # width x groups
                m4_dot = float((gb.T * gx).sum())
                m4_sq = float(((gb @ gb.T) * (xm @ xm.T)).sum())
                pooled = (xm * count[:, None].double()).sum(0) / count.sum().double()
                gsum = gb.sum(0)
                m1_dot, m1_sq = float(gsum @ g @ pooled), float(gsum.pow(2).sum() * pooled.pow(2).sum())
                f, share = top_factors(-g)
                factors[name] = f
                rows[name] = {
                    "energy": e,
                    "explained_by_group_means": (2 * m4_dot - m4_sq) / e, "explained_by_one_mean": (2 * m1_dot - m1_sq) / e,
                    "cos_term_gradient_groups": m4_dot / (m4_sq * e) ** 0.5, "cos_term_gradient_one": m1_dot / (m1_sq * e) ** 0.5,
                    "top_direction_energy_share": share,
                    "top_out_to_summed_error": abs(float(F.cosine_similarity(f[0][:, 0].double(), -gsum, dim=0))),
                    "top_in_to_mean_input": abs(float(F.cosine_similarity(f[2][0].double(), pooled, dim=0))),
                }
                if half == 0:
                    rows[name]["mean_input"] = xm.float()
            halves.append({"rows": rows, "factors": factors, "examples": int(count.sum())})
            if str(device) == "mps":
                torch.mps.empty_cache()
            print(f"   half {half}: {int(count.sum())} examples | {time.time() - t0:5.0f} s", flush=True)
    finally:
        for h in handles:
            h.remove()
        b.unet.requires_grad_(False)
    return halves


def pooled(rows: dict, weight: dict, key: str, names: list | None = None) -> float:
    names = [n for n in (names or rows) if n in weight]
    w = np.array([weight[n] for n in names])
    return float(np.array([rows[n][key] for n in names]) @ w / w.sum())


def main() -> None:
    b = bench()
    # One backward pass with the weight gradients of 278 layers needs more than the 11 GB the laptop's
    # GPU is capped at. With checkpointing each block is run again on the way back instead of being
    # kept; the gradients are the same.
    b.unet.enable_gradient_checkpointing()
    factors = {k: load_factors(k) for k in [*HOSTS, *STYLE]}
    layers = sorted(factors["lcm"])
    shared = consensus([factors[h] for h in HOSTS], factors["lcm"])
    # How much each layer matters to the five adapters: its share of an adapter's energy, averaged over them.
    share = lambda f: {n: float(s.pow(2).sum()) / sum(float(x[1].pow(2).sum()) for x in f.values()) for n, (_, s, _) in f.items()}  # noqa: E731
    per = [share(factors[h]) for h in HOSTS]
    weight = {n: float(np.mean([p.get(n, 0.0) for p in per])) for n in layers}

    plans = {
        "plain": lambda: plain_examples(b, STUDY / "teacher_200.pt", 1),
        "lcd": lambda: photo_examples(b, "lcd"),
        "denoise": lambda: photo_examples(b, "denoise"),
    }
    unguided = STUDY / "teacher_g1_s20_from10000_n200.pt"  # study 28's; its two-caption test file is not used
    if unguided.exists():
        plans["unguided"] = lambda: plain_examples(b, unguided, 5)
    wanted = [a for a in sys.argv[1:] if a in plans] or list(plans)
    results = json.loads(RESULT.read_text()) if RESULT.exists() else {}
    results.setdefault("losses", {})
    keys = ("explained_by_group_means", "explained_by_one_mean", "cos_term_gradient_groups", "top_direction_energy_share", "top_out_to_summed_error", "top_in_to_mean_input")
    tops, mean_input = {}, None
    for name in wanted:
        print(f"{name}", flush=True)
        n, step, half_of = plans[name]()
        halves = run(b, layers, min(n, LIMIT) if LIMIT else n, step, half_of, shared, weight)
        if name == "plain":
            mean_input = {layer: r.pop("mean_input") for layer, r in halves[0]["rows"].items()}
            torch.save(mean_input, MEAN_INPUT)
        for h in halves:
            for r in h["rows"].values():
                r.pop("mean_input", None)
        tops[name] = [unit(h["factors"]) for h in halves]
        out = {"examples_per_half": [h["examples"] for h in halves], "halves": []}
        for h in halves:
            rows = h["rows"]
            by_energy = {n: r["energy"] for n, r in rows.items()}
            heavy = sorted(weight, key=weight.get, reverse=True)
            heavy = heavy[: int(np.searchsorted(np.cumsum([weight[n] for n in heavy]), 0.8)) + 1]  # the layers with 80% of the adapters' energy
            out["halves"].append({
                "weighted_by_adapter_energy": {k: pooled(rows, weight, k) for k in keys},
                "weighted_by_gradient_energy": {k: pooled(rows, by_energy, k) for k in keys},
                "median_over_layers": {k: float(np.median([r[k] for r in rows.values()])) for k in keys},
                "layers_with_80pct_of_adapter_energy": {"count": len(heavy), "share_where_group_means_explain_over_half": float(np.mean([rows[n]["explained_by_group_means"] > 0.5 for n in heavy])), "explained_by_group_means": pooled(rows, weight, "explained_by_group_means", heavy)},
                "by_kind": {kd: {k: pooled(rows, weight, k, [n for n in rows if kind(n) == kd]) for k in ("explained_by_group_means", "explained_by_one_mean")} for kd in KINDS if any(kind(n) == kd for n in rows)},
                "top_direction_vs_shared": compare(unit(h["factors"]), shared)["out_cos_weighted"],
            })
        out["even_vs_odd_top_direction"] = compare(tops[name][0], tops[name][1])["out_cos_weighted"]
        results["losses"][name] = out
        RESULT.write_text(json.dumps(results, indent=1))
        for i, r in enumerate(out["halves"]):
            a = r["weighted_by_adapter_energy"]
            print(f"   half {i}: mean term explains {100 * a['explained_by_group_means']:.0f}% of the gradient (one mean: {100 * a['explained_by_one_mean']:.0f}%) weighted by the adapters' energy; {100 * r['weighted_by_gradient_energy']['explained_by_group_means']:.0f}% by the gradient's own | top direction against the shared one {r['top_direction_vs_shared']:.3f} | by layer type " + ", ".join(f"{k} {100 * v['explained_by_group_means']:.0f}%" for k, v in r["by_kind"].items()), flush=True)
        print(f"   even against odd examples, top direction: {out['even_vs_odd_top_direction']:.3f}", flush=True)

    results["between_losses"] = {f"{a}|{c}": float(np.mean([compare(tops[a][i], tops[c][i])["out_cos_weighted"] for i in (0, 1)])) for a in tops for c in tops if a < c}
    for pair, v in results["between_losses"].items():
        print(f"top directions, {pair}: {v:.3f}", flush=True)

    # The same question asked of finished adapters, from their factors: how much of the weight change reads the mean input.
    if MEAN_INPUT.exists():
        mean_input = torch.load(MEAN_INPUT)
        results["adapters"] = out = {}
        for key in [*HOSTS, *STYLE]:
            f = {n: v for n, v in factors[key].items() if n in mean_input}
            one = four = total = 0.0
            for n, (_, s, vh) in f.items():
                xm = mean_input[n].double()
                q, _ = torch.linalg.qr(xm.T)  # an orthonormal basis of the four group means
                c = (vh.double() @ q) * s.double()[:, None]
                unit_mean = F.normalize(xm.mean(0), dim=0)
                one += float(((vh.double() @ unit_mean) * s.double()).pow(2).sum())
                four += float(c.pow(2).sum())
                total += float(s.double().pow(2).sum())
            out[key] = {"layers": len(f), "share_reading_the_mean_input": one / total, "share_reading_the_four_step_means": four / total}
            print(f"{key:14s} {len(f):3d} layers | share of the weight change that reads the mean input {100 * one / total:5.1f}% | the four step means {100 * four / total:5.1f}%", flush=True)
    RESULT.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    with device_lock():
        main()
