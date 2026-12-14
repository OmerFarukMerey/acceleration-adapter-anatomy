"""Study 26: how much of what the adapter does to the network's output does each reduced form do?

Studies 7 and 22 compare scores of finished images. Two models can score the same and still be
different functions. Here the comparison is made at the network's output, step by step, on the
full adapter's own sampling path: at every step the input the full adapter saw is given to the
base model and to each reduced form, and each form's change of the output is compared with the
full adapter's change.

Per step and form, over COCO captions (ratios of sums over captions):
  explained   1 - |form's change - adapter's change|^2 / |adapter's change|^2
  cosine      between the two changes
  size        |form's change| / |adapter's change|
Forms: the top direction (rank1); the bias of the top direction per layer and step (b1) and that
of all ranks (b64), from study 22; study 7's one constant per layer (const) and two constants
(const2); the remainders nc1 and nc64; a random direction per layer at the two-constant
form's size (rand2); the mean of the other four methods' biases (bloo, study 22); and, where
study 37 has fitted it, the shift at the 38 block outputs (blk).

The inputs here are the full adapter's, so the remainder that belongs to this path is the adapter
minus the bias it has on this path (the mean study 22 measures first, with the adapter running):
that is nc1 and nc64, the exact complements of b1 and b64. nc64own subtracts the mean measured on
the remainder's own sampling path instead, the arm study 22 samples with. The row b64+nc64 adds
the changes of the two parts; what it leaves unexplained is their interaction in the network.

Study 40 supplies b64c, the full-path mean from 64 COCO captions. nc64o removes that exact
mean. nc64c removes the one refitted on the changed path. rot64c and nrot64c insert and remove
an orthogonal stepwise vector of the same norm at each layer, step and token group as b64c.
The older rand2 control matches const2. b64i and nc64i use each image's own positional mean.

Two rows use nothing inside the network: out adds one fixed offset to the network's output per
step (per latent pixel and channel: the mean of the adapter's change of the output over the other
half of the captions), outc one number per channel and step. They say how much of the adapter's
change is a constant at the output itself.

    python scripts/study/s40_caption_means.py fit   # after S7 and S22, before replay
    python scripts/study/s26_fidelity.py [n_captions] [--hosts lcm,hyper4]
    Writes results/study/s26_fidelity.json. No images are saved.
"""
from __future__ import annotations

import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from adapters import ADAPTERS, SAMPLERS, bench, load_factors, rank1  # noqa: E402
from s3_mechanism import shaped  # noqa: E402
from s7_quality import HELD_OUT, STEPS, coco_items, token_constants  # noqa: E402
from s22_necessity import bias_hooks, bias_vectors, fit, settled, vector_hooks  # noqa: E402
from s32_dose import image_mean_hooks  # noqa: E402
from s37_block_shift import shift_hooks  # noqa: E402
from s40_caption_means import stepwise_forms  # noqa: E402

from wspd import config  # noqa: E402
from wspd.store import device_lock  # noqa: E402

HOSTS = ["lcm", "tcd", "pcm", "hyper4", "flash"]
STUDY = config.RUNS / "study"
RESULT = config.RESULTS / "study" / "s26_fidelity.json"


def path_of(b, host: str, items: list) -> list:
    """The full adapter's sampling path: per caption and step, the input, the timestep and its output."""
    out = []
    sampler = ADAPTERS[host].sampler
    for it in items:
        cond = b.encode(it["caption"])
        sched = SAMPLERS[sampler](b.sched_cfg)
        sched.set_timesteps(STEPS, device=b.device)
        seed = it["image_id"]
        z = torch.randn((1, 4, 64, 64), generator=torch.Generator("cpu").manual_seed(seed)).to(b.device) * sched.init_noise_sigma
        noise = torch.Generator("cpu").manual_seed(it.get("scheduler_seed", seed + 1))
        rows = []
        for t in sched.timesteps:
            zin = sched.scale_model_input(z, t)
            eps = b.unet(zin, t, encoder_hidden_states=cond).sample
            rows.append((zin.cpu(), t, eps.cpu()))
            extra = {"generator": noise} if sampler != "ddim" else {}
            z = sched.step(eps, t, z, **extra, return_dict=False)[0]
        out.append((cond.cpu(), rows))
    return out


def replay(b, path: list, state: dict) -> list:
    """The network's output on the stored inputs, with whatever is installed and hooked now."""
    out = []
    for cond, rows in path:
        cond = cond.to(b.device)
        per = []
        for step, (zin, t, _) in enumerate(rows):
            state["step"] = step
            per.append(b.unet(zin.to(b.device), t, encoder_hidden_states=cond).sample.cpu())
        out.append(per)
    return out


def main() -> None:
    rest = [a for a in sys.argv[1:] if a.isdigit()]
    n = int(rest[0]) if rest else 100
    if not 2 <= n <= HELD_OUT[0]:
        raise SystemExit("S26 needs 2–5000 development captions for its two halves")
    hosts = sys.argv[sys.argv.index("--hosts") + 1].split(",") if "--hosts" in sys.argv else HOSTS
    means = {h: STUDY / f"means_{h}_captions.pt" for h in hosts}
    missing = [h for h, path in means.items() if not path.exists()]
    if missing:
        raise SystemExit(f"Run s40_caption_means.py fit --hosts {','.join(missing)} before S26")
    items = coco_items(n)
    b = bench()
    device = b.device
    state = {"step": 0}
    results = json.loads(RESULT.read_text()) if RESULT.exists() else {}
    if results.get("n_captions") != n:
        results = {}  # never label a previous pilot's hosts with the new sample size
    results["n_captions"] = n
    results.setdefault("hosts", {})
    every = {k: bias_vectors(load_factors(k), fit(b, k)["r64"]["on"]) for k in HOSTS}  # every method's bias as vectors
    for h in hosts:
        t0 = time.time()
        f = load_factors(h)
        top, m = rank1(f), fit(b, h)
        own = settled(b, h)["off"]  # the remainder's mean on its own path, measured until it stopped moving
        others = [every[k] for k in HOSTS if k != h]
        loo = {name: torch.stack([v[name] for v in others if name in v]).mean(0) for name in sorted({name for v in others for name in v})}
        blocks = STUDY / f"block_shift_{h}.pt"  # study 37's fit, when it has been made
        b.install(f)
        path = path_of(b, h, items)
        b.install(None)
        base = replay(b, path, state)

        const = {name: float(np.mean(v)) for name, v in torch.load(STUDY / f"constants_{h}.pt").items()}
        by_token = token_constants(b.conds, f, device)

        def constants(split: bool, random: bool = False) -> list:
            handles = []
            for name in f:
                module = b.unet.get_submodule(name)
                u = f[name][0][:, 0]
                if random:
                    u = F.normalize(torch.randn(len(u), generator=torch.Generator().manual_seed(zlib.crc32(name.encode()))), dim=0)
                size = float(f[name][1][0]) * (by_token[name][None, :, None] if split and name in by_token else const[name])
                shift = shaped(module, u.to(device)) * size
                handles.append(module.register_forward_hook(lambda mod, a, out, shift=shift: out + shift))
            return handles

        forms = {  # name -> (weight change, hook factory)
            "rank1": (top, None),
            "b1": (None, lambda: bias_hooks(b, top, m["r1"]["on"], state)),
            "b64": (None, lambda: bias_hooks(b, f, m["r64"]["on"], state)),
            "const": (None, lambda: constants(False)),
            "const2": (None, lambda: constants(True)),
            "nc1": (top, lambda: bias_hooks(b, top, m["r1"]["on"], state, sign=-1.0)),
            "nc64": (f, lambda: bias_hooks(b, f, m["r64"]["on"], state, sign=-1.0)),
            "nc64own": (f, lambda: bias_hooks(b, f, own, state, sign=-1.0)),
            "rand2": (None, lambda: constants(True, random=True)),
            "bloo": (None, lambda: vector_hooks(b, loo, state)),
        }
        if blocks.exists():
            shift = torch.load(blocks)["shift"]
            forms["blk"] = (None, lambda: shift_hooks(b, shift, state))
        forms.update(stepwise_forms(b, f, torch.load(means[h]), state))
        forms["b64i"] = (None, lambda: image_mean_hooks(b, f))
        forms["nc64i"] = (f, lambda: image_mean_hooks(b, f, sign=-1.0))
        results["hosts"][h] = rows = {}

        def rate(got: list, path=path, base=base) -> dict:
            err, dot, ee, aa = (np.zeros(STEPS) for _ in range(4))
            for (cond, per), mine, zero in zip(path, got, base):
                for s in range(STEPS):
                    full = (per[s][2] - zero[s]).double().flatten()
                    arm = (mine[s] - zero[s]).double().flatten()
                    err[s] += float((arm - full).pow(2).sum())
                    dot[s] += float(arm @ full)
                    ee[s] += float(full.pow(2).sum())
                    aa[s] += float(arm.pow(2).sum())
            return {
                "explained": [float(1 - err[s] / ee[s]) for s in range(STEPS)],
                "cosine": [float(dot[s] / (ee[s] * aa[s]) ** 0.5) for s in range(STEPS)],
                "size": [float((aa[s] / ee[s]) ** 0.5) for s in range(STEPS)],
                "explained_all_steps": float(1 - err.sum() / ee.sum()),
            }

        def say(name: str, r: dict) -> None:
            print(f"{h:7s} {name:8s} explained " + " ".join(f"{x:+.2f}" for x in r["explained"]) + f" (all {r['explained_all_steps']:+.2f}) | cosine " + " ".join(f"{x:.2f}" for x in r["cosine"]) + " | size " + " ".join(f"{x:.2f}" for x in r["size"]), flush=True)

        parts_out = {}
        for name, (parts, hooks) in forms.items():
            b.install(parts)
            handles = hooks() if hooks else []
            try:
                got = replay(b, path, state)
            finally:
                for handle in handles:
                    handle.remove()
            b.install(None)
            if name in ("b64", "nc64"):
                parts_out[name] = got
            rows[name] = rate(got)
            say(name, rows[name])
        # The two parts' changes added: output of the bias run plus output of the remainder run minus the base output.
        both = [[x + y - z for x, y, z in zip(pb, pr, pz)] for pb, pr, pz in zip(parts_out["b64"], parts_out["nc64"], base)]
        rows["b64+nc64"] = rate(both)
        say("b64+nc64", rows["b64+nc64"])
        del parts_out, both
        # A constant added to the network's output alone, with nothing inside the network: per step
        # the mean of the adapter's change of the output over the other half of the captions, one
        # offset per latent pixel and channel ("out") or one per channel ("outc").
        change = [[per[s][2] - zero[s] for s in range(STEPS)] for (_, per), zero in zip(path, base)]
        halves = [list(range(0, len(change), 2)), list(range(1, len(change), 2))]
        for name, per_channel in (("out", False), ("outc", True)):
            got = [None] * len(change)
            for mine, other in (halves, halves[::-1]):
                if not other:
                    continue
                mean = [torch.stack([change[i][s] for i in other]).mean(0) for s in range(STEPS)]
                if per_channel:
                    mean = [x.mean((2, 3), keepdim=True).expand_as(x) for x in mean]
                for i in mine:
                    got[i] = [base[i][s] + mean[s] for s in range(STEPS)]
            if all(g is not None for g in got):
                rows[name] = rate(got)
                say(name, rows[name])
        del change
        print(f"{h:7s} done in {time.time() - t0:.0f} s", flush=True)
        RESULT.write_text(json.dumps(results, indent=1))
        del path, base, rate


if __name__ == "__main__":
    with device_lock():
        main()
