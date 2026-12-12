"""Study 34: the best bias for an adapter, fitted to its output instead of read from its weights.

Study 22 reads an adapter's bias from its factors: per layer and step, the mean of what the
adapter adds to the layer's output. Here a bias is fitted: a free vector per layer and step on
the base weights (two where the layer reads the prompt: start token, other tokens), on the 278
layers LCM-LoRA touches, trained so that the base model's output with the vectors matches the
full adapter's output at the same input, on the adapter's own sampling path. If reading misses a
bias that exists (Flash Diffusion keeps less than the other four methods with every read form),
the fitted vectors should close the gap. Where reading is already right, fitting should add
nothing.

    python scripts/study/s34_fitted.py fit [--hosts flash,lcm]
        Per host: the adapter's own 4-step path for 200 COCO captions from item 10,000 on, and for
        32 more that are used only to check. Then Adam on the vectors, starting from the read bias
        (study 22's, all ranks), 3 passes, learning rate 3e-4 falling to zero; no search. Reports
        the share of the adapter's change of the network output that the vectors reproduce on the
        32 captions, per step, for the read bias and for the fitted one.
    python scripts/study/s34_fitted.py images [n_captions] [block] [--hosts flash,lcm]
        <host>_bfit: the fitted vectors on the base weights, study 7's captions and seeds.
    python scripts/study/s7_score.py --no-fid --fitted --pruned
    python scripts/study/s34_fitted.py table
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from adapters import ADAPTERS, SAMPLERS, bench, load_factors  # noqa: E402
from s3_mechanism import shaped  # noqa: E402
from s7_quality import STEPS, coco_items  # noqa: E402
from s12_ablation import sample  # noqa: E402
from s22_necessity import FEATS, bias_vectors, fit, kept, link_references, reads_prompt, run_arms, vector_hooks  # noqa: E402

from wspd import config  # noqa: E402
from wspd.metrics import paired_bootstrap  # noqa: E402
from wspd.store import device_lock  # noqa: E402

STUDY = config.RUNS / "study"
SMOKE = "_smoke" if os.environ.get("WSP_SMOKE") else ""  # a quick pass through every code path, kept apart from the real run
ROOT = STUDY / f"quality_fitted{SMOKE}"
TAG = "fittedsmoke" if SMOKE else "fitted"
RESULT = (STUDY if SMOKE else config.RESULTS / "study") / f"s34_fitted{SMOKE}.json"
HOSTS = ["flash", "lcm"]
FIRST, TRAIN, CHECK = 10_000, int(os.environ.get("S34_TRAIN", 200)), int(os.environ.get("S34_CHECK", 32))
EPOCHS, LR = 3, 3e-4


def paths(b, host: str, f: dict) -> list:
    """Per caption: the inputs of the network on the adapter's own sampling path, and the output of
    the adapter and of the base model at those inputs. Inputs are rounded to half precision before
    they are used, so what is stored is exactly what was fed."""
    cache = STUDY / f"outputs_{host}_from{FIRST}_n{TRAIN + CHECK}.pt"
    if cache.exists():
        return torch.load(cache)
    device, sampler, t0 = b.device, ADAPTERS[host].sampler, time.time()
    data = []
    b.install(f)
    for it in coco_items(FIRST + TRAIN + CHECK)[FIRST:]:
        cond = b.encode(it["caption"])
        sched = SAMPLERS[sampler](b.sched_cfg)
        sched.set_timesteps(STEPS, device=device)
        z = torch.randn((1, 4, 64, 64), generator=torch.Generator("cpu").manual_seed(it["image_id"])).to(device) * sched.init_noise_sigma
        noise = torch.Generator("cpu").manual_seed(it["image_id"] + 1)
        inputs, outputs = [], []
        for t in sched.timesteps:
            fed = sched.scale_model_input(z, t).half()
            eps = b.unet(fed.float(), t, encoder_hidden_states=cond).sample
            inputs.append(fed.cpu())
            outputs.append(eps.cpu().half())
            z = sched.step(eps, t, z, **({"generator": noise} if sampler != "ddim" else {}), return_dict=False)[0]
        data.append({"caption": it["caption"], "t": [int(t) for t in sched.timesteps], "z": torch.cat(inputs), "full": torch.cat(outputs)})
    b.install(None)
    for ex in data:
        cond = b.encode(ex["caption"])
        ex["base"] = torch.cat([b.unet(ex["z"][k][None].float().to(device), torch.tensor(ex["t"][k], device=device), encoder_hidden_states=cond).sample.cpu().half() for k in range(STEPS)])
    part = cache.with_name(f"{cache.name}.part{os.getpid()}")
    torch.save(data, part)
    os.replace(part, cache)
    print(f"{host}: the adapter's path for {len(data)} captions | {time.time() - t0:4.0f} s", flush=True)
    return data


def explained(b, examples: list, hooks, state: dict) -> dict:
    """Share of the adapter's change of the network output that a set of hooks on the base weights
    reproduces at the adapter's own inputs: 1 - |with hooks - adapter|^2 / |base - adapter|^2."""
    device = b.device
    num, den = torch.zeros(STEPS, dtype=torch.float64), torch.zeros(STEPS, dtype=torch.float64)
    handles = hooks()
    try:
        for ex in examples:
            cond = b.encode(ex["caption"])
            for k in range(STEPS):
                state["step"] = k
                out = b.unet(ex["z"][k][None].float().to(device), torch.tensor(ex["t"][k], device=device), encoder_hidden_states=cond).sample.cpu().double()[0]
                num[k] += (out - ex["full"][k].double()).pow(2).sum()
                den[k] += (ex["base"][k].double() - ex["full"][k].double()).pow(2).sum()
    finally:
        for h in handles:
            h.remove()
    return {"per_step": (1 - num / den).tolist(), "all": float(1 - num.sum() / den.sum())}


def train(b, host: str, layers: list) -> None:
    path = STUDY / f"fitted_{host}{SMOKE}.pt"
    if path.exists():
        print(f"{host}: already fitted", flush=True)
        return
    f = load_factors(host)
    data = paths(b, host, f)
    examples, held = data[:TRAIN], data[TRAIN:]
    read = bias_vectors(f, fit(b, host)["r64"]["on"])
    device = b.device
    state = {"step": 0}
    width = lambda n: b.unet.get_submodule(n).weight.shape[0]  # noqa: E731
    start = {n: read[n].clone() if n in read else torch.zeros(STEPS, *((2,) if reads_prompt(n) else ()), width(n)) for n in layers}
    params = {n: v.clone().to(device).requires_grad_(True) for n, v in start.items()}

    def trainable() -> list:
        handles = []
        for n, p in params.items():
            if reads_prompt(n):
                handles.append(b.unet.get_submodule(n).register_forward_hook(lambda m, a, out, p=p: out + torch.cat([p[state["step"], :1], p[state["step"], 1:].expand(76, -1)])[None]))
            else:
                handles.append(b.unet.get_submodule(n).register_forward_hook(lambda m, a, out, p=p: out + shaped(m, p[state["step"]])))
        return handles

    before = explained(b, held, lambda: vector_hooks(b, read, state), state)
    print(f"{host}: read bias reproduces {100 * before['all']:.1f}% of the adapter's change of the output on {len(held)} other captions (per step {', '.join(f'{100 * x:.0f}' for x in before['per_step'])})", flush=True)
    opt = torch.optim.Adam(params.values(), lr=LR)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS * len(examples))
    order, curve, t0 = np.random.default_rng(0), [], time.time()
    num = den = 0.0
    handles = trainable()
    try:
        for epoch in range(EPOCHS):
            for count, j in enumerate(order.permutation(len(examples))):
                ex = examples[j]
                cond = b.encode(ex["caption"])
                opt.zero_grad()
                for k in range(STEPS):
                    state["step"] = k
                    target = ex["full"][k][None].float().to(device)
                    with torch.enable_grad():
                        loss = (b.unet(ex["z"][k][None].float().to(device), torch.tensor(ex["t"][k], device=device), encoder_hidden_states=cond).sample - target).pow(2).sum()
                        loss.backward()
                    num += float(loss)
                    den += float((ex["base"][k].double() - ex["full"][k].double()).pow(2).sum())
                opt.step()
                decay.step()
                if (count + 1) % 25 == 0:
                    curve.append(1 - num / den)
                    print(f"{host:6s} pass {epoch} {count + 1:4d}/{len(examples)} | reproduces {100 * curve[-1]:.1f}% on the last 25 training captions | {time.time() - t0:5.0f} s", flush=True)
                    num = den = 0.0
    finally:
        for h in handles:
            h.remove()
    vectors = {n: p.detach().cpu() for n, p in params.items()}
    after = explained(b, held, lambda: vector_hooks(b, vectors, state), state)
    moved = (sum(float((vectors[n] - start[n]).pow(2).sum()) for n in layers) / sum(float(start[n].pow(2).sum()) for n in layers)) ** 0.5
    part = path.with_name(f"{path.name}.part{os.getpid()}")
    torch.save(vectors, part)
    os.replace(part, path)
    results = json.loads(RESULT.read_text()) if RESULT.exists() else {}
    results.setdefault("fit", {})[host] = {
        "train_captions": len(examples), "check_captions": len(held), "passes": EPOCHS, "lr": LR, "layers": len(layers), "layers_of_the_adapter": len(f),
        "parameters": int(sum(p.numel() for p in vectors.values())), "seconds": time.time() - t0,
        "read": before, "fitted": after, "moved_from_read": moved, "training_curve": curve,
    }
    RESULT.write_text(json.dumps(results, indent=1))
    print(f"{host}: fitted bias reproduces {100 * after['all']:.1f}% (read {100 * before['all']:.1f}%) on {len(held)} other captions (per step {', '.join(f'{100 * x:.0f}' for x in after['per_step'])}) | moved {moved:.3f} of the read bias's size | {time.time() - t0:5.0f} s", flush=True)


def images(b, n: int, block: int, hosts: list) -> None:
    items = coco_items(n)
    state = {"step": 0}
    track = lambda step: state.update(step=step)  # noqa: E731
    arms = {}
    for h in hosts:
        if (STUDY / f"fitted_{h}{SMOKE}.pt").exists():
            arms[f"{h}_bfit"] = (h, None, lambda v=torch.load(STUDY / f"fitted_{h}{SMOKE}.pt"): vector_hooks(b, v, state))
    refs = [f"{h}_full" for h in hosts] + [f"none_{s}" for s in sorted({ADAPTERS[h].sampler for h in hosts})] + ["base4_guided"]
    link_references(ROOT, TAG, refs, n)

    def draw(item: dict, host: str) -> np.ndarray:
        return sample(b, item, ADAPTERS[host].sampler, before=track)

    draw.bench = b
    run_arms(ROOT, TAG, items, arms, block, draw)


def table() -> None:
    results = json.loads(RESULT.read_text()) if RESULT.exists() else {}
    have = {p.stem.split("__")[1]: p for p in FEATS.glob(f"{TAG}_pick__*.npy")}
    new = [a for a in have if a.endswith("_bfit")]
    n = min(len(np.load(have[a])) for a in new)
    pod = config.ROOT / "runs" / "pod" / "study" / "quality_features"
    results["n_captions"] = n
    results["hosts"] = out = {}
    for h in HOSTS:
        if f"{h}_bfit" not in have:
            continue
        floor, full = np.load(have[f"none_{ADAPTERS[h].sampler}"])[:n], np.load(have[f"{h}_full"])[:n]
        out[h] = rows = {"none": float(floor.mean()), "full": float(full.mean()), "arms": {}}
        print(f"\n{h}: no adapter {floor.mean():.2f} | full {full.mean():.2f}   ({n} captions)", flush=True)
        for arm, path in ((f"{h}_const2", pod / f"pick__{h}_const2.npy"), (f"{h}_b64", FEATS / f"necessity_pick__{h}_b64.npy"), (f"{h}_bloo", FEATS / f"necessity_pick__{h}_bloo.npy"), (f"{h}_bfit", have[f"{h}_bfit"])):
            if not path.exists() or len(np.load(path)) < n:
                continue
            x = np.load(path)[:n]
            rows["arms"][arm] = r = {"pick": float(x.mean()), "minus_full": paired_bootstrap(x - full), "gain_kept": kept(x, floor, full)}
            lp = path.with_name(path.name.replace("pick__", "lpips_full__"))
            if lp.exists():
                r["lpips_full"] = float(np.load(lp)[:n].mean())
            g, d = r["gain_kept"], r["minus_full"]
            print(f"  {arm:14s} pick {r['pick']:.2f} | minus full {d['mean']:+.2f} [{d['lo']:+.2f}, {d['hi']:+.2f}] | gain kept {100 * g['share']:5.1f}% [{100 * g['lo']:.0f}, {100 * g['hi']:.0f}]" + (f" | LPIPS to full {r['lpips_full']:.3f}" if "lpips_full" in r else ""), flush=True)
    RESULT.write_text(json.dumps(results, indent=1))


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "table"
    hosts = sys.argv[sys.argv.index("--hosts") + 1].split(",") if "--hosts" in sys.argv else HOSTS
    if mode == "table":
        table()
        return
    with device_lock():
        b = bench()
        b.unet.requires_grad_(False)
        if mode == "fit":
            # With checkpointing a block is run again on the way back instead of being kept: the same
            # gradients (identical in a check at a 32 x 32 latent) with 3 GB less GPU memory per update.
            b.unet.enable_gradient_checkpointing()
            layers = list(load_factors("lcm"))
            for h in hosts:
                train(b, h, layers)
        else:
            rest = [a for a in sys.argv[2:] if a.isdigit()]
            images(b, int(rest[0]) if rest else 200, int(rest[1]) if len(rest) > 1 else 50, hosts)


if __name__ == "__main__":
    main()
