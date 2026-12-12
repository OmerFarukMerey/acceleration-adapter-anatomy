"""Study 37: is one shift per block enough?

Studies 7 and 22 add a fixed vector at every layer an adapter changes (278 layers, 128 for Flash
Diffusion). Here the vectors sit at the outputs of the UNet's 38 blocks instead: its 22 residual
blocks and 16 transformer blocks, whatever the adapter changes inside them. Nothing is read from
the adapter's weights. Per block and step the vector is chosen so that the block's mean output,
over the 16 development prompts and all positions, equals the mean it has when the full adapter
runs. The blocks are fitted in the order the network runs them, each with the vectors of the
earlier blocks and steps in place, so on the development prompts the means match.

    python scripts/study/s37_block_shift.py fit [--hosts lcm,tcd]
        Into runs/study/block_shift_<host>.pt and results/study/s37_block_shift.json.
    python scripts/study/s37_block_shift.py images [n_captions] [block] [--hosts lcm,tcd]
        First COCO captions of study 7, same seeds, 4 steps without guidance, on the base weights:
          <host>_blk     the vectors at the 38 block outputs, one per block and step
          <host>_blk1    the same averaged over the four steps: one vector per block
        The base model, the full adapter and study 22's bias arm are read from those studies.
    python scripts/study/s7_score.py --no-fid --blockshift --pruned
    python scripts/study/s37_block_shift.py table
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
from s7_quality import STEPS, coco_items  # noqa: E402
from s12_ablation import sample  # noqa: E402
from s22_necessity import FEATS, HOSTS, kept, link_references, run_arms  # noqa: E402
from s22_necessity import TAG as NECESSITY  # noqa: E402

from wspd import config  # noqa: E402
from wspd.metrics import paired_bootstrap  # noqa: E402
from wspd.splits import dev_items  # noqa: E402
from wspd.store import device_lock  # noqa: E402

STUDY = config.RUNS / "study"
ROOT = STUDY / "quality_blockshift"
TAG = "blockshift"
RESULT = config.RESULTS / "study" / "s37_block_shift.json"


class Stop(Exception):
    """Ends a network call once the block being fitted has run."""


def blocks(unet) -> dict:
    """The residual and transformer blocks by name. The order they run in is found by fit()."""
    out = {}
    for group, mods in (("down_blocks", unet.down_blocks), ("up_blocks", unet.up_blocks)):
        for i, blk in enumerate(mods):
            for kind in ("resnets", "attentions"):
                for j, m in enumerate(getattr(blk, kind, None) or []):
                    out[f"{group}.{i}.{kind}.{j}"] = m
    for kind in ("resnets", "attentions"):
        for j, m in enumerate(getattr(unet.mid_block, kind)):
            out[f"mid_block.{kind}.{j}"] = m
    return out


def shift_hooks(b, shift: dict, state: dict) -> list:
    """Hooks that add shift[name][step] (channels) to each block's output. A transformer block hands
    its output on inside a tuple."""
    handles = []
    for name, m in blocks(b.unet).items():
        vec = shift[name].to(b.device)

        def hook(mod, args, out, vec=vec):
            add = vec[state["step"]].view(1, -1, 1, 1)
            return (out[0] + add, *out[1:]) if isinstance(out, tuple) else out + add

        handles.append(m.register_forward_hook(hook))
    return handles


class Run:
    """One prompt's sampling state, stepped by hand: the network can be called any number of times at
    a step before the step is taken. Follows s12_ablation.sample."""

    def __init__(self, b, item: dict, sampler: str):
        self.b, self.sampler = b, sampler
        self.cond = b.encode(item["caption"])
        self.sched = SAMPLERS[sampler](b.sched_cfg)
        self.sched.set_timesteps(STEPS, device=b.device)
        seed = item["image_id"]
        self.z = torch.randn((1, 4, 64, 64), generator=torch.Generator("cpu").manual_seed(seed)).to(b.device) * self.sched.init_noise_sigma
        self.noise = torch.Generator("cpu").manual_seed(seed + 1)

    def eps(self, step: int) -> torch.Tensor:
        t = self.sched.timesteps[step]
        return self.b.unet(self.sched.scale_model_input(self.z, t), t, encoder_hidden_states=self.cond).sample

    def take(self, eps: torch.Tensor, step: int) -> None:
        extra = {"generator": self.noise} if self.sampler != "ddim" else {}
        self.z = self.sched.step(eps, self.sched.timesteps[step], self.z, **extra, return_dict=False)[0]


def fit(b, host: str) -> dict:
    cache = STUDY / f"block_shift_{host}.pt"
    if cache.exists():
        return torch.load(cache)
    sampler = ADAPTERS[host].sampler
    dev = [{"caption": it.prompt, "image_id": it.seed} for it in dev_items(16)]
    mods = blocks(b.unet)
    state = {"step": 0, "stop": None, "order": []}
    total = {n: None for n in mods}  # summed mean output of a block over the prompts, at the current step
    shift: dict = {}

    def hook(name):
        def call(mod, args, out):
            y = out[0] if isinstance(out, tuple) else out
            if state["order"] is not None and name not in state["order"]:
                state["order"].append(name)
            if state["stop"] == name:  # the block being fitted: its mean before any shift of its own
                keep(name, y)
                raise Stop
            if name in shift:
                y = y + shift[name][state["step"]].float().to(b.device).view(1, -1, 1, 1)
            if state["stop"] == "record":  # a full run: the mean as the next block receives it
                keep(name, y)
            if name in shift:
                return (y, *out[1:]) if isinstance(out, tuple) else y
            return None
        return call

    def keep(name: str, y: torch.Tensor) -> None:
        m = y.mean((0, 2, 3)).cpu().double()
        total[name] = m if total[name] is None else total[name] + m

    def means(parts) -> dict:
        """Mean output per block and step along a full run of the development prompts."""
        b.install(parts)
        out = {n: [] for n in mods}
        runs = [Run(b, it, sampler) for it in dev]
        for step in range(STEPS):
            state.update(step=step, stop="record")
            for n in mods:
                total[n] = None
            for r in runs:
                r.take(r.eps(step), step)
            for n in mods:
                out[n].append(total[n] / len(runs))
        state["stop"] = None
        b.install(None)
        return {n: torch.stack(v) for n, v in out.items()}

    handles = [m.register_forward_hook(hook(n)) for n, m in mods.items()]
    t0 = time.time()
    try:
        # The hand-stepped run must be the run every other study makes.
        r = Run(b, coco_items(1)[0], sampler)
        for step in range(STEPS):
            r.take(r.eps(step), step)
        x = b.vae.decode(r.z / b.vae.config.scaling_factor).sample
        again = ((x.clamp(-1, 1) + 1) * 127.5).round().permute(0, 2, 3, 1).byte().cpu().numpy()[0]
        gap = float(np.abs(again.astype(float) - sample(b, coco_items(1)[0], sampler).astype(float)).mean())
        assert gap < 0.5, f"the hand-stepped run differs from sample(): {gap}"
        order, state["order"] = list(state["order"]), None
        assert len(order) == len(mods) == 38, (len(order), len(mods))

        base, target = means(None), means(load_factors(host))
        shift.update({n: torch.zeros_like(target[n]) for n in order})
        runs = [Run(b, it, sampler) for it in dev]
        for step in range(STEPS):
            state["step"] = step
            for name in order:  # the mean of this block with the shifts of the blocks before it in place
                state["stop"], total[name] = name, None
                for r in runs:
                    try:
                        r.eps(step)
                    except Stop:
                        pass
                shift[name][step] = target[name][step] - total[name] / len(runs)
            state["stop"] = None
            for r in runs:
                r.take(r.eps(step), step)
            print(f"{host:7s} step {step} fitted | {time.time() - t0:4.0f} s", flush=True)
        reached = means(None)  # with every shift in place (the hooks add them); the base weights
    finally:
        for h in handles:
            h.remove()
        b.install(None)
    size = lambda a, c=None: float(sum(((a[n] - (c[n] if c else 0)) ** 2).sum() for n in order)) ** 0.5  # noqa: E731
    out = {
        "shift": {n: shift[n].float() for n in order}, "order": order,
        "summary": {
            "blocks": len(order), "numbers": int(sum(shift[n].numel() for n in order)),
            "mean_gap_left": size(reached, target) / size(target, base),  # 0: the block means of the full adapter are reached
            "shift_against_mean_difference": size(shift) / size(target, base),
            "seconds": time.time() - t0,
        },
    }
    print(f"{host:7s} {len(order)} blocks | gap to the adapter's block means left {out['summary']['mean_gap_left']:.4f} of the adapter's own distance from the base model | size of the shifts {out['summary']['shift_against_mean_difference']:.3f} of that distance | {time.time() - t0:4.0f} s", flush=True)
    part = cache.with_name(f"{cache.name}.part{os.getpid()}")
    torch.save(out, part)
    os.replace(part, cache)
    results = json.loads(RESULT.read_text()) if RESULT.exists() else {}
    results.setdefault("fit", {})[host] = out["summary"]
    RESULT.write_text(json.dumps(results, indent=1))
    return out


def images(n: int, block: int, hosts: list) -> None:
    items = coco_items(n)
    b = bench()
    state = {"step": 0}
    track = lambda step: state.update(step=step)  # noqa: E731
    arms = {}
    for h in hosts:
        shift = fit(b, h)["shift"]
        flat = {name: v.mean(0, keepdim=True).expand_as(v) for name, v in shift.items()}
        arms[f"{h}_blk"] = (h, None, lambda shift=shift: shift_hooks(b, shift, state))
        arms[f"{h}_blk1"] = (h, None, lambda flat=flat: shift_hooks(b, flat, state))
    refs = [f"{h}_full" for h in hosts] + [f"none_{s}" for s in sorted({ADAPTERS[h].sampler for h in hosts})] + ["base4_guided"]
    link_references(ROOT, TAG, refs, n)

    def draw(item: dict, host: str) -> np.ndarray:
        return sample(b, item, ADAPTERS[host].sampler, before=track)

    draw.bench = b
    run_arms(ROOT, TAG, items, arms, block, draw)


def table() -> None:
    results = json.loads(RESULT.read_text()) if RESULT.exists() else {}
    results["hosts"] = {}
    for h in HOSTS:
        new = {a: FEATS / f"{TAG}_pick__{h}_{a}.npy" for a in ("blk", "blk1")}
        if not all(p.exists() for p in new.values()):
            continue
        n = min(len(np.load(p)) for p in new.values())
        load = lambda what, arm: np.load(FEATS / f"{TAG}_{what}__{arm}.npy")[:n]  # noqa: E731
        floor, full, guided = load("pick", f"none_{ADAPTERS[h].sampler}"), load("pick", f"{h}_full"), load("pick", "base4_guided")
        results["hosts"][h] = rows = {"captions": n, "none": float(floor.mean()), "full": float(full.mean()), "arms": {}}
        scores = {a: np.load(p)[:n] for a, p in new.items()}
        bias = FEATS / f"{NECESSITY}_pick__{h}_b64.npy"  # study 22's bias at the adapter's own layers
        if bias.exists() and len(np.load(bias)) >= n:
            scores["b64"] = np.load(bias)[:n]
        print(f"\n{h}: no adapter {floor.mean():.2f} | full {full.mean():.2f}   ({n} captions)", flush=True)
        for a, x in scores.items():
            rows["arms"][a] = r = {"pick": float(x.mean()), "minus_full": paired_bootstrap(x - full), "gain_kept": kept(x, floor, full), "gain_kept_against_guided_base": kept(x, guided, full)}
            if a != "b64":
                r["minus_bias_at_layers"] = paired_bootstrap(x - scores["b64"]) if "b64" in scores else None
                for what in ("clip", "lpips_full"):
                    p = FEATS / f"{TAG}_{what}__{h}_{a}.npy"
                    if p.exists():
                        r[what] = float(np.load(p)[:n].mean())
            d, g = r["minus_full"], r["gain_kept"]
            print(f"  {a:5s} pick {r['pick']:.2f} | minus full {d['mean']:+.2f} [{d['lo']:+.2f}, {d['hi']:+.2f}] | gain kept {100 * g['share']:5.1f}% [{100 * g['lo']:.0f}, {100 * g['hi']:.0f}]" + (f" | LPIPS to full {r['lpips_full']:.3f}" if "lpips_full" in r else ""), flush=True)
    RESULT.write_text(json.dumps(results, indent=1))


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "table"
    hosts = sys.argv[sys.argv.index("--hosts") + 1].split(",") if "--hosts" in sys.argv else HOSTS
    if mode == "table":
        table()
        return
    with device_lock():
        if mode == "fit":
            b = bench()
            for h in hosts:
                fit(b, h)
        else:
            rest = [a for a in sys.argv[2:] if a.isdigit()]
            images(int(rest[0]) if rest else 200, int(rest[1]) if len(rest) > 1 else 50, hosts)


if __name__ == "__main__":
    main()
