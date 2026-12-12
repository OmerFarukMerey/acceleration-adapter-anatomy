"""Study 32: how much of the bias, read from where, and in which layers?

Study 22 runs an adapter's bias alone (per layer and step, the mean of what the adapter adds to
the layer's output) and the adapter without it. Here the bias of all ranks is varied, one thing
at a time, on the base weights unless stated:

  strength    <host>_b64_x0.25 ... _x1.5   the bias times a factor (x1 is study 22's <host>_b64)
              <host>_full_x0.7 ... _x1.3   the whole adapter times a factor
              <host>_half                  the whole adapter with half of its bias taken out
              <host>_bloo_x0.5 ... _x2     the mean of the other four methods' biases times a factor
                                           (x1 is study 22's <host>_bloo); its size and direction
                                           against the host's own bias are written to the results
  read from   <host>_b64_coco    the mean over 16 COCO captions from item 10,000 on, not the 16
                                 development prompts
              <host>_b64_one     the mean over one development prompt
              <host>_b64_empty   the mean with the empty prompt (16 noise seeds)
              <host>_b64_base    the mean on the base model's own sampling path: the weight change
                                 times the base model's mean input. The adapter never runs
  per image   <host>_b64_img     the mean over positions taken again for every image as it is made
                                 (in cross-attention: over the 76 tokens after the start token):
                                 it follows the prompt and the noise, not the position
              <host>_nc64_img    the adapter with that per-image mean subtracted as the image is
                                 made: its coefficient has zero mean over positions in every image,
                                 layer and step, with nothing fitted and nothing left over
              <host>_nc64_img_x2, _x3   the same with the adapter at 2 and 3 times its strength:
                                 what varies over positions made 2 and 3 times as large (4 and 9
                                 times in squared size), still with no mean. Study 24 finds that
                                 a style LoRA's part of this kind is larger than a few-step
                                 adapter's; this asks whether size alone makes it count
  step        <host>_b64_avg     one vector per layer: the bias averaged over the four steps
  layers      <host>_b64_time    only in the 22 layers that add the time embedding
              <host>_b64_notime  everywhere else
              <host>_b64_res     only in the residual blocks and the up- and down-samplers
              <host>_b64_tf      only in the transformer blocks
              <host>_b64_up      only in the decoder (the up blocks), which holds 89% to 97% of
                                 the bias's size
              <host>_b64_noup    only in the encoder and the middle block
  and one check on study 22's remainder (the adapter with its bias subtracted):
              <host>_nc64_r6     its own mean measured and subtracted six times over, not three:
                                 for two methods the mean was still moving after the third round

    python scripts/study/s32_dose.py images [n_captions] [block] [--hosts lcm,tcd]
    python scripts/study/s7_score.py --no-fid --dose --pruned
    python scripts/study/s32_dose.py table
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from adapters import ADAPTERS, bench, load_factors  # noqa: E402
from s7_quality import coco_items  # noqa: E402
from s12_ablation import sample  # noqa: E402
from s22_necessity import FEATS, HELD, HOSTS, bias_hooks, bias_vectors, energy, fit, kept, link_references, measure, reads_prompt, run_arms, vector_hooks  # noqa: E402

from wspd import config  # noqa: E402
from wspd.metrics import paired_bootstrap  # noqa: E402
from wspd.splits import dev_items  # noqa: E402
from wspd.store import device_lock  # noqa: E402

STUDY = config.RUNS / "study"
ROOT = STUDY / "quality_dose"
TAG = "dose"
RESULT = config.RESULTS / "study" / "s32_dose.json"
STRENGTHS = (0.25, 0.5, 0.75, 1.25, 1.5)
SCALES = (0.7, 0.85, 1.15, 1.3)
OTHERS = (0.5, 1.5, 2.0)  # factors on the bias of the other four methods (x1 is study 22's <host>_bloo)
READ = ("coco", "one", "empty", "base")  # the four other ways of reading the bias
MORE_ROUNDS = 3  # rounds added to study 22's three for <host>_nc64_r6
AMPLIFIED = (2.0, 3.0)  # factors on what varies over positions (the adapter without its mean per image)
SUBSETS = {
    "time": lambda n: n.endswith("time_emb_proj"),
    "notime": lambda n: not n.endswith("time_emb_proj"),
    "res": lambda n: ".attentions." not in n,
    "tf": lambda n: ".attentions." in n,
    "up": lambda n: n.startswith("up_blocks"),
    "noup": lambda n: not n.startswith("up_blocks"),
}


def readings(b, host: str, f: dict) -> dict:
    """The mean of the coefficient V x per layer and step, read in four other ways; and study 22's
    mean of the remainder after more rounds ("off6", with how far each added round moved it)."""
    cache = STUDY / f"means_dose_{host}.pt"
    out = torch.load(cache) if cache.exists() else {}
    dev = dev_items(16)
    prompts = [{"caption": it.prompt, "image_id": it.seed} for it in dev]
    own = lambda it, before: sample(b, it, ADAPTERS[host].sampler, before=before)  # noqa: E731

    def more_rounds() -> torch.Tensor:
        seq, moved = [fit(b, host)["r64"]["off"]], []
        for _ in range(MORE_ROUNDS):
            seq.append(measure(b, f, seq[-1], prompts, own))
            moved.append((energy(f, seq[-1], seq[-2]) / energy(f, seq[-2])) ** 0.5)
        out["off6_moved"] = moved
        print(f"{host:7s} remainder's mean, rounds 4 to {3 + MORE_ROUNDS}: moved {', '.join(f'{m:.3f}' for m in moved)}", flush=True)
        return seq[-1]

    todo = {
        "coco": lambda: measure(b, f, None, coco_items(HELD[0] + 16)[HELD[0]:], own),
        "one": lambda: measure(b, f, None, prompts[:1], own),
        "empty": lambda: measure(b, f, None, [{"caption": "", "image_id": it.seed} for it in dev], own),
        "base": lambda: measure(b, f, None, prompts, own, install=False),
        "off6": more_rounds,
    }
    missing = [k for k in todo if k not in out]
    for k in missing:
        out[k] = todo[k]()
    if missing:
        part = cache.with_name(f"{cache.name}.part{os.getpid()}")
        torch.save(out, part)
        os.replace(part, cache)
    return out


def image_mean_hooks(b, parts: dict, sign: float = 1.0, across: bool = False) -> list:
    """Hooks that add, per layer, the adapter's change applied to the mean of this very input over
    positions: U (s * mean over positions of V x), computed in the forward pass. With sign -1 and the
    adapter installed, what is left of the adapter has a coefficient whose mean over positions is
    zero in every image, layer and step. With across=True the mean is also taken over the batch:
    for a batch that holds the two passes of one guided step, one mean per image that both share."""
    device = b.device
    handles = []
    for n, (u, s, vh) in parts.items():
        module = b.unet.get_submodule(n)
        us = (u * s).to(device)
        if isinstance(module, torch.nn.Conv2d):
            v = vh.view(len(s), *module.weight.shape[1:]).to(device)

            def hook(mod, args, out, v=v, us=us):
                c = F.conv2d(args[0], v, stride=mod.stride, padding=mod.padding).mean((2, 3))  # batch x r
                if across:
                    c = c.mean(0, keepdim=True)
                return out + sign * (c @ us.T)[:, :, None, None]
        else:
            v = vh.to(device)
            split = reads_prompt(n)

            def hook(mod, args, out, v=v, us=us, split=split):
                c = F.linear(args[0], v)  # batch x positions x r, or batch x r where the input has no positions
                if c.dim() == 3:
                    c = torch.cat([c[:, :1], c[:, 1:].mean(1, keepdim=True).expand(-1, c.shape[1] - 1, -1)], 1) if split else c.mean(1, keepdim=True)
                if across:
                    c = c.mean(0, keepdim=True)
                return out + sign * (c @ us.T)
        handles.append(module.register_forward_hook(hook))
    return handles


def images(n: int, block: int, hosts: list) -> None:
    items = coco_items(n)
    b = bench()
    state = {"step": 0}
    track = lambda step: state.update(step=step)  # noqa: E731
    arms = {}
    every = {k: bias_vectors(load_factors(k), fit(b, k)["r64"]["on"]) for k in HOSTS}  # every method's bias as vectors
    weigh = lambda n, v: v.double() * (torch.tensor([1 / 77, 76 / 77], dtype=torch.float64).sqrt()[None, :, None] if reads_prompt(n) else 1.0)  # noqa: E731
    dot = lambda x, y: sum(float((weigh(n, x[n]) * weigh(n, y[n])).sum()) for n in x if n in y)  # noqa: E731
    sizes = {}
    for h in hosts:
        f = load_factors(h)
        on = fit(b, h)["r64"]["on"]
        read = readings(b, h, f)
        others = [every[k] for k in HOSTS if k != h]
        loo = {n: torch.stack([v[n] for v in others if n in v]).mean(0) for n in sorted({n for v in others for n in v})}
        inside = {n: v for n, v in loo.items() if n in every[h]}  # the part in the layers the host's adapter changes
        sizes[h] = {
            "own_bias_size": dot(every[h], every[h]) ** 0.5, "other_four_bias_size": dot(loo, loo) ** 0.5, "other_four_in_host_layers_size": dot(inside, inside) ** 0.5,
            "cosine_in_host_layers": dot(every[h], inside) / (dot(every[h], every[h]) * dot(inside, inside)) ** 0.5,
        }
        for a in OTHERS:
            arms[f"{h}_bloo_x{a:g}"] = (h, None, lambda v={n: x * a for n, x in loo.items()}: vector_hooks(b, v, state))

        def bias(mean: dict, parts: dict = f, sign: float = 1.0):
            return lambda: bias_hooks(b, parts, mean, state, sign=sign)

        for a in STRENGTHS:
            arms[f"{h}_b64_x{a:g}"] = (h, None, bias({k: v * a for k, v in on.items()}))
        for a in SCALES:
            arms[f"{h}_full_x{a:g}"] = (h, {k: (u, s * a, vh) for k, (u, s, vh) in f.items()}, None)
        arms[f"{h}_half"] = (h, f, bias({k: v * 0.5 for k, v in on.items()}, sign=-1.0))
        for label in READ:
            arms[f"{h}_b64_{label}"] = (h, None, bias(read[label]))
        arms[f"{h}_nc64_r6"] = (h, f, bias(read["off6"], sign=-1.0))
        arms[f"{h}_b64_img"] = (h, None, lambda f=f: image_mean_hooks(b, f))
        arms[f"{h}_nc64_img"] = (h, f, lambda f=f: image_mean_hooks(b, f, sign=-1.0))
        for a in AMPLIFIED:
            more = {k: (u, s * a, vh) for k, (u, s, vh) in f.items()}
            arms[f"{h}_nc64_img_x{a:g}"] = (h, more, lambda more=more: image_mean_hooks(b, more, sign=-1.0))
        arms[f"{h}_b64_avg"] = (h, None, bias({k: v.mean(0, keepdim=True).expand_as(v).clone() for k, v in on.items()}))
        for label, keep in SUBSETS.items():
            names = [k for k in f if keep(k)]
            if names and len(names) < len(f):  # Flash Diffusion touches attention layers only
                arms[f"{h}_b64_{label}"] = (h, None, bias({k: on[k] for k in names}, parts={k: f[k] for k in names}))

    results = json.loads(RESULT.read_text()) if RESULT.exists() else {}
    results.setdefault("other_four_bias", {}).update(sizes)
    RESULT.write_text(json.dumps(results, indent=1))
    refs = [f"{h}_full" for h in hosts] + [f"none_{s}" for s in sorted({ADAPTERS[h].sampler for h in hosts})] + ["base4_guided"]
    link_references(ROOT, TAG, refs, n)

    def draw(item: dict, host: str) -> np.ndarray:
        return sample(b, item, ADAPTERS[host].sampler, before=track)

    draw.bench = b
    run_arms(ROOT, TAG, items, arms, block, draw)


def table() -> None:
    have = {p.stem.split("__")[1]: p for p in FEATS.glob(f"{TAG}_pick__*.npy")}
    new = [a for a in have if a.split("_")[0] in HOSTS and not a.endswith("_full")]
    n = min(len(np.load(have[a])) for a in new)
    load = lambda what, arm, tag=TAG: np.load(FEATS / f"{tag}_{what}__{arm}.npy")[:n]  # noqa: E731
    results = {"n_captions": n, "hosts": {}, **{k: v for k, v in (json.loads(RESULT.read_text()) if RESULT.exists() else {}).items() if k == "other_four_bias"}}
    order = [f"b64_x{a:g}" for a in STRENGTHS] + [f"full_x{a:g}" for a in SCALES] + ["half", *(f"b64_{k}" for k in READ), "b64_img", "nc64_img", *(f"nc64_img_x{a:g}" for a in AMPLIFIED), "b64_avg", *(f"b64_{k}" for k in SUBSETS), "nc64_r6", *(f"bloo_x{a:g}" for a in OTHERS)]
    for h in HOSTS:
        if f"{h}_full" not in have or not any(a.startswith(f"{h}_") for a in new):
            continue
        floor, full = load("pick", f"none_{ADAPTERS[h].sampler}"), load("pick", f"{h}_full")
        results["hosts"][h] = rows = {"none": float(floor.mean()), "full": float(full.mean()), "arms": {}}
        print(f"\n{h}: no adapter {floor.mean():.2f} | full {full.mean():.2f}   ({n} captions)", flush=True)
        cache = STUDY / f"means_dose_{h}.pt"
        if cache.exists() and "off6_moved" in (read := torch.load(cache)):
            rows["remainder_mean_moved_in_rounds_4_on"] = [float(m) for m in read["off6_moved"]]
        # Study 22's two arms on the same captions, for the x1 and x0 ends of the scales.
        from22 = [(v, FEATS / f"necessity_pick__{h}_{v}.npy") for v in ("b64", "nc64", "bloo")]
        for v, path, tag in [(v, p, "necessity") for v, p in from22 if p.exists() and len(np.load(p)) >= n] + [(v, have[f"{h}_{v}"], TAG) for v in order if f"{h}_{v}" in have]:
            arm = f"{h}_{v}"
            x = np.load(path)[:n]
            rows["arms"][arm] = r = {"pick": float(x.mean()), "minus_full": paired_bootstrap(x - full), "gain_kept": kept(x, floor, full), "from_study_22": tag != TAG}
            for what in ("clip", "lpips_full"):
                p = FEATS / f"{tag}_{what}__{arm}.npy"
                if p.exists():
                    r[what] = float(np.load(p)[:n].mean())
            g, d = r["gain_kept"], r["minus_full"]
            print(f"  {arm:18s} pick {r['pick']:.2f} | minus full {d['mean']:+.2f} [{d['lo']:+.2f}, {d['hi']:+.2f}] | gain kept {100 * g['share']:5.1f}% [{100 * g['lo']:.0f}, {100 * g['hi']:.0f}]" + (f" | LPIPS to full {r['lpips_full']:.3f}" if "lpips_full" in r else "") + ("   (study 22)" if tag != TAG else ""), flush=True)
    RESULT.write_text(json.dumps(results, indent=1))


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "table"
    hosts = sys.argv[sys.argv.index("--hosts") + 1].split(",") if "--hosts" in sys.argv else HOSTS
    if mode == "table":
        table()
        return
    rest = [a for a in sys.argv[2:] if a.isdigit()]
    with device_lock():
        images(int(rest[0]) if rest else 100, int(rest[1]) if len(rest) > 1 else 50, hosts)


if __name__ == "__main__":
    main()
