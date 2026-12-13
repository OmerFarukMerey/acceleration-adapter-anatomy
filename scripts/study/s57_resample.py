"""Study 57: does a few-step adapter keep its gain when what its LoRA branch adds, in every layer and step, is the branch output computed for another caption and another noise?

Study 22 and study 40 call an adapter independent of the prompt because its bias, a mean of what
it adds, keeps most of the gain. Every such reading subtracts or adds a mean, and the share moves
with where the mean is read (studies 22, 32 and 40); a mean put back in place of what the adapter
adds is also an input the network never meets. Here no mean is taken and nothing is fitted: the
adapter runs as hooks on the base weights, two COCO captions are drawn as one batch of two
(items 2j and 2j + 1 of study 7's fixed order, each with its own seed and its own noise), and in
every layer and step each image is given what the adapter's branch computes for the other image.
If the adapter's work does not depend on the prompt or on the image, the exchange costs nothing.
Stable Diffusion 1.5, each host's own sampler, 4 steps, no guidance, study 7's seeds.

Arms per host:
  <host>_swap     the two images of a pair exchange the adapter's branch output in every layer
                  and step: another caption and another noise
  <host>_roll     each image keeps its own branch output, moved by half the map: in a
                  convolution by half the height, in a layer on image tokens by half the tokens
                  (the same half height); in a layer that reads the prompt the start token stays
                  and the other 76 move by 38. Every mean over positions stays as it is; only
                  where things are is broken. A layer without positions (the time embedding's)
                  keeps its output.
  <host>_swapnp   the exchange in every layer but the 32 that read the prompt (attn2.to_k and
                  attn2.to_v), which keep their own: the exchange there also hands an image the
                  other caption's token outputs
The full adapter and the base model are linked from study 7, the bias alone and the adapter
without it (study 40's b64c and nc64c) from study 40 where that study's scores cover the captions.

A smaller part is the contrast: study 24's `stacked` setting, a style LoRA on top of LCM-LoRA at
4 steps (LCM-LoRA in the weights in every arm), with the style LoRA as the hooks. Pixel art and
study 51's trained style LoRA (`trained`, once job b/08 has trained it), the prompt written with
the style LoRA's trigger words, read with study 24's consistent shift of the image embedding:
  <lora>_base     LCM-LoRA alone
  <lora>_full     LCM-LoRA and the style LoRA in the weights
  <lora>_swap     the style LoRA's branch outputs exchanged between the two images
  <lora>_roll     the style LoRA's branch output moved by half the map
The base and full arms are made here, not linked from study 24: its images are pruned after
scoring, and the scorer's distance to <lora>_full opens that arm's images.

Before any arm the first pair is drawn with the hooks and no exchange: each host's images 0 and 1
must be study 7's <host>_full images (mean difference under 2 grey levels), and each style LoRA's
must be the image with both LoRAs in the weights, or the run stops.

    python scripts/study/s57_resample.py images [n_captions] [block] [--hosts lcm,tcd]
        First COCO captions of study 7 in pairs, study 7's seeds; the block must be even.
    python scripts/study/s7_score.py --no-fid --resample --pruned
    python scripts/study/s57_resample.py styles [n_captions] [block] [--loras pixel,trained]
    python scripts/study/s7_score.py --no-fid --resamplestyle --pruned
    python scripts/study/s57_resample.py table
        Share of the gain kept (PickScore, paired bootstrap over captions), the gap between swap
        and roll, the consistent shift of the image embedding for both parts, and the rule.

Only the evaluation captions (items 0 to 4,999) are drawn; nothing is fitted or read from any
caption. WSP_SMOKE=1 is a quick pass through every code path, with files of its own. The table
was tried on made-up scores and the hooks and the batch-of-two sampler on a small stand-in
network; nothing of this setting could be tried with the diffusion model where it was written.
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
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from adapters import ADAPTERS, SAMPLERS, bench, load_factors  # noqa: E402
from s7_quality import ROOT as QUALITY  # noqa: E402
from s7_quality import STEPS, coco_items  # noqa: E402
from s12_ablation import sample  # noqa: E402
from s22_necessity import FEATS, kept, link_references, reads_prompt, run_arms  # noqa: E402

from wspd import config  # noqa: E402
from wspd.metrics import paired_bootstrap  # noqa: E402
from wspd.store import device_lock  # noqa: E402

STUDY = config.RUNS / "study"
SMOKE = "_smoke" if os.environ.get("WSP_SMOKE") else ""  # a quick pass through every code path, kept apart from the real run
ROOT = STUDY / f"quality_resample{SMOKE}"  # the scorer looks for runs/study/quality_<tag>
TAG = "resamplesmoke" if SMOKE else "resample"
STYLE_ROOT = STUDY / f"quality_resamplestyle{SMOKE}"
STYLE_TAG = "resamplestylesmoke" if SMOKE else "resamplestyle"
RESULT = (STUDY if SMOKE else config.RESULTS / "study") / f"s57_resample{SMOKE}.json"
HOSTS = ["lcm", "tcd", "pcm", "hyper4", "flash"]
ARMS = ("swap", "roll", "swapnp")
REFERENCES = ("b64c", "nc64c")  # study 40's arms, read beside the exchange
MEANS_ROOT, MEANS_TAG = STUDY / "quality_captionmeans", "captionmeans"  # study 40's folder and tag
STYLES = ["pixel", "trained"]  # study 24's names: the pixel-art LoRA and study 51's trained style LoRA
STYLE_ARMS = ("swap", "roll")
UNDER = "lcm"  # the few-step adapter under the style LoRA, as in study 24's `stacked`
STORED_LCM = STUDY / "quality_specificlcm"  # study 24's `stacked` images; the first few of each arm stay after scoring
EVALUATION = 5_000  # captions 0 to 4,999 are the evaluation captions; 5,000 to 9,999 are held out
SAME = 2.0  # mean difference in grey levels (of 255) up to which an image counts as the stored one
RULE_CAPTIONS = 500  # captions per host before the rule is read
HOLDS, FAILS = 0.90, 0.75  # share of the gain kept by `swap`: at least HOLDS on four of five methods holds; under FAILS on two or more fails
ROLL_GAP = 0.10  # `swap` this far below `roll` says that the other image's layout does harm that the own layout does not
STYLE_GAP = 0.15  # the style LoRAs' share this far below the lowest few-step share makes the exchange specific to few-step adapters


def swap(branch: torch.Tensor, name: str) -> torch.Tensor:
    assert branch.shape[0] == 2, f"{name}: the exchange needs a batch of two, not {branch.shape[0]}"
    return branch.flip(0)


def roll(branch: torch.Tensor, name: str) -> torch.Tensor:
    if branch.dim() == 4:  # a convolution: half the height, the same move as half the tokens of an attention layer
        return torch.roll(branch, branch.shape[2] // 2, 2)
    if branch.dim() == 2:  # one vector per image: no positions to move
        return branch
    if reads_prompt(name):  # the start token is the same for every caption and is a part of its own in the bias
        return torch.cat([branch[:, :1], torch.roll(branch[:, 1:], (branch.shape[1] - 1) // 2, 1)], 1)
    return torch.roll(branch, branch.shape[1] // 2, 1)


def swap_np(branch: torch.Tensor, name: str) -> torch.Tensor:
    return branch if reads_prompt(name) else swap(branch, name)


# What is done to the branch output before it is added, by arm; "same" is the adapter itself, run as hooks.
MIXES = {"same": lambda branch, name: branch, "swap": swap, "roll": roll, "swapnp": swap_np}


def branch_factors(b, f: dict) -> tuple[dict, dict]:
    """The factors as the two maps of a LoRA branch, on the device: down[n] has the shape
    (rank, *weight.shape[1:]) and up[n] is u * s. Stops at a layer the network does not have or
    whose weight does not fit."""
    down, up = {}, {}
    for n, (u, s, vh) in f.items():
        module = b.unet.get_submodule(n)
        w = module.weight
        assert u.shape == (w.shape[0], len(s)) and vh.shape == (len(s), w.shape[1:].numel()), f"{n}: factors {tuple(u.shape)} and {tuple(vh.shape)} do not fit the weight {tuple(w.shape)}"
        assert not isinstance(module, torch.nn.Conv2d) or module.groups == 1, f"{n}: a grouped convolution"
        down[n] = vh.reshape(len(s), *w.shape[1:]).to(b.device)
        up[n] = (u * s).to(b.device)
    return down, up


def branch_hooks(b, down: dict, up: dict, mix) -> list:
    """Hooks that add a LoRA's branch output up (down x) to each layer's output, after mix(branch,
    name) has acted on it. With the identity this is the weight change installed (study 35's
    lora_hooks without centring)."""
    handles = []
    for n in down:
        module = b.unet.get_submodule(n)

        def run(m, args, out, n=n):
            x = args[0]
            if isinstance(m, torch.nn.Conv2d):
                branch = F.conv2d(F.conv2d(x, down[n], stride=m.stride, padding=m.padding, dilation=m.dilation), up[n][:, :, None, None])
            else:
                branch = F.linear(F.linear(x, down[n]), up[n])
            return out + mix(branch, n)

        handles.append(module.register_forward_hook(run))
    return handles


def draw_pair(b, items: list, sampler: str, steps: int = STEPS) -> list:
    """Two images without guidance drawn as one batch of two, each exactly as study 12's sample()
    draws it alone: its own start latent from its seed, its own scheduler, its own noise generator
    at seed + 1. Only the network calls are shared."""
    device = b.device
    cond = torch.cat([b.encode(it["caption"]) for it in items])
    scheds = [SAMPLERS[sampler](b.sched_cfg) for _ in items]
    for sched in scheds:
        sched.set_timesteps(steps, device=device)
    assert all(torch.equal(sched.timesteps, scheds[0].timesteps) for sched in scheds)
    z = [torch.randn((1, 4, 64, 64), generator=torch.Generator("cpu").manual_seed(it["image_id"])).to(device) * sched.init_noise_sigma for it, sched in zip(items, scheds)]
    noise = [torch.Generator("cpu").manual_seed(it["image_id"] + 1) for it in items]
    for t in scheds[0].timesteps:
        eps = b.unet(torch.cat([sched.scale_model_input(x, t) for sched, x in zip(scheds, z)]), t, encoder_hidden_states=cond).sample
        z = [sched.step(eps[k : k + 1], t, z[k], **({"generator": noise[k]} if sampler != "ddim" else {}), return_dict=False)[0] for k, sched in enumerate(scheds)]
    out = []
    for x in z:  # decoded one at a time, as study 12 decodes
        img = b.vae.decode(x / b.vae.config.scaling_factor).sample
        out.append(((img.clamp(-1, 1) + 1) * 127.5).round().permute(0, 2, 3, 1).byte().cpu().numpy()[0])
    return out


def pairing(b, items: list):
    """draw(item, key) for run_arms: the image of one caption, drawn with its mate (items 2j and
    2j + 1) as one batch of two. The mate's image is kept for the next call, so a pair costs one
    batch. key is (arm, sampler, how the prompt is written); a kept image serves only its own arm."""
    pos = {it["image_id"]: i for i, it in enumerate(items)}
    waiting: dict = {}

    def draw(item: dict, key: tuple) -> np.ndarray:
        arm, sampler, wrap = key
        got = waiting.pop((arm, item["image_id"]), None)
        if got is not None:
            return got
        i = pos[item["image_id"]]
        first = i - i % 2
        pair = items[first : first + 2]
        images = draw_pair(b, [{**it, "caption": wrap.format(it["caption"])} for it in pair], sampler)
        waiting.clear()
        waiting[(arm, pair[1 - i % 2]["image_id"])] = images[1 - i % 2]
        return images[i % 2]

    draw.bench = b
    return draw


def apart(image: np.ndarray, other) -> float | None:
    """Mean difference to another image, or to a stored one, in grey levels; None if it is not there."""
    if isinstance(other, Path):
        if not other.exists():
            return None
        other = np.asarray(Image.open(other).convert("RGB"))
    return float(np.abs(image.astype(np.int16) - other.astype(np.int16)).mean())


def hooked_pair(b, branch: tuple, pair: list, sampler: str, wrap: str = "{}") -> list:
    handles = branch_hooks(b, *branch, MIXES["same"])
    try:
        return draw_pair(b, [{**it, "caption": wrap.format(it["caption"])} for it in pair], sampler)
    finally:
        for h in handles:
            h.remove()


def stop_unless_same(seen: dict, what: str) -> None:
    print(f"the first pair with the hooks and no exchange ({what}): " + ", ".join(f"{k} {v['difference']:.2f} ({v['against']})" for k, v in seen.items()), flush=True)
    results = json.loads(RESULT.read_text()) if RESULT.exists() else {}
    results.setdefault("check", {}).update(seen)
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(json.dumps(results, indent=1))
    wrong = {k: v["difference"] for k, v in seen.items() if v["difference"] > SAME}
    if wrong:
        raise SystemExit(f"not the image of the adapter in the weights (mean difference in grey levels, at most {SAME:g}): {wrong}; no image was made")


def check_hosts(b, pair: list, loaded: dict, branches: dict) -> None:
    """The first pair drawn with each host's adapter as hooks and no exchange, against study 7's
    <host>_full images 0 and 1 (or, where those are not there, against the same captions drawn
    one at a time with the adapter in the weights). Stops the run if one differs."""
    seen = {}
    for h, branch in branches.items():
        sampler = ADAPTERS[h].sampler
        images = hooked_pair(b, branch, pair, sampler)
        for k, it in enumerate(pair):
            d, against = apart(images[k], QUALITY / f"{h}_full" / f"{k:05d}.png"), "study 7"
            if d is None:
                b.install(loaded[h])
                d, against = apart(images[k], sample(b, it, sampler)), "drawn alone with the weights, study 7's image not being there"
                b.install(None)
            seen[f"{h}_full image {k}"] = {"difference": d, "against": against}
    stop_unless_same(seen, "few-step adapters")


COPIED = ("clip", "pick", "emb", "lpips_full")  # the features the scorer caches for a linked arm; without one it opens the images


def covered(tag: str, arm: str, n: int) -> bool:
    """Whether the scorer's cached features of an arm cover the first n captions."""
    paths = [FEATS / f"{tag}_{kind}__{arm}.npy" for kind in COPIED]
    return all(p.exists() and len(np.load(p, mmap_mode="r")) >= n for p in paths)


def link_means(hosts: list, n: int) -> None:
    """Study 40's b64c and nc64c, linked where its scores cover the first n captions. Job a/03 may
    still be adding to them in the other lane: a copy of its features made at an earlier chunk is
    brought up to what study 40 has now, and an arm it does not cover is taken out of the folder
    again, because its links would set the scorer's caption count for every arm, and the scorer
    would open study 40's pruned images."""
    means = [f"{h}_{a}" for h in hosts for a in REFERENCES]
    there = [a for a in means if covered(MEANS_TAG, a, n)]
    for a in means:
        folder = ROOT / a
        if a not in there and folder.is_dir():
            for p in folder.iterdir():
                if p.is_symlink():
                    p.unlink()
            folder.rmdir()
    if len(there) < len(means):
        print(f"study 40's scores do not cover {n} captions for {', '.join(a for a in means if a not in there)}: those are left out of the table", flush=True)
    if not there:
        return
    link_references(ROOT, TAG, there, n, source=MEANS_ROOT, source_tag=f"{MEANS_TAG}_")
    for a in there:
        for kind in COPIED:
            src, dst = FEATS / f"{MEANS_TAG}_{kind}__{a}.npy", FEATS / f"{TAG}_{kind}__{a}.npy"
            if not dst.exists() or len(np.load(dst, mmap_mode="r")) < len(np.load(src, mmap_mode="r")):
                np.save(dst, np.load(src))


def images(n: int, block: int, hosts: list) -> None:
    assert n <= EVALUATION, f"captions from {EVALUATION} on are held out"
    assert block % 2 == 0, "a pair must not straddle two blocks"
    items = coco_items(n + n % 2)  # an odd count still gives its last caption a mate
    b = bench()
    loaded = {h: load_factors(h) for h in hosts}
    branches = {h: branch_factors(b, f) for h, f in loaded.items()}
    check_hosts(b, items[:2], loaded, branches)
    arms = {}
    for h in hosts:
        for a in ARMS:
            arms[f"{h}_{a}"] = ((f"{h}_{a}", ADAPTERS[h].sampler, "{}"), None, lambda h=h, a=a: branch_hooks(b, *branches[h], MIXES[a]))
    link_references(ROOT, TAG, [f"{h}_full" for h in hosts] + [f"none_{s}" for s in sorted({ADAPTERS[h].sampler for h in hosts})], n)
    link_means(hosts, n)
    t0 = time.time()
    run_arms(ROOT, TAG, items[:n], arms, block, pairing(b, items))
    print(f"{len(arms)} arms on {n} captions | {time.time() - t0:4.0f} s", flush=True)


def styles(n: int, block: int, names: list) -> None:
    from s24_specificity import LORAS, Stacked  # here: study 24 loads more than the few-step part needs
    from s24_specificity import factors as style_factors

    assert n <= EVALUATION, f"captions from {EVALUATION} on are held out"
    assert block % 2 == 0, "a pair must not straddle two blocks"
    missing = [x for x in names if x not in LORAS]
    if missing:
        print(f"left out, not known to study 24 (`trained` needs job b/08's factors_style_trained.pt and its note): {', '.join(missing)}", flush=True)
    names = [x for x in names if x in LORAS]
    if not names:
        print("no style LoRA to run", flush=True)
        return
    items = coco_items(n + n % 2)
    b = bench()
    sb = Stacked(b, load_factors(UNDER))  # install(parts) gives base + LCM-LoRA + parts; the hooks act on top of that
    sampler = ADAPTERS[UNDER].sampler
    arms, seen = {}, {}
    for name in names:
        f, wrap = style_factors(name), LORAS[name][1]
        branch = branch_factors(b, f)
        sb.install(f)
        alone = [sample(sb, {**it, "caption": wrap.format(it["caption"])}, sampler) for it in items[:2]]
        sb.install(None)
        pair = hooked_pair(sb, branch, items[:2], sampler, wrap)
        for k in range(2):
            seen[f"{name}_full image {k}"] = {"difference": apart(pair[k], alone[k]), "against": "drawn alone with both LoRAs in the weights"}
            stored = apart(pair[k], STORED_LCM / f"{name}_full" / f"{k:05d}.png")
            if stored is not None:
                seen[f"{name}_full image {k}, study 24"] = {"difference": stored, "against": "study 24's stacked image"}
        arms[f"{name}_base"] = ((f"{name}_base", sampler, wrap), None, None)
        arms[f"{name}_full"] = ((f"{name}_full", sampler, wrap), f, None)
        for a in STYLE_ARMS:
            arms[f"{name}_{a}"] = ((f"{name}_{a}", sampler, wrap), None, lambda branch=branch, a=a: branch_hooks(b, *branch, MIXES[a]))
    stop_unless_same(seen, "style LoRAs on top of LCM-LoRA")
    link_references(STYLE_ROOT, STYLE_TAG, [], n)  # the photos' features: without them the scorer opens the photos
    t0 = time.time()
    try:
        run_arms(STYLE_ROOT, STYLE_TAG, items[:n], arms, block, pairing(sb, items))
    finally:
        b.install(None)  # run_arms ends with LCM-LoRA still in the weights
    print(f"{len(arms)} arms on {n} captions | {time.time() - t0:4.0f} s", flush=True)


def share_gap(x: np.ndarray, y: np.ndarray, floor: np.ndarray, full: np.ndarray, n: int = 5000, seed: int = 0) -> dict:
    """The share of the gain kept by x minus the share kept by y, with a bootstrap interval over
    captions (both shares from the same resamples)."""
    idx = np.random.default_rng(seed).integers(0, len(x), size=(n, len(x)))
    r = (x[idx].mean(1) - y[idx].mean(1)) / (full[idx].mean(1) - floor[idx].mean(1))
    lo, hi = np.percentile(r, [2.5, 97.5])
    return {"mean": float((x.mean() - y.mean()) / (full.mean() - floor.mean())), "lo": float(lo), "hi": float(hi)}


def features(tag: str, kind: str) -> dict:
    return {p.stem.split("__")[1]: p for p in FEATS.glob(f"{tag}_{kind}__*.npy")}


def host_table() -> dict:
    from s24_specificity import consistent  # here: study 24 loads more than this needs

    have, emb = features(TAG, "pick"), features(TAG, "emb")
    out = {}
    for h in HOSTS:
        full, floor = f"{h}_full", f"none_{ADAPTERS[h].sampler}"
        own = [a for a in ARMS if f"{h}_{a}" in have]
        if not own or full not in have or floor not in have:
            continue
        rows = lambda x: len(np.load(have[x], mmap_mode="r"))  # noqa: E731
        n = min(rows(x) for x in [full, floor, *(f"{h}_{a}" for a in own)])
        if n < 2:
            continue
        # Study 40's arms only where they reach as far: a shorter copy must not cut the rule's captions.
        here = own + [a for a in REFERENCES if f"{h}_{a}" in have and rows(f"{h}_{a}") >= n]
        n -= n % 2  # whole pairs only
        top, bottom = np.load(have[full])[:n], np.load(have[floor])[:n]
        # The two captions of a pair are drawn in one batch and exchange their branch outputs, so their scores are
        # not independent: every interval here resamples pairs, through each pair's mean (the means stay the same).
        two = lambda a: a.reshape(-1, 2).mean(1)  # noqa: E731
        out[h] = rows = {"captions": n, "resampled": "pairs of captions", "none": float(bottom.mean()), "full": float(top.mean()), "gain": paired_bootstrap(two(top) - two(bottom)), "arms": {}}
        print(f"{h}: {n} captions | no adapter {bottom.mean():.2f} | full {top.mean():.2f}", flush=True)
        scores = {}
        for a in here:
            x = scores[a] = np.load(have[f"{h}_{a}"])[:n]
            rows["arms"][a] = r = {"pick": float(x.mean()), "minus_full": paired_bootstrap(two(x) - two(top)), "gain_kept": kept(two(x), two(bottom), two(top))}
            line = f"  {a:7s} pick {r['pick']:.2f} | minus full {r['minus_full']['mean']:+.2f} [{r['minus_full']['lo']:+.2f}, {r['minus_full']['hi']:+.2f}] | gain kept {100 * r['gain_kept']['share']:5.1f}% [{100 * r['gain_kept']['lo']:.0f}, {100 * r['gain_kept']['hi']:.0f}]"
            if all(k in emb and len(np.load(emb[k], mmap_mode="r")) >= n for k in (f"{h}_{a}", full, floor)):
                r["consistent"] = c = consistent(np.load(emb[f"{h}_{a}"])[:n], np.load(emb[floor])[:n], np.load(emb[full])[:n])
                line += f" | consistent shift {100 * c['share']:5.1f}% [{100 * c['lo']:.0f}, {100 * c['hi']:.0f}]"
            print(line, flush=True)
        for x, y in (("swap", "roll"), ("swap", "swapnp")):
            if x in scores and y in scores:
                rows[f"{x}_minus_{y}"] = g = share_gap(two(scores[x]), two(scores[y]), two(bottom), two(top))
                print(f"  {x} minus {y}: {100 * g['mean']:+.1f} points of the gain [{100 * g['lo']:+.0f}, {100 * g['hi']:+.0f}]", flush=True)
    return out


def style_table() -> dict:
    from s24_specificity import along, consistent, consistent_part  # here: study 24 loads more than this needs

    emb = features(STYLE_TAG, "emb")
    out = {}
    for name in sorted({a.split("_")[0] for a in emb}):
        base, full = f"{name}_base", f"{name}_full"
        here = [a for a in STYLE_ARMS if f"{name}_{a}" in emb]
        if not here or base not in emb or full not in emb:
            continue
        n = min(len(np.load(emb[x], mmap_mode="r")) for x in [base, full, *(f"{name}_{a}" for a in here)])
        if n < 3:
            continue
        e0, e1 = np.load(emb[base])[:n], np.load(emb[full])[:n]
        out[name] = rows = {"captions": n, "consistent_part": consistent_part(e0, e1), "arms": {}}
        print(f"{name}: {n} captions | consistent part of the style LoRA's shift {100 * rows['consistent_part']:.1f}%", flush=True)
        for a in here:
            x = np.load(emb[f"{name}_{a}"])[:n]
            rows["arms"][a] = r = {"consistent": consistent(x, e0, e1), "along": along(x, e0, e1)}
            print(f"  {a:5s} consistent shift {100 * r['consistent']['share']:5.1f}% [{100 * r['consistent']['lo']:.0f}, {100 * r['consistent']['hi']:.0f}] | own shift {100 * r['along']['share']:5.1f}%", flush=True)
    return out


def reading(hosts: dict) -> dict:
    """The rule on the few-step part: the share of the gain kept by `swap`, method by method."""
    share = lambda a: {h: r["arms"][a]["gain_kept"]["share"] for h, r in hosts.items() if a in r["arms"]}  # noqa: E731
    swaps = share("swap")
    roll_ = share("roll")
    up = [h for h, v in swaps.items() if v >= HOLDS]
    down = [h for h, v in swaps.items() if v < FAILS]
    outcome = "holds" if len(up) >= 4 else "fails" if len(down) >= 2 else "between"
    return {
        "complete": all(h in swaps and hosts[h]["captions"] >= RULE_CAPTIONS for h in HOSTS),
        "captions": min((hosts[h]["captions"] for h in swaps), default=0),
        "thresholds": {"holds": HOLDS, "fails": FAILS, "roll_gap": ROLL_GAP, "captions": RULE_CAPTIONS},
        "outcome": outcome, "swap": swaps, "roll": roll_, "swapnp": share("swapnp"), "b64c": share("b64c"), "nc64c": share("nc64c"),
        "at_least_holds": up, "below_fails": down,
        "swap_below_roll": [h for h in swaps if h in roll_ and swaps[h] <= roll_[h] - ROLL_GAP],
    }


def contrast(hosts: dict, style: dict) -> dict:
    """The style part beside the few-step part, in the same measure (the consistent shift of the
    image embedding) and against the few-step share of the gain kept."""
    few = {h: r["arms"]["swap"]["consistent"]["share"] for h, r in hosts.items() if "consistent" in r["arms"].get("swap", {})}
    gains = {h: r["arms"]["swap"]["gain_kept"]["share"] for h, r in hosts.items() if "swap" in r["arms"]}
    loras = {k: r["arms"]["swap"]["consistent"]["share"] for k, r in style.items() if "swap" in r["arms"]}
    below = lambda ref: None if not (ref and loras) else max(loras.values()) <= min(ref.values()) - STYLE_GAP  # noqa: E731
    return {"gap": STYLE_GAP, "style_swap_consistent": loras, "few_step_swap_consistent": few, "few_step_swap_gain_kept": gains, "specific": below(few), "specific_against_gain_kept": below(gains)}


def table() -> None:
    results = json.loads(RESULT.read_text()) if RESULT.exists() else {}
    results["hosts"] = host_table()
    results["styles"] = style_table()
    results["rule"] = r = reading(results["hosts"])
    results["contrast"] = c = contrast(results["hosts"], results["styles"])
    print(f"rule ({'complete' if r['complete'] else 'not complete'}, {r['captions']} captions): {r['outcome']} | swap keeps at least {100 * HOLDS:.0f}% on {', '.join(r['at_least_holds']) or 'none'}, under {100 * FAILS:.0f}% on {', '.join(r['below_fails']) or 'none'} | at least {100 * ROLL_GAP:.0f} points below roll on {', '.join(r['swap_below_roll']) or 'none'}", flush=True)
    print(f"style LoRAs against few-step adapters, consistent shift kept by swap: specific {c['specific']} (against the gain kept: {c['specific_against_gain_kept']})", flush=True)
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(json.dumps(results, indent=1))


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "table"
    if mode == "table":
        table()
        return
    rest = [a for a in sys.argv[2:] if a.isdigit()]
    n, block = (int(rest[0]) if rest else 500), (int(rest[1]) if len(rest) > 1 else 50)
    with device_lock():
        if mode == "styles":
            styles(n, block, sys.argv[sys.argv.index("--loras") + 1].split(",") if "--loras" in sys.argv else STYLES)
        else:
            assert mode == "images", mode
            images(n, block, sys.argv[sys.argv.index("--hosts") + 1].split(",") if "--hosts" in sys.argv else HOSTS)


if __name__ == "__main__":
    main()
