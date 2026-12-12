"""Study 24: is a LoRA of another kind a bias too?

Study 22 splits a few-step adapter into its bias (per layer and step, the mean of what it adds)
and the remainder. Here the same split is made for LoRAs that were not trained for few steps:
public style LoRAs, run the way their model cards say, with the trigger words in the prompt,
25 DDIM steps and guidance 7.5. With guidance each step has a prompted and an unprompted pass;
one bias per layer and step is shared by both.

Two of the three files also change the text encoder. Only the UNet part is loaded here, in every
arm, so "full" means the full UNet part. The pixel-art LoRA changes the UNet only.

LoRAs of other kinds join the same way (plan 1.5), each under a name for --loras:
  spo     SPO's LoRA, trained for human preference at the usual step count. Its factors are the
          cache that study 48 writes (run s48_weight_map.py first).
  others  listed in runs/study/extra_loras.json, a file that is not part of the repository:
          {"name": {"repo": "...", "file": "...", "revision": "...", "wrap": "a photo of sks dog, {}",
          "what": "a description of what the LoRA adds"}}. A public subject LoRA is added this
          way. A name has no underscore: the scorer reads an arm's LoRA up to the first one.
  trained study 51's style LoRA on the 278 layers of LCM-LoRA at rank 64, once it is trained;
          it has no trigger words.
  trained-<name>
          a LoRA that study 51 trained on the same layers under another name (S51_NAME=<name>),
          for example a subject from a handful of photos: `trained-dog`. How its prompt is
          written and what it adds are read from the note beside its factors.
The table's two measures of the image shift are also taken in DINOv2's embedding, a space that
no caption model shaped, when study 46 has made those embeddings for the same images
(s46_more_scores.py --specific --scores dino, before the images are pruned).

    python scripts/study/s24_specificity.py fit [--loras pixel,moneta]
    python scripts/study/s24_specificity.py images [n_captions] [block] [--loras pixel,moneta]
        First COCO captions of study 7 with the trigger words added, study 7's seeds. Arms per LoRA:
          <lora>_base    the base model, same prompt
          <lora>_full    the LoRA
          <lora>_rank1   its top direction per layer
          <lora>_b1      the bias of the top direction on the base weights
          <lora>_nc1     the top direction with its bias subtracted
          <lora>_ball    the bias of all ranks
          <lora>_ncall   the LoRA with its bias subtracted
    python scripts/study/s7_score.py --no-fid --specific --pruned
    python scripts/study/s24_specificity.py perimage [n_captions] [block] [--loras pixel,moneta]
        Three more arms, in a folder of their own (quality_specificimg). None needs a fitted mean.
          <lora>_reseed  the base model with another noise seed: an image that differs from the
                         base model's and has nothing of the LoRA. It shows what the measures below
                         give to a mere change of the image.
          <lora>_balli   the mean over positions taken again for every image, layer, step and pass
                         as the network runs (study 32's hooks, as in study 40), alone on the base
                         weights
          <lora>_ncalli  the LoRA with that mean subtracted: what varies over positions
    python scripts/study/s24_specificity.py perpass [n_captions] [block] [--loras pixel,moneta]
        Two more arms in that folder. The per-image arms differ from the bias in two ways at once:
        their mean follows the image, and the prompted and the unprompted pass each have their
        own. These two keep one mean for all images and take it per pass:
          <lora>_ballp   the bias of all ranks with one mean per layer, step and pass, read from
                         the development prompts
          <lora>_ncallp  the LoRA with that bias subtracted, the mean settled as in `fit`
    python scripts/study/s24_specificity.py pershared [n_captions] [block] [--loras pixel,moneta]
        The fourth combination, in the same folder: a mean per image that the two passes share.
        A step's two passes run as one batch of two, and the mean is taken over positions and over
        both. No fitted mean.
          <lora>_ballis  that mean alone on the base weights
          <lora>_ncallis the LoRA with that mean subtracted
    python scripts/study/s24_specificity.py percoco [n_captions] [block] [--loras pixel,moneta]
        The arms of `perpass` with the means read from COCO captions instead of the development
        prompts: items 10,000 to 10,015 of the fixed order with the trigger words added, which no
        table scores (the captions `spread` reads), checked on the 8 after them. Study 40 does
        the same for the few-step adapters.
          <lora>_ballpc  the bias with one mean per layer, step and pass, read from those captions
          <lora>_ncallpc the LoRA with that bias subtracted, the mean settled on those captions
    python scripts/study/s7_score.py --no-fid --specificimg --pruned
    python scripts/study/s24_specificity.py unguided [n_captions] [block] [--loras pixel,moneta]
        The split again without guidance: the same prompts, seeds and 25 DDIM steps, one pass per
        step. The few-step adapters are split without guidance and the style LoRAs with guidance
        7.5; this run takes the guidance away from the style LoRAs. The means are read again in
        this setting. A folder of its own (quality_specificg1):
          <lora>_base    the base model
          <lora>_full    the LoRA
          <lora>_ball    the bias of all ranks
          <lora>_ncall   the LoRA with its bias subtracted
    python scripts/study/s7_score.py --no-fid --specificg1 --pruned
    python scripts/study/s24_specificity.py unguided [n_captions] [block] --loras monetb
        The same four arms for a third style LoRA, another author's training of the Monet style at
        rank 8. `unguidedmore` takes `--loras monetb` too.
    python scripts/study/s24_specificity.py unguidedlean [n_captions] [block] --loras pixelh,pixelq
        A LoRA at another strength, without guidance, in the folder of `unguided`. `pixelh` and
        `monetah` are the two LoRAs with their weight change times 0.5, which makes what they add
        a quarter as large in squared size, about what a few-step adapter adds; `pixelq` and
        `monetaq` have it times 0.25. No mean is read beforehand:
          <lora>_base    the base model
          <lora>_full    the LoRA at that strength
          <lora>_balli   its mean over positions per image, layer and step, alone
          <lora>_ncalli  the LoRA at that strength with that mean subtracted
        `unguided` and `unguidedmore` take these names as well.
    python scripts/study/s24_specificity.py unguidedmore [n_captions] [block] [--loras pixel,moneta]
        More arms without guidance, in a second folder (quality_specificg1more), scored against the
        base model and the full LoRA of `unguided`:
          <lora>_reseed  the base model with another noise seed
          <lora>_balli   the mean over positions taken again for every image, layer and step as the
                         network runs, alone on the base weights
          <lora>_ncalli  the LoRA with that mean subtracted: what varies over positions
          <lora>_ballc   the fixed bias with its means read from COCO captions instead of the
                         development prompts (items 10,000 to 10,015 of the fixed order with the
                         trigger words added, checked on the 8 after them), as study 40 does for
                         the few-step adapters
          <lora>_ncallc  the LoRA with that bias subtracted, the mean settled on those captions
    python scripts/study/s7_score.py --no-fid --specificg1more --pruned
    python scripts/study/s24_specificity.py stacked [n_captions] [block] [--loras pixel,moneta,monetb]
        The style LoRA on top of LCM-LoRA, sampled the way the few-step adapters are: LCM-LoRA's
        sampler, 4 steps, no guidance, the same prompts and seeds. So the style LoRA is split in
        the setting the few-step adapters are split in. LCM-LoRA is in the weights in every arm,
        and only the style LoRA is split. Its means are read with both running, from COCO
        captions that no table scores (items 10,000 to 10,063 of the fixed order with the trigger
        words added, checked on the 32 after them). A folder of its own (quality_specificlcm):
          <lora>_base    LCM-LoRA alone
          <lora>_full    LCM-LoRA and the style LoRA
          <lora>_reseed  LCM-LoRA alone with another noise seed
          <lora>_ballc   LCM-LoRA and the style LoRA's bias
          <lora>_ncallc  LCM-LoRA and the style LoRA with its bias subtracted
          <lora>_balli   LCM-LoRA and the style LoRA's mean over positions per image, layer and step
          <lora>_ncalli  LCM-LoRA and the style LoRA with that mean subtracted
    python scripts/study/s7_score.py --no-fid --specificlcm --pruned
    python scripts/study/s24_specificity.py table
        How much of the LoRA's effect each arm keeps, on the CLIP embeddings of the images, with no
        trained scorer of quality:
          consistent shift  The LoRA moves every caption's image embedding. The part of that move
                            that is the same on every caption is its consistent shift; for a
                            caption it is taken as the mean move over the other captions. An arm's
                            share is its own move along that direction against the LoRA's. An
                            image that merely differs from the base model's scores zero on average.
          per caption       The arm's move projected on the LoRA's move of the same caption. This
                            says where the arm's image lies between the base model's and the
                            LoRA's; an unrelated image lies half way, so its floor is not zero.
          style gain        The gain in CLIP similarity to a description of the style.
          away from photos  The LoRA moves the set of images away from the COCO photos (CMMD, from
                            the scorer's file); an arm's share of that move. No interval.
        The first two are also computed for the few-step adapters from the features of studies 7,
        22 and 40, so that the families share a scale.
    python scripts/study/s24_specificity.py spread [n_captions] [--loras pixel,moneta]
        No image is kept. What a LoRA adds to a layer's output is read for each of n COCO captions
        apart (items 10,000 on, which no table scores), with the LoRA running, and its summed
        squared size is split into three: the mean over positions that every caption has, the
        part of that mean that changes with the caption, and what varies over positions. With
        guidance the mean is also split into what the two passes share and what they differ by.
        The same for the five few-step adapters on 2 n captions, at 4 steps without guidance.
        The split is given for all layers, and apart for the cross-attention key and value layers,
        which read the prompt, and for the others, which read the image. The squared size of
        each layer's own output is read too, so that what a LoRA adds can be given as a share of
        what it is added to. Written to s24_spread.json; the means per caption are kept in
        runs/study/spread_<name>.pt.
    python scripts/study/s24_specificity.py spreadtable    (no network: the split again from those files)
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
from adapters import ADAPTERS, SAMPLERS, bench, load_factors, rank1  # noqa: E402
from s7_quality import STEPS as FEW_STEPS  # noqa: E402
from s7_quality import coco_items  # noqa: E402
from s12_ablation import sample  # noqa: E402
from s22_necessity import FEATS, HELD, bias_hooks, energy, measure, reads_prompt, run_arms  # noqa: E402
from s32_dose import image_mean_hooks  # noqa: E402

from wspd import config  # noqa: E402
from wspd.splits import dev_items  # noqa: E402
from wspd.store import device_lock  # noqa: E402

STUDY = config.RUNS / "study"
SMOKE = bool(os.environ.get("WSP_SMOKE"))  # a quick pass through every code path, with its own cache and folder
ROOT = STUDY / ("quality_specific_smoke" if SMOKE else "quality_specific")
TAG = "specificsmoke" if SMOKE else "specific"
RESULT = config.RESULTS / "study" / "s24_specificity.json"
STEPS, GUIDANCE = 25, 7.5
MAX_ROUNDS = 1 if SMOKE else 5  # the remainder's mean is measured again until a round moves it by less than SETTLED of its size
SETTLED = 0.02
OTHER = 1 if SMOKE else 8  # COCO captions, from item 10,000 on, used only to check how much mean is left
DEV = 2 if SMOKE else 16
# name -> (adapter key, how the trigger words go around a caption, a description of the style)
LORAS = {
    "pixel": ("style_pixel", "{}, pixel art, PixArFK", "pixel art"),
    "moneta": ("style_monet_a", "Monet Style, {}", "an impressionist painting by Claude Monet"),
    "monetb": ("style_monet_b", "msl monet, {}", "an impressionist painting by Claude Monet"),
    "pixelh": ("style_pixel", "{}, pixel art, PixArFK", "pixel art"),
    "monetah": ("style_monet_a", "Monet Style, {}", "an impressionist painting by Claude Monet"),
    "pixelq": ("style_pixel", "{}, pixel art, PixArFK", "pixel art"),
    "monetaq": ("style_monet_a", "Monet Style, {}", "an impressionist painting by Claude Monet"),
}
STRENGTH = {"pixelh": 0.5, "monetah": 0.5, "pixelq": 0.25, "monetaq": 0.25}  # a factor on the weight change; 1 where a name is not listed
# LoRAs of other kinds. SPO has no trigger words and no style; its description is what it was trained for.
LORAS["spo"] = ("pref_spo", "{}", "an image that people prefer")
EXTRA_FILE = STUDY / "extra_loras.json"
EXTRA = json.loads(EXTRA_FILE.read_text()) if EXTRA_FILE.exists() else {}
LORAS.update({name: (f"extra_{name}", x["wrap"], x["what"]) for name, x in EXTRA.items()})
# The LoRAs study 51 has trained on LCM-LoRA's layers, each found by the note beside its factors (its name there -> the
# note): `trained` is its style LoRA, without trigger words, and one trained under another name is `trained-<name>`, with
# the prompt and the description of its note. A hyphen, because the scorer takes the part of an arm's name before the
# first underscore as its LoRA: `trained_dog_ball` would be scored against the style LoRA's `trained_full`.
TRAINED = {p.stem[len("factors_"):-len("_trained")]: json.loads(p.read_text()) for p in sorted(STUDY.glob("factors_*_trained.json"))}
LORAS.update({"trained" if k == "style" else f"trained-{k}": (f"{k}_trained", x.get("wrap", "{}"), x["what"]) for k, x in TRAINED.items()})
ARMS = ("base", "full", "rank1", "b1", "nc1", "ball", "ncall")
ROOT_IMG = STUDY / ("quality_specificimg_smoke" if SMOKE else "quality_specificimg")
TAG_IMG = "specificimgsmoke" if SMOKE else "specificimg"
# Another noise seed; the mean over positions per image, and the LoRA without it; the bias with a mean per pass, and the LoRA
# without it; the mean per image shared by the two passes, and the LoRA without it.
IMG_ARMS = ("reseed", "balli", "ncalli", "ballp", "ncallp", "ballis", "ncallis", "ballpc", "ncallpc")
ROOT_G1 = STUDY / ("quality_specificg1_smoke" if SMOKE else "quality_specificg1")
TAG_G1 = "specificg1smoke" if SMOKE else "specificg1"
ARMS_G1 = ("base", "full", "ball", "ncall")  # the split without guidance
ROOT_G1M = STUDY / ("quality_specificg1more_smoke" if SMOKE else "quality_specificg1more")
TAG_G1M = "specificg1moresmoke" if SMOKE else "specificg1more"
G1M_ARMS = ("reseed", "balli", "ncalli", "ballc", "ncallc")  # more arms without guidance
LEAN_ARMS = ("balli", "ncalli")  # the arms of `unguidedlean`, kept in the folder of `unguided`
UNDER = "lcm"  # the few-step adapter that a style LoRA is put on top of in mode `stacked`
ROOT_LCM = STUDY / ("quality_specificlcm_smoke" if SMOKE else "quality_specificlcm")
TAG_LCM = "specificlcmsmoke" if SMOKE else "specificlcm"
LCM_ARMS = ("base", "full", "reseed", "ballc", "ncallc", "balli", "ncalli")
STACK_READ = (2, 1) if SMOKE else (64, 32)  # COCO captions from item READ on: the means are read from the first, checked on the next
FAR = 1_000_003  # added to the noise seed for another image under a sampler that draws noise of its own at seed + 1
HOSTS = ["lcm", "tcd", "pcm", "hyper4", "flash"]
SPREAD = config.RESULTS / "study" / ("s24_spread_smoke.json" if SMOKE else "s24_spread.json")
READ = 10_000  # `spread` reads its captions from this item on
# The few-step adapters' arms by the run that made them: tag -> arms. Each run has its own captions.
FEW_STEP = {
    "necessity": ("rank1", "const", "b1", "nc1", "b64", "nc64", "flip2", "rand2", "shuf2"),
    "necessity500": ("b64", "nc64s"),
    "captionmeans": ("b64c", "nc64c"),
    "perimage": ("b64i", "nc64i"),
    "dose": ("nc64_img", "nc64_img_x2", "nc64_img_x3"),
}


def factors(name: str) -> dict:
    """A LoRA's factors per layer, the singular values times the strength it is run at."""
    key, a = LORAS[name][0], STRENGTH.get(name, 1.0)
    cache = STUDY / f"factors_{key}.pt"
    if name in EXTRA and not cache.exists():  # a file in any of the four namings that study 48 reads
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file

        from adapters import unet_layer_names
        from s48_weight_map import parse

        x = EXTRA[name]
        torch.save(parse(load_file(hf_hub_download(x["repo"], x["file"], revision=x.get("revision"))), unet_layer_names()), cache)
    assert key in ADAPTERS or cache.exists(), f"{name}: {cache.name} is not there" + (" (study 48 writes it)" if name == "spo" else " (study 51 writes it)" if name.startswith("trained") else "")
    f = load_factors(key)
    return f if a == 1.0 else {n: (u, s * a, vh) for n, (u, s, vh) in f.items()}


def guided(b, item: dict, before=None, passes: bool = False, guidance: float = GUIDANCE) -> np.ndarray:
    """A DDIM image with guidance for item["caption"] as given, with study 7's seed.
    before(step) runs ahead of each step's two network calls. With passes=True it runs ahead of
    each call instead, with 2 * step for the prompted pass and 2 * step + 1 for the unprompted one,
    so that a mean can be kept per pass. The network calls and their order are the same.
    With guidance=1 a step is the prompted pass alone."""
    cond = b.encode(item["caption"])
    sched = SAMPLERS["ddim"](b.sched_cfg)
    sched.set_timesteps(STEPS, device=b.device)
    z = torch.randn((1, 4, 64, 64), generator=torch.Generator("cpu").manual_seed(item["image_id"])).to(b.device) * sched.init_noise_sigma
    for step, t in enumerate(sched.timesteps):
        if before:
            before(2 * step if passes else step)
        zin = sched.scale_model_input(z, t)
        eps = b.unet(zin, t, encoder_hidden_states=cond).sample
        if guidance != 1.0:
            if before and passes:
                before(2 * step + 1)
            eps_un = b.unet(zin, t, encoder_hidden_states=b.empty).sample
            eps = eps_un + guidance * (eps - eps_un)
        z = sched.step(eps, t, z, return_dict=False)[0]
    x = b.vae.decode(z / b.vae.config.scaling_factor).sample
    return ((x.clamp(-1, 1) + 1) * 127.5).round().permute(0, 2, 3, 1).byte().cpu().numpy()[0]


def fit(b, name: str, guidance: float = GUIDANCE, coco: bool = False) -> dict:
    """The means of the split, read with the given guidance scale. At another scale than the study's
    they are read for all ranks only and cached apart. With coco=True they are read from COCO
    captions instead of the development prompts, the first ones `spread` reads, and checked on the
    ones after; cached apart as well."""
    scale = "" if guidance == GUIDANCE else f"_g{guidance:g}"
    cache = STUDY / f"means_{name}{scale}{'_coco' if coco else ''}{'_smoke' if SMOKE else ''}.pt"
    if cache.exists():
        return torch.load(cache)
    wrap, f = LORAS[name][1], factors(name)
    if coco:
        pool = [{**it, "caption": wrap.format(it["caption"])} for it in coco_items(READ + DEV + OTHER)[READ:]]
        dev, held = pool[:DEV], pool[DEV:]
    else:
        dev = [{"caption": wrap.format(it.prompt), "image_id": it.seed} for it in dev_items(DEV)]
        held = [{**it, "caption": wrap.format(it["caption"])} for it in coco_items(HELD[0] + OTHER)[HELD[0]:]]
    run = lambda it, before: guided(b, it, before, guidance=guidance)  # noqa: E731
    # Where the same means were read from the development prompts, how far those lie from these.
    other = STUDY / f"means_{name}{scale}{'_smoke' if SMOKE else ''}.pt"
    other = torch.load(other) if coco and other.exists() else None
    out = {}
    for label, parts in (("r1", rank1(f)), ("all", f)) if guidance == GUIDANCE else (("all", f),):
        t0 = time.time()
        on = measure(b, parts, None, dev, run, steps=STEPS, check=True)
        seq, moved = [on], []
        while len(moved) < MAX_ROUNDS and (not moved or moved[-1] >= SETTLED):
            seq.append(measure(b, parts, seq[-1], dev, run, steps=STEPS))
            moved.append((energy(parts, seq[-1], seq[-2]) / energy(parts, seq[-2])) ** 0.5)
        off = seq[-1]
        left = measure(b, parts, off, held, run, steps=STEPS)
        out[label] = {"on": on, "off": off, "summary": {
            "moved_per_round": moved,
            "off_against_on": (energy(parts, off, on) / energy(parts, on)) ** 0.5,
            "left_on_other_captions": (energy(parts, left, off) / energy(parts, off)) ** 0.5,
        }}
        s = out[label]["summary"]
        if other is not None and label in other:
            s["development_mean_against_this"] = (energy(parts, other[label]["on"], on) / energy(parts, on)) ** 0.5
        far = f" | the development prompts' mean against this one {s['development_mean_against_this']:.3f}" if "development_mean_against_this" in s else ""
        print(f"{name:7s} {label:3s}{'' if guidance == GUIDANCE else f' at guidance {guidance:g}'}{', from COCO captions' if coco else ''} | moved per round {', '.join(f'{m:.3f}' for m in moved)} | own-path bias against the running LoRA's {s['off_against_on']:.3f} | mean left on {OTHER} other captions {s['left_on_other_captions']:.3f}{far} | {time.time() - t0:4.0f} s", flush=True)
    part = cache.with_name(f"{cache.name}.part{os.getpid()}")
    torch.save(out, part)
    os.replace(part, cache)
    return out


def stack(under: dict, parts: dict | None) -> dict:
    """The weight change of two LoRAs at once: per layer the factors of both side by side, so that
    (u * s) @ vh is the sum of the two changes."""
    out = dict(under)
    for n, (u, s, vh) in (parts or {}).items():
        out[n] = (torch.cat([under[n][0], u], 1), torch.cat([under[n][1], s]), torch.cat([under[n][2], vh])) if n in under else (u, s, vh)
    return out


class Stacked:
    """The bench with a few-step adapter always in the weights: install(parts) sets the UNet to
    base + adapter + parts and install(None) to base + adapter. Everything else is the bench's.
    The bench's own install(None) takes the adapter out again."""

    def __init__(self, b, under: dict) -> None:
        self._b, self._under = b, under

    def __getattr__(self, name: str):
        return getattr(self._b, name)

    def install(self, parts: dict | None) -> None:
        self._b.install(stack(self._under, parts))


def fit_stacked(sb, name: str) -> dict:
    """The means of the split for a style LoRA that runs on top of the few-step adapter (sb is the
    stacked bench): the adapter's sampler, 4 steps, no guidance. Read from COCO captions, the
    first ones `spread` reads and the ones after, and checked on further ones; settled as in `fit`."""
    cache = STUDY / f"means_{name}_on_{UNDER}{'_smoke' if SMOKE else ''}.pt"
    if cache.exists():
        return torch.load(cache)
    wrap, f = LORAS[name][1], factors(name)
    pool = [{**it, "caption": wrap.format(it["caption"])} for it in coco_items(READ + sum(STACK_READ))[READ:]]
    dev, held = pool[: STACK_READ[0]], pool[STACK_READ[0] :]
    run = lambda it, before: sample(sb, it, ADAPTERS[UNDER].sampler, before=before)  # noqa: E731
    t0 = time.time()
    on = measure(sb, f, None, dev, run, steps=FEW_STEPS, check=True)
    seq, moved = [on], []
    while len(moved) < MAX_ROUNDS and (not moved or moved[-1] >= SETTLED):
        seq.append(measure(sb, f, seq[-1], dev, run, steps=FEW_STEPS))
        moved.append((energy(f, seq[-1], seq[-2]) / energy(f, seq[-2])) ** 0.5)
    off = seq[-1]
    left = measure(sb, f, off, held, run, steps=FEW_STEPS)
    out = {"on": on, "off": off, "summary": {
        "captions_read": len(dev),
        "moved_per_round": moved,
        "off_against_on": (energy(f, off, on) / energy(f, on)) ** 0.5,
        "left_on_other_captions": (energy(f, left, off) / energy(f, off)) ** 0.5,
    }}
    s = out["summary"]
    print(f"{name:7s} on {UNDER}, {FEW_STEPS} steps, from {len(dev)} COCO captions | moved per round {', '.join(f'{m:.3f}' for m in moved)} | own-path bias against the running LoRA's {s['off_against_on']:.3f} | mean left on {len(held)} other captions {s['left_on_other_captions']:.3f} | {time.time() - t0:4.0f} s", flush=True)
    part = cache.with_name(f"{cache.name}.part{os.getpid()}")
    torch.save(out, part)
    os.replace(part, cache)
    return out


def guided_pair(b, item: dict, before=None) -> np.ndarray:
    """As `guided`, with the two passes of a step in one batch of two (prompted first), so that a
    hook can take a mean over both. Same seed, steps and guidance."""
    both = torch.cat([b.encode(item["caption"]), b.empty])
    sched = SAMPLERS["ddim"](b.sched_cfg)
    sched.set_timesteps(STEPS, device=b.device)
    z = torch.randn((1, 4, 64, 64), generator=torch.Generator("cpu").manual_seed(item["image_id"])).to(b.device) * sched.init_noise_sigma
    for step, t in enumerate(sched.timesteps):
        if before:
            before(step)
        zin = sched.scale_model_input(z, t)
        eps, eps_un = b.unet(torch.cat([zin, zin]), t, encoder_hidden_states=both).sample.chunk(2)
        z = sched.step(eps_un + GUIDANCE * (eps - eps_un), t, z, return_dict=False)[0]
    x = b.vae.decode(z / b.vae.config.scaling_factor).sample
    return ((x.clamp(-1, 1) + 1) * 127.5).round().permute(0, 2, 3, 1).byte().cpu().numpy()[0]


def fit_passes(b, name: str, coco: bool = False) -> dict:
    """The bias of all ranks with a mean per pass. Per layer a tensor 2 * STEPS x r (x 2 x r where
    the layer reads the prompt): entry 2 * step is a step's prompted pass, 2 * step + 1 its
    unprompted one. Same prompts, rounds and check captions as `fit`. With coco=True the means are
    read from COCO captions instead, the first ones `spread` reads, and checked on the ones after."""
    cache = STUDY / f"means_{name}_passes{'_coco' if coco else ''}{'_smoke' if SMOKE else ''}.pt"
    if cache.exists():
        return torch.load(cache)
    wrap, f = LORAS[name][1], factors(name)
    if coco:
        pool = [{**it, "caption": wrap.format(it["caption"])} for it in coco_items(READ + DEV + OTHER)[READ:]]
        dev, held = pool[:DEV], pool[DEV:]
    else:
        dev = [{"caption": wrap.format(it.prompt), "image_id": it.seed} for it in dev_items(DEV)]
        held = [{**it, "caption": wrap.format(it["caption"])} for it in coco_items(HELD[0] + OTHER)[HELD[0]:]]
    run = lambda it, before: guided(b, it, before, passes=True)  # noqa: E731
    t0 = time.time()
    on = measure(b, f, None, dev, run, steps=2 * STEPS, check=True)
    pairs = {n: v.view(STEPS, 2, *v.shape[1:]) for n, v in on.items()}
    if coco:
        # No mean shared by the passes was read on these captions. `spread` read the mean of each of
        # them apart, per pass: where its file is there, their average has to be this mean.
        shared = {n: v.mean(1) for n, v in pairs.items()}
        seen = torch.load(spread_file(name)) if spread_file(name).exists() else None
        if seen is not None and seen["captions"] == [it["image_id"] for it in dev]:
            gap = (energy(f, {n: torch.stack([x[n] for x in seen["means"]]).mean(0) for n in f}, on) / energy(f, on)) ** 0.5
            print(f"{name:7s} per pass | the mean over these captions against the average of the means `spread` read for each: {gap:.1e} of its size", flush=True)
            assert gap < 1e-2, f"the means of `spread` do not average to this mean: {gap}"
        gap = None
    else:
        # The two passes' means must average to the mean `fit` shares between them, read on the same
        # prompts: this guards the index per pass. How far apart the two are is a result in itself.
        shared_cache = STUDY / f"means_{name}{'_smoke' if SMOKE else ''}.pt"
        shared = torch.load(shared_cache)["all"]["on"] if shared_cache.exists() else measure(b, f, None, dev, lambda it, before: guided(b, it, before), steps=STEPS)
        gap = (energy(f, {n: v.mean(1) for n, v in pairs.items()}, shared) / energy(f, shared)) ** 0.5
    apart = (energy(f, {n: (v[:, 0] - v[:, 1]) / 2 for n, v in pairs.items()}) / energy(f, shared)) ** 0.5
    if coco:
        print(f"{name:7s} per pass, from COCO captions | half the two passes' difference is {apart:.3f} of the size of what they share", flush=True)
    else:
        print(f"{name:7s} per pass | the two passes' means average to the shared mean within {gap:.1e} of its size | half their difference is {apart:.3f} of its size", flush=True)
        assert gap < 1e-2, f"the two passes' means do not average to the shared mean: {gap}"
    seq, moved = [on], []
    while len(moved) < MAX_ROUNDS and (not moved or moved[-1] >= SETTLED):
        seq.append(measure(b, f, seq[-1], dev, run, steps=2 * STEPS))
        moved.append((energy(f, seq[-1], seq[-2]) / energy(f, seq[-2])) ** 0.5)
    off = seq[-1]
    left = measure(b, f, off, held, run, steps=2 * STEPS)
    out = {"on": on, "off": off, "summary": {
        "moved_per_round": moved,
        "passes_average_to_shared_within": gap,
        "half_difference_of_passes_against_shared": apart,
        "off_against_on": (energy(f, off, on) / energy(f, on)) ** 0.5,
        "left_on_other_captions": (energy(f, left, off) / energy(f, off)) ** 0.5,
    }}
    s = out["summary"]
    print(f"{name:7s} per pass{', from COCO captions' if coco else ''} | moved per round {', '.join(f'{m:.3f}' for m in moved)} | own-path bias against the running LoRA's {s['off_against_on']:.3f} | mean left on {OTHER} other captions {s['left_on_other_captions']:.3f} | {time.time() - t0:4.0f} s", flush=True)
    part = cache.with_name(f"{cache.name}.part{os.getpid()}")
    torch.save(out, part)
    os.replace(part, cache)
    return out


def moments(b, parts: dict, items: list, run, calls: int) -> tuple[list, list, list]:
    """For each image apart: the mean over positions of the coefficient V x per layer and network
    call (`measure` gives its average over images), and per layer and call the squared size of what
    the LoRA adds, U (s * V x), averaged over positions. Where the layer reads the prompt, start
    token and other tokens are kept apart and weighted as in `energy`. Third, the squared size of
    the layer's own output, the LoRA's part included, averaged over positions the same way.
    run(item, before) is as in `measure`, with one network call for each value that before() is
    given."""
    device = b.device
    state = {"step": 0}
    box = {}
    token = torch.tensor([1 / 77, 76 / 77], dtype=torch.float64)

    def record(n):
        s, vh = parts[n][1].to(device), parts[n][2].to(device)
        mod = b.unet.get_submodule(n)
        conv = isinstance(mod, torch.nn.Conv2d)
        v = vh.view(len(s), *mod.weight.shape[1:]) if conv else vh
        s2 = parts[n][1].double().pow(2)

        def hook(module, args, output):
            x = args[0]
            if conv:
                c = F.conv2d(x, v, stride=module.stride, padding=module.padding)
                both = torch.stack([c.mean((0, 2, 3)), c.pow(2).mean((0, 2, 3))])
            elif reads_prompt(n):
                c = F.linear(x, v)
                both = torch.stack([torch.stack([c[:, 0].mean(0), c[:, 1:].mean((0, 1))]), torch.stack([c[:, 0].pow(2).mean(0), c[:, 1:].pow(2).mean((0, 1))])])
            else:
                c = F.linear(x, v).flatten(0, -2)
                both = torch.stack([c.mean(0), c.pow(2).mean(0)])
            both = both.cpu().double()
            k = state["step"]
            box["mean"][n][k] += both[0]
            sq = (both[1] * s2).sum(-1)
            box["size"][n][k] += float((sq * token).sum()) if reads_prompt(n) else float(sq)
            box["out"][n][k] += float(output.float().pow(2).sum(1 if conv else -1).mean())  # summed over channels
            box["seen"][n][k] += 1
        return hook

    b.install(parts)
    handles = [b.unet.get_submodule(n).register_forward_hook(record(n)) for n in parts]
    means, sizes, outs = [], [], []
    try:
        for it in items:
            box.update(
                mean={n: torch.zeros(calls, *((2,) if reads_prompt(n) else ()), len(parts[n][1]), dtype=torch.float64) for n in parts},
                size={n: torch.zeros(calls, dtype=torch.float64) for n in parts},
                out={n: torch.zeros(calls, dtype=torch.float64) for n in parts},
                seen={n: torch.zeros(calls, dtype=torch.long) for n in parts},
            )
            run(it, lambda step: state.update(step=step))
            assert all(bool((v == 1).all()) for v in box["seen"].values()), "a layer was not read exactly once per network call"
            means.append({n: v.float() for n, v in box["mean"].items()})
            sizes.append({n: v.float() for n, v in box["size"].items()})
            outs.append({n: v.float() for n, v in box["out"].items()})
    finally:
        for h in handles:
            h.remove()
        b.install(None)
    return means, sizes, outs


def split(parts: dict, means: list, totals: list, passes: bool) -> dict:
    """Shares of the summed squared size of what a LoRA adds (the mean of `totals` over captions):
    the mean over positions that every caption has, the part of the mean that changes with the
    caption, and what varies over positions. The first is the squared size of the mean over the k
    captions with what their spread adds to it taken out: (k |mean|^2 - mean of |x|^2) / (k - 1).
    With passes=True a layer's tensor holds the prompted and the unprompted pass in turn. The mean
    is then written as what the two passes share and half of what they differ by; the squared
    sizes of those two add up to half that of the pair."""
    k = len(means)

    def two(xs: list) -> tuple[float, float]:
        each = float(np.mean([energy(parts, x) for x in xs]))
        fixed = (k * energy(parts, {n: torch.stack([x[n] for x in xs]).mean(0) for n in parts}) - each) / (k - 1)
        return fixed, each - fixed

    if passes:
        pair = [{n: v.view(len(v) // 2, 2, *v.shape[1:]) for n, v in x.items()} for x in means]
        (fs, vs), (fd, vd) = two([{n: v.mean(1) for n, v in x.items()} for x in pair]), two([{n: (v[:, 0] - v[:, 1]) / 2 for n, v in x.items()} for x in pair])
        out = {"fixed_shared": 2 * fs, "fixed_between_passes": 2 * fd, "by_caption_shared": 2 * vs, "by_caption_between_passes": 2 * vd}
    else:
        out = dict(zip(("fixed", "by_caption"), two(means)))
    whole = float(np.mean(totals))
    out["over_positions"] = whole - sum(out.values())
    return {name: x / whole for name, x in out.items()}


def describe(parts: dict, means: list, totals: list, passes: bool, dev: dict | None) -> dict:
    """`split` with a jackknife standard error over captions; how far a caption's mean lies from
    the mean of the other captions, against that mean's size; and how far the development prompts'
    mean lies from these captions', next to what the spread alone would give two such sets."""
    k = len(means)
    whole = split(parts, means, totals, passes)
    less = [split(parts, means[:i] + means[i + 1:], totals[:i] + totals[i + 1:], passes) for i in range(k)] if k > 2 else []
    shares = {name: {"share": x, **({"se": float(((k - 1) / k * sum((r[name] - np.mean([q[name] for q in less])) ** 2 for r in less)) ** 0.5)} if less else {})} for name, x in whole.items()}
    fixed = sum(x for name, x in whole.items() if name.startswith("fixed"))
    moving = sum(x for name, x in whole.items() if name.startswith("by_caption"))
    summed = {n: torch.stack([x[n] for x in means]).sum(0) for n in parts}
    others = [{n: (summed[n] - x[n]) / (k - 1) for n in parts} for x in means]
    row = {
        "captions": k,
        "shares": shares,
        "fixed_share_of_the_mean": fixed / (fixed + moving),
        "caption_against_the_others": [(energy(parts, x, o) / energy(parts, o)) ** 0.5 for x, o in zip(means, others)],
    }
    if dev is not None:
        mine = {n: v / k for n, v in summed.items()}
        row["development_mean_against_these"] = (energy(parts, dev, mine) / energy(parts, mine)) ** 0.5
        row["expected_from_the_spread"] = (max(moving, 0.0) / fixed * (1 / 16 + 1 / k)) ** 0.5
    return row


def by_layers(parts: dict, means: list, sizes: list, passes: bool, dev: dict | None, outs: list | None = None) -> dict:
    """`describe` for all layers, for the cross-attention key and value layers, which read the
    prompt, for the other layers, which read the image, and for the layers of the attention
    blocks, which the style LoRAs and the few-step adapters both change; with each group's share
    of the summed squared size of what the LoRA adds, and that size per network call."""
    whole = float(np.mean([sum(float(v.double().sum()) for v in x.values()) for x in sizes]))
    calls = len(next(iter(sizes[0].values())))
    out = {}
    for label, pick in (("all", lambda n: True), ("reads_the_prompt", reads_prompt), ("reads_the_image", lambda n: not reads_prompt(n)), ("attention_blocks", lambda n: ".attentions." in n)):
        sub = {n: p for n, p in parts.items() if pick(n)}
        if not sub:
            continue
        totals = [sum(float(x[n].double().sum()) for n in sub) for x in sizes]
        cut = lambda x: {n: x[n] for n in sub}  # noqa: E731
        for x, total in zip(means, totals):
            assert energy(sub, cut(x)) <= total * (1 + 1e-3), f"{label}: the mean is larger than the whole"
        out[label] = {"layers": len(sub), "share_of_the_whole": float(np.mean(totals)) / whole, "added_per_call": float(np.mean(totals)) / calls, **describe(sub, [cut(x) for x in means], totals, passes, cut(dev) if dev is not None else None)}
        if outs is not None:
            # What is added against the outputs it is added to: of the group as a whole, and layer by layer.
            added = {n: sum(float(x[n].double().sum()) for x in sizes) for n in sub}
            output = {n: sum(float(x[n].double().sum()) for x in outs) for n in sub}
            each = sorted(added[n] / output[n] for n in sub)
            out[label].update(output_per_call=sum(output.values()) / len(outs) / calls, added_share_of_output=sum(added.values()) / sum(output.values()), added_share_of_output_by_layer={"median": float(np.median(each)), "min": each[0], "max": each[-1]})
    return out


def spread_file(label: str) -> Path:
    return STUDY / f"spread_{label}{'_smoke' if SMOKE else ''}.pt"


def spread(b, n: int, names: list) -> None:
    pool = coco_items(READ + 2 * n)[READ:]

    def read(label: str, parts: dict, items: list, run, calls: int) -> None:
        t0 = time.time()
        means, sizes, outs = moments(b, parts, items, run, calls)
        if SMOKE:  # the means per image have to average to what `measure` reads on the same images
            ref = measure(b, parts, None, items, run, steps=calls)
            gap = (energy(parts, {m: torch.stack([x[m] for x in means]).mean(0) for m in parts}, ref) / energy(parts, ref)) ** 0.5
            print(f"   means per image against `measure` on the same images: {gap:.1e} of its size", flush=True)
            assert gap < 1e-3, gap
        file = spread_file(label)
        part = file.with_name(f"{file.name}.part{os.getpid()}")
        torch.save({"captions": [it["image_id"] for it in items], "means": means, "sizes": sizes, "outputs": outs}, part)
        os.replace(part, file)
        print(f"{label:7s} read on {len(items)} captions | {time.time() - t0:4.0f} s", flush=True)

    for name in names:
        items = [{**it, "caption": LORAS[name][1].format(it["caption"])} for it in pool[:n]]
        read(name, factors(name), items, lambda it, before: guided(b, it, before, passes=True), 2 * STEPS)
    for h in HOSTS[:1] if SMOKE else HOSTS:
        read(h, load_factors(h), pool, lambda it, before, h=h: sample(b, it, ADAPTERS[h].sampler, before=before), FEW_STEPS)


def spread_table() -> None:
    """The split of `spread`, from the files it wrote. No network."""
    results = {"captions_from": READ, "loras": {}, "few_step": {}}
    rows = [("loras", name, True, STUDY / f"means_{name}_passes.pt", ("on",), f"{STEPS} steps, guidance {GUIDANCE}") for name in LORAS]
    rows += [("few_step", h, False, STUDY / f"means_{h}.pt", ("r64", "on"), f"{FEW_STEPS} steps, no guidance") for h in HOSTS]
    for group, label, passes, cache, where, setting in rows:
        if not spread_file(label).exists():
            continue
        got, parts = torch.load(spread_file(label)), factors(label) if group == "loras" else load_factors(label)
        dev = torch.load(cache) if cache.exists() else None
        for k in where if dev is not None else ():
            dev = dev[k]
        table = by_layers(parts, got["means"], got["sizes"], passes, dev, got.get("outputs"))
        results[group][label] = {"setting": setting, "layers": table}
        for which, row in table.items():
            s = row["shares"]
            pc = lambda name, s=s: f"{100 * s[name]['share']:.1f}%" + (f" ±{100 * s[name]['se']:.1f}" if "se" in s[name] else "")  # noqa: E731
            if passes:
                text = f"same for every caption: shared by the passes {pc('fixed_shared')}, between the passes {pc('fixed_between_passes')} | changes with the caption: shared {pc('by_caption_shared')}, between the passes {pc('by_caption_between_passes')}"
            else:
                text = f"same for every caption {pc('fixed')} | changes with the caption {pc('by_caption')}"
            each = row["caption_against_the_others"]
            more = f" | the development prompts' mean against these captions' {row['development_mean_against_these']:.3f} ({row['expected_from_the_spread']:.3f} from the spread alone)" if dev is not None else ""
            head = f"{label:7s} ({row['captions']} captions, {setting})" if which == "all" else f"   {which.replace('_', ' ')}"
            print(f"{head}: {row['layers']} layers, {100 * row['share_of_the_whole']:.1f}% of what it adds, {row['added_per_call']:.1f} per network call | {text} | varies over positions {pc('over_positions')}", flush=True)
            print(f"        of the mean, the same for every caption {100 * row['fixed_share_of_the_mean']:.1f}% | a caption's mean against the mean of the others {np.mean(each):.3f} of its size ({min(each):.3f} to {max(each):.3f}){more}", flush=True)
            if "added_share_of_output" in row:
                by = row["added_share_of_output_by_layer"]
                print(f"        what it adds against the layers' outputs {100 * row['added_share_of_output']:.2f}% in squared size | layer by layer: median {100 * by['median']:.2f}%, {100 * by['min']:.3f}% to {100 * by['max']:.1f}%", flush=True)
    SPREAD.write_text(json.dumps(results, indent=1))


def images(n: int, block: int, names: list, mode: str = "images") -> None:
    items = coco_items(n)
    b = bench()
    state = {"step": 0}
    track = lambda step: state.update(step=step)  # noqa: E731
    arms = {}
    sb = Stacked(b, load_factors(UNDER)) if mode == "stacked" else None
    for name in names:
        f = factors(name)
        if mode == "stacked":  # the few-step adapter is in the weights in every arm; hooks do not look at the weights
            m = fit_stacked(sb, name)
            arms[f"{name}_base"] = (name, None, None)
            arms[f"{name}_full"] = (name, f, None)
            arms[f"{name}_reseed"] = (f"{name}+", None, None)
            arms[f"{name}_ballc"] = (name, None, lambda f=f, m=m: bias_hooks(b, f, m["on"], state))
            arms[f"{name}_ncallc"] = (name, f, lambda f=f, m=m: bias_hooks(b, f, m["off"], state, sign=-1.0))
            arms[f"{name}_balli"] = (name, None, lambda f=f: image_mean_hooks(b, f))
            arms[f"{name}_ncalli"] = (name, f, lambda f=f: image_mean_hooks(b, f, sign=-1.0))
            continue
        if mode == "perimage":
            arms[f"{name}_reseed"] = (f"{name}+", None, None)
            arms[f"{name}_balli"] = (name, None, lambda f=f: image_mean_hooks(b, f))
            arms[f"{name}_ncalli"] = (name, f, lambda f=f: image_mean_hooks(b, f, sign=-1.0))
            continue
        if mode == "perpass":
            m = fit_passes(b, name)
            arms[f"{name}_ballp"] = (f"{name}~", None, lambda f=f, m=m: bias_hooks(b, f, m["on"], state))
            arms[f"{name}_ncallp"] = (f"{name}~", f, lambda f=f, m=m: bias_hooks(b, f, m["off"], state, sign=-1.0))
            continue
        if mode == "percoco":
            m = fit_passes(b, name, coco=True)
            arms[f"{name}_ballpc"] = (f"{name}~", None, lambda f=f, m=m: bias_hooks(b, f, m["on"], state))
            arms[f"{name}_ncallpc"] = (f"{name}~", f, lambda f=f, m=m: bias_hooks(b, f, m["off"], state, sign=-1.0))
            continue
        if mode == "pershared":
            arms[f"{name}_ballis"] = (f"{name}=", None, lambda f=f: image_mean_hooks(b, f, across=True))
            arms[f"{name}_ncallis"] = (f"{name}=", f, lambda f=f: image_mean_hooks(b, f, sign=-1.0, across=True))
            continue
        if mode == "unguidedmore":
            m = fit(b, name, guidance=1.0, coco=True)
            arms[f"{name}_reseed"] = (f"{name}-+", None, None)
            arms[f"{name}_balli"] = (f"{name}-", None, lambda f=f: image_mean_hooks(b, f))
            arms[f"{name}_ncalli"] = (f"{name}-", f, lambda f=f: image_mean_hooks(b, f, sign=-1.0))
            arms[f"{name}_ballc"] = (f"{name}-", None, lambda f=f, m=m: bias_hooks(b, f, m["all"]["on"], state))
            arms[f"{name}_ncallc"] = (f"{name}-", f, lambda f=f, m=m: bias_hooks(b, f, m["all"]["off"], state, sign=-1.0))
            continue
        if mode == "unguidedlean":  # no mean is read: the LoRA, and its mean per image alone and taken out
            arms[f"{name}_base"] = (f"{name}-", None, None)
            arms[f"{name}_full"] = (f"{name}-", f, None)
            arms[f"{name}_balli"] = (f"{name}-", None, lambda f=f: image_mean_hooks(b, f))
            arms[f"{name}_ncalli"] = (f"{name}-", f, lambda f=f: image_mean_hooks(b, f, sign=-1.0))
            continue
        if mode == "unguided":
            m = fit(b, name, guidance=1.0)
            arms[f"{name}_base"] = (f"{name}-", None, None)
            arms[f"{name}_full"] = (f"{name}-", f, None)
            arms[f"{name}_ball"] = (f"{name}-", None, lambda f=f, m=m: bias_hooks(b, f, m["all"]["on"], state))
            arms[f"{name}_ncall"] = (f"{name}-", f, lambda f=f, m=m: bias_hooks(b, f, m["all"]["off"], state, sign=-1.0))
            continue
        top, m = rank1(f), fit(b, name)
        arms[f"{name}_base"] = (name, None, None)
        arms[f"{name}_full"] = (name, f, None)
        arms[f"{name}_rank1"] = (name, top, None)
        arms[f"{name}_b1"] = (name, None, lambda top=top, m=m: bias_hooks(b, top, m["r1"]["on"], state))
        arms[f"{name}_nc1"] = (name, top, lambda top=top, m=m: bias_hooks(b, top, m["r1"]["off"], state, sign=-1.0))
        arms[f"{name}_ball"] = (name, None, lambda f=f, m=m: bias_hooks(b, f, m["all"]["on"], state))
        arms[f"{name}_ncall"] = (name, f, lambda f=f, m=m: bias_hooks(b, f, m["all"]["off"], state, sign=-1.0))

    def draw(item: dict, name: str) -> np.ndarray:
        if name.endswith("+"):  # the same prompt with another noise seed
            name, item = name[:-1], {**item, "image_id": item["image_id"] + (FAR if mode == "stacked" else 1)}
        if mode == "stacked":
            return sample(sb, {**item, "caption": LORAS[name][1].format(item["caption"])}, ADAPTERS[UNDER].sampler, before=track)
        passes = name.endswith("~")  # the step counter runs per pass, for a bias that has a mean per pass
        pair = name.endswith("=")  # the two passes in one batch, for a mean that both share
        plain = name.endswith("-")  # without guidance
        name = name.rstrip("~=-")
        item = {**item, "caption": LORAS[name][1].format(item["caption"])}
        return guided_pair(b, item, track) if pair else guided(b, item, track, passes=passes, guidance=1.0 if plain else GUIDANCE)

    if mode == "pershared":  # the batch of two has to give the image that two separate passes give
        first = {**items[0], "caption": LORAS[names[0]][1].format(items[0]["caption"])}
        gap = float(np.abs(guided_pair(b, first).astype(int) - guided(b, first).astype(int)).mean())
        print(f"base model, two passes as one batch against two separate passes: mean pixel difference {gap:.3f}", flush=True)
        assert gap < 1.0, gap
    draw.bench = sb if mode == "stacked" else b
    root, tag = {"images": (ROOT, TAG), "unguided": (ROOT_G1, TAG_G1), "unguidedlean": (ROOT_G1, TAG_G1), "unguidedmore": (ROOT_G1M, TAG_G1M), "stacked": (ROOT_LCM, TAG_LCM)}.get(mode, (ROOT_IMG, TAG_IMG))
    run_arms(root, tag, items, arms, block, draw)
    b.install(None)  # after `stacked` the few-step adapter is still in the weights


def along(arm: np.ndarray, base: np.ndarray, full: np.ndarray, n: int = 5000, seed: int = 0) -> dict:
    """Share of the full LoRA's shift of the image embedding that an arm reproduces: per caption the
    arm's shift from the base image projected on the full LoRA's shift; ratio of sums over captions."""
    d = (full - base).astype(np.float64)
    a, w = ((arm - base) * d).sum(1), (d * d).sum(1)
    idx = np.random.default_rng(seed).integers(0, len(a), size=(n, len(a)))
    r = a[idx].sum(1) / w[idx].sum(1)
    lo, hi = np.percentile(r, [2.5, 97.5])
    return {"share": float(a.sum() / w.sum()), "lo": float(lo), "hi": float(hi)}


def consistent(arm: np.ndarray, base: np.ndarray, full: np.ndarray, n: int = 5000, seed: int = 0) -> dict:
    """Share of the full LoRA's consistent shift that an arm reproduces. For each caption the
    direction is the mean of the LoRA's shift over the other captions, so the caption's own base
    image is in neither factor twice; ratio of sums over captions."""
    d = (full - base).astype(np.float64)
    m = (d.sum(0, keepdims=True) - d) / (len(d) - 1)
    a, w = ((arm - base) * m).sum(1), (d * m).sum(1)
    idx = np.random.default_rng(seed).integers(0, len(a), size=(n, len(a)))
    r = a[idx].sum(1) / w[idx].sum(1)
    lo, hi = np.percentile(r, [2.5, 97.5])
    return {"share": float(a.sum() / w.sum()), "lo": float(lo), "hi": float(hi)}


def consistent_part(base: np.ndarray, full: np.ndarray) -> float:
    """How much of the LoRA's shift of the image embedding is the same on every caption: the squared
    size of the mean shift against the mean squared size of the shift, the first estimated without
    a caption's own shift."""
    d = (full - base).astype(np.float64)
    m = (d.sum(0, keepdims=True) - d) / (len(d) - 1)
    return float((d * m).sum() / (d * d).sum())


def gain(arm: np.ndarray, base: np.ndarray, full: np.ndarray, n: int = 5000, seed: int = 0) -> dict:
    idx = np.random.default_rng(seed).integers(0, len(arm), size=(n, len(arm)))
    r = (arm[idx].mean(1) - base[idx].mean(1)) / (full[idx].mean(1) - base[idx].mean(1))
    lo, hi = np.percentile(r, [2.5, 97.5])
    return {"share": float((arm.mean() - base.mean()) / (full.mean() - base.mean())), "lo": float(lo), "hi": float(hi)}


def table() -> None:
    from transformers import CLIPModel, CLIPProcessor

    from s7_score import CMMD_CLIP, feats

    clip = CLIPModel.from_pretrained(CMMD_CLIP).eval()
    proc = CLIPProcessor.from_pretrained(CMMD_CLIP)

    def text(phrase: str) -> np.ndarray:
        ids = proc(text=[phrase], return_tensors="pt", padding=True)
        return F.normalize(feats(clip.get_text_features(input_ids=ids["input_ids"], attention_mask=ids["attention_mask"])), dim=-1)[0].numpy()

    results = {"steps": STEPS, "guidance": GUIDANCE, "loras": {}, "few_step": {}}

    def scorer(file: str, n: int) -> dict:
        """CMMD to the photos per arm from the scorer's file, if that file is for the same captions."""
        path = config.RESULTS / "study" / file
        got = json.loads(path.read_text()) if path.exists() else {}
        return {a: r["cmmd"] for a, r in got.get("arms", {}).items() if "cmmd" in r} if got.get("n_captions") == n else {}

    def fits(files: dict) -> dict:
        """What each fit printed about itself, from the files of means that are there:
        label -> (file, keys down to the entry that holds the summary)."""
        out = {}
        for label, (file, *where) in files.items():
            if (STUDY / file).exists():
                got = torch.load(STUDY / file)
                for k in where:
                    got = got[k]
                out[label] = got["summary"]
        return out

    for name, (key, wrap, style) in LORAS.items():
        if not (FEATS / f"{TAG}_emb__{name}_ncall.npy").exists():
            continue
        n = min(len(np.load(FEATS / f"{TAG}_emb__{name}_{a}.npy")) for a in ARMS)
        load = lambda what, arm: np.load(FEATS / f"{TAG}_{what}__{name}_{arm}.npy")[:n]  # noqa: E731
        emb = {a: load("emb", a) for a in ARMS}
        t = text(style)
        score = {a: emb[a] @ t for a in ARMS}
        results["loras"][name] = rows = {
            "adapter": key, "prompt": wrap, "style": style, "captions": n,
            "lpips_base_to_full": float(load("lpips_full", "base").mean()),
            "consistent_part_of_the_shift": consistent_part(emb["base"], emb["full"]),
            "style_similarity": {"base": float(score["base"].mean()), "full": float(score["full"].mean())},
            "pick": {"base": float(load("pick", "base").mean()), "full": float(load("pick", "full").mean())},
            "fits": fits({"top_direction": (f"means_{name}.pt", "r1"), "all_ranks": (f"means_{name}.pt", "all"), "per_pass": (f"means_{name}_passes.pt",), "per_pass_from_coco": (f"means_{name}_passes_coco.pt",)}),
            "arms": {},
        }
        print(f"\n{name} ({n} captions): LPIPS base to full {rows['lpips_base_to_full']:.3f} | consistent part of the shift {100 * rows['consistent_part_of_the_shift']:.1f}% | similarity to '{style}': base {score['base'].mean():.4f}, full {score['full'].mean():.4f} | pick base {rows['pick']['base']:.2f}, full {rows['pick']['full']:.2f}", flush=True)

        cmmd = scorer("s24_specificity_quality.json", n)

        def say(a: str, r: dict, more: str, other: dict = cmmd) -> None:
            ends = [cmmd.get(f"{name}_{x}") for x in ("base", "full")]
            if None not in ends and f"{name}_{a}" in other:
                r["cmmd_move_kept"] = (other[f"{name}_{a}"] - ends[0]) / (ends[1] - ends[0])
            c, e, g = r["consistent_shift_kept"], r["embedding_shift_kept"], r["style_gain_kept"]
            away = f" | away from photos {100 * r['cmmd_move_kept']:5.1f}%" if "cmmd_move_kept" in r else ""
            print(f"  {a:6s} consistent shift kept {100 * c['share']:5.1f}% [{100 * c['lo']:.0f}, {100 * c['hi']:.0f}] | per caption {100 * e['share']:5.1f}% [{100 * e['lo']:.0f}, {100 * e['hi']:.0f}] | style gain kept {100 * g['share']:5.1f}% [{100 * g['lo']:.0f}, {100 * g['hi']:.0f}]{away} | {more}", flush=True)

        for a in ARMS[2:]:
            rows["arms"][a] = r = {"consistent_shift_kept": consistent(emb[a], emb["base"], emb["full"]), "embedding_shift_kept": along(emb[a], emb["base"], emb["full"]), "style_gain_kept": gain(score[a], score["base"], score["full"]), "lpips_full": float(load("lpips_full", a).mean()), "pick": float(load("pick", a).mean())}
            say(a, r, f"LPIPS to full {r['lpips_full']:.3f} | pick {r['pick']:.2f}")
        # The same two measures in DINOv2's embedding, where study 46 has made it for these images.
        if all((FEATS / f"{TAG}_dino__{name}_{a}.npy").exists() for a in ARMS):
            unit = lambda x: x / np.linalg.norm(x, axis=1, keepdims=True)  # noqa: E731
            k = min(n, *(len(np.load(FEATS / f"{TAG}_dino__{name}_{a}.npy", mmap_mode="r")) for a in ARMS))
            dino = {a: unit(np.load(FEATS / f"{TAG}_dino__{name}_{a}.npy")[:k].astype(np.float64)) for a in ARMS}
            rows["dino"] = {"captions": k, "consistent_part_of_the_shift": consistent_part(dino["base"], dino["full"]), "arms": {}}
            print(f"  in DINOv2's embedding ({k} captions): consistent part of the shift {100 * rows['dino']['consistent_part_of_the_shift']:.1f}%", flush=True)
            for a in ARMS[2:]:
                rows["dino"]["arms"][a] = r = {"consistent_shift_kept": consistent(dino[a], dino["base"], dino["full"]), "embedding_shift_kept": along(dino[a], dino["base"], dino["full"])}
                c, e = r["consistent_shift_kept"], r["embedding_shift_kept"]
                print(f"    {a:6s} consistent shift kept {100 * c['share']:5.1f}% [{100 * c['lo']:.0f}, {100 * c['hi']:.0f}] | per caption {100 * e['share']:5.1f}% [{100 * e['lo']:.0f}, {100 * e['hi']:.0f}]", flush=True)
        # The arms of the second folder, once they have been made and scored (their own tag).
        for a in IMG_ARMS:
            p = FEATS / f"{TAG_IMG}_emb__{name}_{a}.npy"
            if not p.exists():
                continue
            k = min(n, len(np.load(p)))
            mine = np.load(p)[:k]
            rows["arms"][a] = r = {"captions": k, "consistent_shift_kept": consistent(mine, emb["base"][:k], emb["full"][:k]), "embedding_shift_kept": along(mine, emb["base"][:k], emb["full"][:k]), "style_gain_kept": gain(mine @ t, score["base"][:k], score["full"][:k]), "pick": float(np.load(FEATS / f"{TAG_IMG}_pick__{name}_{a}.npy")[:k].mean())}
            say(a, r, f"pick {r['pick']:.2f} ({k} captions)", scorer("s24_specificity_more_quality.json", n) if k == n else {})

    # The split in the two settings with one pass per step, each against its own base model and
    # full LoRA: without guidance (modes `unguided`, `unguidedlean`, `unguidedmore`), and on top of
    # the few-step adapter at 4 steps (mode `stacked`, where the base model is that adapter alone).
    # A name has the arms that its run made.
    settings = (
        ("unguided", "without guidance", TAG_G1, (*ARMS_G1, *LEAN_ARMS), "s24_specificity_unguided_quality.json", STEPS),
        ("stacked", f"on {UNDER} at {FEW_STEPS} steps", TAG_LCM, LCM_ARMS, "s24_specificity_stacked_quality.json", FEW_STEPS),
    )
    for (group, title, tag, order, file, steps), (name, (key, wrap, style)) in ((g, x) for g in settings for x in LORAS.items()):
        here = [a for a in order if (FEATS / f"{tag}_emb__{name}_{a}.npy").exists()]
        if here[:2] != ["base", "full"] or len(here) < 3:
            continue
        n = min(len(np.load(FEATS / f"{tag}_emb__{name}_{a}.npy")) for a in here)
        load = lambda what, arm: np.load(FEATS / f"{tag}_{what}__{name}_{arm}.npy")[:n]  # noqa: E731
        emb = {a: load("emb", a) for a in here}
        t = text(style)
        score = {a: emb[a] @ t for a in here}
        cmmd = scorer(file, n)
        read = {"development_prompts": (f"means_{name}_g1.pt", "all"), "coco_captions": (f"means_{name}_g1_coco.pt", "all")} if group == "unguided" else {"coco_captions": (f"means_{name}_on_{UNDER}.pt",)}
        results.setdefault(group, {})[name] = rows = {
            "adapter": key, "strength": STRENGTH.get(name, 1.0), "captions": n, "steps": steps, "guidance": 1.0,
            "lpips_base_to_full": float(load("lpips_full", "base").mean()),
            "consistent_part_of_the_shift": consistent_part(emb["base"], emb["full"]),
            "style_similarity": {"base": float(score["base"].mean()), "full": float(score["full"].mean())},
            "pick": {"base": float(load("pick", "base").mean()), "full": float(load("pick", "full").mean())},
            "fits": fits(read),
            "arms": {},
        }
        if group == "stacked":
            rows["under"] = UNDER
        print(f"\n{name} {title} ({n} captions): LPIPS base to full {rows['lpips_base_to_full']:.3f} | consistent part of the shift {100 * rows['consistent_part_of_the_shift']:.1f}% | similarity to '{style}': base {score['base'].mean():.4f}, full {score['full'].mean():.4f} | pick base {rows['pick']['base']:.2f}, full {rows['pick']['full']:.2f}", flush=True)

        def say_plain(a: str, r: dict, more: str, other: dict) -> None:
            ends = [cmmd.get(f"{name}_{x}") for x in ("base", "full")]
            if None not in ends and f"{name}_{a}" in other:
                r["cmmd_move_kept"] = (other[f"{name}_{a}"] - ends[0]) / (ends[1] - ends[0])
            c, e, g = r["consistent_shift_kept"], r["embedding_shift_kept"], r["style_gain_kept"]
            away = f" | away from photos {100 * r['cmmd_move_kept']:5.1f}%" if "cmmd_move_kept" in r else ""
            print(f"  {a:6s} consistent shift kept {100 * c['share']:5.1f}% [{100 * c['lo']:.0f}, {100 * c['hi']:.0f}] | per caption {100 * e['share']:5.1f}% [{100 * e['lo']:.0f}, {100 * e['hi']:.0f}] | style gain kept {100 * g['share']:5.1f}% [{100 * g['lo']:.0f}, {100 * g['hi']:.0f}]{away} | {more}", flush=True)

        for a in here[2:]:
            rows["arms"][a] = r = {"consistent_shift_kept": consistent(emb[a], emb["base"], emb["full"]), "embedding_shift_kept": along(emb[a], emb["base"], emb["full"]), "style_gain_kept": gain(score[a], score["base"], score["full"]), "lpips_full": float(load("lpips_full", a).mean()), "pick": float(load("pick", a).mean())}
            say_plain(a, r, f"LPIPS to full {r['lpips_full']:.3f} | pick {r['pick']:.2f}", cmmd)
        # The arms of the second folder without guidance, once they have been made and scored.
        for a in G1M_ARMS if group == "unguided" else ():
            p = FEATS / f"{TAG_G1M}_emb__{name}_{a}.npy"
            if a in rows["arms"] or not p.exists():
                continue
            k = min(n, len(np.load(p)))
            mine = np.load(p)[:k]
            rows["arms"][a] = r = {"captions": k, "consistent_shift_kept": consistent(mine, emb["base"][:k], emb["full"][:k]), "embedding_shift_kept": along(mine, emb["base"][:k], emb["full"][:k]), "style_gain_kept": gain(mine @ t, score["base"][:k], score["full"][:k]), "pick": float(np.load(FEATS / f"{TAG_G1M}_pick__{name}_{a}.npy")[:k].mean())}
            say_plain(a, r, f"pick {r['pick']:.2f} ({k} captions)", scorer("s24_specificity_unguided_more_quality.json", n) if k == n else {})

    # The same embedding measure for the few-step adapters (4 steps, no guidance), from the features
    # of the runs that made each arm. Every run is read on its own captions.
    for h in HOSTS:
        rows = {}
        for tag, arms in FEW_STEP.items():
            ends = {"base": FEATS / f"{tag}_emb__none_{ADAPTERS[h].sampler}.npy", "full": FEATS / f"{tag}_emb__{h}_full.npy"}
            need = {a: FEATS / f"{tag}_emb__{h}_{a}.npy" for a in arms}
            need = {a: p for a, p in need.items() if p.exists()}
            if not need or not all(p.exists() for p in ends.values()):
                continue
            n = min(len(np.load(p)) for p in [*need.values(), *ends.values()])
            e0, e1 = (np.load(ends[k])[:n] for k in ("base", "full"))
            rows[tag] = {"captions": n, "consistent_part_of_the_shift": consistent_part(e0, e1), "arms": {a: {"consistent_shift_kept": consistent(np.load(p)[:n], e0, e1), "embedding_shift_kept": along(np.load(p)[:n], e0, e1)} for a, p in need.items()}}
            print(f"{h:7s} {tag:13s} ({n} captions, 4 steps; consistent part {100 * rows[tag]['consistent_part_of_the_shift']:.0f}%), consistent shift kept (per caption): " + " | ".join(f"{a} {100 * r['consistent_shift_kept']['share']:.0f}% [{100 * r['consistent_shift_kept']['lo']:.0f}, {100 * r['consistent_shift_kept']['hi']:.0f}] ({100 * r['embedding_shift_kept']['share']:.0f}%)" for a, r in rows[tag]["arms"].items()), flush=True)
        if rows:
            results["few_step"][h] = rows
    RESULT.write_text(json.dumps(results, indent=1))


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "table"
    names = sys.argv[sys.argv.index("--loras") + 1].split(",") if "--loras" in sys.argv else ["pixel", "moneta"]
    if mode in ("table", "spreadtable"):
        table() if mode == "table" else spread_table()
        return
    unknown = [n for n in names if n not in LORAS]
    assert not unknown, f"no LoRA named {unknown} among {sorted(LORAS)} (one that study 51 trains is there once its note is)"
    # The scorer takes the part of an arm's name before the first underscore as its LoRA, so `my_dog_ball` would be read as an arm of `my`.
    assert not [n for n in names if "_" in n], f"a LoRA's name cannot have an underscore: {names}"
    with device_lock():
        if mode == "fit":
            b = bench()
            for name in names:
                fit(b, name)
        elif mode == "spread":
            rest = [a for a in sys.argv[2:] if a.isdigit()]
            spread(bench(), int(rest[0]) if rest else 16, names)
            spread_table()
        else:
            rest = [a for a in sys.argv[2:] if a.isdigit()]
            assert mode in ("images", "perimage", "perpass", "pershared", "percoco", "unguided", "unguidedlean", "unguidedmore", "stacked"), mode
            images(int(rest[0]) if rest else 50, int(rest[1]) if len(rest) > 1 else 50, names, mode=mode)


if __name__ == "__main__":
    main()
