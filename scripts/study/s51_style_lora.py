"""Study 51: a style LoRA with LCM-LoRA's shape (plan 1.5).

The public style LoRAs of study 24 differ from the few-step adapters in two ways at once: in what
they were trained for, and in where they sit (192 layers at rank 32 or less, against 278 layers
at rank 64). If a style LoRA is less of a bias than a few-step adapter, is that the style, or the
layers it has? Here a style LoRA is trained on exactly the 278 layers LCM-LoRA changes, at rank
64, with the usual denoising loss.

Its pictures are, unless others are given, made by the base model with the pixel-art LoRA of
study 24 (25 steps, guidance 7.5, the trigger words in the prompt) for COCO captions from item
10,000 on. The new LoRA is trained on them with the plain caption, so it carries the style without
a trigger. With S51_IMAGES=<folder> it is trained on pictures of one's own instead: the folder
holds captions.jsonl, one line per picture, {"file": "name.png", "prompt": "..."}; S51_WHAT then
says in a few words what the style is (study 24 scores the similarity to that description).

The plan's panel also has one or two subject LoRAs, and the public ones sit on other layers and
ranks again. So a subject is trained here in the same way, from a handful of photos, and the
script keeps several LoRAs apart, each under a name:

    S51_NAME    the name, small letters and digits (default `style`). The LoRA's files carry it:
                runs/study/factors_<name>_trained.pt, the note beside it, results/study/s51_<name>_lora.json.
    S51_IMAGES  the folder of its pictures, as above. S51_TRAIN is the most that are taken, so a
                small folder is used whole. A picture is resized to 512 by 512 without a flip;
                one that is not square is first cut to a square around its centre, and refused
                if its sides differ by more than 2% (the cut would take away part of the subject).
    S51_WRAP    how study 24 is to write a caption for this LoRA: the words its pictures were
                captioned with, around {} (`a photo of sks dog, {}`; default `{}`, no trigger words).
    S51_WHAT    what the LoRA adds, in a few words (`a dog`).

    python scripts/study/s51_style_lora.py train
        Writes runs/study/factors_style_trained.pt, in the form of the public adapters, and a
        note of what it was trained on beside it. Study 24 then knows the LoRA as `trained`,
        and one with another name as `trained-<name>`:
    python scripts/study/s24_specificity.py fit --loras trained        # and its other modes
    python scripts/study/s51_style_lora.py profile
        Weights only: how much of the trained LoRA is its top direction, and its agreement with
        the LoRA that made its pictures, with the few-step adapters and with what those share.

S51_TRAIN pictures (1,000), S51_UPDATES updates (2,000) of S51_BATCH pictures (8), learning rate
1e-4 (not searched). A subject needs far fewer updates than a style: the queue's job takes 500
updates of 4 photos. The DreamBooth LoRA example of the diffusers library also takes 500 updates
at this learning rate, with one photo in each. WSP_SMOKE=1 is a quick pass (4 pictures, 2
updates) with files of its own.
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from adapters import factorize, load_factors  # noqa: E402

from wspd import config  # noqa: E402

STUDY = config.RUNS / "study"
SMOKE = "_smoke" if os.environ.get("WSP_SMOKE") else ""
NAME = os.environ.get("S51_NAME", "style")
# The scorer takes the part of an arm's name before the first underscore as its LoRA, so a name has none.
assert re.fullmatch(r"[a-z0-9]+", NAME), f"S51_NAME={NAME!r}: small letters and digits only (it becomes part of file names and of study 24's arm names)"
KEY = f"{NAME}_trained{SMOKE}"  # the name of its cache: adapters.load_factors reads it under this key
STORED, NOTE = STUDY / f"factors_{KEY}.pt", STUDY / f"factors_{KEY}.json"
RESULT = (STUDY if SMOKE else config.RESULTS / "study") / f"s51_{NAME}_lora{SMOKE}.json"
FIRST = int(os.environ.get("S51_FIRST", 10_000))
N_TRAIN = 4 if SMOKE else int(os.environ.get("S51_TRAIN", 1000))
UPDATES = 2 if SMOKE else int(os.environ.get("S51_UPDATES", 2000))
BATCH = 2 if SMOKE else int(os.environ.get("S51_BATCH", 8))
LR, CLIP, RANK = 1e-4, 1.0, 64
SQUARE = 1.02  # the longer side of a picture of S51_IMAGES over its shorter one, at most: a few rows of pixels may be cut away, a part of the subject may not
TEACHER = "pixel"  # study 24's name of the LoRA that makes the pictures
OWN = os.environ.get("S51_IMAGES")
WRAP = os.environ.get("S51_WRAP", "{}")
# Without the place for the caption every image of study 24 would have the same prompt: found here, not after the training.
assert "{}" in WRAP and WRAP.format("x"), f"S51_WRAP={WRAP!r}: the caption goes where {{}} stands"


def train(b, latents: list, conds: list, alphas: torch.Tensor, layers: list) -> dict:
    """A rank-64 LoRA on `layers`, trained to predict the noise added to the pictures' latents."""
    from s35_same_recipe import lora_hooks  # here: that study loads more than the profile needs

    device = b.device
    mods = {n: b.unet.get_submodule(n) for n in layers}
    gen = torch.Generator().manual_seed(0)
    down = {}
    for n in layers:  # the usual LoRA start, as in study 35: down uniform within 1 / sqrt(fan-in), up zero
        d = torch.empty(RANK, *mods[n].weight.shape[1:])
        down[n] = ((torch.rand(d.shape, generator=gen) * 2 - 1) / math.sqrt(d[0].numel())).to(device).requires_grad_(True)
    up = {n: torch.zeros(mods[n].weight.shape[0], RANK, device=device, requires_grad=True) for n in layers}
    params = [*down.values(), *up.values()]
    handles = lora_hooks(b, down, up, False)
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    rng = np.random.default_rng(0)
    curve, t0 = [], time.time()
    try:
        for update in range(UPDATES):
            opt.zero_grad()
            total = 0.0
            for _ in range(BATCH):
                i, t, seed = int(rng.integers(0, len(latents))), int(rng.integers(0, len(alphas))), int(rng.integers(0, 2**31 - 1))
                x, a = latents[i].to(device), alphas[t]
                noise = torch.randn(x.shape, generator=torch.Generator().manual_seed(seed)).to(device)
                z = a.sqrt() * x + (1 - a).sqrt() * noise
                with torch.enable_grad():
                    loss = (b.unet(z, t, encoder_hidden_states=conds[i].to(device)).sample - noise).pow(2).mean() / BATCH
                    loss.backward()  # gradients add up over the batch
                total += float(loss)
            torch.nn.utils.clip_grad_norm_(params, CLIP)
            opt.step()
            curve.append(total)
            assert math.isfinite(total), f"the loss is not finite at update {update}"
            if (update + 1) % 50 == 0 or update + 1 == UPDATES:
                print(f"update {update + 1:5d}/{UPDATES} | loss {np.mean(curve[-50:]):.5f} | {time.time() - t0:6.0f} s", flush=True)
    finally:
        for h in handles:
            h.remove()
    return {"stored": {n: factorize(up[n].detach().cpu(), down[n].detach().cpu(), 1.0) for n in layers}, "curve": curve, "seconds": time.time() - t0}


def encode(b, picture: np.ndarray) -> torch.Tensor:
    x = torch.from_numpy(picture).float().div(127.5).sub(1).permute(2, 0, 1)[None]
    return (b.vae.encode(x.to(b.device)).latent_dist.mode() * b.vae.config.scaling_factor).cpu()


def square(width: int, height: int, name: str) -> tuple:
    """The box that cuts a picture to a square around its centre: the whole of a square picture,
    a few rows or columns less of one that is nearly square. Any other is refused, since the cut
    would take away a part that nobody chose. The queue's fetch.py asks this too when it writes a
    subject's folder, so that a job does not start on a picture that stops it."""
    side = min(width, height)
    assert max(width, height) <= SQUARE * side, f"{name} is {width} by {height}: a picture is cut to a square around its centre and resized to 512 by 512, and the sides of this one differ by more than {SQUARE - 1:.0%}. Crop it by hand first"
    left, top = (width - side) // 2, (height - side) // 2
    return left, top, left + side, top + side


def pictures(b) -> tuple:
    """Latents and captions of the LoRA's pictures, and a note of where they came from."""
    if OWN:
        from PIL import Image, ImageOps

        rows = [json.loads(line) for line in (Path(OWN) / "captions.jsonl").read_text().splitlines() if line.strip()][:N_TRAIN]
        assert rows, f"{OWN}/captions.jsonl lists no picture"
        latents = []
        for r in rows:
            # A camera keeps a photo taken on its side as it lay, with a tag that says which way is up.
            im = ImageOps.exif_transpose(Image.open(Path(OWN) / r["file"])).convert("RGB")
            im = im.crop(square(im.width, im.height, r["file"]))
            latents.append(encode(b, np.array(im.resize((512, 512), Image.LANCZOS))))
        return latents, [r["prompt"] for r in rows], {"pictures": str(OWN), "what": os.environ.get("S51_WHAT", "the style of the pictures")}
    import s24_specificity as S24
    from s7_quality import coco_items

    items, wrap = coco_items(FIRST + N_TRAIN)[FIRST:], S24.LORAS[TEACHER][1]
    file = STUDY / f"style_latents_{TEACHER}_{FIRST}_{N_TRAIN}.pt"  # study 49 writes the same file for the same photos
    if not file.exists():
        b.install(S24.factors(TEACHER))
        made = [encode(b, S24.guided(b, {**it, "caption": wrap.format(it["caption"])})) for it in items]
        b.install(None)
        torch.save(made, file)
    return torch.load(file), [it["caption"] for it in items], {"pictures": f"the base model with study 24's LoRA `{TEACHER}`, captions from item {FIRST}", "what": S24.LORAS[TEACHER][2], "teacher": TEACHER}


def train_all() -> None:
    from diffusers import DDIMScheduler

    from s14_gradient import model

    if STORED.exists():
        print("already trained", flush=True)
        return
    b = model()
    b.unet.requires_grad_(False)
    if not torch.cuda.is_available():
        # A backward pass through all 278 layers keeps more than the 11 GB the laptop's GPU is capped
        # at. With checkpointing each block is run again on the way back: the same gradients for more time.
        b.unet.enable_gradient_checkpointing()
    latents, captions, note = pictures(b)
    conds = [b.encode(c).cpu() for c in captions]
    alphas = DDIMScheduler.from_config(b.sched_cfg).alphas_cumprod.to(b.device)
    got = train(b, latents, conds, alphas, sorted(load_factors("lcm")))
    every = max(1, UPDATES // 40)
    note = {**note, "wrap": WRAP, "rank": RANK, "layers": len(got["stored"]), "pictures_used": len(latents), "updates": UPDATES, "batch": BATCH, "learning_rate": LR}
    # The note first: study 24 finds a trained LoRA by its note, and a run that stops between the two files trains again.
    # Each file appears whole: study 24 reads every note when it starts, and it may start in the other lane at any time.
    part = NOTE.with_name(f"{NOTE.name}.part{os.getpid()}")
    part.write_text(json.dumps(note, indent=1))
    os.replace(part, NOTE)
    part = STORED.with_name(f"{STORED.name}.part{os.getpid()}")
    torch.save(got["stored"], part)
    os.replace(part, STORED)
    results = {"training": {**note, "seconds": got["seconds"], "loss_first": float(np.mean(got["curve"][:every])), "loss_last": float(np.mean(got["curve"][-every:])), "loss_curve": [float(np.mean(got["curve"][i : i + every])) for i in range(0, UPDATES, every)]}}
    RESULT.write_text(json.dumps(results, indent=1))
    print(f"done | loss {results['training']['loss_first']:.5f} -> {results['training']['loss_last']:.5f} | {got['seconds']:6.0f} s", flush=True)


def profile() -> None:
    from s1_weights import compare
    from s1_weights import profile as describe
    from s2_function import HOSTS, consensus

    f, note = torch.load(STORED), json.loads(NOTE.read_text())
    hosts = {h: load_factors(h) for h in HOSTS}
    others = {**hosts, "shared direction": consensus([hosts[h] for h in HOSTS], hosts["lcm"])}
    if note.get("teacher"):  # from the note, not from the environment: the profile of any name needs its name only
        import s24_specificity as S24

        others = {f"its teacher ({note['teacher']})": S24.factors(note["teacher"]), **others}
    p = describe(f)
    results = json.loads(RESULT.read_text()) if RESULT.exists() else {}
    results["weights"] = r = {"layers": p["layers"], "rank": p["rank"], "top1_energy_share": p["top1_energy_share"], "top1_share_median_layer": p["top1_share_median_layer"], "with": {}}
    print(f"trained LoRA `{NAME}` ({note['what']}): {p['layers']} layers, rank {p['rank']} | top direction holds {100 * p['top1_energy_share']:.0f}% of the energy (median layer {100 * p['top1_share_median_layer']:.0f}%)", flush=True)
    for name, g in others.items():
        c = compare(f, g)
        r["with"][name] = {k: c[k] for k in ("layers", "out_cos_weighted", "mismatched_out_cos_weighted", "random_out_cos", "delta_cos_global", "same_sign_share")}
        print(f"  with {name:22s} top output directions {c['out_cos_weighted']:.3f} (mismatched {c['mismatched_out_cos_weighted']:.3f}) | whole changes {c['delta_cos_global']:+.3f} | {c['layers']} layers", flush=True)
    RESULT.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "profile"
    if mode == "profile":
        profile()
    else:
        from wspd.store import device_lock

        assert mode == "train", mode
        with device_lock():
            train_all()
