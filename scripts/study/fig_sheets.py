"""Image sheets for studies 16 to 18, 20, 22 and later, from the images those studies wrote under runs/study/.

    python scripts/study/fig_sheets.py [s22 s23 ...]           # every sheet, or the named studies' only
    WSP_RUNS_DIR=runs/pod python scripts/study/fig_sheets.py   # from the images copied back from the GPU run
"""
from __future__ import annotations

import sys

import numpy as np
from PIL import Image

from wspd import config

STUDY = config.RUNS / "study"
OUT = config.RESULTS / "study"
SIZE = 144


def tile(root, arm: str | None, index: int) -> np.ndarray:
    """One image of an arm, or a white square where the row names no arm."""
    if arm is None:
        return np.full((SIZE, SIZE, 3), 255, np.uint8)
    return np.asarray(Image.open(root / arm / f"{index:05d}.png").convert("RGB").resize((SIZE, SIZE), Image.LANCZOS))


def sheet(root, rows: list[list[str | None]], captions: list[int], path, across: bool = True) -> None:
    """One block per caption, side by side or (across=False) one under the other. Each row of a block
    lists the arms shown left to right; None leaves a place empty."""
    blocks = [np.concatenate([np.concatenate([tile(root, arm, index) for arm in row], 1) for row in rows], 0) for index in captions]
    gap = np.full((blocks[0].shape[0], 8, 3) if across else (8, blocks[0].shape[1], 3), 255, np.uint8)
    parts = [x for block in blocks for x in (block, gap)][:-1]
    Image.fromarray(np.concatenate(parts, 1 if across else 0)).save(path, quality=88)
    print(path)


def later(want) -> None:
    """Studies 22 and later. Their folders keep the first six images of each arm; study 7's arms are
    links, or are read from study 7's own folder (../quality)."""
    samplers = {"lcm": "lcm", "tcd": "tcd", "pcm": "ddim", "hyper4": "ddim", "flash": "lcm"}
    if want("s22", "quality_necessity"):
        rows = [[f"none_{s}", f"{h}_full", f"{h}_b64", f"{h}_nc64", f"{h}_bloo", f"{h}_flip2"] for h, s in samplers.items()]
        sheet(STUDY / "quality_necessity", rows, [0, 3], OUT / "s22_necessity.jpg")
    if want("s23", "quality_solvers"):
        rows = [["unipc_s4_g1", "unipc_s4_g5", "dpm_s8_g7.5", "ref_base25", "../quality/lcm_full", "../quality/hyper4_full"]]
        sheet(STUDY / "quality_solvers", rows, [0, 3, 5], OUT / "s23_solvers.jpg", across=False)
    if want("s36", "quality_yoso"):
        rows = [["none_lcm" if k == "yoso4" else f"{k}_none", f"{k}_full", f"{k}_rank1", f"{k}_b64", f"{k}_nc64"] for k in ("yoso2g", "yoso4")]
        sheet(STUDY / "quality_yoso", rows, [0, 3], OUT / "s36_yoso.jpg")
    if want("s40", "quality_captionmeans"):
        # The two per-image arms are shown once study 40 has made them.
        per_image = (STUDY / "quality_perimage" / "flash_nc64i" / "00003.png").exists()
        rows = [
            [f"none_{s}", f"{h}_full", f"{h}_b64c", f"../quality_necessity500/{h}_nc64s", f"{h}_nc64c"] + ([f"../quality_perimage/{h}_b64i", f"../quality_perimage/{h}_nc64i"] if per_image else [])
            for h, s in samplers.items()
        ]
        sheet(STUDY / "quality_captionmeans", rows, [0, 3], OUT / "s40_caption_means.jpg")
    if want("s24", "quality_specific"):
        # Base model and full LoRA, then pairs: a mean alone and the LoRA without it. One fixed mean
        # shared by the two passes of guidance; one fixed mean per pass, read from the development
        # prompts and read from COCO captions; a mean per image that the passes share; a mean per
        # image and pass. The pairs of the second folder are shown once made.
        more = [a for a in ("ballp", "ncallp", "ballpc", "ncallpc", "ballis", "ncallis", "balli", "ncalli") if (STUDY / "quality_specificimg" / f"moneta_{a}" / "00003.png").exists()]
        rows = [[f"{k}_{a}" for a in ("base", "full", "ball", "ncall")] + [f"../quality_specificimg/{k}_{a}" for a in more] for k in ("pixel", "moneta")]
        sheet(STUDY / "quality_specific", rows, [0, 3], OUT / "s24_specificity.jpg", across=False)
    if want("s24", "quality_specificg1"):
        # The same without guidance: base model and full LoRA, then the fixed bias alone and the LoRA
        # without it, with the means read from the development prompts and from COCO captions, and
        # the mean per image alone and the LoRA without it. The last two pairs are shown once made.
        # A third LoRA gets a row once it has been run; a pair it does not have stays empty.
        made = lambda k, a: (STUDY / "quality_specificg1more" / f"{k}_{a}" / "00003.png").exists()  # noqa: E731
        names = [k for k in ("pixel", "moneta", "monetb") if (STUDY / "quality_specificg1" / f"{k}_ncall" / "00003.png").exists()]
        more = [a for a in ("ballc", "ncallc", "balli", "ncalli") if made("moneta", a)]
        rows = [[f"{k}_{a}" for a in ("base", "full", "ball", "ncall")] + [f"../quality_specificg1more/{k}_{a}" if made(k, a) else None for a in more] for k in names]
        sheet(STUDY / "quality_specificg1", rows, [0, 3], OUT / "s24_unguided.jpg", across=False)
    if want("s24", "quality_specificlcm"):
        # The style LoRAs on top of LCM-LoRA at 4 steps without guidance: LCM-LoRA alone, both LoRAs,
        # then the style LoRA's bias alone and the style LoRA without it, and its mean per image
        # alone and the style LoRA without that.
        names = [k for k in ("pixel", "moneta", "monetb") if (STUDY / "quality_specificlcm" / f"{k}_ncalli" / "00003.png").exists()]
        if names:
            rows = [[f"{k}_{a}" for a in ("base", "full", "ballc", "ncallc", "balli", "ncalli")] for k in names]
            sheet(STUDY / "quality_specificlcm", rows, [0, 3], OUT / "s24_stacked.jpg", across=False)
    if want("s33", "quality_sdxlnec"):
        rows = [[f"none_{s}", f"{h}_full", f"{h}_b64", f"{h}_nc64", f"{h}_bloo"] for h, s in (("lcm", "lcm"), ("tcd", "tcd"), ("hyper4", "ddim"), ("dmd2", "lcm"))]
        sheet(STUDY / "quality_sdxlnec", rows, [0, 3], OUT / "s33_sdxl_necessity.jpg")


def main() -> None:
    captions = [0, 3]
    want = lambda study, folder: (not sys.argv[1:] or study in sys.argv[1:]) and (STUDY / folder).exists()  # noqa: E731
    later(want)
    if want("s16", "quality_steps"):
        other = {1: 8, 2: 8, 4: 1, 8: 1}  # the step count whose strength is borrowed in the last-but-one column
        rows = [[f"hyper{k}_{a}" for a in ("none", "full", "rank1", "shared", "profile", f"str{other[k]}", "rand")] for k in (1, 2, 4, 8)]
        sheet(STUDY / "quality_steps", rows, captions, OUT / "s16_steps.jpg")
    if want("s17", "quality_kinds"):
        rows = [["none_lcm", "flash_full", "flash_rank1", "flash_const", "flash_const_values", "flash_const2_values", "flash_const2", "flash_posavg", "flash_posrec"]]
        sheet(STUDY / "quality_kinds", rows, [0, 3, 5], OUT / "s17_flash.jpg", across=False)
    for tag in ("ds8", "rv51", "cf25"):
        root = STUDY / f"quality_ft_{tag}"
        if want("s18", f"quality_ft_{tag}"):
            rows = [[f"none_{s}", f"{h}_full", f"{h}_rank1", f"{h}_const", f"{h}_loo"] for h, s in (("lcm", "lcm"), ("tcd", "tcd"), ("hyper4", "ddim"))]
            rows.append(["ref_base25", "base4_guided", "none_ddim", "trained_strength", "trained_gradient"])
            sheet(root, rows, captions, OUT / f"s18_finetune_{tag}.jpg")
    for model, hosts in (("sd3", ("hyper4", "pcm4", "flash")), ("flux", ("hyper8", "turbo", "tdd"))):
        root = STUDY / f"quality_{model}"
        if want("s20", f"quality_{model}"):
            rows = [[f"{h}_{a}" for a in ("none", "full", "rank1", "const_step", "const")] for h in hosts]
            sheet(root, rows + [["ref_base", None, None, None, None]], captions, OUT / f"s20_{model}.jpg")


if __name__ == "__main__":
    main()
