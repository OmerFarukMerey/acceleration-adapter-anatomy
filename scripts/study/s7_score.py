"""Scores the images written by s7_quality.py.

Per arm, on the captions that every arm has finished:
  clip        CLIP ViT-B/32 image-text similarity (prompt alignment)
  pick        PickScore v1 (learned human preference; higher is better)
  cmmd        CLIP-MMD to the real COCO images of the same captions (lower is better)
  cmmd_ref    CLIP-MMD to the 25-step base-model images
  fid, kid    clean-fid against the real COCO images (lower is better; biased at this sample size,
              so only differences between arms mean anything)
  lpips_full  LPIPS to the same adapter's full version on the same seed
Differences in clip and pick against the adapter's full version come with paired bootstrap intervals.

    python scripts/study/s7_score.py [--no-fid] [--trained] [--long] [--sdxl] [--ablation] [--transfer] [--steps] [--steptransfer] [--kinds] [--sd3] [--flux] [--necessity] [--solvers] [--specific] [--stepcounts] [--ft_<model>] [--sdxlft_<model>]
    python scripts/study/s7_score.py --seed K      # the images of s7_quality.py --seed K, into s7_scale_seed<K>.json
    python scripts/study/s7_score.py --no-fid --necessity --pruned
        --pruned is for a folder whose scored images were deleted to save disk: the number of captions is
        then taken from the highest image number of each arm, and only images without cached features are read.
    python scripts/study/s7_score.py --no-fid --nonphoto
        A tag of PROMPTS below: the images were made from a file of prompts (s7_quality.py --prompts),
        which have no photos. There is then no photo arm, no distance to photos and no FID.
    python scripts/study/s7_score.py --seed K --only 'lcm_*,tcd_*'
        Computes and caches the per-image features of the matching arms and stops. Several such runs can
        share a CUDA GPU; run --only real first, then the arms, then the command without --only for the table.
"""
from __future__ import annotations

import json
import os
import sys
from fnmatch import fnmatch
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import evaluation_cache as cache  # noqa: E402
from s7_quality import CAPTIONS, ROOT, coco_items, prompt_items, seed_root  # noqa: E402

from wspd import config  # noqa: E402
from wspd.metrics import Evaluator, paired_bootstrap  # noqa: E402
from wspd.model import best_device  # noqa: E402
from wspd.store import device_lock  # noqa: E402

REAL = CAPTIONS.parent.parent / "val2014"
FEATS = ROOT.parent / "quality_features"
OTHER = {
    "sdxl": "s11_sdxl_quality.json", "ablation": "s12_ablation_quality.json", "transfer": "s13_transfer_quality.json",
    "steps": "s16_steps_quality.json", "kinds": "s17_layer_types_quality.json",
    "long": "s10_long_quality.json", "steptransfer": "s19_steps_transfer_quality.json",
    "sd3": "s20_sd3_quality.json", "sd3t5": "s20_sd3t5_quality.json", "sd35": "s20_sd35_quality.json", "flux": "s20_flux_quality.json",
    "necessity": "s22_necessity_quality.json", "necessity500": "s22_necessity500_quality.json", "necessityseed1": "s22_necessity_seed1_quality.json", "solvers": "s23_solvers_quality.json", "solvers500": "s23_solvers500_quality.json",
    "specificmatched": "s24_matched_quality.json",
    "specific": "s24_specificity_quality.json", "specificimg": "s24_specificity_more_quality.json", "specificg1": "s24_specificity_unguided_quality.json", "specificg1more": "s24_specificity_unguided_more_quality.json", "specificlcm": "s24_specificity_stacked_quality.json", "stepcounts": "s25_step_counts_quality.json",
    "nonphoto": "s45_nonphoto_quality.json", "lcd": "s50_consistency_training_quality.json",
    "basesamplers": "s53_base_samplers_quality.json", "basesamplers500": "s53_base_samplers500_quality.json", "tonenull": "s54_tone_null_quality.json", "guidancetime": "s55_guidance_time_quality.json",
    "biasgeometry": "s56_bias_geometry_quality.json", "resample": "s57_resample_quality.json", "resamplestyle": "s57_resample_style_quality.json", "sd3split": "s20_sd3split_quality.json",
    "sdxlfull": "s60_full_students_quality.json", "ftbiasds8": "s62_bias_transfer_ds8_quality.json", "ftbiascf25": "s62_bias_transfer_cf25_quality.json",
    "factorial": "s28_factorial_quality.json", "manysteps": "s30_many_steps_quality.json", "dose": "s32_dose_quality.json", "sdxlnec": "s33_sdxl_necessity_quality.json", "sdxlimg": "s33_sdxl_per_image_quality.json", "fitted": "s34_fitted_quality.json", "samerecipe": "s35_same_recipe_quality.json", "yoso": "s36_yoso_quality.json", "blockshift": "s37_block_shift_quality.json", "guided": "s39_with_guidance_quality.json", "guidedout": "s44_guidance_outside_quality.json", "heldout": "s45_heldout_quality.json", "heldouts1": "s45_heldout_seed1_quality.json", "captionmeans": "s40_caption_means_quality.json", "perimage": "s40_per_image_quality.json", "specificsmoke": "s24_specificity_smoke_quality.json", "factorialsmoke": "s28_factorial_smoke_quality.json",
}
# Tags whose images are of captions from this item of the fixed order on (study 45's held-out captions).
FIRST = {"heldout": 5_000, "heldouts1": 5_000}
# Tags whose images are of the prompts of a file (one JSON object per line) instead of COCO captions.
PROMPTS = {"nonphoto": ROOT.parent / "prompts" / "nonphoto.jsonl"}
# --ft_<model> scores study 18's arms on that model and --sdxlft_<model> study 11's on a fine-tune of SDXL.
BY_MODEL = {"ft_": "s18_finetune_{}_quality.json", "sdxlft_": "s11_sdxl_{}_quality.json"}
PICK, PICK_PROCESSOR, CMMD_CLIP = "yuvalkirstain/PickScore_v1", "laion/CLIP-ViT-H-14-laion2B-s32B-b79K", "openai/clip-vit-large-patch14-336"


def captions_of(tag: str | None, n: int | None) -> tuple[list[dict], bool]:
    """The captions that the images of a tag were made from (the first n), and whether they come with photos."""
    if tag in PROMPTS:
        return prompt_items(PROMPTS[tag], n), False
    if tag in FIRST and (os.environ.get("WSP_HELDOUT") != "1" or n is None or not 0 < n <= 5000):
        raise SystemExit("held-out scoring needs WSP_HELDOUT=1 and 1–5,000 captions")
    first = FIRST.get(tag, 0)
    return coco_items(first + n)[first:], True


def real_image(item: dict) -> Image.Image:
    """The COCO photo, center-cropped to a square and resized to 512."""
    im = Image.open(REAL / item["file_name"]).convert("RGB")
    side = min(im.size)
    left, top = (im.width - side) // 2, (im.height - side) // 2
    return im.crop((left, top, left + side, top + side)).resize((512, 512), Image.BICUBIC)


def cached(name: str, arm: str, n: int, compute) -> np.ndarray:
    """Per-image features, stored so that a later run with more images only computes the new ones."""
    path = FEATS / f"{name}__{arm}.npy"
    have = np.load(path) if path.exists() else None
    if have is not None and len(have) >= n:
        return have[:n]
    start = 0 if have is None else len(have)
    new = compute(start, n)
    out = new if have is None else np.concatenate([have, new])
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(f".part{os.getpid()}")
    with part.open("wb") as f:
        np.save(f, out)
    os.replace(part, path)
    return out


def feats(x) -> torch.Tensor:
    """Newer transformers return an output object from get_*_features; the projected features are its pooler_output."""
    return x if torch.is_tensor(x) else x.pooler_output


def pick_scorer(device, revision=None, processor_revision=None):
    """PickScore v1 as a function of a list of images and their prompts."""
    from transformers import AutoModel, AutoProcessor

    model = AutoModel.from_pretrained(PICK, revision=revision).to(device).eval()
    proc = AutoProcessor.from_pretrained(PICK_PROCESSOR, revision=processor_revision)

    def score(images: list[Image.Image], prompts: list[str]) -> np.ndarray:
        inputs = proc(images=images, text=prompts, padding="max_length", truncation=True, max_length=77, return_tensors="pt").to(device)
        im = F.normalize(feats(model.get_image_features(pixel_values=inputs["pixel_values"])), dim=-1)
        tx = F.normalize(feats(model.get_text_features(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"])), dim=-1)
        return (model.logit_scale.exp() * (im * tx).sum(-1)).float().cpu().numpy()

    return score


def mmd_estimates(x: np.ndarray, y: np.ndarray, sigma: float = 10.0) -> dict:
    """Three CMMD estimates from the same kernels, in blocks to bound memory at 5,000 captions.

    The historical estimate keeps all cross pairs. For caption-matched samples the paired
    estimate drops i=j in XX, YY and XY. The empirical squared distance includes all pairs.
    Both off-diagonal estimates can be negative. Paired requires equal lengths and ordering.
    """
    x, y = torch.as_tensor(x, dtype=torch.float64), torch.as_tensor(y, dtype=torch.float64)
    m, n = len(x), len(y)
    if min(m, n) < 2 or sigma <= 0:
        raise ValueError("CMMD needs two or more rows per set and a positive bandwidth")

    def kernel_means(a, b):
        total = diag = 0.0
        for i in range(0, len(a), 512):
            k = torch.cdist(a[i : i + 512], b).square_().mul_(-0.5 / sigma**2).exp_()
            total += k.sum().item()
            diag += k.diagonal(offset=i).sum().item()
        return total / (len(a) * len(b)), (total - diag) / (len(a) * len(b) - min(len(a), len(b)))

    xx, xx_off = kernel_means(x, x)
    yy, yy_off = kernel_means(y, y)
    xy, xy_off = kernel_means(x, y)
    return {
        "legacy": 1000 * (xx_off + yy_off - 2 * xy),
        "paired": 1000 * (xx_off + yy_off - 2 * xy_off) if m == n else None,
        "with_diagonal": 1000 * (xx + yy - 2 * xy),
    }


def mmd(x: np.ndarray, y: np.ndarray, sigma: float = 10.0, diagonal: bool = False) -> float:
    """Keep historical callers comparable. Use mmd_estimates for matched-caption reports."""
    return mmd_estimates(x, y, sigma)["with_diagonal" if diagonal else "legacy"]


def main() -> None:
    device = best_device()
    # --trained also scores the study 10 arms, on the captions those have (fewer), into its own file.
    trained = "--trained" in sys.argv
    # --sdxl, --ablation, --transfer, --steps and --kinds score the arms of studies 11, 12, 13, 16 and 17, each with its
    # own feature cache and results file.
    other = next((k for k in OTHER if f"--{k}" in sys.argv), None) or next((a[2:] for a in sys.argv[1:] if a[2:].startswith(tuple(BY_MODEL)) and a.startswith("--")), None)
    # --seed K scores one seed of the run at scale, with its own feature cache and results file. Seed 0
    # shares its images, and so its cached features, with the 500-caption run of study 7.
    seed = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else None
    root = ROOT.parent / f"quality_{other}" if other else seed_root(seed)
    tag = f"{other}_" if other else f"seed{seed}_" if seed else ""
    only = sys.argv[sys.argv.index("--only") + 1].split(",") if "--only" in sys.argv else None
    wanted = lambda arm: only is None or any(fnmatch(arm, p) for p in only)  # noqa: E731
    folders = {p.name: p for p in root.iterdir() if p.is_dir()}
    if trained:
        folders.update({p.name: p for p in (ROOT.parent / "quality_trained").iterdir() if p.is_dir()})
    arms = sorted(folders)
    hosts = {a[: -len("_full")] for a in arms if a.endswith("_full")}
    if "--pruned" in sys.argv:
        # Scored images were deleted: an arm counts by its highest image number, or by its cached
        # PickScore rows where another tag's scores were copied in and no image of them was made
        # (study 22's `more`, the `best` modes of studies 23 and 53); its folder is then empty.
        def count(a: str) -> int:
            rows = FEATS / f"{tag}pick__{a}.npy"
            top = max((int(p.stem) for p in folders[a].glob("*.png")), default=-1) + 1
            return max(top, len(np.load(rows, mmap_mode="r")) if rows.exists() else 0)

        n = min(count(a) for a in arms)
    else:
        n = min(len(list(folders[a].glob("*.png"))) for a in arms)
    if other in PROMPTS:  # a file of prompts is scored to its end, whatever its length
        n = min(n, len(captions_of(other, None)[0]))
        assert "--no-fid" in sys.argv, "prompts from a file have no photos: add --no-fid"
    else:
        n -= n % 50
    items, photos = captions_of(other, n)
    real = ["real"] if photos else []
    prompts = [it["caption"] for it in items]
    print(f"{len(arms)} arms, {n} captions each", flush=True)

    def load(arm: str, start: int, stop: int) -> list[Image.Image]:
        if arm == "real":
            return [real_image(it) for it in items[start:stop]]
        return [Image.open(folders[arm] / f"{i:05d}.png").convert("RGB") for i in range(start, stop)]

    evaluator = Evaluator(device)
    from transformers import CLIPModel, CLIPProcessor

    pick_rev = proc_rev = emb_rev = None
    if other in cache.REPLICATES:
        cache.register_features(root, FEATS, items, other)
        pick_rev = cache.hf_revision(PICK)
        proc_rev = cache.hf_revision(PICK_PROCESSOR, "preprocessor_config.json")
        emb_rev = cache.hf_revision(CMMD_CLIP)
        revisions = {
            "pick": {PICK: pick_rev, PICK_PROCESSOR: proc_rev},
            "clip": {config.CLIP_ID: config.CLIP_REVISION},
            "emb": {CMMD_CLIP: emb_rev},
            "lpips_full": {"lpips": version("lpips"), "backbone": "alex"},
        }
        if "--no-fid" not in sys.argv:
            revisions["inception"] = {"clean-fid": version("clean-fid")}
        for kind, info in revisions.items():
            cache.scorer(FEATS, other, kind, {**info, "transformers": version("transformers"), "torch": version("torch")})
    pick = pick_scorer(device, pick_rev, proc_rev)
    big = CLIPModel.from_pretrained(CMMD_CLIP, revision=emb_rev).to(device).eval()
    big_proc = CLIPProcessor.from_pretrained(CMMD_CLIP, revision=emb_rev)

    def batches(start, stop, size=16):
        return [(i, min(i + size, stop)) for i in range(start, stop, size)]

    def clip_score(arm):
        return lambda start, stop: np.concatenate([evaluator.clip_similarity(np.stack([np.asarray(im) for im in load(arm, a, b)]), prompts[a:b]) for a, b in batches(start, stop)])

    def pick_score(arm):
        return lambda start, stop: np.concatenate([pick(load(arm, a, b), prompts[a:b]) for a, b in batches(start, stop)])

    def embedding(arm):
        def compute(start, stop):
            out = []
            for a, b in batches(start, stop):
                pixels = big_proc(images=load(arm, a, b), return_tensors="pt")["pixel_values"].to(device)
                out.append(F.normalize(feats(big.get_image_features(pixel_values=pixels)), dim=-1).float().cpu().numpy())
            return np.concatenate(out)
        return compute

    def lpips_full(arm, full):
        def compute(start, stop):
            return np.concatenate([evaluator.lpips(np.stack([np.asarray(im) for im in load(arm, a, b)]), np.stack([np.asarray(im) for im in load(full, a, b)])) for a, b in batches(start, stop)])
        return cached(tag + "lpips_full", arm, n, compute)

    inception_of = None
    if "--no-fid" not in sys.argv:
        from cleanfid import fid

        # clean-fid calls scipy's sqrtm with an argument that newer scipy removed.
        sqrtm = fid.linalg.sqrtm
        fid.linalg = type("linalg", (), {"sqrtm": staticmethod(lambda m, disp=None: sqrtm(m) if disp is None else (sqrtm(m), 0.0))})

        # The photos of the same captions: a tag that starts later in the fixed order has a folder of its own.
        real_dir = ROOT.parent / "quality_real" / (f"from{FIRST[other]}_{n}" if other in FIRST else str(n))
        if not real_dir.exists():
            # Written under another name and then renamed, so that no other run reads a half-filled folder.
            part = real_dir.with_name(f"{n}.part{os.getpid()}")
            part.mkdir(parents=True)
            for i, it in enumerate(items):
                real_image(it).save(part / f"{i:05d}.png")
            os.rename(part, real_dir)
        # One pass of the Inception network per image, cached like the other features; FID and KID are
        # both computed from it. On the GPU when there is a CUDA one (clean-fid does not run on Apple's).
        on = torch.device("cuda" if device == "cuda" else "cpu")
        inception = fid.build_feature_extractor("clean", on, use_dataparallel=False)

        def inception_of(arm):
            folder = real_dir if arm == "real" else folders[arm]
            return cached(tag + "inception", arm, n, lambda start, stop: fid.get_files_features([str(folder / f"{i:05d}.png") for i in range(start, stop)], inception, num_workers=8 if device == "cuda" else 0, batch_size=32, device=on, mode="clean", verbose=False))

    with torch.no_grad():
        per = {}
        for arm in [*real, *arms]:
            if not wanted(arm):
                continue
            per[arm] = {"clip": cached(tag + "clip", arm, n, clip_score(arm)), "pick": cached(tag + "pick", arm, n, pick_score(arm)), "emb": cached(tag + "emb", arm, n, embedding(arm))}
            host = arm.split("_")[0]
            if host in hosts and not arm.endswith("_full"):
                per[arm]["lpips_full"] = lpips_full(arm, f"{host}_full")
            if inception_of:
                per[arm]["inception"] = inception_of(arm)
            print(f"features {arm}", flush=True)
        if only:
            return
        results = {}
        for arm in [*real, *arms]:
            p = per[arm]
            results[arm] = r = {"clip": float(p["clip"].mean()), "pick": float(p["pick"].mean())}
            if arm != "real" and photos:
                dist = mmd_estimates(p["emb"], per["real"]["emb"])
                r["cmmd"], r["cmmd_paired"] = dist["legacy"], dist["paired"]
                r["cmmd_halves"] = [mmd(p["emb"][h::2], per["real"]["emb"][h::2]) for h in (0, 1)]
            if arm not in ("real", "ref_base25") and "ref_base25" in per:
                dist = mmd_estimates(p["emb"], per["ref_base25"]["emb"])
                r["cmmd_ref"], r["cmmd_ref_paired"] = dist["legacy"], dist["paired"]
            host = arm.split("_")[0]
            if host in hosts and not arm.endswith("_full"):
                full = f"{host}_full"
                r["clip_minus_full"] = paired_bootstrap(p["clip"] - per[full]["clip"])
                r["pick_minus_full"] = paired_bootstrap(p["pick"] - per[full]["pick"])
                r["pick_win_rate_vs_full"] = float((p["pick"] > per[full]["pick"]).mean())
                r["lpips_full"] = float(p["lpips_full"].mean())
            if inception_of and arm != "real":
                r["fid"] = float(fid.fid_from_feats(p["inception"], per["real"]["inception"]))
                np.random.seed(0)  # above 1,000 images KID averages over random subsets
                r["kid"] = float(fid.kernel_distance(p["inception"], per["real"]["inception"]))

    out = config.RESULTS / "study" / (OTHER.get(other) or next(name.format(other[len(pre):]) for pre, name in BY_MODEL.items() if other.startswith(pre)) if other else "s10_quality.json" if trained else "s7_quality.json" if seed is None else f"s7_scale_seed{seed}.json")
    out.write_text(json.dumps({"n_captions": n, "arms": results}, indent=1))
    for arm, r in results.items():
        extra = "".join(f" | {k} {r[k]:.3f}" for k in ("cmmd", "cmmd_ref", "fid", "lpips_full") if k in r)
        delta = f" | pick-full {r['pick_minus_full']['mean']:+.3f} [{r['pick_minus_full']['lo']:+.3f}, {r['pick_minus_full']['hi']:+.3f}]" if "pick_minus_full" in r else ""
        print(f"{arm:18s} clip {r['clip']:.4f} | pick {r['pick']:.3f}{extra}{delta}", flush=True)


if __name__ == "__main__":
    # Feature-only runs on a CUDA machine do not queue behind each other: several of them share a GPU.
    if "--only" in sys.argv and best_device() == "cuda":
        main()
    else:
        with device_lock():
            main()
