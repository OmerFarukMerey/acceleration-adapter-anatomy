"""Study 46: more scores for the images of any study (plan 1.8, and the scorers of 2.1).

Every table so far rests on PickScore, with CLIP score and CMMD beside it. This script adds, per
image, cached like the scorer's features and under the same tag:

  hps     HPS v2.1 (Wu et al., 2023), a second learned preference score, trained on other data
  ir      ImageReward v1.0 (Xu et al., 2023), a third
  dino    the DINOv2 ViT-L/14 embedding of the image (class token). Distances between sets of
          images can then be taken in a space that no caption model shaped (FD-DINOv2, Stein et
          al., 2023)
  stats   four numbers of the image itself, each 0 to 1: mean saturation, the contrast of the
          luminance (its standard deviation), mean luminance, and the share of the luminance's
          spectral energy above a quarter of the Nyquist frequency once the image is reduced to
          256 px and its mean removed. A preference score can be moved by more colour, more
          light or more fine detail alone. The share depends on the reduction and on the image
          size: it compares arms of one study, not studies

    python scripts/study/s46_more_scores.py --<tag> [--pruned] [--scores hps,ir,dino,stats] [--only PATTERNS]
        <tag> is one of the scorer's tags (see s7_score.py), or --seed K for the run at scale. The
        same image folders are read, so this has to run before a folder is pruned. With --pruned
        only the images without a cached value are read, as in the scorer. An arm whose images
        are no longer there is left as it is and named; nothing stops because of it. The same
        holds for the photos where they are not on the machine.
    python scripts/study/s46_more_scores.py table --<tag>
        Per arm: the means (the four of `stats` as saturation, contrast, brightness and
        high_frequency); the difference to the adapter's full version with a paired bootstrap
        interval; and the Frechet distance of its DINOv2 embeddings to the photos' and to the full
        version's. Written to results/study/s46_more_scores_<tag>.json.

HPS v2.1 and ImageReward come as packages (hpsv2, image-reward) with model files of their own,
fetched on first use; DINOv2 is fetched from Hugging Face. None of the three is on the laptop: this
script was written there, where only `stats` (on made-up images: flat ones, checkerboards and
single waves, whose four numbers are known) and the table could be tried.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from fnmatch import fnmatch
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import evaluation_cache as cache  # noqa: E402
from s7_quality import ROOT, seed_root  # noqa: E402
from s7_score import BY_MODEL, FEATS, OTHER, PROMPTS, REAL, cached, captions_of, real_image  # noqa: E402

from wspd import config  # noqa: E402
from wspd.metrics import paired_bootstrap  # noqa: E402
from wspd.model import best_device  # noqa: E402
from wspd.store import device_lock  # noqa: E402

KINDS = ("hps", "ir", "dino", "stats")
STATS = ("saturation", "contrast", "brightness", "high_frequency")  # the columns of `stats`, in this order
SIDE = 256  # the luminance is reduced to this many pixels a side before its spectrum is taken
CUT = 0.25  # "high" frequencies lie above this share of the Nyquist frequency of the reduced image
# A tag whose first images were scored under another tag and are never made in its own folder
# (study 22's `more` and study 23's and 53's `best` copy the scorer's features of their first
# captions): the scores of this script are copied for those captions in the same way. Without it
# such an arm is skipped in every chunk, and its later images are pruned unread.
COPIED = {"necessity500": "necessity", "solvers500": "solvers", "basesamplers500": "basesamplers"}
DINO = "facebook/dinov2-large"
HPS_FILE = ("xswu/HPSv2", "HPS_v2.1_compressed.pt")
BATCH = 16


def hps_scorer(device: str, revisions=None):
    """HPS v2.1 as a function of images and their prompts. The package's own `score` loads the
    checkpoint again on every call, so the model is built once here, as that function builds it."""
    from hpsv2.src.open_clip import create_model_and_transforms, get_tokenizer
    from huggingface_hub import hf_hub_download

    model, _, preprocess = create_model_and_transforms(
        "ViT-H-14", "laion2B-s32B-b79K", precision="amp", device=device, jit=False, force_quick_gelu=False, force_custom_text=False, force_patch_dropout=False,
        force_image_size=None, pretrained_image=False, image_mean=None, image_std=None, light_augmentation=True, aug_cfg={}, output_dict=True,
        with_score_predictor=False, with_region_predictor=False,
    )
    path = Path(hf_hub_download(*HPS_FILE))
    if revisions is not None:
        revisions.update({HPS_FILE[0]: path.parent.name, "checkpoint": HPS_FILE[1], "hpsv2": version("hpsv2")})
    model.load_state_dict(torch.load(path, map_location="cpu")["state_dict"])
    model = model.to(device).eval()
    tokenizer = get_tokenizer("ViT-H-14")

    def score(images: list, prompts: list) -> np.ndarray:
        out = model(torch.stack([preprocess(im) for im in images]).to(device), tokenizer(prompts).to(device))
        return (out["image_features"] * out["text_features"]).sum(-1).float().cpu().numpy()

    return score


def ir_scorer(device: str, revisions=None):
    import ImageReward

    model = ImageReward.load("ImageReward-v1.0", device=device)
    if revisions is not None:
        # ImageReward.load does not expose the checkpoint revision. Hash the actual loaded weights.
        digest = hashlib.sha256()
        for name, value in sorted(model.state_dict().items()):
            digest.update(name.encode())
            digest.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy())
        revisions.update({"image-reward": version("image-reward"), "ImageReward-v1.0_sha256": digest.hexdigest()})
    return lambda images, prompts: np.array([float(model.score(p, im)) for im, p in zip(images, prompts)], dtype=np.float32)


def dino_embedder(device: str, revisions=None):
    from transformers import AutoImageProcessor, AutoModel

    rev = cache.hf_revision(DINO) if revisions is not None else None
    if revisions is not None:
        revisions.update({DINO: rev, "transformers": version("transformers")})
    proc, model = AutoImageProcessor.from_pretrained(DINO, revision=rev), AutoModel.from_pretrained(DINO, revision=rev).to(device).eval()
    return lambda images, prompts: model(pixel_values=proc(images=images, return_tensors="pt")["pixel_values"].to(device)).pooler_output.float().cpu().numpy()


def high_frequency(lum: np.ndarray) -> float:
    """Share of a luminance map's energy, its mean removed, at spatial frequencies above CUT of
    the Nyquist frequency (the frequency of a point is the length of its two-dimensional
    frequency vector, so the corners of the spectrum count as high). A flat map has no energy to
    share out and gives 0."""
    x = lum.astype(np.float64) - lum.mean(dtype=np.float64)
    if (x**2).mean() < 1e-12:  # flat up to rounding: a ratio of rounding errors would be noise
        return 0.0
    power = np.abs(np.fft.fft2(x)) ** 2
    high = np.hypot(np.fft.fftfreq(x.shape[0])[:, None], np.fft.fftfreq(x.shape[1])[None, :]) > CUT * 0.5
    return float(power[high].sum() / power.sum())


def stats(images: list, prompts: list) -> np.ndarray:
    """Per image, the columns STATS: mean saturation, the standard deviation of the luminance, its
    mean, and the high-frequency share of its spectrum."""
    out = []
    for im in images:
        grey = im.convert("L")
        lum = np.asarray(grey, dtype=np.float32) / 255
        # A box filter: at 512 px every reduced pixel is the plain mean of four, and nothing is rounded twice.
        small = grey.convert("F") if grey.size == (SIDE, SIDE) else grey.convert("F").resize((SIDE, SIDE), Image.BOX)
        out.append((np.asarray(im.convert("HSV"), dtype=np.float32)[..., 1].mean() / 255, lum.std(), lum.mean(), high_frequency(np.asarray(small) / 255)))
    return np.array(out, dtype=np.float32).reshape(-1, len(STATS))


def where() -> tuple:
    """The image folder, feature tag and results name that the command line names, as in s7_score.py."""
    other = next((k for k in OTHER if f"--{k}" in sys.argv), None) or next((a[2:] for a in sys.argv[1:] if a[2:].startswith(tuple(BY_MODEL)) and a.startswith("--")), None)
    seed = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else None
    root = ROOT.parent / f"quality_{other}" if other else seed_root(seed)
    return root, (f"{other}_" if other else f"seed{seed}_" if seed else ""), other or (f"seed{seed}" if seed else "s7"), other


def features() -> None:
    root, tag, _, other = where()
    # The option is not called --kinds: that is the scorer's tag of study 17.
    kinds = sys.argv[sys.argv.index("--scores") + 1].split(",") if "--scores" in sys.argv else list(KINDS)
    assert set(kinds) <= set(KINDS), kinds
    only = sys.argv[sys.argv.index("--only") + 1].split(",") if "--only" in sys.argv else None
    folders = {p.name: p for p in root.iterdir() if p.is_dir()}
    arms = sorted(folders)
    if "--pruned" in sys.argv:
        # Scored images were deleted: count by the highest image number of each arm. An arm whose
        # scores were copied from another tag has no image of its own up to there and is counted
        # by its cached PickScores.
        rows = lambda a: len(np.load(FEATS / f"{tag}pick__{a}.npy", mmap_mode="r")) if (FEATS / f"{tag}pick__{a}.npy").exists() else 0  # noqa: E731
        n = min(max(max((int(p.stem) for p in folders[a].glob("*.png")), default=-1) + 1, rows(a)) for a in arms)
    else:
        n = min(len(list(folders[a].glob("*.png"))) for a in arms)
    if other in PROMPTS:  # a file of prompts is scored to its end, as in the scorer
        n = min(n, len(captions_of(other, None)[0]))
    else:
        n -= n % 50
    if n <= 0:
        print(f"{len(arms)} arms, the shortest without a block of images: nothing to read", flush=True)
        return
    items, photos = captions_of(other, n)
    if other in cache.REPLICATES:
        cache.register_features(root, FEATS, items, other)
    prompts = [it["caption"] for it in items]
    print(f"{len(arms)} arms, {n} captions each, kinds: {', '.join(kinds)}", flush=True)
    device = best_device()
    makers = {"hps": hps_scorer, "ir": ir_scorer, "dino": dino_embedder, "stats": lambda device, revisions: stats}

    def load(arm: str, start: int, stop: int) -> list:
        if arm == "real":
            return [real_image(it) for it in items[start:stop]]
        return [Image.open(folders[arm] / f"{i:05d}.png").convert("RGB") for i in range(start, stop)]

    def there(arm: str, i: int) -> bool:
        return (REAL / items[i]["file_name"]).exists() if arm == "real" else (folders[arm] / f"{i:05d}.png").exists()

    def ready(kind: str, arm: str) -> bool:
        """Whether the cache of a kind can be brought to n images for an arm. Where images it would
        need are gone (pruned before this script ran, never made in this folder, or photos that are
        not on the machine) the arm is named and left as it is: this script runs inside every chunk
        of every study, and one arm must not stop a study."""
        path = FEATS / f"{tag}{kind}__{arm}.npy"
        start = len(np.load(path, mmap_mode="r")) if path.exists() else 0
        if kind == "stats" and path.exists() and np.load(path, mmap_mode="r").shape[1:] != (len(STATS),):
            # Written before brightness and the high-frequency share were added. It is made again
            # where every image can still be read; otherwise it stays, and the tables read the
            # columns it has.
            if not all(there(arm, i) for i in range(n)):
                print(f"  {kind} {arm}: an older file with {np.load(path, mmap_mode='r').shape[1]} columns, and its images are gone: kept as it is", flush=True)
                return False
            path.unlink()
            start = 0
        if start >= n:
            return True
        first = next((i for i in range(start, n) if there(arm, i)), n)
        if first > start and other in COPIED:
            source = FEATS / f"{COPIED[other]}_{kind}__{arm}.npy"
            rows = np.load(source) if source.exists() else None
            if rows is not None and len(rows) >= first and (kind != "stats" or rows.shape[1:] == (len(STATS),)):
                part = path.with_name(f"{path.name}.part{os.getpid()}")
                path.parent.mkdir(parents=True, exist_ok=True)
                with open(part, "wb") as f:  # a file object: np.save would add .npy to the name
                    np.save(f, rows[:first] if start == 0 else np.concatenate([np.load(path), rows[start:first]]))
                os.replace(part, path)
                start = first
        gone = [i for i in range(start, n) if not there(arm, i)]
        if gone:
            print(f"  {kind} {arm}: {len(gone)} of the images {start} to {n - 1} are not there (the first is {gone[0]}): left at {start} images", flush=True)
        return not gone

    with torch.no_grad():
        for kind in kinds:
            revisions = {"torch": version("torch")} if other in cache.REPLICATES else None
            fn = makers[kind](device, revisions)
            if revisions is not None:
                if kind == "stats":
                    revisions.update({"columns": list(STATS), "side": SIDE, "cut": CUT})
                cache.scorer(FEATS, other, kind, revisions)
            for arm in [*(["real"] if photos and kind in ("dino", "stats") else []), *arms]:  # the photos have no prompt-following to score twice
                if (only is None or any(fnmatch(arm, p) for p in only)) and ready(kind, arm):
                    cached(f"{tag}{kind}", arm, n, lambda start, stop, arm=arm, fn=fn: np.concatenate([fn(load(arm, a, min(a + BATCH, stop)), prompts[a : min(a + BATCH, stop)]) for a in range(start, stop, BATCH)]))
            del fn
            print(f"features {kind}", flush=True)


def frechet(x: np.ndarray, y: np.ndarray) -> float:
    """Frechet distance between two sets of embeddings. Biased upward when there are few images for
    the embedding's width: compare arms at the same number of images, not across studies."""
    from scipy import linalg

    x, y = x.astype(np.float64), y.astype(np.float64)
    mu, nu, a, b = x.mean(0), y.mean(0), np.cov(x, rowvar=False), np.cov(y, rowvar=False)
    root = linalg.sqrtm(a @ b)
    return float(((mu - nu) ** 2).sum() + np.trace(a) + np.trace(b) - 2 * np.trace(root.real))


def table() -> None:
    _, tag, name, _ = where()
    have = lambda kind: {p.stem.split("__")[1]: p for p in FEATS.glob(f"{tag}{kind}__*.npy")}  # noqa: E731
    results, n = {}, None
    files = {kind: have(kind) for kind in KINDS}
    arms = sorted({a for f in files.values() for a in f} - {"real"})
    assert arms, f"no feature of this script under the tag {tag!r}"
    n = min(len(np.load(p, mmap_mode="r")) for f in files.values() for a, p in f.items() if a != "real")
    hosts = {a[: -len("_full")] for a in arms if a.endswith("_full")}
    get = lambda kind, arm: np.load(files[kind][arm])[:n] if arm in files[kind] else None  # noqa: E731
    for arm in arms:
        results[arm] = r = {}
        full = f"{arm.split('_')[0]}_full" if arm.split("_")[0] in hosts and not arm.endswith("_full") else None
        for kind in ("hps", "ir"):
            x = get(kind, arm)
            if x is not None:
                r[kind] = float(x.mean())
                if full and get(kind, full) is not None:
                    r[f"{kind}_minus_full"] = paired_bootstrap(x - get(kind, full))
        s = get("stats", arm)
        if s is not None:
            # A file from before brightness and the high-frequency share has the first two columns only.
            r.update({k: float(s[:, i].mean()) for i, k in enumerate(STATS[: s.shape[1]])})
            if full and get("stats", full) is not None:
                f = get("stats", full)
                r.update({f"{k}_minus_full": paired_bootstrap(s[:, i].astype(np.float64) - f[:, i]) for i, k in enumerate(STATS[: min(s.shape[1], f.shape[1])])})
        d = get("dino", arm)
        if d is not None and len(d) > d.shape[1]:  # a covariance of fewer images than dimensions is not worth a distance
            if get("dino", "real") is not None:
                r["fd_dino_to_photos"] = frechet(d, get("dino", "real"))
            if full and get("dino", full) is not None:
                r["fd_dino_to_full"] = frechet(d, get("dino", full))
        line = f"{arm:22s}" + "".join(f" | {k} {v:.4f}" for k, v in r.items() if isinstance(v, float))
        for k in ("hps_minus_full", "ir_minus_full"):
            if k in r:
                line += f" | {k.replace('_', ' ')} {r[k]['mean']:+.4f} [{r[k]['lo']:+.4f}, {r[k]['hi']:+.4f}]"
        print(line, flush=True)
    out = config.RESULTS / "study" / f"s46_more_scores_{name}.json"
    out.write_text(json.dumps({"n_captions": n, "arms": results}, indent=1))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "table":
        table()
    else:
        with device_lock():
            features()
