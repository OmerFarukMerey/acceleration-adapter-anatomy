"""Check the S47 evaluator's actual dependencies with its own offline Python.

The child only resolves local files and imports the evaluator's dependencies.
It never constructs the detector or loads a model.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

CONFIG = "mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco.py"
# OpenCLIP 2.24.0 src/open_clip/pretrained.py, _VITL14["openai"] URL.
LEGACY_SHA = "b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836"
# djghosh13/geneval evaluation/object_names.txt in detector class order.
# Hash the stripped lines as the evaluator reads them. A permutation silently
# changes the meaning of Mask2Former outputs even when all 80 labels exist.
CLASSES_SHA = "8aad18a0fdff92ac691f5387a560abfee0c4027fd731fb8bbf83d5df11233cf5"


def detector_rows(rows):
    """GenEval keys detections by exact class name. Preserve the original captions and IDs."""
    return [
        {**r, "reference": "computer keyboard"}
        if r["task"] == "spatial" and r["reference"] == "keyboard"
        else r
        for r in rows
    ]


def _color_location(pretrained, cache):
    """Mirror the installed OpenCLIP registry without invoking a download helper."""
    cfg = pretrained.get_pretrained_cfg("ViT-L-14", "openai")
    hub = cfg.get("hf_hub")
    if hub:
        from huggingface_hub import try_to_load_from_cache

        repo, _, filename = hub.rpartition("/")
        filename = filename or getattr(pretrained, "HF_WEIGHTS_NAME", "open_clip_pytorch_model.bin")
        safe = getattr(pretrained, "_get_safe_alternatives", lambda _: ())
        for name in (*safe(filename), filename):
            asset = try_to_load_from_cache(repo, name, cache_dir=cache)
            if isinstance(asset, (str, Path)) and Path(asset).is_file():
                return Path(asset), "hf"
        raise ValueError(f"Missing cached OpenCLIP ViT-L-14 openai file for {repo} in {cache}")
    # In the historical environment the URL loader ignores HF_HUB_CACHE.
    # HOME may differ between the workstation and the detector account.
    if not cfg.get("url", "").endswith(f"/{LEGACY_SHA}/ViT-L-14.pt"):
        raise ValueError("Unsupported OpenCLIP ViT-L-14 openai weight mapping")
    return Path.home() / ".cache/clip/ViT-L-14.pt", "openai"


def _inspect():
    # The script runs with the same directory and offline guard as evaluate_images.py.
    guard = Path(__file__).with_name("offline") / "sitecustomize.py"
    if Path(getattr(sys.modules.get("sitecustomize"), "__file__", "")).resolve() != guard.resolve():
        raise RuntimeError("Missing S68 detector network guard")
    sys.path[0] = str(Path(sys.argv[1]).resolve().parent)
    import mmcv
    import mmcv.ops  # noqa: F401
    import mmdet
    import pandas  # noqa: F401
    import torch
    from clip_benchmark.metrics import zeroshot_classification  # noqa: F401
    from mmdet.apis import inference_detector, init_detector  # noqa: F401
    from open_clip import create_model_and_transforms, get_tokenizer, pretrained  # noqa: F401

    if not torch.version.cuda:
        raise ValueError("GenEval needs a CUDA build of torch")
    config = Path(mmdet.__file__).parent.parent / "configs/mask2former" / CONFIG
    # Config.text includes the inherited base configs from an editable checkout.
    content = mmcv.Config.fromfile(str(config)).text
    path, source = _color_location(pretrained, os.environ["HF_HUB_CACHE"])
    return dict(
        config=str(config),
        config_sha256=hashlib.sha256(content.encode()).hexdigest(),
        cuda_build=torch.version.cuda,
        color_path=str(path),
        color_source=source,
    )


def probe(paths):
    from s63_plan import sha
    from s68_pipeline import offline_detector

    evaluator = Path(paths["evaluator"]).resolve()
    names = evaluator.with_name("object_names.txt")
    if not names.is_file():
        raise ValueError("GenEval needs evaluation/object_names.txt")
    labels = [s.strip() for s in names.read_text().splitlines()]
    if hashlib.sha256("\n".join(labels).encode()).hexdigest() != CLASSES_SHA:
        raise ValueError("Unexpected GenEval classes or ordering in evaluation/object_names.txt")
    with offline_detector(paths["color_cache"]):
        child = subprocess.run(
            [paths["detector_python"], "-B", str(Path(__file__).resolve()), str(evaluator)],
            env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
            timeout=120,
            text=True,
            capture_output=True,
        )
    if child.returncode or not child.stdout.strip():
        raise ValueError(f"GenEval dependency probe failed: {child.stderr.strip()[-700:]}")
    result = json.loads(child.stdout.strip().splitlines()[-1])
    path = Path(result["color_path"])
    if not path.is_file() or not path.stat().st_size:
        raise ValueError(f"Missing offline GenEval color weights at {path}")
    result["color_sha256"] = sha(path)
    if result["color_source"] == "openai" and result["color_sha256"] != LEGACY_SHA:
        raise ValueError(f"Incorrect OpenAI ViT-L-14.pt checksum at {path}")
    return dict(**result, object_names_sha256=sha(names))


if __name__ == "__main__":
    print(json.dumps(_inspect()))
