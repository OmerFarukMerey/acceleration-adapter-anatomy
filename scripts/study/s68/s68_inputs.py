"""S68-only cache inspection. Never populate the model cache or fit to evaluation data."""

from __future__ import annotations

from importlib.metadata import version, PackageNotFoundError
import os
from pathlib import Path
import platform
import subprocess

from s63_plan import digest, read, sha
from s68_plan import COMPONENT, S67, SOURCES, settings

S47 = {
    "evaluator_sha256": "c0fdeb8315f7d3ed72b56f466652afba5216f854109c6eeea339f9982474ea46",
    "weights_sha256": {
        "mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco.pth": "743b7d99015f1224c6d57fd4b14d04b15cc8ec72ae7ee7831e7c71d8873b7a54"
    },
}


def archived_model(archive, host, examples):
    """Require original immutable model, split, run and paired calibration sidecars."""
    if not archive or host == COMPONENT:
        return None
    setting, key, _ = SOURCES[host]
    model = settings(host)[2]
    where = Path(archive) / "s67/real" / setting / "s67"
    src = where / "models" / (key + ".safetensors")
    if not src.is_file():
        return None
    info = read(src.with_suffix(".json"))
    m = read(where / "manifest.json")
    plan = read(where / "run.json")
    if (
        info != read(S67 / setting / "models" / (key + ".json"))
        or digest(plan) != info["run"]
        or digest(m) != plan["manifest"]
        or m["calibration"] != examples
        or model["calibration"] != digest(examples)
        or sha(src) != model["means"]
        or read(src.with_suffix(".calibration.json"))
        != dict(
            host=key,
            run=info["run"],
            means=model["means"],
            source=model["source"],
            examples=digest(examples),
        )
    ):
        raise ValueError(f"stale archived calibration for {host}")
    return dict(path=str(src.resolve()), sha256=model["means"], run=info["run"])


def _tree(path):
    path = Path(path)
    assets = {
        str(p.relative_to(path)): sha(p)
        for p in sorted(path.rglob("*"))
        if p.is_file() and "__pycache__" not in p.parts and ".git" not in p.parts
    }
    if not assets:
        raise ValueError(f"empty asset folder {path}")
    return assets


def _snapshot(repo, rev):
    """Resolve only files the S67 scorer consumes, keeping the snapshot symlink path.

    The Hub can reject a partial repo snapshot even when all required assets
    are cached. The LAION repository supplies only the processor here.
    """
    from huggingface_hub import try_to_load_from_cache
    from s64_metrics import PINS

    _, processor, dino = PINS
    lookup = (
        ("preprocessor_config.json", "processor_config.json")
        if repo == processor
        else ("config.json",)
    )
    for name in lookup:
        f = try_to_load_from_cache(repo, name, revision=rev)
        if isinstance(f, (str, os.PathLike)) and Path(f).is_file():
            p = Path(f).parent
            if p.name != rev:
                raise ValueError("scorer revision mismatch")
            break
    else:
        raise ValueError(f"missing cached configuration for {repo}@{rev}")
    if repo != processor:
        for weights in ("model.safetensors", "pytorch_model.bin"):
            if (p / weights).is_file():
                break
            index = p / (weights + ".index.json")
            if index.is_file():
                shards = set(read(index).get("weight_map", {}).values())
                if not shards or any(Path(k).name != k or not (p / k).is_file() for k in shards):
                    raise ValueError("incomplete scorer weight shards")
                break
        else:
            raise ValueError("missing cached scorer weights")
    if repo == dino:
        from transformers import AutoImageProcessor

        AutoImageProcessor.from_pretrained(str(p), local_files_only=True)
    return p


def _native_imports():
    """Check the installed integration, including lazy imports, before loading any weights."""
    from diffusers import StableDiffusion3Pipeline
    from diffusers.utils import USE_PEFT_BACKEND
    from peft import LoraConfig, inject_adapter_in_model
    from transformers import AutoModel, AutoProcessor, AutoImageProcessor

    if not USE_PEFT_BACKEND or not all(
        callable(f)
        for f in (
            LoraConfig,
            inject_adapter_in_model,
            StableDiffusion3Pipeline.load_lora_weights,
            StableDiffusion3Pipeline.unload_lora_weights,
            AutoModel.from_pretrained,
            AutoProcessor.from_pretrained,
            AutoImageProcessor.from_pretrained,
        )
    ):
        raise RuntimeError("SD3 pipeline requires an active, compatible PEFT backend")


def _tokens(base, processor, texts):
    from transformers import AutoTokenizer, AutoProcessor

    tokenizers = [
        (AutoTokenizer.from_pretrained(str(base / k), local_files_only=True), limit)
        for k, limit in (("tokenizer", 77), ("tokenizer_2", 77), ("tokenizer_3", 256))
    ]
    tokenizers.append(
        (AutoProcessor.from_pretrained(str(processor), local_files_only=True).tokenizer, 77)
    )
    results = []
    for tok, limit in tokenizers:
        ids = tok(texts, padding=False, truncation=False)["input_ids"]
        if len(set(map(tuple, ids))) != len(texts) or max(map(len, ids)) > limit:
            raise ValueError("tokenizer collision or truncation")
        results.append(
            dict(
                name=tok.__class__.__name__,
                limit=limit,
                longest=max(map(len, ids)),
                token_ids=digest(ids),
            )
        )
    return results


def _detector(paths):
    from s64_metrics import detector_versions
    from s68_detector import probe

    identity = detector_versions(paths["evaluator"], paths["weights"])
    if identity["evaluator_sha256"] != S47["evaluator_sha256"] or not all(
        identity["weights_sha256"].get(k) == v for k, v in S47["weights_sha256"].items()
    ):
        raise ValueError("expected the recorded GenEval evaluator and Mask2Former")
    exe = paths["detector_python"]
    if not exe or not os.access(exe, os.X_OK) or not paths["color_cache"]:
        raise ValueError("provide GenEval Python and its populated OpenCLIP cache")
    packages = subprocess.check_output(
        [
            exe,
            "-c",
            "import importlib.metadata as m;print(sorted((str(p.metadata['Name']),p.version) for p in m.distributions()))",
        ],
        text=True,
        timeout=60,
    )
    return dict(
        **identity,
        python=sha(exe),
        packages=digest(packages),
        resources=_tree(Path(paths["evaluator"]).parent),
        runtime=probe(paths),
    )


def environment(design, paths):
    """Report every known missing dependency instead of substituting a model."""
    from s64_metrics import PINS
    from s67_engine import local_files

    errors = []
    result = dict(
        python=platform.python_version(),
        packages={},
        models={},
        archives={},
        scorers={},
        cache_files={},
        initialization=None,
        detector=None,
    )
    settings67 = read(S67 / "native/run.json")
    versions = settings67["scores"]
    if PINS != versions["models"]:
        raise ValueError("scorer revisions drifted")
    pins = {
        **settings67["packages"],
        **{p: versions[p] for p in ("torch", "pillow", "transformers", "numpy")},
    }
    for name in [*pins, "peft", "accelerate", "torchvision", "huggingface-hub"]:
        try:
            actual = version(name)
            result["packages"][name] = actual
            if name in pins and actual.split("+")[0] != pins[name]:
                errors.append(f"{name} {actual} differs from S67 {pins[name]}")
        except PackageNotFoundError:
            errors.append(f"missing {name}")
    if not errors:
        try:
            _native_imports()
        except (ImportError, AttributeError, OSError, ValueError, RuntimeError, TypeError) as exc:
            errors.append(f"SD3/PEFT import check failed: {exc}")
    base = None
    for host in design["hosts"]:
        key, spec, model = settings(host)
        result["archives"][host] = archived_model(paths["archive"], host, design["calibration"])
        try:
            base_file, release, actual = local_files(spec, key)
            if actual != model["source"]:
                raise ValueError("S67 source hash or scale mismatch")
            if base is None:
                base = base_file
                result["cache_files"]["base"] = _tree(base)
            result["models"][host] = dict(source=actual, release=str(release))
            if host == "stepx4":
                init = release.parent / "additive_init/adapter_model.safetensors"
                if init.is_file() and init.with_name("adapter_config.json").is_file():
                    result["initialization"] = dict(path=str(init), files=_tree(init.parent))
        except (OSError, ValueError, RuntimeError) as exc:
            errors.append(f"{host} local snapshot: {str(exc)[:240]}")
    if COMPONENT in design["hosts"]:
        if not paths.get("learned_origin"):
            errors.append(
                "supply a reviewable source and revision for the independent learned file"
            )
        if not result["initialization"] or not paths["learned"]:
            errors.append("component requires cached init and independent learned factors")
        else:
            learned = Path(paths["learned"])
            if not learned.is_file() or not learned.with_name("adapter_config.json").is_file():
                errors.append("independent learned file or PEFT config missing")
            else:
                result["learned"] = dict(
                    path=str(learned),
                    sha256=sha(learned),
                    config=sha(learned.with_name("adapter_config.json")),
                )
    for repo, rev in PINS.items():
        try:
            src = _snapshot(repo, rev)
            result["scorers"][repo] = str(src)
            result["cache_files"][repo] = _tree(src)
        except (OSError, ValueError, RuntimeError, ImportError) as exc:
            errors.append(f"{repo}@{rev} not available locally: {str(exc)[:120]}")
    if base and len(result["scorers"]) == len(PINS):
        texts = sorted(
            {
                c["target"]
                for split in ("qa", "confirmation", "calibration")
                for c in (design[split] if split == "calibration" else design[split]["cases"])
            }
        )
        try:
            result["prompt_tokens"] = _tokens(base, Path(result["scorers"][list(PINS)[1]]), texts)
        except (ValueError, OSError, RuntimeError, ImportError) as exc:
            errors.append(f"tokenizer verification failed: {exc}")
    try:
        result["detector"] = _detector(paths)
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        errors.append(f"GenEval: {exc}")
    return result, errors


def gpu_identity():
    import torch
    from s63_run import require_gpu

    require_gpu()
    if torch.cuda.device_count() != 1 or not os.getenv("CUDA_VISIBLE_DEVICES"):
        raise RuntimeError("set CUDA_VISIBLE_DEVICES to one authorized GPU")
    d = torch.cuda.get_device_properties(0)
    return dict(
        name=d.name,
        uuid=str(d.uuid),
        bytes=d.total_memory,
        cuda=torch.version.cuda,
        compute=[d.major, d.minor],
        torch=str(torch.__version__),
    )


def paths_for(args):
    def absolute(p):
        return os.path.abspath(os.path.expanduser(str(p))) if p else None

    return {
        name: absolute(getattr(args, name))
        for name in ("archive", "evaluator", "weights", "detector_python", "color_cache", "learned")
    }
