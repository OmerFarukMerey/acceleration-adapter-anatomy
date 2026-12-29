"""CPU-only stand-ins for the external GenEval environment. No model or verdict is generated."""

from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import sys

import pytest

STUDY = Path(__file__).parents[1] / "scripts/study"


@pytest.fixture
def detector(monkeypatch):
    monkeypatch.syspath_prepend(str(STUDY))
    monkeypatch.syspath_prepend(str(STUDY / "s68"))
    import s68_detector

    return s68_detector


def test_detector_uses_exact_class_key_and_original_captions(detector):
    from s64_metrics import _requests, query_count
    from s68_manifest import make_manifest

    rows = [dict(r, arm="AN") for r in make_manifest()["cases"]]
    saved = copy.deepcopy(rows)
    checked = detector.detector_rows(rows)
    assert saved == rows
    changed = [(a, b) for a, b in zip(saved, checked) if a != b]
    assert len(changed) == 2 * 2 * 2
    for old, new in changed:
        assert old["reference"] == "keyboard"
        assert new == {**old, "reference": "computer keyboard"}
        for _, question in _requests(new):
            assert question["prompt"] == old["target"]
            assert question["include"][0]["class"] == "computer keyboard"
    assert query_count(checked) == query_count(saved) == 2560


@pytest.fixture
def install(detector, tmp_path, monkeypatch):
    # These import stubs live only in the detector subprocess, next to its entrypoint.
    monkeypatch.setenv("HOME", str(tmp_path))
    folder = tmp_path / "evaluation"
    folder.mkdir()
    evaluator = folder / "evaluate_images.py"
    evaluator.write_text("raise AssertionError('must not start GenEval')")
    classes = "\n".join(str(i) for i in range(80))
    monkeypatch.setattr(detector, "CLASSES_SHA", hashlib.sha256(classes.encode()).hexdigest())
    (folder / "object_names.txt").write_text(classes + "\n")
    config = folder / "configs/mask2former" / detector.CONFIG
    config.parent.mkdir(parents=True)
    config.write_text("config")
    for package in ("mmcv", "mmdet", "clip_benchmark"):
        (folder / package).mkdir()
        (folder / package / "__init__.py").write_text("")
    (folder / "mmcv/__init__.py").write_text(
        "from pathlib import Path\nfrom types import SimpleNamespace\n"
        "class Config:\n    def fromfile(p): return SimpleNamespace(text=Path(p).read_text())"
    )
    (folder / "mmcv/ops.py").write_text("")
    (folder / "mmdet/apis.py").write_text("inference_detector = init_detector = None")
    (folder / "pandas.py").write_text("")
    (folder / "torch.py").write_text(
        "import os\nfrom types import SimpleNamespace\n"
        "assert os.environ['CUDA_VISIBLE_DEVICES'] == ''\n"
        "assert os.environ['HF_HUB_OFFLINE'] == '1'\nversion = SimpleNamespace(cuda='fixture')"
    )
    (folder / "clip_benchmark/metrics.py").write_text("zeroshot_classification = None")
    (folder / "open_clip.py").write_text(
        "create_model_and_transforms = get_tokenizer = None\n"
        "class pretrained:\n"
        "    def get_pretrained_cfg(model,source):\n"
        "        assert model=='ViT-L-14' and source=='openai'\n"
        f"        return dict(url='https://example.invalid/{detector.LEGACY_SHA}/ViT-L-14.pt')\n"
    )
    cache = tmp_path / "hub"
    cache.mkdir()
    return dict(evaluator=str(evaluator), detector_python=sys.executable, color_cache=str(cache))


def test_reject_wrong_cache_corruption_or_wrong_environment(detector, install, monkeypatch):
    old = os.getenv("HF_HUB_CACHE")
    (Path(install["color_cache"]) / "unrelated.bin").write_bytes(b"unused")
    with pytest.raises(ValueError, match="Missing offline GenEval color weights"):
        detector.probe(install)
    legacy = Path.home() / ".cache/clip/ViT-L-14.pt"
    legacy.parent.mkdir(parents=True)
    legacy.write_bytes(b"fixture")
    with pytest.raises(ValueError, match="checksum"):
        detector.probe(install)
    monkeypatch.setattr(detector, "LEGACY_SHA", hashlib.sha256(legacy.read_bytes()).hexdigest())
    data = detector.probe(install)
    assert data["color_path"] == str(legacy)
    assert json.loads(json.dumps(data)) == data == detector.probe(install)
    folder = Path(install["evaluator"]).parent
    (folder / "mmcv/ops.py").write_text("raise ImportError('missing compiled ops')")
    with pytest.raises(ValueError, match="missing compiled ops"):
        detector.probe(install)
    (folder / "object_names.txt").write_text("\n".join(str(i) for i in reversed(range(80))))
    with pytest.raises(ValueError, match="ordering"):
        detector.probe(install)
    assert os.getenv("HF_HUB_CACHE") == old


def test_hub_backed_color_weights_bound_by_content(detector, install):
    folder = Path(install["evaluator"]).parent
    (folder / "open_clip.py").write_text(
        "create_model_and_transforms = get_tokenizer = None\n"
        "class pretrained:\n"
        "    def get_pretrained_cfg(*a): return dict(hf_hub='fixture/model/')\n"
        "    def _get_safe_alternatives(name): return ['open_clip_model.safetensors']"
    )
    (folder / "huggingface_hub.py").write_text(
        "from pathlib import Path\n"
        "def try_to_load_from_cache(repo,name,cache_dir):\n"
        "    assert repo=='fixture/model'\n    return str(Path(cache_dir)/name)"
    )
    with pytest.raises(ValueError, match="Missing cached OpenCLIP"):
        detector.probe(install)
    weights = Path(install["color_cache"]) / "open_clip_model.safetensors"
    weights.write_bytes(b"fixture one")
    data = detector.probe(install)
    assert data["color_path"] == str(weights)
    weights.write_bytes(b"fixture two")
    assert data["color_sha256"] != detector.probe(install)["color_sha256"]
