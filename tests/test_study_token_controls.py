"""Synthetic checks for the optional study 17 experiment. No checkpoints or COCO needed."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from wspd import config


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(config.ROOT / "scripts" / "study"))
    with torch.enable_grad():
        import s17_token_controls
    return s17_token_controls


def test_development_bounds_and_seeds(study, monkeypatch, tmp_path):
    rows = tmp_path / "development.json"
    rows.write_text(json.dumps([{"image_id": i} for i in range(5000)]))
    monkeypatch.setattr(study, "CAPTIONS", rows)
    monkeypatch.setenv("WSP_HELDOUT", "1")
    items = study.development(4900, (0, 1, 2))
    assert [items[0]["image_id"], items[-1]["image_id"]] == [100, 4999]
    for n, seeds in ((4901, (0,)), (-1, (0,)), (2, (1, 1)), (2, (3,)), (2, ())):
        with pytest.raises(ValueError):
            study.development(n, seeds)


def test_split_coefficients_and_key_value_isolation(study):
    # Token 0 is invariant. The other singleton must use a mean across prompts.
    conds = [torch.tensor([[[9.], [2.], [3.], [6.]]]), torch.tensor([[[9.], [4.], [3.], [6.]]])]
    names = ["x.attn2.to_k", "x.attn2.to_v", "x.attn2.to_q", "x.attn1.to_v"]
    f = {name: (torch.ones(1, 1), torch.ones(1), torch.ones(1, 1)) for name in names}
    splits = {"bos": study.token_constants(conds, f, "cpu"), "pos1": study.position_one(conds, f, "cpu")}
    for name in names[:2]:
        assert splits["bos"][name].tolist() == [9, 4, 4, 4]
        assert splits["pos1"][name].tolist() == [6, 3, 6, 6]

    modules = {name: torch.nn.Identity() for name in names}
    installs = []
    b = SimpleNamespace(unet=SimpleNamespace(get_submodule=modules.get), device="cpu", install=installs.append)
    uniform = dict.fromkeys(names, 5.25)
    for arm in study.ARMS:
        with study.intervention(b, f, uniform, splits, arm):
            for name, mod in modules.items():
                value = mod(torch.zeros(1, 4, 1)).flatten()
                if arm in ("full", "rank1"):
                    assert installs[-1] is not None
                    assert not value.any()
                elif name in names[:2] and name[-1] in arm.partition("_")[2]:
                    assert torch.equal(value, splits[arm.partition("_")[0]][name])
                else:
                    assert value.tolist() == [5.25] * 4
        assert installs[-1] is None
        assert all(not m._forward_hooks for m in modules.values())


def test_noise_seeds_and_paired_scores(study, monkeypatch, tmp_path):
    monkeypatch.setattr(study, "HOSTS", ("flash",))
    monkeypatch.setattr(study, "RESULT", tmp_path / "test.json")
    monkeypatch.setattr(study, "bench", lambda: SimpleNamespace(install=lambda f: None, conds=[], device="cpu"))
    monkeypatch.setattr(study, "fit_constants", lambda *args: {})
    monkeypatch.setattr(study, "load_factors", lambda h: {})
    items = [{"image_id": 50 + i, "caption": str(i)} for i in range(3)]
    seen = []

    def sample(b, item, sampler):
        seen.append((item["image_id"], sampler))
        return np.full((2, 2, 3), item["image_id"] % 100, np.uint8)

    monkeypatch.setattr(study, "sample", sample)
    study.images(tmp_path, items, (0, 2))
    assert seen == [(it["image_id"] + s * 1_000_000, "lcm") for s in (0, 2) for _ in study.ARMS for it in items]
    monkeypatch.setattr(study, "best_device", lambda: "cpu")
    monkeypatch.setattr(study, "Evaluator", lambda d: SimpleNamespace(lpips=lambda a, b: (a - b).mean((1, 2, 3))))

    def score(batch, captions):
        x = np.array([im.getpixel((0, 0))[0] for im in batch])
        assert captions == [str(i - 50) for i in x]
        return x

    monkeypatch.setattr(study.cache, "hf_revision", lambda *args: "test")
    monkeypatch.setattr(study, "pick_scorer", lambda *args: score)
    study.score(tmp_path, items, (0, 2))
    # Add a different synthetic effect in each seed, keeping the caption means paired.
    for s, shift in ((0, (1, 2, 3)), (2, (3, 2, 1))):
        path = tmp_path / "flash" / str(s) / "bos_v" / "scores.npz"
        np.savez(path, pick=np.arange(50, 53) + shift, lpips=np.zeros(3))
    study.table(tmp_path, items, (0, 2))
    r = json.loads(study.RESULT.read_text())["hosts"]["flash"]["pick"]
    assert r["bos_v"]["minus_pos1"] == {"mean": 2, "lo": 2, "hi": 2, "per_seed": [2, 2]}
    assert r["bos_kv"]["interaction"]["mean"] == -2
    np.savez(path, pick=np.ones(2), lpips=np.zeros(2))
    with pytest.raises(ValueError, match="incomplete"):
        study.table(tmp_path, items, (0, 2))
