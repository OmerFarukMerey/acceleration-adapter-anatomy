"""S28 control checks with toy latents and fabricated scores. No fitting or generation."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from wspd import config


@pytest.fixture
def matched(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(config.ROOT / "scripts" / "study"))
    with torch.enable_grad():
        import s28_matched as study

    monkeypatch.setattr(study, "ROOT", tmp_path)
    monkeypatch.setattr(study, "RESULT", tmp_path / "matched.json")
    return study


def test_local_targets_restart_at_the_same_teacher_latents(matched, monkeypatch):
    # Coarse integration advances five units at once. Fine integration re-evaluates each unit.
    def grid(b, steps):
        stride = 20 // steps
        return torch.arange(0, 20, stride), lambda z, eps, k: z + stride * eps

    def network(z, t, encoder_hidden_states):
        return SimpleNamespace(sample=z * 0.1 + encoder_hidden_states)

    monkeypatch.setattr(matched.s28, "grid", grid)
    b = SimpleNamespace(device="cpu", unet=network, empty=torch.tensor(0.))
    states = torch.arange(21, dtype=torch.float16)[:, None]
    row = {"states": states.clone(), "cond": torch.tensor(1.)}
    matched.matched_targets(b, [row])
    starts = states[:20:5].float()
    torch.testing.assert_close(row["states"], states)
    torch.testing.assert_close(row["guidance"], starts + 5 * (0.1 * starts + 7.5))
    for name, scale in (("steps", 1.), ("joint", 7.5)):
        expected = starts.clone()
        for _ in range(5):
            expected = expected + 0.1 * expected + scale
        torch.testing.assert_close(row[name], expected)
    assert not set(matched.CELLS).intersection(matched.s28.DEFAULT)


def test_matched_budget_and_paired_arms(matched, monkeypatch):
    s28 = matched.s28
    monkeypatch.setattr(matched, "N", 4)
    monkeypatch.setattr(matched, "bench", lambda: SimpleNamespace(
        unet=SimpleNamespace(requires_grad_=lambda flag: None, enable_gradient_checkpointing=lambda: None)))
    monkeypatch.setattr(matched, "load_factors", lambda name: {"proj": None})
    teacher = [{"states": i} for i in range(4)]
    monkeypatch.setattr(s28, "teacher", lambda b, cfg, n: teacher)
    monkeypatch.setattr(matched, "matched_targets", lambda b, data: None)
    calls = []

    def record(b, name, layers, data, form, steps, guidance, epochs, *, target_key):
        assert data is teacher and target_key == name
        assert (form, steps, guidance, epochs) == ("free", 4, 1., matched.EPOCHS)
        calls.append(name)
        return {"proj": torch.full((4, 2), float(len(calls)))}, {}

    monkeypatch.setattr(s28, "fit_vector", record)
    matched.train()
    matched.train()  # does not refit completed cells
    assert calls == list(matched.CELLS)
    monkeypatch.setattr(matched, "coco_items", lambda n: [{"image_id": i, "caption": str(i)} for i in range(n)])
    arms = {}

    def record_arms(b, layers, items, generated, root, tag):
        assert len(items) == 4 and tag is None
        arms.update(generated)

    monkeypatch.setattr(s28, "generate_arms", record_arms)
    matched.images(4)
    assert set(arms) == set(matched.ARMS)
    assert all(a[:2] == (4, 1.) for a in arms.values())
    assert arms["base"][2] is None
    assert (arms["sum"][2]["proj"] == 3).all()
    with pytest.raises(ValueError, match="development"):
        matched.images(5001)
    with pytest.raises(ValueError, match="inconsistent"):
        matched.images(5)  # do not append to an unrelated score cache

    (matched.ROOT / "scorer.json").write_text("{}")
    for arm, shift in zip(matched.ARMS, (0, 2, 4, 10, 7)):
        np.save(matched.ROOT / f"pick_{arm}.npy", np.array([2., 4., 1., 9.]) + shift)
    matched.table()
    report = json.loads(matched.RESULT.read_text())
    assert report["development_only"] and report["n_captions"] == 4
    for name, expected in (("training_target_interaction", 4), ("deployment_interaction", 1), ("joint_minus_sum", 3)):
        assert report["contrasts"][name] == {"mean": expected, "lo": expected, "hi": expected}


def test_incomplete_factorial_is_not_reported(matched):
    arrays = {name: np.arange(4.) for name in matched.ARMS}
    for broken in (np.arange(3.), np.array([0., 1., 2., np.nan])):
        with pytest.raises(ValueError, match="five arms"):
            matched.contrasts({**arrays, "joint": broken}, 4)
    arrays.pop("guidance")
    with pytest.raises(ValueError, match="five arms"):
        matched.contrasts(arrays, 4)
