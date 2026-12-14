"""Synthetic S40 insertion, removal and S26 replay checks. No model or dataset access."""

import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from wspd import config


@pytest.fixture
def controls(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(config.ROOT / "scripts" / "study"))
    with torch.enable_grad():  # the adapter registry disables gradients at import
        import s22_necessity as s22
        import s26_fidelity as s26
        import s40_caption_means as s40

    for module in (s40, s22):
        monkeypatch.setattr(module, "FEATS", tmp_path)
        monkeypatch.setattr(module, "STUDY", tmp_path)
    monkeypatch.setattr(config, "RESULTS", tmp_path)
    monkeypatch.setattr(s40, "RESULT", tmp_path / "table.json")
    return s40, s26


class ToyDenoiser(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(3, 3, bias=False)
        self.attn2 = torch.nn.Module()
        self.attn2.to_v = torch.nn.Linear(3, 3, bias=False)

    def forward(self, z, t, encoder_hidden_states):
        return SimpleNamespace(sample=torch.stack((self.proj(z), self.attn2.to_v(encoder_hidden_states))))


def test_matched_forms_on_full_path(controls, monkeypatch):
    s40, s26 = controls
    b = SimpleNamespace(unet=ToyDenoiser(), device="cpu", conds=[])
    name = "attn2.to_v"
    parts = {n: (torch.eye(3), torch.tensor([2., 1., 1.]), torch.eye(3)) for n in ("proj", name)}
    on = {"proj": torch.arange(12.).reshape(4, 3), name: torch.arange(24.).reshape(4, 2, 3)}
    m = {"on": on, "off": {n: x * 3 for n, x in on.items()}}
    monkeypatch.setattr(s40, "rescue_mean", lambda *a: {n: x * 1.5 for n, x in on.items()})
    monkeypatch.setattr(s40, "fit_constants", lambda *a: {"proj": [1, 3, 5, 7]})
    monkeypatch.setattr(s40, "token_constants", lambda *a: {name: torch.tensor([5.] + [-1.] * 76)})
    state = {}
    forms = s40.matched_forms(b, "lcm", parts, m, state)
    assert set(forms) == set(s40.FORMS)
    assert all((weights is None) == (key in ("b64c", "rot64c")) for key, (weights, _) in forms.items())
    x = torch.zeros(1, 77, 3)
    path = [(x, [(x, step, None) for step in range(4)])]

    def replay(form):
        handles = form[1]()
        try:
            return torch.stack(s26.replay(b, path, state)[0]).squeeze(2)
        finally:
            for handle in handles:
                handle.remove()

    # With zero inputs, both weight settings output zero before the hooks.
    got = {key: replay(form) for key, form in forms.items()}
    bias = got["b64c"]
    torch.testing.assert_close(bias[:, 1, 0], on[name][:, 0] * parts[name][1])
    torch.testing.assert_close(bias[:, 1, 1:], (on[name][:, 1:] * parts[name][1]).expand(-1, 76, -1))
    torch.testing.assert_close(got["nc64o"], -bias)
    torch.testing.assert_close(got["nc64c"], -3 * bias)
    torch.testing.assert_close(got["rescue64c"], 0.5 * bias)
    turned = got["rot64c"]
    torch.testing.assert_close(got["nrot64c"], -turned)
    torch.testing.assert_close(turned.norm(dim=-1), bias.norm(dim=-1))
    assert ((turned * bias).sum(-1).abs() <= 1e-5 * bias.square().sum(-1)).all()
    repeat = s26.stepwise_forms(b, parts, m, state)
    torch.testing.assert_close(replay(repeat["rot64c"]), turned, rtol=0, atol=0)
    assert (got["nconst2"][:, 0, :, 0] == -8).all()
    assert (got["nconst2"][:, 1, 0, 0] == -10).all()
    assert (got["nconst2"][:, 1, 1:, 0] == 2).all()
    assert (got["nconst2"][..., 1:] == 0).all()


def test_rescue_fit_is_independent_and_cached(controls, monkeypatch):
    study, _ = controls
    calls = []
    monkeypatch.setattr(study, "coco_items", lambda n: list(range(n)))

    def measure(b, parts, minus, items, run):
        assert minus is None  # measure while the full adapter is running
        calls.append(items)
        return {"proj": torch.ones(4, 3)}

    monkeypatch.setattr(study, "measure", measure)
    for _ in range(2):
        assert study.rescue_mean(None, "lcm", {})["proj"].shape == (4, 3)
    assert calls == [list(range(10128, 10192))]
    assert min(calls[0]) >= max(sum(study.READ), sum(study.CHECK))


def test_replay_requires_matched_calibration_and_never_uses_reserved_prompts(controls, monkeypatch, tmp_path):
    s40, s26 = controls
    monkeypatch.setattr(s26, "STUDY", tmp_path)
    monkeypatch.setattr(sys, "argv", ["s26_fidelity.py", "200", "--hosts", "lcm"])
    with pytest.raises(SystemExit, match="s40_caption_means.py fit"):
        s26.main()
    monkeypatch.setattr(sys, "argv", ["s26_fidelity.py", "5001"])
    with pytest.raises(SystemExit, match="development"):
        s26.main()
    with pytest.raises(SystemExit, match="development"):
        s40.images(5001, 1, ["lcm"])


@pytest.mark.parametrize("weak", ["none_lcm", "none_ddim", None])
def test_report_uses_paired_references_and_suppresses_weak_shares(controls, weak):
    study, _ = controls
    full = np.linspace(20., 22., 32)
    scores = {"lcm_full": full, "none_lcm": np.full(32, 17.), "none_ddim": np.full(32, 19.)}
    if weak:
        scores[weak] = full + np.tile([-1., 1.], 16)  # mean is zero with a positive SE
    for i, name in enumerate(study.FORMS):
        scores[f"lcm_{name}"] = full - i / 2
    for arm, score in scores.items():
        np.save(study.FEATS / f"{study.TAG}_pick__{arm}.npy", score)

    with np.errstate(divide="raise", invalid="raise"):
        study.table()
    host = json.loads(study.RESULT.read_text())["hosts"]["lcm"]
    assert not host["missing_forms"]
    assert host["paired_controls"]["rescue64c_minus_nc64o"]["mean"] == pytest.approx(-1.5)
    removal = host["arms"]["lcm_nc64o"]
    assert removal["minus_full"]["mean"] == pytest.approx(-1)
    for name, field, expected in (("none_lcm", "gain_kept", 0.75), ("none_ddim", "gain_kept_against_ddim", 0.5)):
        if weak == name:
            assert removal[field] is None
        else:
            assert removal[field]["share"] == pytest.approx(expected)
