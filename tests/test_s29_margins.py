"""Study 29 must compare the same image seeds, including across cached studies."""
import json

import numpy as np
import pytest
import torch

from wspd import config


@pytest.fixture
def margins(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(config.ROOT / "scripts" / "study"))
    # The study adapter registry disables gradients at import time.
    with torch.enable_grad():
        import s29_margins as study

    monkeypatch.setattr(study, "FEATS", tmp_path)
    monkeypatch.setattr(study, "RESULT", tmp_path / "margins.json")
    monkeypatch.setattr(study, "DRAWS", 25)
    monkeypatch.setattr(study, "CAPTIONS", 12)
    monkeypatch.setattr(study, "FRESH", 4)
    monkeypatch.setattr(study, "TRANSFER_CAPTIONS", 8)
    monkeypatch.setattr(study, "TRAINED_CAPTIONS", 6)
    return study


def test_single_seed_forms_transfer_and_training_use_seed_zero(margins):
    def save(tag, arm, value, n):
        x = np.arange(n) + float(value)
        if arm.startswith("none_") or arm == "base4_guided":
            x[::2] += .125
            x[1::2] -= .125
        np.save(margins.FEATS / f"{tag}pick__{arm}.npy", x)

    for seed in range(3):
        tag = f"seed{seed}_" if seed else ""
        shift = 12 * seed
        for arm, base in (("none_ddim", 0), ("none_lcm", 2), ("none_tcd", 2), ("base4_guided", 6), ("ref_base25", 8)):
            save(tag, arm, base + shift, margins.CAPTIONS)
        for h in margins.HOSTS:
            save(tag, f"{h}_full", 10 + shift, margins.CAPTIONS)
            for form in ("rank1", "const", "const2"):
                save(tag, f"{h}_{form}", 10 + shift + seed, margins.CAPTIONS)
            if seed == 0:
                save(tag, f"{h}_const_step", 8, margins.CAPTIONS)
                save("transfer_", f"{h}_full", 10, margins.TRANSFER_CAPTIONS)
                save("transfer_", f"{h}_loo", 9, margins.TRANSFER_CAPTIONS)
    for i, suffix in enumerate(("", "_s1", "_s2")):
        for variant in ("strength_lr", "bias_adam", "gradient_lr", "random_lr"):
            save("long_", f"trained_{variant}_n2000_e4_cos{suffix}", 7 + i, margins.TRAINED_CAPTIONS)
    for sampler in ("ddim", "lcm", "tcd"):
        save("transfer_", f"none_{sampler}", 0, margins.TRANSFER_CAPTIONS)

    margins.main()
    result = json.loads(margins.RESULT.read_text())
    forms = result["hosts"]["lcm"]["forms"]
    step = forms["const_step"]
    assert step["seeds"] == 1
    assert step["minus_full"] == {"mean": -2, "lo": -2, "hi": -2, "captions": 12}
    assert step["minus_full_fresh_captions"]["mean"] == -2
    assert step["kept_against_no_guidance"]["share"] == 0.8
    assert step["kept_against_own_sampler"]["share"] == 0.75
    assert step["kept_against_guided_base"]["share"] == 0.5
    assert forms["const2"]["seeds"] == 3
    assert forms["const2"]["minus_full"]["mean"] == 1
    assert result["transfer"]["lcm"]["kept_against_guided_base"]["share"] == 0.75
    trained = result["trained"]["bias_adam"]
    assert trained["minus_guided_base"]["mean"] == 2
    assert trained["minus"]["lcm"]["mean"] == -2


def test_incomplete_seed_cache_does_not_change_the_pairing(margins):
    np.save(margins.FEATS / "pick__a.npy", np.ones(margins.CAPTIONS))
    np.save(margins.FEATS / "seed2_pick__a.npy", np.ones(margins.CAPTIONS))
    with pytest.raises(FileNotFoundError, match="seed1_pick__a"):
        margins.scores("a")
    np.save(margins.FEATS / "seed1_pick__a.npy", np.ones(margins.CAPTIONS - 1))
    with pytest.raises(ValueError, match="seed1_pick__a"):
        margins.scores("a")


def test_zero_or_negative_gains_are_suppressed(margins):
    floor = np.ones(10)
    for x in (floor, floor - 1, np.arange(10) - 10, np.arange(10) - 4):
        assert margins.share(x, floor, x, np.random.default_rng(0)) is None
    assert "n/a" in margins.pct(None)
