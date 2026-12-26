"""Offline routing and provenance checks. No weights, network, CUDA, or original caches."""

import copy
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/study"))
import s63_engine as s63  # noqa: E402


CASE = {
    "target": "red bag",
    "partner": "blue bag",
    "host": "lcm",
    "stream": {"latent": 100, "scheduler": 101},
    "alternate": {"latent": 200, "scheduler": 201},
}


class Denoiser(nn.Module):
    """Nonlinear cross-token, spatial and temporal layers with repeated feedback."""

    def __init__(self):
        super().__init__()
        self.attn2 = nn.Module()
        self.attn2.to_v = nn.Linear(3, 3)
        self.attn1 = nn.Module()
        self.attn1.to_q = nn.Linear(3, 3)
        self.proj = nn.Conv2d(3, 3, 1)
        self.time = nn.Linear(3, 3)
        self.fail = False

    def forward(self, x, t, encoder_hidden_states):
        v = self.attn2.to_v(encoder_hidden_states)
        y = self.proj(x).permute(0, 2, 3, 1)
        y = torch.tanh(y + v[:, :1, None] + v[:, 1:].mean(1)[:, None, None])
        time = self.time(x.new_ones(len(x), 3) * t / 4)
        if self.fail:
            raise RuntimeError("injected failure")
        out = self.attn1.to_q(y.flatten(1, 2)) + time[:, None, :]
        return SimpleNamespace(sample=out.transpose(1, 2).reshape_as(x).tanh())


class Scheduler:
    init_noise_sigma = 0.7

    def __init__(self, registry):
        registry.append(self)
        self.streams = []
        self.history = []

    def set_timesteps(self, steps, device):
        self.timesteps = torch.arange(steps - 1, -1, -1, device=device)

    def scale_model_input(self, x, t):
        return x / (1 + 0.1 * t)

    def step(self, y, t, z, *, generator=None, return_dict):
        assert len(z) == 1 and self.timesteps[len(self.history)] == t
        self.streams.append(generator)
        draw = torch.randn(z.shape, generator=generator) if generator is not None else torch.zeros_like(z)
        self.history.append(draw)
        return (0.77 * z + 0.6 * y + 0.14 * draw,)


@pytest.fixture
def runner():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(723)
        model = Denoiser().eval()
        parts, vectors, original = {}, {}, {}
        for name, module in model.named_modules():
            if not hasattr(module, "weight"):
                continue
            original[name] = module.weight.detach().clone()
            parts[name] = (torch.eye(3), torch.tensor([0.40, 0.28, 0.33]), torch.eye(3))
            vectors[name] = torch.randn((4, 2, 3) if name == "attn2.to_v" else (4, 3)) * 0.1

    def install(weights):
        for name, weight in original.items():
            m = model.get_submodule(name)
            m.weight.copy_(weight)
            if weights:
                u, s, v = weights[name]
                m.weight.add_(((u * s) @ v).view_as(weight))

    def encode(text):
        gen = torch.Generator().manual_seed(sum(text.encode()))
        return torch.rand((1, 77, 3), generator=gen)

    vae = SimpleNamespace(
        decode=lambda z: SimpleNamespace(sample=z), config=SimpleNamespace(scaling_factor=1)
    )
    b = SimpleNamespace(unet=model, device="cpu", encode=encode, install=install, vae=vae, sched_cfg=[])
    return s63.Runner(b, parts, vectors, Scheduler, True, shape=(3, 4, 4))


def draw(runner, arm, case=CASE):
    return runner.run(*s63.inputs(case, arm), trace=True)


def same_steps(a, i, b, j=0):
    for left, right in ((a.latents, b.latents), (a.predictions, b.predictions)):
        assert len(left) == len(right) == 4
        for u, v in zip(left, right):
            torch.testing.assert_close(u[i], v[j], rtol=1e-5, atol=2e-6)
    np.testing.assert_array_equal(a.images[i], b.images[j])


def test_real_sanity_path_exercised_on_toy_denoiser(runner):
    result = s63._sanity(runner, CASE)
    assert result["passed"] and result["sites"] == 4
    assert set(result["checks"]) == {
        "hook_vs_merged",
        "identity",
        "donor_vs_standalone",
        "recipient_vs_replay",
        "donor_invariance",
    }
    assert max(result["recipient_effect"]["prediction_relative_l2"]) > 0.01
    json.dumps(result, allow_nan=False)
    assert all(not m._forward_hooks for m in runner.b.unet.modules())


@pytest.mark.parametrize(
    "arm,donor_prompt,stream",
    [
        ("both", "partner", "alternate"),
        ("prompt_only", "partner", "stream"),
        ("noise_only", "target", "alternate"),
        ("reciprocal", "partner", "alternate"),
    ],
)
def test_pair_input_contract_and_scheduler_isolation(runner, arm, donor_prompt, stream):
    mode, pair = s63.inputs(CASE, arm)
    assert mode == ("reciprocal" if arm == "reciprocal" else "direct")
    assert pair == [(CASE[donor_prompt], CASE[stream]), (CASE["target"], CASE["stream"])]
    draw(runner, arm)
    donor, recipient = runner.b.sched_cfg
    assert donor is not recipient and donor.streams[0] is not recipient.streams[0]
    for sched, (_, spec) in zip((donor, recipient), pair):
        assert len(sched.history) == 4 and len({id(g) for g in sched.streams}) == 1
        gen = torch.Generator().manual_seed(spec["scheduler"])
        for recorded in sched.history:
            torch.testing.assert_close(recorded, torch.randn(recorded.shape, generator=gen))
    assert all(torch.equal(x, y) == (arm == "prompt_only") for x, y in zip(donor.history, recipient.history))


@pytest.mark.parametrize("arm", ["both", "prompt_only", "noise_only"])
def test_live_donor_standalone_replay_and_no_return_path(runner, arm):
    _, (donor, target) = s63.inputs(CASE, arm)
    tape = {}
    solo = runner.run("full", [donor], record=tape, trace=True)
    recorded = runner.run("replay", [target], replay=tape, trace=True)
    assert set(tape) == {(step, name) for name in runner.sites for step in range(4)}
    live = draw(runner, arm)
    same_steps(live, 0, solo)
    same_steps(live, 1, recorded)
    changed = runner.run("direct", [donor, ("purple fish", {"latent": 42, "scheduler": 43})], trace=True)
    same_steps(live, 0, changed)
    assert not torch.allclose(live.latents[-1][1], changed.latents[-1][1])


@pytest.mark.parametrize("arm", ["reciprocal", "both", "noise_only", "prompt_only"])
def test_same_input_is_identity(runner, arm):
    identical = dict(CASE, partner=CASE["target"], alternate=CASE["stream"])
    got = draw(runner, arm, identical)
    ref = draw(runner, "full")
    same_steps(got, 0, ref)
    same_steps(got, 1, ref)


def test_reciprocal_has_return_path(runner):
    pair = draw(runner, "reciprocal")
    changed = draw(runner, "reciprocal", dict(CASE, target="puppy"))
    direct = draw(runner, "both")
    assert not torch.allclose(pair.predictions[0][0], changed.predictions[0][0])
    assert not torch.allclose(pair.latents[-1][1], direct.latents[-1][1])


def test_branch_only_and_token_groups(runner):
    z = torch.arange(2 * 3 * 4 * 4).reshape(2, 3, 4, 4).float()
    m = runner.b.unet.proj
    unadapted = m(z)
    with runner._hooks("direct") as (before, _):
        before(0)
        actual = m(z)
    expected = z[:1] * runner.parts["proj"][1][None, :, None, None]
    torch.testing.assert_close(actual, unadapted + expected)
    assert not torch.allclose(actual[0], actual[1])  # recipient keeps its base output
    v = runner.means["attn2.to_v"]
    assert v.shape == (4, 1, 77, 3)
    torch.testing.assert_close(v[:, :, 1:], v[:, :, 1:2].expand(-1, -1, 76, -1))
    assert not torch.equal(v[:, :, :1], v[:, :, 1:2])
    assert runner.means["proj"].shape == (4, 1, 3, 1, 1)
    assert not torch.allclose(draw(runner, "mean").latents[-1], draw(runner, "full").latents[-1])


@pytest.mark.parametrize("arm", ["base", "full", "both", "mean", "reciprocal"])
def test_exception_does_not_leak_hooks(runner, arm):
    clean = draw(runner, "base")
    runner.b.unet.fail = True
    with pytest.raises(RuntimeError, match="injected"):
        draw(runner, arm)
    runner.b.unet.fail = False
    assert all(not m._forward_hooks for m in runner.b.unet.modules())
    same_steps(draw(runner, "base"), 0, clean)


def test_rejects_bad_layout_missing_sites_and_fused_weights(runner):
    _, slots = s63.inputs(CASE, "both")
    with pytest.raises(ValueError, match="conditional slots"):
        runner.run("direct", slots * 2)
    with pytest.raises(ValueError, match="unguided"):
        draw(runner, "both", dict(CASE, guidance=7.5))
    with pytest.raises(RuntimeError, match="missing sites"):
        with runner._hooks("direct") as (before, after):
            before(0)
            after()
    with torch.no_grad():
        runner.b.install(runner.parts)
    with pytest.raises(RuntimeError, match="merged weights"):
        draw(runner, "both")


def test_shared_scheduler_detection_and_ddim_dispatch(runner):
    sched = Scheduler([])
    runner.scheduler = lambda _: sched
    with pytest.raises(ValueError, match="shared scheduler"):
        draw(runner, "both")
    runner.stochastic = False
    draw(runner, "full")
    assert sched.streams == [None] * 4


def test_tokenizer_defenses():
    def tok(text, **kwargs):
        return SimpleNamespace(input_ids=[ord(c) for c in text.lower()])

    assert s63._tokens(tok, [CASE])["prompts"] == 2
    with pytest.raises(ValueError, match="identical CLIP"):
        s63._tokens(tok, [dict(CASE, partner=CASE["target"].upper())])
    with pytest.raises(ValueError, match="truncate"):
        s63._tokens(tok, [dict(CASE, partner="a" * 78)])


def test_rejects_false_calibration_slice_and_cache_tampering(tmp_path):
    path = tmp_path / "fake.json"
    path.write_text('{"annotations": []}')
    with pytest.raises(ValueError, match="S40"):
        s63._calibration_items(path)
    identity = {"host": "lcm", "revision": "r"}
    items = [{"image_id": i, "caption": str(i)} for i in range(64)]
    calls = []

    def compute():
        calls.append(True)
        return {"proj": torch.ones(4, 2)}, {"layers": {}}

    one = s63._calibration(tmp_path, identity, items, compute)
    two = s63._calibration(tmp_path, identity, items, compute)
    assert len(calls) == 1 and one[2] == two[2]
    torch.testing.assert_close(one[0], two[0])
    with pytest.raises(ValueError, match="unverified"):
        s63._calibration(tmp_path, dict(identity, revision="new"), items, compute)
    with pytest.raises(ValueError, match="unverified"):
        s63._calibration(tmp_path, identity, items[::-1], compute)
    (tmp_path / one[2]["energy_file"]).write_bytes(b"{}")
    with pytest.raises(ValueError, match="unverified"):
        s63._calibration(tmp_path, identity, items, compute)


def test_checkpoint_formats_pinned_scaling_and_no_legacy_cache(monkeypatch, tmp_path):
    from safetensors.torch import save_file
    import huggingface_hub

    with torch.no_grad():
        import adapters

    path = tmp_path / "fake.safetensors"
    save_file(
        {
            "lora_unet_attn1_to_q.lora_up.weight": torch.eye(3),
            "lora_unet_attn1_to_q.lora_down.weight": torch.eye(3),
            "lora_unet_attn1_to_q.alpha": torch.tensor(6.0),
            "unet.attn2.to_v.lora.up.weight": torch.eye(3),
            "unet.attn2.to_v.lora.down.weight": -torch.eye(3),
        },
        str(path),
    )

    def local(repo, file, revision):
        assert (repo, file, revision) == ("fake", "fake.safetensors", "pinned")
        return str(path)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", local)
    monkeypatch.setattr(adapters.config, "RUNS", tmp_path)
    spec = SimpleNamespace(repo="fake", file=path.name, rev="pinned")
    parts, checksum = s63._factors(adapters, spec, Denoiser())
    assert checksum == s63._sha(path)
    torch.testing.assert_close(adapters.dense(*parts["attn1.to_q"]), 2 * torch.eye(3))
    torch.testing.assert_close(adapters.dense(*parts["attn2.to_v"]), -torch.eye(3))
    assert list(tmp_path.iterdir()) == [path]


def test_energy_bos_weighting_and_stepwise_groups():
    names = ["m.attn2.to_v", "m.attn1.to_k", "m.proj"]
    vectors = {
        names[0]: torch.tensor([[[2.0], [1.0]]]).expand(4, 2, 1),
        names[1]: torch.ones(4, 1),
        names[2]: torch.ones(4, 1),
    }
    sums = {name: (torch.arange(4.0) + 3) * 64 for name in names}
    stats = s63._energy(vectors, sums, dict(zip(names, [77, 64, 1])), 64)
    assert stats["groups"]["text_kv"] == pytest.approx([v - 80 / 77 for v in range(3, 7)])
    assert stats["groups"]["self_attn"] == stats["groups"]["rest"] == [2, 3, 4, 5]


def test_calibration_reproduces_direct_full_branch_means_and_residuals(runner, monkeypatch):
    # Use S22.measure and S40's on-path definition. Replace only the heavyweight
    # sampler entry with a four-step recurrence through our tiny installed UNet.
    with torch.no_grad():
        import s12_ablation

    values = {k: [] for k in runner.sites}
    handles = []
    for name, (module, down, up) in runner.sites.items():

        def record(m, args, out, name=name, down=down, up=up):
            z = s63._branch(m, args[0], down, up)
            if down.ndim == 4:
                z = z.movedim(1, -1)
            values[name].append(z.reshape(-1, 3))

        handles.append(module.register_forward_hook(record))

    def sample(b, item, sampler, before):
        gen = torch.Generator().manual_seed(item["image_id"])
        z = torch.randn((1, 3, 4, 4), generator=gen)
        for t in range(4):
            before(t)
            z = b.unet(z, t, encoder_hidden_states=b.encode(item["caption"])).sample

    monkeypatch.setattr(s12_ablation, "sample", sample)
    items = [{"image_id": i, "caption": str(i)} for i in range(3)]
    try:
        with torch.no_grad():
            means, stats = s63._fit(runner.b, runner.parts, runner.sites, "dummy", items)
    finally:
        for handle in handles:
            handle.remove()
    for name, rows in values.items():
        raw = torch.stack(rows).reshape(len(items), 4, -1, 3)
        if name == "attn2.to_v":
            expected = torch.stack([raw[:, :, :1].mean((0, 2)), raw[:, :, 1:].mean((0, 2))], 1)
            b = torch.cat([expected[:, :1], expected[:, 1:].expand(-1, 76, -1)], 1)
        else:
            expected = raw.mean((0, 2))
            b = expected[:, None]
        torch.testing.assert_close(means[name], expected)
        direct = (raw - b).square().sum(-1).mean((0, 2))
        assert stats["layers"][name]["residual"] == pytest.approx(direct.tolist(), abs=2e-6)
        assert stats["layers"][name]["positions"] == raw.shape[2]


def test_pipeline_smoke_uses_no_global_rng():
    data = copy.deepcopy(CASE)
    a = [s63.toy_generate(data, arm).tobytes() for arm in s63.ARMS]
    assert len(set(a)) == len(s63.ARMS) and all(len(x) == 32 * 32 * 3 for x in a)
    assert a == [s63.toy_generate(data, arm).tobytes() for arm in s63.ARMS]
    assert data == CASE
