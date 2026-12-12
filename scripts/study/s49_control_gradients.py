"""Study 49: do losses that have nothing to do with few steps point the same way? (plan 1.7)

Studies 14, 15 and 21 took the first gradient step of four few-step losses at the base weights
and found that, layer by layer, it points toward the direction the adapters share. That could be a
property of the network and not of the losses: perhaps any loss moves these layers that way. Here
the same measurement is made for three losses that are controls, with study 21's student (the
base model as a one-step denoiser of a noised photo latent, at one of four timesteps), its random
draws and its chain rule:

  denoise    the base model's own training loss, in the clean latent: the student's prediction
             against the photo's latent. No teacher, no guidance, nothing about steps.
  style      the same loss toward another kind of picture: the photo's latent is replaced by the
             latent of a pixel-art picture of the same caption, made by the base model with the
             pixel-art LoRA of study 24 (25 steps, guidance 7.5), and the prompt has the LoRA's
             trigger words. This is the first step of learning a style.
  unguided   a teacher without guidance: the student's prediction against the base model's own
             answer after MORE_STEPS further DDIM steps from the same noised latent, with no
             guidance anywhere. This one is a few-step loss; what it lacks is the guidance.

Three losses of the earlier studies are also taken again at this study's number of photos, where
their two halves of the photos agreed poorly before (lcd: the consistency loss of study 15; dm and
adv: the distribution-matching and the adversarial loss of study 21), into caches of their own.

    python scripts/study/s49_control_gradients.py [n_photos] [--losses denoise,style,unguided,lcd,dm,adv] [--out FILE]
    Writes results/study/s49_control_gradients.json: per loss, its top direction per layer
    against the shared direction, every adapter and the other gradients; the same from the even
    and from the odd photos; and whether it stays at or below 0.15 with the shared direction,
    the level the plan names for a loss that is unrelated.

The photos are COCO items from 10,000 on (S49_FIRST sets another start), which no score uses.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import s15_loss_gradient as S15  # noqa: E402
import s21_other_losses as S21  # noqa: E402
from adapters import ACCEL, STYLE, load_factors  # noqa: E402
from s1_weights import compare  # noqa: E402
from s2_function import HOSTS, consensus  # noqa: E402
from s14_gradient import unit  # noqa: E402

from wspd import config  # noqa: E402
from wspd.store import device_lock  # noqa: E402

STUDY = config.RUNS / "study"
RESULT = config.RESULTS / "study" / "s49_control_gradients.json"
FIRST = int(os.environ.get("S49_FIRST", 10_000))
RULE = 0.15
MORE_STEPS = 4  # DDIM steps of the unguided teacher from the student's timestep down to zero
STYLE_LORA = "pixel"  # study 24's name for the LoRA that makes the style pictures
LOSSES = ("denoise", "style", "unguided", "lcd", "dm", "adv")
NAMES = {"denoise": "plain denoising", "style": "denoising toward a style", "unguided": "teacher without guidance", "lcd": "consistency (again)", "dm": "distribution matching (again)", "adv": "adversarial (again)"}
EARLIER = {"plain teacher matching (study 14)": S15.PLAIN, "consistency (study 15)": S15.CACHE, "distribution matching (study 21)": S21.CACHES["dm"], "adversarial (study 21)": S21.CACHES["adv"]}


def cache(kind: str, n: int) -> Path:
    return STUDY / f"factors_gradient_{kind}_from{FIRST}_n{n}.pt"


class StyleSetup(S21.Setup):
    """Study 21's photos and draws with every photo's latent replaced by that of a style picture of
    its caption, and the trigger words in the prompt."""

    def __init__(self, n: int):
        super().__init__(n)
        import s24_specificity as S24  # here: its import reads a list of LoRAs that the other losses do not need

        b, wrap = self.b, S24.LORAS[STYLE_LORA][1]
        file = STUDY / f"style_latents_{STYLE_LORA}_{FIRST}_{n}.pt"
        if not file.exists():
            b.install(S24.factors(STYLE_LORA))
            made = []
            for it in self.items:
                picture = S24.guided(b, {**it, "caption": wrap.format(it["caption"])})
                x = torch.from_numpy(picture).float().div(127.5).sub(1).permute(2, 0, 1)[None]
                made.append((b.vae.encode(x.to(b.device)).latent_dist.mode() * b.vae.config.scaling_factor).cpu())
            b.install(None)
            torch.save(made, file)
        self.latents = torch.load(file)
        self.conds = [b.encode(wrap.format(it["caption"])).cpu() for it in self.items]


def to_target(s, kind: str, target) -> dict:
    """The squared distance of the student's prediction to target(i), as a gradient on that prediction."""
    def on_output(i: int, x0):
        d = x0 - target(i)
        return 2 * d / d.numel(), float(d.pow(2).mean())

    return S21.accumulate(s, kind, on_output)


def unguided_answer(s, i: int) -> torch.Tensor:
    """The clean latent the base model reaches from the student's noised latent in MORE_STEPS DDIM steps, without guidance."""
    b, (tau, noise) = s.b, s.own[i][:2]
    cond = s.conds[i].to(b.device)
    z = s.noised(s.latents[i].to(b.device), tau, noise)
    times = [int(round(tau * (MORE_STEPS - k) / MORE_STEPS)) for k in range(MORE_STEPS + 1)]
    x = None
    for t, t_next in zip(times[:-1], times[1:]):
        eps = b.unet(z, t, encoder_hidden_states=cond).sample
        x = S15.clean(eps, z, s.alphas[t])
        z = s.alphas[t_next].sqrt() * x + (1 - s.alphas[t_next]).sqrt() * eps
    return x


def gradients(n: int, wanted: list) -> dict:
    out, setups = {}, {}
    if not torch.cuda.is_available():
        # A backward pass through all 278 layers keeps more than the 11 GB the laptop's GPU is capped
        # at. With checkpointing each block is run again on the way back: the same gradients for more time.
        S15.model().unet.enable_gradient_checkpointing()

    def setup(kind: str):
        key = "style" if kind == "style" else "photos"
        if key not in setups:
            S15.FIRST = FIRST  # study 15's class reads its first photo from here
            setups[key] = StyleSetup(n) if key == "style" else S21.Setup(n)
        return setups[key]

    for kind in wanted:
        file = cache(kind, n)
        if file.exists():
            out[kind] = torch.load(file)
            continue
        if kind == "lcd":  # study 15 writes its own cache: point it at this study's
            S15.FIRST, S15.CACHE = FIRST, file
            out[kind] = S15.gradient(n)
            continue
        s = setup(kind)
        if kind in ("denoise", "style"):
            g = to_target(s, kind, lambda i, s=s: s.latents[i].to(s.b.device))
        elif kind == "unguided":
            g = to_target(s, kind, lambda i, s=s: unguided_answer(s, i))
        else:
            g = {"dm": S21.distribution_matching, "adv": S21.adversarial}[kind](s)
        part = file.with_name(f"{file.name}.part{os.getpid()}")
        torch.save(g, part)
        os.replace(part, file)
        out[kind] = g
    return out


def main() -> None:
    rest = [a for a in sys.argv[1:] if a.isdigit()]
    n = int(rest[0]) if rest else 1600
    wanted = sys.argv[sys.argv.index("--losses") + 1].split(",") if "--losses" in sys.argv else list(LOSSES)
    assert set(wanted) <= set(LOSSES), wanted
    out_path = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else RESULT
    with device_lock():
        grads = gradients(n, wanted)

    factors = {k: load_factors(k) for k in [*ACCEL, *STYLE]}
    targets = {"shared": consensus([factors[h] for h in HOSTS], factors["lcm"]), **factors}
    for name, path in EARLIER.items():
        if path.exists() and path not in [cache(k, n) for k in wanted]:
            targets[name] = unit(torch.load(path)["sum"])
    keep = ("layers", "out_cos_weighted", "out_cos_median", "in_cos_weighted", "random_out_cos", "mismatched_out_cos_weighted", "same_sign_share", "delta_cos_global", "by_block", "by_kind")
    results = {"photos": n, "first_photo": FIRST, "rule_at_most": RULE, "losses": {}}
    for kind, g in grads.items():
        mine = unit(g["sum"])
        r = results["losses"][kind] = {"name": NAMES[kind], "loss_at_base": float(np.mean(g["loss"])), "gradient_top1_energy_share_median": float(np.median(list(g["share_sum"].values()))), "pairs": {}}
        others = {NAMES[k]: unit(grads[k]["sum"]) for k in grads if k != kind}
        for name, f in {**targets, **others}.items():
            r["pairs"][name] = {k: v for k, v in compare(mine, f).items() if k in keep}
        halves = [unit(h) for h in g["halves"]]
        c = compare(halves[0], halves[1])
        r["split_half"] = {"even_vs_odd_photos": {k: c[k] for k in ("out_cos_weighted", "out_cos_median", "in_cos_weighted")}, "each_half_vs_shared": [compare(h, targets["shared"])["out_cos_weighted"] for h in halves]}
        p = r["pairs"]["shared"]
        r["at_most_the_rule"] = bool(p["out_cos_weighted"] <= RULE)
        print(
            f"{NAMES[kind]:30s} with the shared direction {p['out_cos_weighted']:.3f} (mismatched {p['mismatched_out_cos_weighted']:.3f}, random {p['random_out_cos']:.3f}; whole change {p['delta_cos_global']:+.3f}, same sign {100 * p['same_sign_share']:.0f}%)"
            f" | even against odd photos {c['out_cos_weighted']:.3f} | each half with the shared direction {', '.join(f'{x:.3f}' for x in r['split_half']['each_half_vs_shared'])}"
            f" | {'at or below' if r['at_most_the_rule'] else 'ABOVE'} {RULE}", flush=True,
        )
        for name in ("lcm", "hyper4", *others):
            q = r["pairs"][name]
            print(f"    with {name:30s} {q['out_cos_weighted']:.3f} (mismatched {q['mismatched_out_cos_weighted']:.3f})", flush=True)
    out_path.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
