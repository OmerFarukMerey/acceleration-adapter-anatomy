"""Study 21: where do a distribution-matching loss and an adversarial loss point at the base weights?

Studies 14 and 15 took the gradient of a plain teacher-matching loss and of LCM's consistency
loss. DMD2, Flash Diffusion, Hyper-SD and PCM add two other kinds of term, and each needs a
second network. Here each second network is put in the simplest state it has at the start of
training, and the gradient is taken with respect to the student's weights.

The student is the base model used as a one-step denoiser: a COCO photo's latent is noised to
one of the four timesteps of a 4-step schedule (999, 749, 499, 249) and the student predicts
the clean latent. Its prediction is noised again to a random timestep before either loss sees
it, as in DMD2.

  Distribution matching, in DMD2's form. A "real" model (the base model with guidance) and a
  "fake" model of the student's outputs both predict the clean latent, and their difference is
  the gradient on the student's output. Training starts the fake model as a copy of the base
  model, and that is where it is taken here. The difference is then the base model's own
  guidance term.

  Adversarial, with the discriminator design that DMD2, SDXL-Lightning and Flash Diffusion
  share: a small head on the bottleneck features of the frozen base UNet, on noised latents. A
  head that has not been trained gives a gradient without meaning. So a head is first trained
  to tell photo latents from the student's predictions on one half of the images, and the
  student's gradient is taken on the other half. Then the halves swap. A fifth of each
  training half is kept aside, and the head stops at the pass where its loss there is lowest.

The photos are items 500 onward of the fixed COCO order, used for no score. The top direction
per layer of each gradient is compared with every adapter's, with the direction they share and
with the directions of studies 14 and 15.

    python scripts/study/s21_other_losses.py [n_images]
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from adapters import ACCEL, STYLE, load_factors  # noqa: E402
from s1_weights import compare  # noqa: E402
from s2_function import HOSTS, consensus  # noqa: E402
from s14_gradient import CACHE as PLAIN  # noqa: E402
from s14_gradient import FULL, top_factors, unit  # noqa: E402
from s15_loss_gradient import CACHE as LCD  # noqa: E402
from s15_loss_gradient import Data, clean  # noqa: E402

from wspd import config  # noqa: E402

TAUS = (999, 749, 499, 249)  # the student's timesteps
T_MIN, T_MAX = 20, 980  # range of the timestep at which the student's prediction is noised again
GUIDANCE = 7.5  # of the real model
DRAWS, EPOCHS, BATCH = 6, 40, 64  # for the discriminator head: noised copies per image, passes, batch size
VALIDATION = 5  # every fifth training image is kept aside to choose the pass at which the head stops
CACHES = {kind: config.RUNS / "study" / f"factors_gradient_{kind}.pt" for kind in ("dm", "adv")}


class Setup(Data):
    """Study 15's photos and captions with this study's random draws, fixed per image."""

    def __init__(self, n: int):
        super().__init__(n)
        self.n = n
        self.own = []
        for it in self.items:
            gen = torch.Generator().manual_seed(it["image_id"] + 21)
            self.own.append((TAUS[int(torch.randint(0, len(TAUS), (1,), generator=gen))], torch.randn((1, 4, 64, 64), generator=gen), int(torch.randint(T_MIN, T_MAX, (1,), generator=gen)), torch.randn((1, 4, 64, 64), generator=gen)))
        self.conds = [self.b.encode(it["caption"]).cpu() for it in self.items]

    def noised(self, x, t: int, noise):
        a = self.alphas[t]
        return a.sqrt() * x + (1 - a).sqrt() * noise.to(x.device)

    def student(self, i: int):
        """The clean latent the base model predicts in one step from the noised photo."""
        tau, noise = self.own[i][:2]
        z = self.noised(self.latents[i].to(self.b.device), tau, noise)
        return clean(self.b.unet(z, tau, encoder_hidden_states=self.conds[i].to(self.b.device)).sample, z, self.alphas[tau])


def fit_head(head, x, y, x_val, y_val, device, seed: int) -> dict:
    """Trains a discriminator head and leaves it at the pass with the lowest loss on the validation
    features, which come from images the head is not trained on."""
    opt = torch.optim.AdamW(head.parameters(), lr=1e-4, weight_decay=1e-2)
    order, best = torch.Generator().manual_seed(seed), {"loss": float("inf")}
    for epoch in range(EPOCHS):
        with torch.enable_grad():
            for idx in torch.randperm(len(x), generator=order).split(BATCH):
                loss = F.binary_cross_entropy_with_logits(head(x[idx].to(device))[:, 0], y[idx].to(device))
                opt.zero_grad()
                loss.backward()
                opt.step()
        with torch.no_grad():
            logits = torch.cat([head(part.to(device))[:, 0].cpu() for part in x_val.split(BATCH)])
        value = float(F.binary_cross_entropy_with_logits(logits, y_val))
        if value < best["loss"]:
            best = {"loss": value, "pass": epoch + 1, "accuracy": float(((logits > 0).float() == y_val).float().mean()), "state": {k: v.detach().clone() for k, v in head.state_dict().items()}}
    head.load_state_dict(best.pop("state"))
    head.requires_grad_(False)
    return best


def accumulate(s: Setup, kind: str, on_output) -> dict:
    """Factors of minus a loss gradient per layer, from all images and from each half.

    on_output(i, x0) returns the gradient of the loss with respect to the student's prediction x0
    and the loss value. The chain rule then takes it to the weights.
    """
    b = s.b
    weights = {name: b.unet.get_submodule(name).weight for name in sorted(load_factors("lcm"))}
    b.unet.requires_grad_(False)
    for w in weights.values():
        w.requires_grad_(True)
    total = {name: torch.zeros(w.shape) for name, w in weights.items()}
    out = {"n": s.n, "halves": [], "loss": [0.0] * s.n, "tau": [o[0] for o in s.own]}
    t0 = time.time()
    for half in (0, 1):
        for i in range(half, s.n, 2):
            with torch.enable_grad():
                x0 = s.student(i)
            on_x0, out["loss"][i] = on_output(i, x0.detach())
            with torch.enable_grad():
                (x0 * on_x0).sum().backward()  # gradients add up over the images
        grads = {name: w.grad.detach().cpu() for name, w in weights.items()}
        for name, w in weights.items():
            w.grad = None
            total[name] += grads[name]
        out["halves"].append({name: top_factors(-g)[0] for name, g in grads.items()})
        print(f"{kind} half {half} | mean loss {np.mean(out['loss'][half::2]):.5f} | {time.time() - t0:5.0f} s", flush=True)
    b.unet.requires_grad_(False)
    both = {name: top_factors(-g) for name, g in total.items()}
    out["sum"], out["share_sum"] = {k: v[0] for k, v in both.items()}, {k: v[1] for k, v in both.items()}
    return out


def distribution_matching(s: Setup) -> dict:
    """DMD2's generator loss with the fake model at its starting point, the base model."""
    b, empty = s.b, s.b.empty

    def on_output(i: int, x0):
        _, _, t, noise = s.own[i]
        x_t, a, cond = s.noised(x0, t, noise), s.alphas[t], s.conds[i].to(b.device)
        eps_c, eps_u = b.unet(x_t, t, encoder_hidden_states=cond).sample, b.unet(x_t, t, encoder_hidden_states=empty).sample
        fake, real = clean(eps_c, x_t, a), clean(eps_u + GUIDANCE * (eps_c - eps_u), x_t, a)
        p_real, p_fake = x0 - real, x0 - fake
        grad = (p_real - p_fake) / p_real.abs().mean()
        # DMD2's loss is 0.5 * mse(x0, stopgrad(x0 - grad)); its gradient on x0 is grad over the number of elements.
        return grad / grad.numel(), float(0.5 * grad.pow(2).mean())

    return accumulate(s, "dm", on_output)


def adversarial(s: Setup) -> dict:
    """The generator's non-saturating loss against a head trained on the other half of the images."""
    b, device = s.b, s.b.device
    seen = {}
    handle = b.unet.mid_block.register_forward_hook(lambda m, a, out: seen.__setitem__("mid", out))

    def features(x, t: int, cond):
        b.unet(x, t, encoder_hidden_states=cond)
        return seen["mid"]

    def new_head():
        torch.manual_seed(0)
        return torch.nn.Sequential(torch.nn.Conv2d(1280, 256, 1), torch.nn.SiLU(), torch.nn.Conv2d(256, 256, 4, 2, 1), torch.nn.SiLU(), torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Linear(256, 1)).to(device)

    # Bottleneck features of photo latents and of the student's predictions, each noised DRAWS times.
    t0, feats, taus = time.time(), {"real": [], "fake": []}, torch.tensor([o[0] for o in s.own])
    for i in range(s.n):
        cond, sets = s.conds[i].to(device), {"real": s.latents[i].to(device), "fake": s.student(i)}
        for label, x in sets.items():
            gen = torch.Generator().manual_seed(s.items[i]["image_id"] + (100 if label == "real" else 200))
            ts = torch.randint(T_MIN, T_MAX, (DRAWS,), generator=gen)
            feats[label].append(torch.cat([features(s.noised(x, int(t), torch.randn((1, 4, 64, 64), generator=gen)), int(t), cond).cpu() for t in ts]))
    feats = {k: torch.stack(v) for k, v in feats.items()}  # images x DRAWS x 1280 x 8 x 8
    print(f"adv features of {s.n} images x {DRAWS} draws | {time.time() - t0:5.0f} s", flush=True)

    heads, report = [], []
    def pairs(images):
        """Features and labels of the photo latents (1) and the student's predictions (0) of some images."""
        return torch.cat([feats["real"][images].flatten(0, 1), feats["fake"][images].flatten(0, 1)]), torch.cat([torch.ones(len(images) * DRAWS), torch.zeros(len(images) * DRAWS)])

    for half in (0, 1):  # the head for the images of this half is trained on the other half
        other, held = torch.arange(1 - half, s.n, 2), torch.arange(half, s.n, 2)
        aside = torch.arange(len(other)) % VALIDATION == 0
        train = other[~aside]
        head = new_head()
        r = {"stopped": fit_head(head, *pairs(train), *pairs(other[aside]), device, half)}
        logit = lambda f: torch.cat([head(part.to(device))[:, 0].cpu() for part in f.flatten(0, 1).split(BATCH)]).view(len(f), DRAWS)  # noqa: E731
        real, fake = logit(feats["real"][held]), logit(feats["fake"][held])
        r |= {"accuracy_on_held_out_images": float(((real > 0).float().mean() + (fake < 0).float().mean()) / 2), "accuracy_on_training_images": float(((logit(feats["real"][train]) > 0).float().mean() + (logit(feats["fake"][train]) < 0).float().mean()) / 2)}
        r["held_out_accuracy_by_student_timestep"] = {str(tau): float(((real[taus[held] == tau] > 0).float().mean() + (fake[taus[held] == tau] < 0).float().mean()) / 2) for tau in TAUS}
        heads.append(head)
        report.append(r)
        print(f"adv head for half {half} | stopped after pass {r['stopped']['pass']} of {EPOCHS} | accuracy on its training images {r['accuracy_on_training_images']:.3f} | on the held-out images {r['accuracy_on_held_out_images']:.3f} | by student timestep {r['held_out_accuracy_by_student_timestep']}", flush=True)
    feats.clear()  # the features are no longer needed; this frees their memory

    def on_output(i: int, x0):
        _, _, t, noise = s.own[i]
        x_t = s.noised(x0, t, noise).requires_grad_(True)
        with torch.enable_grad():
            loss = F.softplus(-heads[i % 2](features(x_t, t, s.conds[i].to(device)))).mean()
            grad = torch.autograd.grad(loss, x_t)[0]
        return s.alphas[t].sqrt() * grad, float(loss)  # x_t is sqrt(alpha_t) times x0 plus noise

    out = accumulate(s, "adv", on_output)
    handle.remove()
    out["heads"] = report
    return out


def main() -> None:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    grads, setup = {}, None
    for kind, compute in (("dm", distribution_matching), ("adv", adversarial)):
        if CACHES[kind].exists():
            grads[kind] = torch.load(CACHES[kind])
            continue
        setup = setup or Setup(n)
        grads[kind] = compute(setup)
        torch.save(grads[kind], CACHES[kind])

    factors = {k: load_factors(k) for k in [*ACCEL, *STYLE]}
    targets = {"shared": consensus([factors[h] for h in HOSTS], factors["lcm"]), **factors}
    for key in FULL:
        path = config.RUNS / "study" / f"factors_{key}.pt"
        if path.exists():
            targets[key] = {name: v[:3] for name, v in torch.load(path).items()}
    for name, path in (("plain_loss_gradient", PLAIN), ("consistency_loss_gradient", LCD)):
        if path.exists():
            targets[name] = unit(torch.load(path)["sum"])
    keep = ("layers", "out_cos_weighted", "out_cos_median", "in_cos_weighted", "random_out_cos", "mismatched_out_cos_weighted", "same_sign_share", "delta_cos_global", "by_block", "by_kind")
    results = {"images": n, "student_timesteps": list(TAUS), "guidance_of_the_real_model": GUIDANCE, "renoise_range": [T_MIN, T_MAX], "losses": {}}
    names = {"dm": "distribution_matching", "adv": "adversarial"}
    for kind, g in grads.items():
        r = results["losses"][names[kind]] = {"loss_at_base": float(np.mean(g["loss"])), "gradient_top1_energy_share_median": float(np.median(list(g["share_sum"].values()))), "pairs": {}}
        others = {names[k]: unit(grads[k]["sum"]) for k in grads if k != kind}
        for name, f in {**targets, **others}.items():
            r["pairs"][name] = p = {k: v for k, v in compare(unit(g["sum"]), f).items() if k in keep}
            print(f"{names[kind]:21s} gradient vs {name:25s} out {p['out_cos_weighted']:.3f} (median {p['out_cos_median']:.3f}, random {p['random_out_cos']:.3f}, mismatched {p['mismatched_out_cos_weighted']:.3f}) | in {p['in_cos_weighted']:.3f}", flush=True)
        halves = [unit(h) for h in g["halves"]]
        c = compare(halves[0], halves[1])
        r["split_half"] = {"even_vs_odd_images": {k: c[k] for k in ("out_cos_weighted", "out_cos_median", "in_cos_weighted")}, "each_half_vs_shared": [compare(h, targets["shared"])["out_cos_weighted"] for h in halves]}
        print(f"{names[kind]:21s} gradient from even against odd images: out {c['out_cos_weighted']:.3f} | each half vs shared {[round(x, 3) for x in r['split_half']['each_half_vs_shared']]}", flush=True)
        if "heads" in g:
            r["discriminator_heads"] = g["heads"]
    (config.RESULTS / "study" / "s21_other_losses.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
