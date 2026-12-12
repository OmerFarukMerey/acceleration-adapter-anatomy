"""Study 43: is the guidance in the weights? Twins that differ in where the guidance is (weights only).

Two releases come in versions that differ in how guidance is used. PCM's "smallcfg" adapters are
meant for little or no guidance and its "normalcfg" adapters for an ordinary guidance scale.
Hyper-SD's 8-step LoRA has a plain version, used without guidance, and a "CFG" version that
leaves guidance to the sampler. If what a few-step adapter adds were mostly stored guidance, the
twin that leaves guidance outside should be another change: less of one direction per layer, or
along another direction. No image is made. Per adapter and per pair of twins:

  top direction      the share of the change's energy that its top direction per layer holds
  twins              |cosine| between the twins' top output directions, layers weighted as in
                     study 1, and with layers of equal shape mismatched; the cosine of the two
                     whole changes; the size of one change against the other
  shared direction   |cosine| of each twin's top output direction with the direction that the
                     other four methods share (study 2's consensus, built without the twin's own
                     method, so that a twin is not compared with itself)
  difference         the change that leads from the twin with guidance stored to the twin with
                     guidance outside, factorized per layer: its size against the twins', the
                     share of it that its top direction holds, and that direction's |cosine|
                     with each twin's top direction and with the shared one

    python scripts/study/s43_guidance_weights.py [--pairs name=outside,inside ...] [--out FILE]
    Writes results/study/s43_guidance_weights.json. Four files beyond the earlier studies' are
    fetched from the two releases on first use (about 0.7 GB). --pairs compares other adapters
    that are already cached, to try the code.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from adapters import ADAPTERS, Adapter, factorize, load_factors  # noqa: E402
from s1_weights import compare, profile  # noqa: E402
from s2_function import HOSTS, consensus  # noqa: E402

from wspd import config  # noqa: E402

RESULT = config.RESULTS / "study" / "s43_guidance_weights.json"
_PCM, _HYPER = ADAPTERS["pcm"], ADAPTERS["hyper8"]
# Not in adapters.ADAPTERS: that list is what the first studies loop over.
EXTRA = {
    "pcm_normal4": Adapter(_PCM.repo, "sd15/pcm_sd15_normalcfg_4step_converted.safetensors", _PCM.rev, _PCM.family, "ddim", 4),
    "pcm_normal8": Adapter(_PCM.repo, "sd15/pcm_sd15_normalcfg_8step_converted.safetensors", _PCM.rev, _PCM.family, "ddim", 8),
    "pcm_small8": Adapter(_PCM.repo, "sd15/pcm_sd15_smallcfg_8step_converted.safetensors", _PCM.rev, _PCM.family, "ddim", 8),
    "hyper8_cfg": Adapter(_HYPER.repo, "Hyper-SD15-8steps-CFG-lora.safetensors", _HYPER.rev, _HYPER.family, "ddim", 8),
}
# pair -> (the twin that leaves guidance outside, the twin with guidance stored)
PAIRS = {"PCM, 4 steps": ("pcm_normal4", "pcm"), "PCM, 8 steps": ("pcm_normal8", "pcm_small8"), "Hyper-SD, 8 steps": ("hyper8_cfg", "hyper8")}


def method(key: str) -> str:
    """Which of the five methods of the panel a file belongs to."""
    return "pcm" if key.startswith("pcm") else "hyper4" if key.startswith("hyper") else key


def difference(fa: dict, fb: dict) -> dict:
    """The change a minus the change b, factorized per layer like an adapter (rank up to the two ranks added)."""
    out = {}
    for n in fa:
        if n in fb:
            (ua, sa, va), (ub, sb, vb) = fa[n], fb[n]
            out[n] = factorize(torch.cat([ua * sa, -(ub * sb)], 1), torch.cat([va, vb], 0), 1.0)
    return out


def energy(f: dict) -> float:
    return sum(float(s.double().pow(2).sum()) for _, s, _ in f.values())


def main() -> None:
    pairs = dict(PAIRS)
    if "--pairs" in sys.argv:
        given = [a for a in sys.argv[sys.argv.index("--pairs") + 1 :] if "=" in a and not a.startswith("--")]
        pairs = {name: tuple(keys.split(",")) for name, keys in (a.split("=", 1) for a in given)}
    out_path = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else RESULT
    hosts = {h: load_factors(h) for h in HOSTS}
    keys = sorted({k for pair in pairs.values() for k in pair})
    factors = {k: hosts[k] if k in hosts else load_factors(k, adapter=EXTRA.get(k)) for k in keys}
    # The direction the other four methods share, on this adapter's layers.
    shared = {k: consensus([hosts[h] for h in HOSTS if h != method(k)], factors[k]) for k in keys}
    results = {"adapters": {}, "pairs": {}, "panel": {}}

    for k in keys:
        p, c = profile(factors[k]), compare(factors[k], shared[k])
        a = EXTRA.get(k) or ADAPTERS[k]
        results["adapters"][k] = {
            "file": a.file, "layers": p["layers"], "rank": p["rank"], "norm": p["norm"], "top1_energy_share": p["top1_energy_share"], "top1_share_median_layer": p["top1_share_median_layer"],
            "shared_direction_of_the_other_four": {"out_cos_weighted": c["out_cos_weighted"], "mismatched_out_cos_weighted": c["mismatched_out_cos_weighted"], "same_sign_share": c["same_sign_share"]},
        }
        print(f"{k:12s} {p['layers']} layers, rank {p['rank']} | top direction holds {100 * p['top1_energy_share']:.0f}% of the energy (median layer {100 * p['top1_share_median_layer']:.0f}%) | size {p['norm']:.2f} | with the other four methods' shared direction {c['out_cos_weighted']:.3f} (mismatched {c['mismatched_out_cos_weighted']:.3f})", flush=True)

    # For scale: each method of the panel against the direction its four peers share.
    for h in HOSTS:
        c = compare(hosts[h], consensus([hosts[o] for o in HOSTS if o != h], hosts[h]))
        results["panel"][h] = {"out_cos_weighted": c["out_cos_weighted"], "mismatched_out_cos_weighted": c["mismatched_out_cos_weighted"]}
    print("the panel's methods with their four peers' shared direction: " + ", ".join(f"{h} {r['out_cos_weighted']:.3f}" for h, r in results["panel"].items()), flush=True)

    for name, (outside, inside) in pairs.items():
        fo, fi = factors[outside], factors[inside]
        c = compare(fo, fi)
        d = difference(fo, fi)
        p = profile(d)
        eo, ei, ed = energy(fo), energy(fi), energy(d)
        to_o, to_i, to_s = compare(d, fo), compare(d, fi), compare(d, shared[outside])
        results["pairs"][name] = {
            "guidance_outside": outside, "guidance_stored": inside, "layers": c["layers"],
            "out_cos_weighted": c["out_cos_weighted"], "out_cos_median": c["out_cos_median"], "mismatched_out_cos_weighted": c["mismatched_out_cos_weighted"],
            "in_cos_weighted": c["in_cos_weighted"], "cos_of_whole_changes": c["delta_cos_global"], "same_sign_share": c["same_sign_share"],
            "size_outside_against_stored": (eo / ei) ** 0.5,
            "difference": {
                "size_against_outside": (ed / eo) ** 0.5, "size_against_stored": (ed / ei) ** 0.5,
                "top1_energy_share": p["top1_energy_share"], "top1_share_median_layer": p["top1_share_median_layer"],
                "out_cos_with_outside": to_o["out_cos_weighted"], "out_cos_with_stored": to_i["out_cos_weighted"],
                "out_cos_with_shared_direction": to_s["out_cos_weighted"], "mismatched_out_cos_with_shared_direction": to_s["mismatched_out_cos_weighted"],
            },
        }
        r = results["pairs"][name]
        print(
            f"\n{name}: {outside} (guidance outside) against {inside} (guidance stored), {c['layers']} layers\n"
            f"  top output directions {r['out_cos_weighted']:.3f} (median layer {r['out_cos_median']:.3f}, mismatched {r['mismatched_out_cos_weighted']:.3f}) | input side {r['in_cos_weighted']:.3f} | whole changes {r['cos_of_whole_changes']:+.3f} | same sign in {100 * r['same_sign_share']:.0f}% of layers | size {r['size_outside_against_stored']:.2f} of the stored twin's\n"
            f"  the difference: {r['difference']['size_against_outside']:.2f} of the outside twin's size, {r['difference']['size_against_stored']:.2f} of the stored twin's | its top direction holds {100 * p['top1_energy_share']:.0f}% of it"
            f" | that direction with the outside twin's {to_o['out_cos_weighted']:.3f}, with the stored twin's {to_i['out_cos_weighted']:.3f}, with the shared direction {to_s['out_cos_weighted']:.3f} (mismatched {to_s['mismatched_out_cos_weighted']:.3f})",
            flush=True,
        )
    out_path.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
