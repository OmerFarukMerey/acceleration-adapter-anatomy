"""Study 48: is the shared direction a "people like this" direction? Preference models (plan 0.4; weights only).

The few-step adapters raise PickScore, and one of them (Hyper-SD) was trained with a human-preference
reward. So the direction they share could be what any model learns when it is pushed toward images
that people prefer, with or without fewer steps. Two models of Stable Diffusion 1.5 were trained
for preference alone, at the usual step count: SPO, a LoRA, and Diffusion-DPO, a fully fine-tuned
UNet. If the shared direction were a preference direction, they should have it. No image is made.
Per model:

  top direction      the share of its change's energy that its top direction per layer holds
  with each method   |cosine| of its top output direction with the method's, layers weighted as in
                     study 1, and with layers of equal shape mismatched; the cosine of the two
                     whole changes; the share of its change that lies along the method's top
                     direction (study 9's measure)
  with the shared    the same against the direction the five methods share (study 2's consensus)
  direction
The style LoRAs of study 1 are the control level: trained changes that have nothing to do with
few steps. The plan's rule: the preference models agree with the shared direction at that level,
at most 0.10.

    python scripts/study/s48_weight_map.py [--models spo,dpo] [--out FILE]
    Writes results/study/s48_weight_map.json. The two models are fetched on first use (SPO's LoRA
    a few MB, Diffusion-DPO's UNet 3.4 GB); the commit that was fetched is written beside the
    numbers. For Diffusion-DPO, a full fine-tune, the top 64 directions per layer are kept (as in
    study 9): its "whole change" below is that part, and the share of the energy it holds is given.
    Every measure here is unchanged by one scale for the whole file, so a LoRA file that does not
    store its alpha is read with scale 1. The plan's other half, the LoRAs of SD3.5 Medium, is
    not here: it waits for the choice of those files (plan 2.2).
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from adapters import STYLE, factorize, load_factors, unet_layer_names  # noqa: E402
from s1_weights import compare, profile  # noqa: E402
from s2_function import HOSTS, consensus  # noqa: E402

from wspd import config  # noqa: E402

STUDY = config.RUNS / "study"
RESULT = config.RESULTS / "study" / "s48_weight_map.json"
SPO = "SPO-Diffusion-Models/SPO-SD-v1-5_4k-p_10ep_LoRA"
DPO = "mhdang/dpo-sd1.5-text2image-v1"
RULE = 0.10  # the plan's level for "as unrelated as a style LoRA"
# How LoRA files name a layer's two matrices: (pattern of the down matrix, its word, the up matrix's word).
STYLES = (
    (r"lora_unet_(.+)\.lora_down\.weight", "lora_down.weight", "lora_up.weight"),  # kohya: flattened names, alpha beside them
    (r"unet\.(.+)\.lora\.down\.weight", "lora.down.weight", "lora.up.weight"),  # diffusers
    (r"(?:unet\.)?(.+)\.lora_A(?:\.default)?\.weight", "lora_A", "lora_B"),  # PEFT
    (r"unet\.(.+)\.processor\.(to_q|to_k|to_v|to_out)_lora\.down\.weight", "_lora.down.weight", "_lora.up.weight"),  # attention processors
)


def parse(raw: dict, names: dict) -> dict:
    """A LoRA file's UNet part as (u, s, vh) per dotted module name, for the four ways such files
    name their layers. names maps a flattened layer name to the dotted one (adapters.unet_layer_names)."""
    out, seen = {}, 0
    for k in sorted(raw):
        for pattern, down_word, up_word in STYLES:
            m = re.fullmatch(pattern, k)
            if not m:
                continue
            seen += 1
            layer = m.group(1) if len(m.groups()) == 1 else f"{m.group(1)}.{'to_out.0' if m.group(2) == 'to_out' else m.group(2)}"
            dotted = names.get(layer.replace(".", "_"))
            if dotted is not None:  # otherwise a text-encoder layer, or one this UNet does not have
                stem = k[: k.rindex(down_word)]
                down, up = raw[k].float(), raw[stem + up_word + k[k.rindex(down_word) + len(down_word) :]].float()
                alpha = raw.get(stem + "alpha")
                out[dotted] = factorize(up, down, float(alpha) / down.shape[0] if alpha is not None else 1.0)
            break
    assert out, f"no UNet LoRA layer recognised among {len(raw)} keys ({seen} looked like LoRA matrices); first keys: {sorted(raw)[:4]}"
    return out


def commit(repo: str) -> str:
    from huggingface_hub import HfApi

    return HfApi().model_info(repo).sha


def spo(names: dict) -> tuple:
    """SPO's LoRA, factorized like the other adapters (the cache is one that adapters.load_factors
    reads under the key "pref_spo"), and where it came from."""
    cache, where = STUDY / "factors_pref_spo.pt", STUDY / "factors_pref_spo.json"
    if cache.exists() and where.exists():
        return torch.load(cache), json.loads(where.read_text())
    from huggingface_hub import hf_hub_download, list_repo_files
    from safetensors.torch import load_file

    rev = commit(SPO)
    files = sorted(f for f in list_repo_files(SPO, revision=rev) if f.endswith(".safetensors"))
    assert files, f"no .safetensors file in {SPO}"
    file = next((f for f in files if "diffusers" in f.lower()), files[0])  # the same LoRA may be there in two namings
    print(f"spo: {file} of {files} at {rev[:12]}", flush=True)
    out, source = parse(load_file(hf_hub_download(SPO, file, revision=rev)), names), {"repo": SPO, "file": file, "revision": rev}
    torch.save(out, cache)
    where.write_text(json.dumps(source))
    return out, source


def dpo(layers: list) -> tuple:
    """Diffusion-DPO's UNet minus the base model's: per layer the top 64 directions, the whole
    spectrum and the base weight's size (study 9's reading of a full fine-tune)."""
    import s9_full_models as S9

    where = STUDY / "factors_pref_dpo.json"
    if not where.exists():
        from huggingface_hub import list_repo_files

        rev = commit(DPO)
        have = [f for f in ("unet/diffusion_pytorch_model.safetensors", "unet/diffusion_pytorch_model.bin") if f in list_repo_files(DPO, revision=rev)]
        assert have, f"no UNet weights in {DPO}"
        where.write_text(json.dumps({"repo": DPO, "file": have[0], "revision": rev}))
    source = json.loads(where.read_text())
    S9.FULL["pref_dpo"] = S9.Full(source["repo"], source["revision"], source["file"], S9.SD15, "preference (Diffusion-DPO)")
    return S9.factors("pref_dpo", layers), source


def along(f: dict, g: dict, total: float) -> float:
    """Share of f's energy that lies along g's top direction (its unit rank-1 matrix), layer by layer."""
    return sum(float((f[n][0].T @ g[n][0][:, 0] * f[n][1] * (f[n][2] @ g[n][2][0])).sum()) ** 2 for n in f if n in g) / total


def main() -> None:
    wanted = sys.argv[sys.argv.index("--models") + 1].split(",") if "--models" in sys.argv else ["spo", "dpo"]
    out_path = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else RESULT
    names = unet_layer_names()
    hosts = {h: load_factors(h, names) for h in HOSTS}
    shared = consensus([hosts[h] for h in HOSTS], hosts["lcm"])
    results = {"rule_at_most": RULE, "models": {}, "control": {}}
    for key in wanted:
        if key == "spo":
            f, source = spo(names)
            p = profile(f)
            r = {"source": source, "layers": p["layers"], "rank": p["rank"], "top1_energy_share": p["top1_energy_share"], "top1_share_median_layer": p["top1_share_median_layer"]}
            total = p["norm"] ** 2
        elif key == "dpo":
            import s9_full_models as S9

            whole, source = dpo(sorted(hosts["lcm"]))
            f = {n: v[:3] for n, v in whole.items()}
            p = S9.profile(whole)
            total = sum(float((v[3] ** 2).sum()) for v in whole.values())
            r = {"source": source, "layers": p["layers"], "rank": "full", "top1_energy_share": p["top1_energy_share"], "top1_share_median_layer": p["top1_share_median_layer"],
                 "kept_directions": S9.KEEP, "kept_energy_share": sum(float((v[1] ** 2).sum()) for v in whole.values()) / total}
        else:  # any other name is an adapter that is already cached: a way to try the code
            f = load_factors(key, names)
            p = profile(f)
            r = {"source": "cached adapter", "layers": p["layers"], "rank": p["rank"], "top1_energy_share": p["top1_energy_share"], "top1_share_median_layer": p["top1_share_median_layer"]}
            total = p["norm"] ** 2
        results["models"][key] = r
        r["with"] = {}
        print(f"{key:8s} {r['layers']} layers, rank {r['rank']} | top direction holds {100 * r['top1_energy_share']:.0f}% of the energy (median layer {100 * r['top1_share_median_layer']:.0f}%)" + (f" | top {r['kept_directions']} directions hold {100 * r['kept_energy_share']:.0f}%" if "kept_energy_share" in r else ""), flush=True)
        for other, g in {**hosts, "shared direction": shared}.items():
            c = compare(f, g)
            r["with"][other] = w = {k: c[k] for k in ("layers", "out_cos_weighted", "mismatched_out_cos_weighted", "random_out_cos", "in_cos_weighted", "delta_cos_global", "same_sign_share")}
            w["energy_share_along_top_direction"] = along(f, g, total)
            print(f"  {other:16s} top output directions {c['out_cos_weighted']:.3f} (mismatched {c['mismatched_out_cos_weighted']:.3f}, random {c['random_out_cos']:.3f}) | whole changes {c['delta_cos_global']:+.3f} | same sign in {100 * c['same_sign_share']:.0f}% of {c['layers']} layers | {100 * w['energy_share_along_top_direction']:.2f}% of its energy along it", flush=True)
        r["at_control_level"] = bool(r["with"]["shared direction"]["out_cos_weighted"] <= RULE)
        print(f"  with the shared direction {r['with']['shared direction']['out_cos_weighted']:.3f}: {'at' if r['at_control_level'] else 'ABOVE'} the control level of {RULE:.2f}", flush=True)
    # The control level on the same scale: the style LoRAs against the shared direction.
    for key in STYLE:
        c = compare(load_factors(key, names), shared)
        results["control"][key] = {"layers": c["layers"], "out_cos_weighted": c["out_cos_weighted"], "mismatched_out_cos_weighted": c["mismatched_out_cos_weighted"], "delta_cos_global": c["delta_cos_global"]}
    print("style LoRAs with the shared direction: " + ", ".join(f"{k} {r['out_cos_weighted']:.3f}" for k, r in results["control"].items()), flush=True)
    out_path.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
