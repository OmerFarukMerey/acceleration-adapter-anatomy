"""Study 27: against what is the agreement between methods high?

Study 1 compared the adapters' top output directions per layer with random vectors (0.02 to
0.03), with layers of equal shape mismatched, and with style LoRAs. A layer's outputs do not
fill their space evenly, so two directions that both follow the activations would agree far
more than random vectors do. Two further references, both from the base model's own activations
on the 16 development prompts (4 DDIM steps, no guidance):

  activation null   pairs of directions drawn from a Gaussian with the layer's output covariance
                    (and, separately, with its uncentred second moment, which includes the mean
                    output). Per layer: the mean and the 99th percentile of |cosine|. The agreement
                    of two adapters is a weighted mean over layers, so the same weighted mean is
                    also formed under the null, once per draw: its mean, spread and 99th percentile.
  style LoRAs       the same comparison for three style LoRAs against the five methods and against
                    each other: trained LoRAs that were not trained for few steps.
  mean and top      |cosine| of each adapter's top direction with the layer's mean output and
                    with the first principal direction of its outputs.

And a comparison that has a sign. A top direction is defined up to sign; the bias is not:
  bias              per layer, the mean of what the adapter adds to the layer's output (study 22),
                    on the adapter's own sampling path and on the base model's path (weight
                    change times the base model's mean input). Signed cosine between methods,
                    with the mismatched-layer control of study 1. The style LoRAs' biases on the
                    base model's path are compared with the methods' the same way.

    python scripts/study/s27_nulls.py        # needs study 22's fit; writes results/study/s27_nulls.json
"""
from __future__ import annotations

import gc
import json
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from adapters import bench, load_factors  # noqa: E402
from s12_ablation import sample  # noqa: E402
from s22_necessity import fit, measure, reads_prompt  # noqa: E402

from wspd import config  # noqa: E402
from wspd.splits import dev_items  # noqa: E402
from wspd.store import device_lock  # noqa: E402

HOSTS = ["lcm", "tcd", "pcm", "hyper4", "flash"]
RESULT = config.RESULTS / "study" / "s27_nulls.json"
PAIRS = 2000  # pairs of directions drawn per layer
STYLES = {"pixel": "style_pixel", "monet_a": "style_monet_a", "monet_b": "style_monet_b"}  # study 1's controls
WIDE = 4096  # layers with more outputs are summed off the GPU and decomposed in single precision


def moments(b, names: list, dev: list) -> dict:
    """Per layer: the mean and the uncentred second moment of the base model's output, over prompts,
    steps and positions."""
    total, mean, calls = {}, {}, defaultdict(int)

    def hook(n):
        def run(module, args, output):
            y = (output[0].flatten(1).T if output.dim() == 4 else output.reshape(-1, output.shape[-1])).float()  # positions x width
            m, mu = (y.T @ y) / len(y), y.mean(0)
            if len(mu) > WIDE:  # the widest layers (10,240 outputs, a 0.4 GB matrix each) are summed off the GPU
                m, mu = m.cpu(), mu.cpu()
            if n in total:
                total[n] += m
                mean[n] += mu
            else:
                total[n], mean[n] = m, mu
            calls[n] += 1
        return run

    handles = [b.unet.get_submodule(n).register_forward_hook(hook(n)) for n in names]
    try:
        for it in dev:
            sample(b, it, "ddim")
    finally:
        for h in handles:
            h.remove()
    # Kept in single precision; main() turns one layer at a time into double precision.
    out = {}
    for n in names:
        out[n] = ((mean.pop(n) / calls[n]).cpu(), (total.pop(n) / calls[n]).cpu())
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    return out


def null(second: torch.Tensor, seed: int) -> dict:
    """|cosine| between pairs of draws from a zero-mean Gaussian with this second moment."""
    w, v = torch.linalg.eigh(second)
    half = v * w.clamp_min(0).sqrt()
    # The draws are made in double precision and cast, so a layer gets the same draws in either precision.
    g = torch.randn(2, PAIRS, len(w), dtype=torch.float64, generator=torch.Generator().manual_seed(seed)).to(half.dtype) @ half.T
    c = torch.nn.functional.cosine_similarity(g[0].double(), g[1].double(), dim=-1).abs().numpy()
    p = (w.clamp_min(0) / w.clamp_min(0).sum()).double()
    return {"mean": float(c.mean()), "p99": float(np.percentile(c, 99)), "draws": c.astype(np.float32), "top": v[:, -1].double().clone(), "effective_rank": float(1 / (p**2).sum())}


def against_null(fa: dict, fb: dict, layers: dict) -> dict:
    """|cosine| between the top output directions of two adapters in the layers they share, weighted
    as in study 1, against the layers' nulls. Layer by layer the seen value is held against the
    null's 99th percentile. The weighted mean over layers is held against the same weighted mean
    under the null, formed once per draw (the draws of different layers are independent)."""
    shared = [n for n in fa if n in fb and n in layers]
    w = np.array([float(fa[n][1].norm() * fb[n][1].norm()) for n in shared])
    seen = np.array([abs(float(fa[n][0][:, 0] @ fb[n][0][:, 0])) for n in shared])
    order = np.argsort(-w)
    heavy = order[: int(np.searchsorted(np.cumsum(w[order]) / w.sum(), 0.9)) + 1]  # the layers that hold 90% of the weight
    row = {"layers": len(shared), "out_cos_weighted": float(seen @ w / w.sum()), "layers_with_90pct_of_weight": len(heavy)}
    for kind in ("centred", "uncentred"):
        m = np.array([layers[n][kind]["mean"] for n in shared])
        p = np.array([layers[n][kind]["p99"] for n in shared])
        pooled = (np.stack([layers[n][kind]["draws"] for n in shared]).astype(np.float64) * w[:, None]).sum(0) / w.sum()
        row[kind] = {
            "null_mean_weighted": float(m @ w / w.sum()), "null_p99_weighted": float(p @ w / w.sum()),
            "weight_share_above_p99": float(w[seen > p].sum() / w.sum()),
            "heavy_layers_above_p99": float((seen[heavy] > p[heavy]).mean()),
            "heavy_layers_above_p99_count": int((seen[heavy] > p[heavy]).sum()),
            "heavy_layers_above_null_mean": float((seen[heavy] > m[heavy]).mean()),
            "smallest_margin_in_heavy_layers": float((seen[heavy] - p[heavy]).min()),
            "weighted_mean_under_null": {"mean": float(pooled.mean()), "sd": float(pooled.std(ddof=1)), "p99": float(np.percentile(pooled, 99)), "max": float(pooled.max())},
            "seen_in_sd_above_null": float((row["out_cos_weighted"] - pooled.mean()) / pooled.std(ddof=1)),
        }
    return row


def show(a: str, c: str, row: dict) -> None:
    cen, unc = row["centred"], row["uncentred"]
    pooled = cen["weighted_mean_under_null"]
    print(
        f"{a:7s} {c:7s} seen {row['out_cos_weighted']:.3f} | activation null mean {cen['null_mean_weighted']:.3f}, 99th {cen['null_p99_weighted']:.3f} (uncentred {unc['null_mean_weighted']:.3f}, {unc['null_p99_weighted']:.3f})"
        f" | heavy layers above the 99th percentile {100 * cen['heavy_layers_above_p99']:.0f}% ({100 * unc['heavy_layers_above_p99']:.0f}%), above the null's mean {100 * cen['heavy_layers_above_null_mean']:.0f}%"
        f" | the weighted mean under the null {pooled['mean']:.3f} ± {pooled['sd']:.3f}, 99th {pooled['p99']:.3f}, largest of {PAIRS} {pooled['max']:.3f}: seen is {cen['seen_in_sd_above_null']:+.1f} sd"
        f" (uncentred {unc['weighted_mean_under_null']['mean']:.3f} ± {unc['weighted_mean_under_null']['sd']:.3f}, {unc['seen_in_sd_above_null']:+.1f} sd)",
        flush=True,
    )


def bias_vector(parts: dict, mean: dict, n: str) -> torch.Tensor:
    """The bias of one layer as one vector: steps x width, flattened; where the layer reads the
    prompt the start token and the other tokens are weighted by how many tokens they stand for."""
    u, s, _ = parts[n]
    vec = ((mean[n] * s) @ u.T).double()
    if reads_prompt(n):
        vec = vec * torch.tensor([1 / 77, 76 / 77], dtype=torch.float64).sqrt()[None, :, None]
    return vec.flatten()


def signed(biases: dict, a: str, b: str) -> dict:
    shared = [n for n in biases[a] if n in biases[b]]
    cos = lambda x, y: float(x @ y / (x.norm() * y.norm()).clamp_min(1e-30))  # noqa: E731
    w = np.array([float(biases[a][n].norm() * biases[b][n].norm()) for n in shared])
    c = np.array([cos(biases[a][n], biases[b][n]) for n in shared])
    by_shape = defaultdict(list)
    for n in shared:
        by_shape[len(biases[a][n])].append(n)
    mis, mw = [], []
    for group in by_shape.values():
        if len(group) > 1:
            for i, n in enumerate(group):
                other = group[(i + 1) % len(group)]
                mis.append(cos(biases[a][n], biases[b][other]))
                mw.append(float(biases[a][n].norm() * biases[b][other].norm()))
    return {"layers": len(shared), "cos_weighted": float(c @ w / w.sum()), "cos_median": float(np.median(c)), "same_sign_share": float((c > 0).mean()), "mismatched_cos_weighted": float(np.array(mis) @ np.array(mw) / np.sum(mw))}


def main() -> None:
    b = bench()
    factors = {h: load_factors(h) for h in HOSTS}
    dev = [{"caption": it.prompt, "image_id": it.seed} for it in dev_items(16)]
    names = list(factors["lcm"])
    mom = moments(b, names, dev)
    # Everything else that needs the network is read here, so that the model can be dropped before
    # the decompositions below, which take several GB for the widest layers: the coefficient on the
    # base model's path (for the bias there) and study 22's fitted means.
    base_path = {h: measure(b, factors[h], None, dev, lambda it, before: sample(b, it, "ddim", before=before), install=False) for h in HOSTS}
    own_path = {h: fit(b, h) for h in HOSTS}
    styles = {label: load_factors(key) for label, key in STYLES.items()}
    style_path = {label: measure(b, f, None, dev, lambda it, before: sample(b, it, "ddim", before=before), install=False) for label, f in styles.items()}
    del b
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    layers = {}
    for i, n in enumerate(names):
        mu, second = mom.pop(n)
        mu = mu.double()
        if len(mu) <= WIDE:  # a 10,240 x 10,240 matrix would need about 4 GB to decompose in double precision
            second = second.double()
        layers[n] = {"uncentred": null(second, i), "mean": mu / mu.norm().clamp_min(1e-30), "mean_share_of_second_moment": float(mu @ mu / second.trace().double())}
        m = mu.to(second.dtype)
        second -= torch.outer(m, m)  # now the covariance
        del m
        layers[n]["centred"] = null(second, i)
        del second
        if i % 40 == 0:
            print(f"   nulls drawn for {i + 1} of {len(names)} layers", flush=True)
    results = {"dev_prompts": len(dev), "pairs_drawn_per_layer": PAIRS, "pairs": {}, "style_pairs": {}, "adapters": {}, "bias": {}}

    for h in HOSTS:
        f = {n: v for n, v in factors[h].items() if n in layers}
        w = np.array([float(f[n][1].norm() ** 2) for n in f])
        to_mean = np.array([abs(float(f[n][0][:, 0].double() @ layers[n]["mean"])) for n in f])
        to_top = np.array([abs(float(f[n][0][:, 0].double() @ layers[n]["centred"]["top"])) for n in f])
        results["adapters"][h] = {"top_direction_to_mean_output": float(to_mean @ w / w.sum()), "top_direction_to_first_principal_direction": float(to_top @ w / w.sum())}
        print(f"{h:7s} top direction against the layer's mean output {to_mean @ w / w.sum():.3f} | against its first principal direction {to_top @ w / w.sum():.3f}", flush=True)

    for a, c in combinations(HOSTS, 2):
        results["pairs"][f"{a}|{c}"] = row = against_null(factors[a], factors[c], layers)
        show(a, c, row)

    # Trained LoRAs of another kind on the same scale: each style LoRA against each method, and the
    # style LoRAs against each other (two of them were trained for the same style by different people).
    print("\nstyle LoRAs against the methods, and against each other", flush=True)
    for label, fs in styles.items():
        for h in HOSTS:
            results["style_pairs"][f"{label}|{h}"] = row = against_null(fs, factors[h], layers)
            show(label, h, row)
    for a, c in combinations(styles, 2):
        results["style_pairs"][f"{a}|{c}"] = row = against_null(styles[a], styles[c], layers)
        show(a, c, row)

    eff = np.array([layers[n]["centred"]["effective_rank"] for n in names])
    results["layers"] = {"count": len(names), "effective_rank_of_output_covariance_median": float(np.median(eff)), "width_median": float(np.median([len(layers[n]["mean"]) for n in names])), "mean_share_of_second_moment_median": float(np.median([layers[n]["mean_share_of_second_moment"] for n in names]))}
    RESULT.write_text(json.dumps(results, indent=1))  # the nulls are kept if the part below stops

    for label in ("own_path_all_ranks", "own_path_top_direction", "base_path_all_ranks"):
        biases = {}
        for h in HOSTS:
            parts = factors[h] if "all_ranks" in label else {n: (u[:, :1], s[:1], vh[:1]) for n, (u, s, vh) in factors[h].items()}
            mean = own_path[h]["r64" if "all_ranks" in label else "r1"]["on"] if label.startswith("own") else base_path[h]
            biases[h] = {n: bias_vector(parts, mean, n) for n in parts}
        results["bias"][label] = rows = {f"{a}|{c}": signed(biases, a, c) for a, c in combinations(HOSTS, 2)}
        print(f"\nbias, {label}: signed cosine between methods (mismatched layers) | share of layers with the same sign", flush=True)
        for pair, r in rows.items():
            print(f"  {pair:15s} {r['cos_weighted']:+.3f} ({r['mismatched_cos_weighted']:+.3f}) | {100 * r['same_sign_share']:.0f}%", flush=True)

    # The same signed comparison for trained LoRAs of another kind, on the base model's path: each
    # style LoRA's bias against each method's, and the style LoRAs' against each other.
    biases = {h: {n: bias_vector(factors[h], base_path[h], n) for n in factors[h]} for h in HOSTS}
    biases.update({label: {n: bias_vector(f, style_path[label], n) for n in f} for label, f in styles.items()})
    rows = {f"{label}|{h}": signed(biases, label, h) for label in styles for h in HOSTS}
    rows.update({f"{a}|{c}": signed(biases, a, c) for a, c in combinations(styles, 2)})
    results["bias"]["base_path_style_loras"] = rows
    print("\nbias, base_path, style LoRAs: signed cosine (mismatched layers) | share of layers with the same sign", flush=True)
    for pair, r in rows.items():
        print(f"  {pair:15s} {r['cos_weighted']:+.3f} ({r['mismatched_cos_weighted']:+.3f}) | {100 * r['same_sign_share']:.0f}%", flush=True)
    RESULT.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    with device_lock():
        main()
