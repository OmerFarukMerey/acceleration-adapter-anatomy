# Restoring and exporting selected LoRA updates

Studies 65 and 66 use a 12-bit integer mask. Bit `4 * group_index + step` is set for a live update, with zero-based step indices in sampling order.

| Group index | Bits | Adapted modules |
|---|---|---|
| 0 | 0–3 | Self-attention projections under `attn1` |
| 1 | 4–7 | Text cross-attention `attn2.to_k` and `attn2.to_v` |
| 2 | 8–11 | Every remaining adapted module, including cross-attention queries and outputs |

At a live site the branch computes its full update on the current input. At a fixed site the layer receives the Study 40 stepwise mean. There is one addition per layer call. An all-off mask of 0 reproduces the mean arm. An all-on mask of 4095 reproduces the full arm. An empty group has no effect. The per-host map and empty cells are in the run's `routing/<host>/layers.json`.

The calibration cache records the mean squared residual norm per layer, step and position, averaged over 64 calibration trajectories. For each layer and step, subtract the squared norm of its mean from the mean squared update norm. Text keys and values weight the two squared mean norms by 1/77 and 76/77. The group summary sums the per-layer values. Position counts are stored separately. This descriptive energy statistic uses no scored captions.

## Planning and exporting

Run from the repository root in the project environment. The study scripts are importable with `PYTHONPATH=scripts/study`. Use the study CLI for experiment execution and workload accounting. The snippets below describe the Python API for a single model.

Given an initialized S63 engine `e` and a mask selected on development data, the in-memory view shares existing tensors. This allows twelve separate S65 checks without duplicating the full checkpoint. The exported file is independent of that view.

```python
from pathlib import Path
import s66_compact as compact

cat = compact.catalog(e)
cost = compact.sizes(cat)               # 4096 exact serialized byte counts
model = compact.Compact.from_engine(e, mask)
path = Path("hybrid.safetensors")
receipt = compact.export(e, mask, path)
assert receipt["actual_bytes"] == cost[mask]
baseline = compact.export_svd(e, cost[mask], Path("svd.safetensors"))
assert baseline["actual_bytes"] <= cost[mask]
```

`estimate(cat, mask)` and `estimate_svd(cat, budget)` only read the JSON catalog. They return live and shift parameter counts, layer and call counts, tensor bytes, metadata bytes and total file bytes. `toy_catalog` supplies synthetic dimensions for smoke tests only. `parity(e, sanity_case)` uses four single-image runs to check both extremes. `roundtrip(e, sanity_case, mask, path)` uses two to compare a hybrid before and after saving. At all four steps the relative L2 errors in the noise prediction and next latent must each be at most 0.00001. Mean absolute image difference must be at most 0.05 on a 0–255 scale.

## Loading without the full adapter

The following runs in a fresh process with the exported file, the project and the pinned SD 1.5 base. Provide the artifact hash from the corresponding run receipt. Loading may fetch the base model if missing. It never calls the full LoRA loader, reads a means cache or recalibrates. A caller that already holds a clean, matching, unmerged base can supply it as the second argument.

The loader keeps each linear down factor in the transposed memory layout that the
engine's own factors have. The values are the same in either layout, but CUDA matrix
multiplication rounds differently for a row-major tensor, and over four steps that
difference exceeded the reload bound on the first real run. See the
[record of the run](STUDIES_63_67_RESULTS.md#record-of-the-run).

```python
import json
from pathlib import Path
from s66_compact import Compact

path = Path("hybrid.safetensors")
receipt = json.loads(path.with_suffix(".json").read_text())
model = Compact.load(path, expected_sha256=receipt["sha256"])
image = model.generate({
    "target": "a bicycle beside a fountain",
    "stream": {"latent": 4123, "scheduler": 4124},
})
```

The CLI writes a JSON receipt beside each artifact. When using `export` directly, pass the returned `receipt["sha256"]` to the loading process.

## File format and budget

Each file is a single safetensors artifact. Its `s66` metadata contains the schema revision, model and revision, host, sampler, latent shape, FP32 dtype, site shapes, group map, mask and optional per-layer SVD ranks. The one-dimensional `weights` tensor stores layers in sorted name order. Each layer contributes its down and scaled up tensors once if any step is live, followed by the shifts for its fixed steps in order. Text K/V layers store two vectors per fixed step. No stepwise copies of live weights or full weights of fixed-only layers are stored.

An additional live step at a layer that already has live weights removes a stored shift. Consequently a partial mask can cost more bytes than all-on. The estimator includes the 8-byte header length, padded JSON including routing metadata and 4 bytes per FP32 element. Export validates the actual file length and refuses to overwrite different contents. External receipts, shared base weights and experiment logs are outside the adapter byte budget.

The SVD control uses truncated singular factors throughout sampling. It increases the rank of every layer in passes up to the released rank. Within a pass it fills the cheapest increments first, breaking ties by layer name. This gives the largest uniform rank that fits, then allocates spare bytes deterministically. Rank metadata counts toward the same cap. If rank one cannot fit, selection fails explicitly. Compare serialized sizes and report any unused budget.

## GPU timing

Use the S66 benchmark command after export. The corresponding API call is `benchmark(e, sanity_case, path, warmups=2, repeats=5)` on a fresh idle S63 engine, with no other adapter views retained. Run on one otherwise idle CUDA device. The helper temporarily offloads the engine's own adapter tensors. It measures merged full, unmerged full, mean-only and the selected compact artifact one at a time on the same loaded base, batch size one. Full and mean comparison artifacts use the same FP32 format. Merging is charged at load time.

The host timer synchronizes CUDA before and after each recorded sample. Load time covers reading, validating and installing an artifact on an already loaded base. It excludes export, checkpoint download and calibration. Repeated inference includes prompt encoding, four unguided denoiser calls, VAE decoding and the CPU RGB image. Warm-ups are excluded. The report separates load peaks, resident bytes, peak allocated and peak reserved device bytes during repeated inference. These are PyTorch allocator measurements. Operating-system file caches can affect loading, and background CUDA work can affect timing. File size alone establishes neither latency nor peak memory.

The offline tests use a nonlinear CPU fixture with stochastic scheduling. They exercise round trips, exact byte accounting, token grouping, live routing and an independently merged reference. They cannot establish real-model fidelity or GPU speed.
