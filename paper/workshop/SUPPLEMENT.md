# Rank and input dependence in four-step diffusion LoRAs

This archive reproduces the SD3.5 Medium development comparisons from
pair-level data and a diagnostic from calibration vectors. It includes the
native StepX and Turbo settings and a Turbo sensitivity check using the
StepX resolution and schedule. Matched StepX repeats native StepX and is
included once.

## Run locally

Extract the archive to an empty directory. From that directory run the
following with Python and NumPy installed. The checks were tested with
Python 3.13.12 and NumPy 2.5.4. They do not access a network or GPU.

```sh
python paired.py --check
python calibration.py --csv-only
python directions.py --check
```

All three programs check the exported CSV digests and grid completeness. The
first prints arm means, contrasts and pointwise 95% intervals. The
second prints calibration statistics, with proportions on a 0–1 scale.
The third estimates how well each step's mean aligns with the leading
direction of the other three means at the same site.
For a quick check, StepX's native `rank1_minus_full` PickScore should
round to −3.086 and its median retained squared norm to 26.90%.

## Reading the data

* **data/pairs.csv** contains 960 rows. Each panel includes the same
  64 prompt pairs crossed with five arms. A row averages two target
  directions and two streams. `pick` is PickScore in points, `dino` is
  the DINOv2 cosine distance from the same-stream live full image, and
  `diversity` averages the two within-prompt distances between streams.
  The exploratory distance comparison subtracts full diversity from the
  fixed all-directions arm's same-stream distance to full.
* **data/calibration.csv** contains 4,124 site and step combinations.
  `full_sq` and `rank1_sq` are squared norms of the all-directions mean
  correction and its leading-direction counterpart, fitted on the same
  32 full live calibration trajectories. `ratio` is the second divided
  by the first. The median weights each site and step equally. The
  ratio of sums gives larger means more weight. The byte count covers
  one FP32 vector per site and step, excluding file metadata.
* **data/grams.csv** has the six off-diagonal inner products between
  stepwise means at each of 1,031 sites across the three settings.
  The four diagonal entries come from the corresponding full squared
  norms in the calibration CSV. This check reuses the same prompts
  across steps. No generator was run with these alternative directions.

`base` omits the adapter. `full` and `rank1` compute live corrections
using all directions and one direction per layer, respectively. `mean`
and `rank1_mean` use their corresponding fixed vectors. The interaction
is the change from fixing one direction minus the change from fixing all.

The bootstrap resamples 32 color, 16 count, 8 spatial and 8 unrelated
pairs within their tasks, preserving all arms and panels in each of
10,000 draws with seed 67064. This retains the observed task weights.
The estimates are exploratory and unadjusted for multiple comparisons.

The `reports/s67/` directory contains the native prompt and stream
manifest, model receipts, and aggregate tables including semantic outcomes.
The paired script checks the recomputed estimates and intervals against
the archived reports. The `reports/pilot/` directory provides aggregate
SD1.5 tables for the exchange, restoration and storage comparisons.
The archive omits model weights, images, individual detector labels,
legacy COCO results and raw score files. The `--root` extraction options
require the original run archive. Standalone checks cannot verify
image generation or scoring.
