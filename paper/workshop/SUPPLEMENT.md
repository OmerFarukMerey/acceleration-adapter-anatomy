# What Does Diffusion Acceleration Require? Evidence from Fixed and Low-Rank Approximations

Start with [the study index](EVIDENCE.md). It links each of the 67 studies to
the corresponding aggregate records in this archive. The entries in
[data/studies.csv](data/studies.csv) use paths relative to the archive root.
The short summaries are curated. Some studies reanalyze the same outputs.

The earlier studies cover weight structure, replacement, removal, replay,
training controls, cross-model comparisons and the SD1.5 holdout. Studies
63–67 use new development pairs. No locked confirmation or human ratings
are included. The original joint test for Study 45 remains indeterminate.

## Run locally

Extract the archive to an empty directory. From that directory run the
following with Python and NumPy installed. The checks were tested with
Python 3.13.12 and NumPy 2.5.4. They do not access a network or GPU.

```sh
python earlier.py --check
python paired.py --check
python calibration.py --csv-only
python directions.py --check
```

The first command checks Tables 1–6 against the saved reports in
`reports/earlier/` and the paired GenEval rates.

* Table 2 uses each study's own trained rank-64 reference. In S35 the mean
  differences are −0.527 after truncation and −0.013 after direct rank-one
  training. The intervals cover caption sampling for these fitted models.
* In Table 5 we add the fixed-minus-full mean from S45 to the full score
  before subtracting each solver reference. At eight and sixteen evaluations
  we report the larger mean of each pair of recorded solver baselines.
  Fixed rank-one Flash scores 21.027, which is +3.167 relative to its
  own four-evaluation base and −0.465 relative to guided DDIM at 50.
  These comparisons are descriptive. The aggregate data do not permit
  recomputing caption-level intervals from scratch.

The remaining programs check the paired SD3.5 CSV digests and grid
completeness. They print the paired estimates and pointwise 95% intervals,
calibration statistics and the squared alignment of a step's mean with
a direction fit to the other three means. Matched StepX repeats native
StepX and is counted once. For a quick check, StepX's native `rank1_minus_full` PickScore should
round to −3.086 and its median retained squared norm to 26.90%.

## Reading the SD3.5 data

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
and raw image-level score files. A local workspace prefix was removed
from paths in the earlier reports. The `--root` extraction options
require the original run archive. Standalone checks cannot verify
image generation or scoring.
