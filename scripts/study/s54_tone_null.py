"""Study 54: how much of an adapter's PickScore gain appears when the base model's 4-step image is given the adapter image's brightness, contrast, saturation and sharpness, and how much is lost when the adapter's image gets the base image's back? (a control on the score that every share is a share of)

Every share in the studies before this one is a share of a PickScore gain, and a constant vector
per layer is the natural carrier of a shift in mean colour. Study 46's `stats` measures
saturation and contrast per arm and moves nothing; study 26 compares the network's output, not
images. Here no model runs. The arms are made on the CPU from study 7's stored images of the
first captions (seed 0): the base model's 4-step image without guidance (none_<sampler>) and the
full adapter's image of the same caption and noise (<host>_full).

An image is taken to Y, Cb and Cr (the full-range form of JPEG, in floating point), changed
there by one scale and one shift per channel and, where sharpness is matched, one factor per ring
of spatial frequency on Y, and rounded back to RGB once. "Statistics" are the mean and the
standard deviation of Y, Cb and Cr. "Spectrum" is the radially averaged power spectrum of Y
(root mean square amplitude per ring), so that the rings together are the variance of Y and the
two matches ask for the same contrast; it is taken on the image set beside its mirror images,
because a plain transform treats a picture as periodic and a filter then draws stripes along
its borders. The base model's images have far less contrast than the adapters', so the stretch
runs into the ends of the range and the picture falls short of what was set: an arm that is
matched to one image is therefore matched, cut to the range and matched again, 8 times.

Arms per host (lcm, tcd, pcm, hyper4, flash):
  <host>_tone      the base image with the statistics of the adapter's image of the same caption:
                   the brightness, contrast and saturation of the right image, which no fixed
                   transform can know
  <host>_tonespec  the base image with the statistics and the spectrum of the adapter's image
                   (within a round no phase moves): its sharpness too
  <host>_tonefix   one fixed colour grade for every image, fitted on the base images and the
                   adapter's images of COCO items 10,000 to 10,499. Per channel, the deviations
                   from the image's own mean are scaled by the ratio of the two sets' average
                   standard deviations (contrast, saturation), and the image's mean is moved
                   along the least-squares line from the base images' means to the adapter's
                   (brightness, tint). One scale and shift on every pixel would multiply the
                   differences between the images' means by that scale too (two to six times):
                   tried on stored images, it left each image's mean 13 to 27 levels of Y from
                   the adapter's and cut 12 to 20% of the pixels, against 7 to 8 levels and 4
                   to 9% here, and so would make the fixed arms a weaker null than they need be.
  <host>_specfix   the same, then one fixed factor per ring, which takes the average spectrum of
                   those base images to that of the adapter's. A colour grade and a sharpening
                   filter.
  <host>_untone    the adapter's image with the base image's statistics
  <host>_sham      the base image through the conversion and back, nothing changed
The first two are oracles per image, so they are upper bounds: a high value there means nothing
before the fixed arms are read. The fixed transforms are fitted, like every other fit, on
captions from item 10,000 on, of which study 7 makes the two arms for this study alone:

    python scripts/study/s7_quality.py 500 50 --first 10000 --root quality_tonefit --arms 'none_*,*_full'

    python scripts/study/s54_tone_null.py images [n_captions] [block] [--hosts lcm,tcd]
        Makes the arms of the first captions into runs/study/quality_tonenull/. Before any image
        is written it checks that study 7's images are there for every caption it needs (job 01
        of the queue makes those of the first captions, the line above those of the fit) and, on
        caption 0, that the conversion and back returns the image as it was and that each matched
        arm, as the file will hold it, has come at least three quarters of the way to its
        target's statistics. The fixed transforms are fitted once and kept in
        runs/study/tonenull_fixed_10000_500.json, with what the cut to the range leaves of the
        gap on the captions of the fit; how far each arm's images end from their targets is kept
        in runs/study/tonenull_made.json. The base model's arms and the full adapters are linked
        from study 7.
    python scripts/study/s7_score.py --no-fid --tonenull --pruned
    python scripts/study/s54_tone_null.py table
        Per host and arm: PickScore, its difference to the base image and to the adapter's with
        paired bootstrap intervals, and the share of the adapter's gain that the arm keeps; the
        same for CLIP score and, where study 46 has scored them, HPS v2.1 and ImageReward. The
        rule is read on 1,000 captions, five methods, every arm on the same captions. The sham
        must be within 0.02 points of the base arm, or nothing is read. It holds ("the gain is
        not global colour, tone or sharpness") if tonespec keeps at most 20% and untone at least
        85%, each on four methods. If tonespec keeps over 35% on two or more methods the fixed
        arms decide (per method the larger share of tonefix and specfix): over 20% on two or
        more methods it fails, and every share is to be given net of the null; otherwise the
        oracle's knowledge of the single image is the reason. Anything else is in between, and
        the null's row goes into the main table.

S54_WORKERS is the number of processes that make the images (as many as the machine has
processors, 8 at most). WSP_SMOKE=1 is a quick pass through the code (2 captions, a fit on 2),
with files of its own. Everything but the scorer could be tried where this was written: the
image functions on made-up arrays and, in memory, on a few of study 7's stored images; `images`
on made-up pictures; the table and its rule on made-up scores. No score of any of these arms has
been seen.
"""
from __future__ import annotations

import json
import os
import sys
import time
from contextlib import nullcontext
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))

from wspd import config  # noqa: E402

# No sibling study is imported up here: the processes that make the images load this module
# again, and the siblings bring the model libraries with them. They are imported where they are used.
STUDY = config.RUNS / "study"
SMOKE = "_smoke" if os.environ.get("WSP_SMOKE") else ""  # a quick pass through every code path, kept apart from the real run
SOURCE = STUDY / "quality"  # study 7's seed-0 images (s7_quality.ROOT), read and never written
FEATS = STUDY / "quality_features"
ROOT = STUDY / f"quality_tonenull{SMOKE}"  # the scorer looks for runs/study/quality_<tag>
TAG = "tonenullsmoke" if SMOKE else "tonenull"
RESULT = (STUDY if SMOKE else config.RESULTS / "study") / f"s54_tone_null{SMOKE}.json"
HOSTS = ["lcm", "tcd", "pcm", "hyper4", "flash"]
NULLS = ("tone", "tonespec", "tonefix", "specfix", "untone", "sham")
FITTED = ("tonefix", "specfix")  # the arms whose transform is fitted
FIT = (10_000, 2 if SMOKE else 500)  # the captions the fixed transforms are fitted on: the first item of the fixed order, and how many
FITSET = STUDY / "quality_tonefit"  # study 7's two arms of those captions, numbered from 0 (s7_quality.py --first 10000 --root quality_tonefit)
FIXED = STUDY / f"tonenull_fixed_{FIT[0]}_{FIT[1]}{SMOKE}.json"  # the fit; its name carries the captions it was made on
MADE = STUDY / f"tonenull_made{SMOKE}.json"  # how far the arms' images are from their targets, as running means
ROUNDS = 8  # times an image is matched to its target and cut to 0..255 again: the cut moves the statistics that were just set
SCORES = ("clip", "hps", "ir")  # the scores read beside PickScore, where their files are there
WORKERS = int(os.environ.get("S54_WORKERS", min(8, os.cpu_count() or 1)))
YCC = np.array([[0.299, 0.587, 0.114], [-0.168736, -0.331264, 0.5], [0.5, -0.418688, -0.081312]])  # RGB to Y, Cb, Cr as JPEG defines them (BT.601, full range)
RGB = np.linalg.inv(YCC)
OFFSET = np.array([0.0, 128.0, 128.0])  # Cb and Cr are centred on 128
TINY = 1e-6  # a spread or a power below this is none: there is nothing to scale
DONE = 0.01  # levels (of 255): statistics this near their target are matched
SAME = 1.0  # mean pixel difference (of 255) under which two images count as the same
NEAR, CLOSER = 1.0, 0.25  # the check before the run: a matched arm is within NEAR levels of its target's statistics, or has a quarter of the distance left at most
CAPTIONS = 1_000  # the rule is read on these captions and on no more
SHAM = 0.02  # PickScore points the sham may differ from the base arm
LOW, HIGH, BACK = 0.20, 0.35, 0.85  # shares of the gain: tonespec at most LOW and untone at least BACK to hold; tonespec over HIGH lets the fixed arms decide
METHODS, SEVERAL = 4, 2  # "on four of five methods"; "on two or more methods"


def to_ycc(rgb: np.ndarray) -> np.ndarray:
    """Y, Cb and Cr of an RGB image in floating point, not rounded. PIL's own conversion rounds to
    whole levels and does not come back to the same image."""
    return np.einsum("ijc,dc->ijd", rgb.astype(np.float64), YCC) + OFFSET


def in_range(ycc: np.ndarray) -> np.ndarray:
    """Y, Cb and Cr of the image once its RGB values are cut to 0..255, not rounded."""
    return np.einsum("ijc,dc->ijd", np.clip(np.einsum("ijc,dc->ijd", ycc - OFFSET, RGB), 0, 255), YCC) + OFFSET


def to_rgb(ycc: np.ndarray) -> np.ndarray:
    """The RGB image of Y, Cb and Cr, cut to 0..255 and rounded: the only rounding an arm goes through."""
    return np.rint(np.clip(np.einsum("ijc,dc->ijd", ycc - OFFSET, RGB), 0, 255)).astype(np.uint8)


def statistics(ycc: np.ndarray) -> np.ndarray:
    """The mean (first row) and the standard deviation (second row) of Y, Cb and Cr."""
    flat = ycc.reshape(-1, 3)
    return np.stack([flat.mean(0), flat.std(0)])


def mirrored(y: np.ndarray) -> np.ndarray:
    """One channel beside its mirror images, 2h x 2w. Repeated, this has no jump where the
    picture's opposite borders meet, so a filter has nothing there to turn into stripes."""
    return np.block([[y, y[:, ::-1]], [y[::-1], y[::-1, ::-1]]])


@lru_cache(maxsize=4)
def rings(h: int, w: int) -> np.ndarray:
    """For each frequency of the transform of an h x w channel beside its mirror images, the
    ring it is averaged in: its distance from zero in cycles per 2h x 2w, rounded. Ring r is
    r / 2 cycles per image."""
    return np.rint(np.hypot((np.fft.fftfreq(2 * h) * 2 * h)[:, None], (np.fft.fftfreq(2 * w) * 2 * w)[None, :])).astype(np.int64)


def spectrum(y: np.ndarray) -> np.ndarray:
    """The radially averaged power spectrum of one channel: the mean of |FFT|^2 per ring. Power
    and not amplitude is averaged, so that the rings above 0 add up to the channel's variance."""
    ring = rings(*y.shape).ravel()
    return np.bincount(ring, weights=(np.abs(np.fft.fft2(mirrored(y))) ** 2).ravel()) / np.maximum(np.bincount(ring), 1)


def measured(ycc: np.ndarray) -> tuple:
    """(statistics, spectrum of Y) of an image."""
    return statistics(ycc), spectrum(ycc[..., 0])


def filtered(y: np.ndarray, gain: np.ndarray) -> np.ndarray:
    """One channel with every frequency multiplied by its ring's factor. The factors are real,
    not negative and the same in every direction: every phase stays where it was, and the
    mirror images stay mirror images, so the first quarter is the whole answer."""
    h, w = y.shape
    return np.fft.ifft2(np.fft.fft2(mirrored(y)) * gain[rings(h, w)]).real[:h, :w]


def identity(shape: tuple | None = None) -> dict:
    """The transform that changes nothing: scale 1 and shift 0 per channel and, for images of
    `shape` (height, width), factor 1 per ring. Without a shape it has no factors at all."""
    return {"scale": np.ones(3), "shift": np.zeros(3), **({"gain": np.ones(int(rings(*shape).max()) + 1)} if shape else {})}


def transform(ycc: np.ndarray, t: dict) -> np.ndarray:
    """The image through a transform: scale and shift per channel, then, if the transform has
    them, the factor per ring on Y. Not cut to the range. A fitted grade (one with a "slope")
    scales each channel about the image's own mean m and puts that mean at slope * m + shift."""
    if "slope" in t:
        mean = ycc.reshape(-1, 3).mean(0)
        out = (ycc - mean) * np.asarray(t["scale"]) + np.asarray(t["slope"]) * mean + np.asarray(t["shift"])
    else:
        out = ycc * np.asarray(t["scale"]) + np.asarray(t["shift"])
    if "gain" in t:
        gain = np.asarray(t["gain"])
        assert len(gain) == rings(*ycc.shape[:2]).max() + 1, f"the transform was fitted on images of another size than {ycc.shape[:2]}"
        out[..., 0] = filtered(out[..., 0], gain)
    return out


def update(t: dict, now: tuple, want: tuple) -> dict:
    """The transform `t` followed by what takes `now` to `want`, both (statistics, spectrum of
    Y): of the images that `t` gave, and of the target. The scale and shift take the statistics
    `now` to `want`; the factors then take the spectrum, already multiplied by that scale of Y,
    to the target's. Ring 0 is the mean, which belongs to the shift: its factor stays 1. A
    channel or a ring with nothing in it keeps what it has."""
    scale = np.where(now[0][1] > TINY, want[0][1] / np.maximum(now[0][1], TINY), 1.0)
    out = {"scale": t["scale"] * scale, "shift": t["shift"] * scale + want[0][0] - scale * now[0][0]}
    if "gain" in t:
        have = scale[0] ** 2 * now[1]
        gain = np.sqrt(np.where(have > TINY, want[1] / np.maximum(have, TINY), 1.0))
        gain[0] = 1.0
        out["gain"] = t["gain"] * gain
    return out


def line(x: np.ndarray, y: np.ndarray) -> tuple:
    """Per channel, the least-squares line y = slope * x + shift through the rows of x and y
    (captions x 3). A channel whose x varies by less than a level keeps slope 1, as a slope
    fitted to rounding would be noise: its mean is moved by the difference of the averages."""
    dx, dy = x - x.mean(0), y - y.mean(0)
    var = (dx**2).mean(0)
    slope = np.where(var > 1.0, (dx * dy).mean(0) / np.maximum(var, 1.0), 1.0)
    return slope, y.mean(0) - slope * x.mean(0)


def matched(source: np.ndarray, target: np.ndarray, sharpness: bool = False) -> np.ndarray:
    """An image within the range with the statistics of `target` and, with `sharpness`, the
    spectrum of its Y, made from `source`; both as Y, Cb and Cr. The source is given them (one
    scale and shift per channel, one factor per ring: no phase moves), cut to the range, and
    given them again, ROUNDS times: one round is the plain match, the later ones make up for
    what the cut took away. Of the rounds' images the one nearest the target's statistics comes
    back, so that a round that went astray costs nothing."""
    measure = measured if sharpness else lambda x: (statistics(x), None)
    start = identity(source.shape[:2] if sharpness else None)
    want = measure(target)
    image, best, least = source, source, np.inf
    for k in range(ROUNDS + 1):  # the last pass only measures what the last round gave
        now = measure(image)
        gap = float(np.abs(now[0] - want[0]).max())
        if k and gap <= least:
            best, least = image, gap
        if k == ROUNDS or (not sharpness and gap < DONE):
            break
        image = in_range(transform(image, update(start, now, want)))
    return best


def null(name: str, base: np.ndarray, full: np.ndarray, fixed: dict | None) -> np.ndarray:
    """Y, Cb and Cr of one arm's image, from those of the base image and of the adapter's image.
    `fixed` holds the host's two fitted transforms."""
    if name == "sham":
        return base
    if name in FITTED:
        assert "slope" in fixed[name], f"{name}: a fit of the older form, one scale and shift on every pixel: delete {FIXED.name}"
        return transform(base, fixed[name])
    if name == "untone":
        return matched(full, base)
    assert name in ("tone", "tonespec"), name
    return matched(base, full, sharpness=name == "tonespec")


def apart(now: tuple, want: tuple) -> np.ndarray:
    """How far an image is from a target, both as (statistics, spectrum of Y). Seven numbers: the
    three means and the three standard deviations of the image minus the target's, in levels of
    255, and the mean over the rings above 0 of the absolute log ratio of the two spectra, as
    amplitudes."""
    a, b = now[1][1:], want[1][1:]
    ok = (a > TINY) & (b > TINY)
    return np.array([*(now[0] - want[0]).ravel(), 0.5 * np.abs(np.log(a[ok] / b[ok])).mean() if ok.any() else 0.0])


def load(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"))


def read_pair(job: tuple) -> dict:
    """For one fitting caption (its number in FITSET), host -> what the fit reads: per fixed arm
    the statistics and the spectrum of the base image after that arm's transform as it stands and
    the cut to the range and, where the job asks for it, under "full" those of the adapter's image.
    A job carries its folder: a process that loaded this module again has not seen what the
    caller set."""
    i, hosts, bases, source, transforms, targets = job
    seen, out = {}, {}

    def ycc(arm: str) -> np.ndarray:
        if arm not in seen:
            seen[arm] = to_ycc(load(Path(source) / arm / f"{i:05d}.png"))
        return seen[arm]

    for h in hosts:
        out[h] = {v: measured(in_range(transform(ycc(bases[h]), t))) for v, t in transforms[h].items()}
        if targets:
            out[h]["full"] = measured(ycc(f"{h}_full"))
    return out


def one_caption(job: tuple) -> dict:
    """Writes the arms of one caption that the job names. Returns, per arm, how far the written
    image is from the image whose statistics it was to get (`apart`): the adapter's, or for
    `untone` the base model's. For the sham that is how far the two source images are apart."""
    i, names, bases, fixed, source, root = job
    seen, out = {}, {}

    def read(arm: str) -> tuple:
        if arm not in seen:
            ycc = to_ycc(load(Path(source) / arm / f"{i:05d}.png"))
            seen[arm] = (ycc, measured(ycc))
        return seen[arm]

    for name in names:
        h, v = name.rsplit("_", 1)
        (base, base_is), (full, full_is) = read(bases[h]), read(f"{h}_full")
        assert base.shape == full.shape, (name, i, base.shape, full.shape)
        image = to_rgb(null(v, base, full, fixed.get(h)))
        part = Path(root) / name / f"{i:05d}.part"  # written under another name first: a killed run leaves no half image
        Image.fromarray(image).save(part, format="PNG")
        os.replace(part, Path(root) / name / f"{i:05d}.png")
        out[name] = apart(measured(to_ycc(image)), base_is if v == "untone" else full_is).tolist()
    return out


def check(hosts: list, bases: dict) -> None:
    """Stops the job unless, on caption 0 of every host, the two source images are two images of
    one size, the conversion and back returns the base image as it was, and each matched arm,
    as the file will hold it, is near its target's statistics (and tonespec its spectrum)."""
    for h in hosts:
        base, full = load(SOURCE / bases[h] / "00000.png"), load(SOURCE / f"{h}_full" / "00000.png")
        assert base.shape == full.shape, (h, base.shape, full.shape)
        moved = float(np.abs(base.astype(int) - full.astype(int)).mean())
        assert moved >= SAME, f"{h}: the base model's image and the adapter's image of caption 0 are one image ({moved:.3f})"
        b, f = to_ycc(base), to_ycc(full)
        assert np.array_equal(to_rgb(b), base), f"{h}: the conversion and back changes the image"
        before = apart(measured(b), measured(f))
        line = f"check, {h:7s} caption 0: the two images are {np.abs(before[:6]).max():5.2f} levels apart in the six statistics, {before[6]:.3f} in the spectrum"
        for v in ("tone", "tonespec", "untone"):
            after = apart(measured(to_ycc(to_rgb(null(v, b, f, None)))), measured(b if v == "untone" else f))
            line += f" | {v} {np.abs(after[:6]).max():.2f}, {after[6]:.3f}"
            assert np.abs(after[:6]).max() <= max(NEAR, CLOSER * np.abs(before[:6]).max()), f"{h}_{v}: the statistics are not matched ({after[:6].round(2).tolist()} levels left of {before[:6].round(2).tolist()})"
            if v == "tonespec":
                assert after[6] <= CLOSER * before[6], f"{h}_{v}: the spectrum is not matched ({after[6]:.3f} left of {before[6]:.3f})"
        print(line, flush=True)


def fit(hosts: list, bases: dict, run) -> dict:
    """host -> its two fixed transforms, fitted on the captions FIT (in FITSET) and kept in FIXED. "tonefix"
    scales each channel about the image's own mean by the ratio of the adapter's images' average
    standard deviation to the base images', and moves the mean along the least-squares line from
    the base images' means to the adapter's ("slope", "shift"); "specfix" has, besides, the factor
    per ring that takes the average spectrum of Y to the adapter's. The deviations are averaged,
    not the per-image scales: one nearly grey base image would own an average of ratios. Nothing is set
    again after the cut to the range: a scale raised until the cut images reach the average
    contrast cuts half of all values (tried on stored images). What the cut leaves of the gap
    on those captions is measured in a second pass and kept under "left". `run(fn, jobs)`
    applies a function to a list of jobs, in order."""
    fixed = json.loads(FIXED.read_text()) if FIXED.exists() else {}
    new = [h for h in hosts if h not in fixed]
    if not new:
        return fixed
    t0 = time.time()
    shape = load(FITSET / bases[new[0]] / "00000.png").shape[:2]
    assert shape == load(SOURCE / bases[new[0]] / "00000.png").shape[:2], "the images of the fit are of another size than those the transforms are for"
    t = {h: {"tonefix": identity(), "specfix": identity(shape)} for h in new}
    jobs = lambda targets: [(j, new, bases, str(FITSET), t, targets) for j in range(FIT[1])]  # noqa: E731
    mean = lambda rows, h, v: tuple(np.mean([r[h][v][k] for r in rows], axis=0) for k in (0, 1))  # noqa: E731
    rows = list(run(read_pair, jobs(True)))
    want = {h: mean(rows, h, "full") for h in new}
    for h in new:
        # In this first pass the transforms change nothing, so "tonefix" holds the base images' own statistics.
        slope, shift = line(np.array([r[h]["tonefix"][0][0] for r in rows]), np.array([r[h]["full"][0][0] for r in rows]))
        t[h] = {v: {**update(t[h][v], mean(rows, h, v), want[h]), "slope": slope, "shift": shift} for v in FITTED}
    rows = list(run(read_pair, jobs(False)))  # the images after the transforms and the cut: measured, nothing is set from them
    for h in new:
        left = {v: apart(mean(rows, h, v), want[h]) for v in FITTED}
        fixed[h] = f = {**{v: {key: x.tolist() for key, x in t[h][v].items()} for v in FITTED}, "left": {v: {"statistics": left[v][:6].tolist(), "spectrum": float(left[v][6])} for v in FITTED}, "pairs": FIT[1], "captions": [FIT[0], FIT[0] + FIT[1] - 1]}
        for v in FITTED:
            numbers = [*f[v]["scale"], *f[v]["slope"], *f[v]["shift"], *f[v].get("gain", [])]
            assert np.isfinite(numbers).all() and min(f[v]["scale"]) > 0, (h, v, f[v]["scale"], f[v]["slope"], f[v]["shift"])
            print(f"{h:7s} {v:8s} | " + " | ".join(f"{c} x{a:.3f}, mean x{k:.2f} {s:+.2f}" for c, a, k, s in zip(("Y", "Cb", "Cr"), f[v]["scale"], f[v]["slope"], f[v]["shift"])) + ("" if "gain" not in f[v] else " | factor at 4, 16, 64 and 128 cycles per image " + ", ".join(f"{f[v]['gain'][2 * r]:.2f}" for r in (4, 16, 64, 128) if 2 * r < len(f[v]["gain"]))) + f" | after the cut the average statistics are {np.abs(left[v][:6]).max():.2f} levels from the adapter's at most | {time.time() - t0:4.0f} s", flush=True)
    part = FIXED.with_name(f"{FIXED.name}.part{os.getpid()}")  # written under another name first: a killed run leaves no half file
    part.write_text(json.dumps(fixed))
    os.replace(part, FIXED)
    return fixed


def record(rows: list) -> dict:
    """Adds the images made now to the running means in MADE. arm -> how many images, "off" (the
    mean of `apart`: on which side of the target the arm ends on average) and "apart" (the mean
    of its absolute values: how far a single image ends from its target)."""
    made = json.loads(MADE.read_text()) if MADE.exists() else {}
    for row in rows:
        for name, gap in row.items():
            old = made.get(name, {"images": 0, "off": [0.0] * len(gap), "apart": [0.0] * len(gap)})
            k = old["images"]
            made[name] = {"images": k + 1, "off": [(a * k + g) / (k + 1) for a, g in zip(old["off"], gap)], "apart": [(a * k + abs(g)) / (k + 1) for a, g in zip(old["apart"], gap)]}
    part = MADE.with_name(f"{MADE.name}.part{os.getpid()}")
    part.write_text(json.dumps(made, indent=1))
    os.replace(part, MADE)
    return made


def images(n: int, block: int, hosts: list) -> None:
    # Here, not at the top: these bring the model libraries, which the processes that make the images do not need.
    from adapters import ADAPTERS
    from s7_quality import HELD_OUT
    from s22_necessity import link_references, scored

    n = min(n, 2) if SMOKE else n
    assert n <= HELD_OUT[0] and FIT[0] >= HELD_OUT[1], "captions 5,000 to 9,999 are held out; study 45 alone runs on them"
    bases = {h: f"none_{ADAPTERS[h].sampler}" for h in hosts}
    arms = sorted({*bases.values(), *(f"{h}_full" for h in hosts)})
    names = [f"{h}_{v}" for h in hosts for v in NULLS]
    done = {name: scored(TAG, name) for name in names}  # a scored image may have been deleted: it is not made again
    todo = {i: [name for name in names if i >= done[name] and not (ROOT / name / f"{i:05d}.png").exists()] for i in range(n)}
    needed = sorted({0, *(i for i in todo if todo[i])})  # caption 0 is what the check reads
    absent = [SOURCE / arm / f"{i:05d}.png" for arm in arms for i in needed if not (SOURCE / arm / f"{i:05d}.png").exists()]
    assert not absent, f"{len(absent)} of study 7's images are not there, the first is {absent[0]}: job 01 of the queue makes them (s7_quality.py {max(needed) + 1} 50 --seed 0)"
    fitted = json.loads(FIXED.read_text()) if FIXED.exists() else {}
    if any(h not in fitted for h in hosts):
        absent = [FITSET / arm / f"{j:05d}.png" for arm in arms for j in range(FIT[1]) if not (FITSET / arm / f"{j:05d}.png").exists()]
        assert not absent, f"{len(absent)} images of the fit are not there, the first is {absent[0]}: s7_quality.py {FIT[1]} 50 --first {FIT[0]} --root {FITSET.name} --arms 'none_*,*_full' makes them"
    check(hosts, bases)
    for name in names:
        (ROOT / name).mkdir(parents=True, exist_ok=True)
    # Spawned on every system, not forked: this process has imported torch and the model libraries,
    # and a forked child would inherit their threads and state. Spawn is also the way it was tried.
    with (get_context("spawn").Pool(WORKERS) if WORKERS > 1 else nullcontext()) as pool:
        run = (lambda fn, jobs: pool.imap(fn, jobs, chunksize=2)) if pool else map  # in order: the fit must not depend on which process finished first
        fixed = fit(hosts, bases, run)
        if not SMOKE:  # the reference arms and the photos' features under this tag, or the scorer opens the photos themselves
            guided = ["base4_guided"] if all((SOURCE / "base4_guided" / f"{i:05d}.png").exists() for i in range(n)) else []
            link_references(ROOT, TAG, [*(f"{h}_full" for h in hosts), *sorted(set(bases.values())), *guided], n, source=SOURCE)
        t0 = time.time()
        for start in range(0, n, block):
            jobs = [(i, todo[i], bases, {h: fixed[h] for h in hosts}, str(SOURCE), str(ROOT)) for i in range(start, min(start + block, n)) if todo[i]]
            if not jobs:
                continue
            record(list(run(one_caption, jobs)))
            print(f"block {start:4d} | {sum(len(j[1]) for j in jobs):4d} images | {time.time() - t0:5.0f} s", flush=True)
    made = json.loads(MADE.read_text()) if MADE.exists() else {}
    for v in NULLS:  # over the hosts: what the cut to the range and the rounding left of the match
        rows = [made[f"{h}_{v}"] for h in hosts if f"{h}_{v}" in made]
        if rows:
            gap = np.average([r["apart"] for r in rows], axis=0, weights=[r["images"] for r in rows])
            print(f"{v:9s} | {sum(r['images'] for r in rows):5d} images | an image is from its target's statistics: means {gap[:3].max():.2f} levels at most, standard deviations {gap[3:6].max():.2f} | spectrum {gap[6]:.3f}", flush=True)


def outcome(sham: dict, spec: dict, back: dict, fixed: dict) -> str:
    """The rule. Each argument is host -> a number: the sham's PickScore minus the base arm's, the
    share of the gain that tonespec keeps, the share that untone keeps, and the larger share of
    the two fixed arms."""
    if any(abs(v) > SHAM for v in sham.values()):
        return "not read"
    if sum(v <= LOW for v in spec.values()) >= METHODS and sum(v >= BACK for v in back.values()) >= METHODS:
        return "holds"
    if sum(v > HIGH for v in spec.values()) >= SEVERAL:
        return "fails" if sum(v > LOW for v in fixed.values()) >= SEVERAL else "per image"
    return "between"


def table() -> None:
    # Here, not at the top: see `images`.
    from adapters import ADAPTERS
    from s22_necessity import kept

    from wspd.metrics import paired_bootstrap

    files = {kind: {p.stem.split("__")[1]: p for p in FEATS.glob(f"{TAG}_{kind}__*.npy")} for kind in ("pick", "lpips_full", *SCORES)}
    count = lambda p: len(np.load(p, mmap_mode="r"))  # noqa: E731
    spread = lambda d: f"{d['mean']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]"  # noqa: E731
    channels = lambda x: dict(zip(("Y", "Cb", "Cr"), x))  # noqa: E731
    results = {"read_on": {"captions": CAPTIONS, "fixed_arms_fitted_on": [FIT[0], FIT[0] + FIT[1] - 1]}, "hosts": {}}
    if FIXED.exists():  # the transforms themselves, for the text: the factor per ring at a few rings only
        results["fixed"] = {h: {v: {"scale": channels(f[v]["scale"]), "mean_slope": channels(f[v]["slope"]), "shift": channels(f[v]["shift"]), **({"factor_at_cycles_per_image": {str(r): f[v]["gain"][2 * r] for r in (1, 2, 4, 8, 16, 32, 64, 128, 256) if 2 * r < len(f[v]["gain"])}} if "gain" in f[v] else {}), "left_on_fitted_captions": {"means": channels(f["left"][v]["statistics"][:3]), "deviations": channels(f["left"][v]["statistics"][3:]), "spectrum": f["left"][v]["spectrum"]}} for v in FITTED} for h, f in json.loads(FIXED.read_text()).items()}
    if MADE.exists():
        results["made"] = {name: {"images": r["images"], "means_off": r["off"][:3], "deviations_off": r["off"][3:6], "means_apart": r["apart"][:3], "deviations_apart": r["apart"][3:6], "spectrum_apart": r["apart"][6]} for name, r in json.loads(MADE.read_text()).items()}
    pick = files["pick"]
    for h in HOSTS:
        floor_arm, full_arm = f"none_{ADAPTERS[h].sampler}", f"{h}_full"
        here = [v for v in NULLS if f"{h}_{v}" in pick]
        if not here or floor_arm not in pick or full_arm not in pick:
            continue
        n = min(CAPTIONS, min(count(pick[a]) for a in [floor_arm, full_arm, *(f"{h}_{v}" for v in here)]))
        floor, full = np.load(pick[floor_arm])[:n], np.load(pick[full_arm])[:n]
        results["hosts"][h] = rows = {"captions": n, "none": float(floor.mean()), "full": float(full.mean()), "gain": paired_bootstrap(full - floor), "arms": {}}
        print(f"\n{h}: {n} captions | no adapter {floor.mean():.3f} | full {full.mean():.3f} | gain {spread(rows['gain'])}", flush=True)
        for v in here:
            arm = f"{h}_{v}"
            x = np.load(pick[arm])[:n]
            rows["arms"][v] = r = {"pick": float(x.mean()), "minus_none": paired_bootstrap(x - floor), "minus_full": paired_bootstrap(x - full), "gain_kept": kept(x, floor, full)}
            if arm in files["lpips_full"] and count(files["lpips_full"][arm]) >= n:
                r["lpips_full"] = float(np.load(files["lpips_full"][arm])[:n].mean())
            line = f"  {v:9s} | pick {r['pick']:.3f} | minus none {spread(r['minus_none'])} | minus full {spread(r['minus_full'])} | gain kept {100 * r['gain_kept']['share']:5.1f}% [{100 * r['gain_kept']['lo']:.0f}, {100 * r['gain_kept']['hi']:.0f}]"
            for kind in SCORES:
                f = files[kind]
                if not all(a in f and count(f[a]) >= n for a in (arm, floor_arm, full_arm)):
                    continue
                y, lo, hi = (np.load(f[a])[:n] for a in (arm, floor_arm, full_arm))
                r[kind] = s = {"mean": float(y.mean()), "minus_none": paired_bootstrap(y - lo), "adapter_gain": paired_bootstrap(hi - lo)}
                if s["adapter_gain"]["lo"] > 0:  # a share of a gain that may be nothing says nothing
                    s["gain_kept"] = kept(y, lo, hi)
                line += f" | {kind} minus none {s['minus_none']['mean']:+.4f}" + (f" ({100 * s['gain_kept']['share']:.0f}% of the gain)" if "gain_kept" in s else "")
            print(line, flush=True)

    rows = results["hosts"]
    if not rows:
        print(f"no arm is scored under the tag {TAG}", flush=True)
        return
    if all(h in rows and all(v in rows[h]["arms"] for v in NULLS) for h in HOSTS):
        share = lambda v: {h: rows[h]["arms"][v]["gain_kept"]["share"] for h in HOSTS}  # noqa: E731
        sham = {h: rows[h]["arms"]["sham"]["minus_none"]["mean"] for h in HOSTS}
        fixed = {h: max(share(v)[h] for v in FITTED) for h in HOSTS}
        n = min(r["captions"] for r in rows.values())
        results["rule"] = rule = {"captions": n, "complete": n == CAPTIONS, "sham_minus_none": sham, "tonespec": share("tonespec"), "untone": share("untone"), "tonefix": share("tonefix"), "specfix": share("specfix"), "fixed": fixed, "margins": {"sham": SHAM, "low": LOW, "high": HIGH, "back": BACK, "methods": METHODS, "several": SEVERAL}, "outcome": outcome(sham, share("tonespec"), share("untone"), fixed)}
        pct = lambda d: ", ".join(f"{h} {100 * x:.0f}%" for h, x in d.items())  # noqa: E731
        print(f"\nrule: sham minus none {', '.join(f'{h} {x:+.3f}' for h, x in sham.items())} | tonespec keeps {pct(rule['tonespec'])} | untone keeps {pct(rule['untone'])} | the larger fixed arm keeps {pct(fixed)}: {rule['outcome']}" + ("" if rule["complete"] else f" ({n} of {CAPTIONS} captions: not the rule's reading yet)"), flush=True)
    else:
        print("\nrule: not every arm of every method is scored yet", flush=True)
    RESULT.write_text(json.dumps(results, indent=1))


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "table"
    if mode == "table":
        table()
        return
    assert mode == "images", mode
    hosts = sys.argv[sys.argv.index("--hosts") + 1].split(",") if "--hosts" in sys.argv else HOSTS
    rest = [a for a in sys.argv[2:] if a.isdigit()]
    images(int(rest[0]) if rest else CAPTIONS, int(rest[1]) if len(rest) > 1 else 50, hosts)


if __name__ == "__main__":
    main()
