"""Study 45: the reduced forms on captions that nothing was chosen on (plan 2.1).

Every earlier table uses the first 5,000 captions of the fixed COCO order, and the forms, the
constants and the thresholds were all looked at on them. Captions 5,000 to 9,999 were kept
aside. Here the forms that were named beforehand run on them once, with one seed. The images are
made by the scripts that made the earlier ones, so the arms are the same objects:

    WSP_HELDOUT=1 python scripts/study/s7_quality.py 5000 50 --first 5000 --root quality_heldout \\
        --arms 'none_*,ref_base25,*_full,*_rank1,*_const2,lcm_const,lcm_const_step,hyper4_const,hyper4_const_step'
        The base model without guidance and at 25 guided steps; each method's full adapter and its
        rank-one and two-constant forms; for LCM-LoRA and Hyper-SD also one constant and one constant per step.
    WSP_HELDOUT=1 python scripts/study/s7_quality.py 5000 50 --first 5000 --root quality_heldouts1 --seed 1 --arms 'lcm_full,hyper4_full'
        Two full adapters have a second seed in the original plan. Use --arms '*_full' for the optional
        complete five-method image-distance figure, and run S46 on --heldouts1 as well.
    WSP_HELDOUT=1 python scripts/study/s45_heldout.py guided [n_captions] [block]
        The best study 23 arm at 4 evaluations (equal cost), plus arms at 8 and 16 evaluations (no
        adapter): at each cost the best arm of study 23 and the best arm of study 53, as each study
        chose them on the first 200 captions. Where study 53 has no arm, study 23's two best.
    WSP_HELDOUT=1 python scripts/study/s45_heldout.py bias [n_captions] [block] [--arms PATTERNS]
        The secondary forms, see below.
    python scripts/study/s45_heldout.py check [--arms PATTERNS]
        Only the check that `bias` makes before its first image, see below; no image is kept.
    WSP_HELDOUT=1 python scripts/study/s7_score.py --heldout
    WSP_HELDOUT=1 python scripts/study/s7_score.py --no-fid --heldouts1
    WSP_HELDOUT=1 python scripts/study/s46_more_scores.py --heldout     # HPS v2.1, ImageReward, DINOv2, colour
    python scripts/study/s45_heldout.py table

The table implements the original plan and the proposed pre-run amendments documented in
docs/ANALYSIS_PLAN.md. Per method it reads the two-constant form minus the full adapter in PickScore, with a
paired bootstrap interval over captions. The form is not worse than the full adapter when the
interval's lower end is above -0.1 points: that margin decides. The same reading at 0.2 points is
written beside it as a sensitivity reading and decides nothing. The other forms that are there are
read the same way.

HPS v2.1 and ImageReward have no margin in points. The margin of each is one sixth of the range
(highest minus lowest) of the five methods' full-adapter means on the same captions; it is computed
from the full adapters alone, before any reduced form is read. A form then gets, for each of the
two scores, the interval's reading against that margin and the one-sided bootstrap p-value of "the
form is worse than the full adapter by the margin or more": the share of bootstrap means at or
below minus the margin. The two p-values of a method and form are corrected by Holm's method and
read at a one-sided level of 0.025, the level of the lower end of a 95% interval. A missing full-adapter mean prevents that score's margin. Both scores are required
for a Holm verdict.

The table also gives the full adapter against the base model's best arms at 1x, 2x and 4x its
cost, and the distance of each form's image set to the full adapter's (CMMD), against the distance
between two seeds of the full adapter.

The secondary forms (the mode `bias`). The two-constant form is the form that decides. The form the
later studies lean on is the bias of all ranks, and the claim that an adapter acts as a bias rests
on the adapter without it; neither would otherwise run where nothing was chosen. Their means are
study 40's, read from COCO items 10,000 to 10,063 (runs/study/means_<host>_captions.pt, written by
"s40_caption_means.py fit"); this mode never fits, so copies of it can share the work.

  <host>_b64    the bias alone on the base weights: per layer and step, the mean of the adapter's
                coefficient with the adapter running, in all 64 directions
  <host>_nc64   the adapter without its bias: the adapter installed, with the mean of its own path
                (measured until it settled) subtracted at every layer and step
  vec_full      study 28's trained free vector per layer and step (the cell g_to_4, trained on 2,000
                captions from item 10,000 on) through DDIM: the only form with no public adapter in it

They are read like every other form (PickScore against the two margins, the other scores, CMMD).
The row of <host>_nc64 also carries the plan's reading of "is the constant needed": the share of the
full adapter's gain it keeps, at most 25% with the interval's upper end at most 35%. vec_full has no
verdict: its gain over the base model at 4 DDIM steps and its difference to Hyper-SD's full adapter
(the public adapter with the same sampler) are reported under "trained".

Before it makes an image the mode draws the first caption of study 7 with every arm and compares it
with the image an earlier job kept of the same object (study 40's <host>_b64c and <host>_nc64c, study
35's vec_full): a mean pixel difference of 1 or more, or a missing image of study 40, stops it.
"s45_heldout.py check" does that alone and makes nothing. The trained vector is taken only when it
is the one trained on 2,000 captions: study 28's record of the training has to say so.

The scripts refuse captions 5,000 to 9,999 unless WSP_HELDOUT=1 is set. It is set for this study's
job alone, once the analysis plan is committed: these captions can be used for the first time only
once. The result records which commit of the plan the run was made under when the file
runs/study/analysis_plan_commit.txt is there (one line: the commit's hash, a space, its date).

The same forms on prompts that are not photo captions (the second part of plan 2.1). Every caption
so far describes a photo, so a constant could be a "photo look" that fails where the prompt asks
for a drawing or a painting:

    python scripts/study/s45_heldout.py prompts FILE [FILE ...] [--take 800]
        Writes runs/study/prompts/nonphoto.jsonl from lists of prompts (a JSON list of strings, or
        a text file with one prompt per line), the same number from the start of each file.
    python scripts/study/s7_quality.py 800 50 --prompts runs/study/prompts/nonphoto.jsonl --root quality_nonphoto \\
        --arms 'none_*,ref_base25,*_full,*_rank1,*_const2,lcm_const,lcm_const_step,hyper4_const,hyper4_const_step'
    python scripts/study/s45_heldout.py guided 800 50 --tag nonphoto
    python scripts/study/s45_heldout.py bias 800 50 --tag nonphoto
    python scripts/study/s7_score.py --no-fid --nonphoto ; python scripts/study/s46_more_scores.py --nonphoto
    python scripts/study/s45_heldout.py table --tag nonphoto      # into results/study/s45_nonphoto.json
The table is the same code and gives the same readings, with the margins of the other scores taken
from the full adapters on these prompts. The prompts are the three non-photo styles of the HPSv2
benchmark (anime, concept-art, paintings): 800 prompts in all, taken evenly from the start of each
file (267, 267 and 266); "bash runs/pod/queue_dec/pipeline.sh prompts" fetches them on the rented
machine.

The bias alone on GenEval's prompts, one call per noise seed, into the folders study 47 reads:

    python scripts/study/s45_heldout.py bias 553 50 --geneval K
        <host>_b64 into runs/study/quality_geneval_s<K>, with the noise of "s7_quality.py --seed K".
        Without --arms only the bias alone is made there: the other two have no rule on GenEval.

WSP_SMOKE=1 makes `bias` and `guided` a quick pass: two items, into folders of their own
(quality_heldout_smoke, quality_nonphoto_smoke, quality_geneval_smoke_s<K>), after the same checks.
In place of the held-out captions a quick pass takes the first two captions of study 7; it never
touches a held-out caption and needs no WSP_HELDOUT.

Where this was written no model could be run. The arms of `bias` and its check were tried on a small
stand-in network, the table and the rules on made-up scores, and `guided` with a stand-in for study
53. Nothing was sampled from Stable Diffusion.
"""
from __future__ import annotations

import json
import os
import sys
from fnmatch import fnmatch
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import evaluation_cache as cache  # noqa: E402
from adapters import ADAPTERS, bench, load_factors  # noqa: E402
from evaluation_cache import settled_fit  # noqa: E402
from s3_mechanism import shaped  # noqa: E402
from s7_quality import HELD_OUT, HOSTS, STEPS, coco_items, prompt_items  # noqa: E402
from s22_necessity import FEATS, bias_hooks, reads_prompt, run_arms, safe_kept, share_text  # noqa: E402

from wspd import config  # noqa: E402
from wspd.metrics import paired_bootstrap  # noqa: E402
from wspd.store import device_lock  # noqa: E402

STUDY = config.RUNS / "study"
SMOKE = "_smoke" if os.environ.get("WSP_SMOKE") else ""  # a quick pass of `bias` and `guided`: two items, folders of their own, never a held-out caption
ROOT = STUDY / "quality_heldout"
TAG, TAG_SEED = "heldout", "heldouts1"
RESULT = config.RESULTS / "study" / "s45_heldout.json"
PLAN_COMMIT = config.RUNS / "study" / "analysis_plan_commit.txt"  # written where the run is set up, not here: the commit of docs/ANALYSIS_PLAN.md and its date
MARGINS = (0.1, 0.2)  # PickScore points. The first decides; the second is a sensitivity reading and decides nothing (docs/ANALYSIS_PLAN.md, "The main test")
FORMS = ("const2", "const", "const_step", "rank1", "b64", "nc64")  # const2 is the form that decides; the others are secondary
SCORES = ("pick", "clip", "hps", "ir")
OTHER_SCORES = ("hps", "ir")  # no margin in points: each one's margin comes from the full adapters' means (the plan's "Other scores")
LEVEL = 0.025  # one-sided: the level at which the lower end of a 95% interval reads a margin
COSTS = (4, 8, 16)  # 1x, 2x and 4x the cost of an unguided four-step adapter
BIAS_ARMS = {"b64": "b64c", "nc64": "nc64c"}  # an arm of the mode `bias` -> study 40's arm, the same object on the first captions
VEC, VEC_CELL, VEC_CAPTIONS = "vec_full", "g_to_4", 2_000  # the trained vector's arm, its cell of study 28, and the captions it has to be trained on (the laptop's pilot had 200)
TRAINED = {VEC: ("none_ddim", "hyper4_full")}  # a trained arm -> the base model with its sampler, and the public adapter with that sampler
ACTS_AS = (0.25, 0.35)  # "is the constant needed": the share the adapter keeps without its bias is at most the first, the interval's upper end at most the second
ROOM = 10  # a share is not written when the full adapter's gain is within this many standard errors of zero (the plan's "References and shares")
SAME = 1.0  # mean pixel difference (of 255) below which two images count as the same object, as study 23 checks itself
GENEVAL = STUDY / "geneval" / "prompts.jsonl"  # GenEval's prompts, where study 47 reads them


def option(name: str) -> str | None:
    """The value that follows an option on the command line; None without the option."""
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else None


def other_tag() -> str | None:
    """--tag NAME: the same arms and table on a file of prompts (s7_score.PROMPTS) instead of the held-out captions."""
    return option("--tag")


def write_prompts(files: list, take: int) -> None:
    """One file of prompts from several lists: the same number from the start of each, in the order given."""
    from s7_score import PROMPTS

    lists = []
    for f in files:
        text = Path(f).read_text()
        rows = json.loads(text) if text.lstrip().startswith("[") else [line for line in text.splitlines() if line.strip()]
        lists.append([r if isinstance(r, str) else r["prompt"] for r in rows])
    share = [take // len(lists) + (i < take % len(lists)) for i in range(len(lists))]
    assert all(len(x) >= k for x, k in zip(lists, share)), f"a file has fewer prompts than its share of {take}: {[len(x) for x in lists]}"
    out = PROMPTS["nonphoto"]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps({"prompt": p.strip(), "source": Path(f).name}) + "\n" for f, x, k in zip(files, lists, share) for p in x[:k]))
    print(f"{out}: {sum(share)} prompts, " + ", ".join(f"{k} from {Path(f).name}" for f, k in zip(files, share)), flush=True)


def place(n: int, geneval: int | None = None) -> tuple:
    """Where a mode that makes images works: the items, the image folder, the tag its scores are cached under, and words for the log.
    The held-out captions, unless --tag names a file of prompts or `geneval` is a noise seed of GenEval's prompts (the folder and the
    seeds are then those of "s7_quality.py --seed K"). A quick pass takes two items into a folder of its own, and in place of the
    held-out captions the first two of study 7."""
    tag = other_tag()
    assert tag is None or geneval is None, "--tag and --geneval name two different sets of prompts"
    n = 2 if SMOKE else n
    if geneval is not None:
        items = cache.evaluation_items(prompt_items(GENEVAL, n), geneval)
        return items, STUDY / f"quality_geneval{SMOKE}_s{geneval}", f"geneval{SMOKE.replace('_', '')}_s{geneval}", f"GenEval's prompts, noise seed {geneval}"
    if tag:
        from s7_score import PROMPTS

        return cache.evaluation_items(prompt_items(PROMPTS[tag], n)), ROOT.parent / f"quality_{tag}{SMOKE}", tag + SMOKE.replace("_", ""), f"the prompts of {tag}"
    if SMOKE:
        return cache.evaluation_items(coco_items(n)), ROOT.with_name(ROOT.name + SMOKE), TAG + SMOKE.replace("_", ""), "the first captions of study 7, which stand in for the held-out ones in a quick pass"
    # An error, not an assert, so that it also stops a run with assertions switched off; only the exact value 1 opens the captions.
    if os.environ.get("WSP_HELDOUT") != "1":
        raise SystemExit("captions 5,000 to 9,999 are held out until the analysis plan is committed; set WSP_HELDOUT=1 to run on them")
    if not cache.plan_commit():
        raise SystemExit("record the committed analysis plan before opening held-out captions")
    first = HELD_OUT[0]
    if n <= 0 or first + n > HELD_OUT[1]:
        raise SystemExit(f"{n:,} captions from item {first:,} would run past the held-out captions, which end at item {HELD_OUT[1] - 1:,}")
    return cache.evaluation_items(coco_items(first + n)[first:]), ROOT, TAG, "the held-out captions"


def base_arms() -> dict:
    """One arm of S23 at four evaluations. At 8 and 16 network evaluations the best arm of
    study 23 and the best arm of study 53, two per cost. Where one study has no arm at a cost, the other's second arm takes the
    place, so without study 53 these are study 23's two best, as before. Both studies list their chosen arms best first."""
    import s23_solvers as S23  # here, not above: the table needs no model

    by_cost = {cost: ([], []) for cost in COSTS}  # cost -> (study 23's arms, study 53's arms)
    for name, spec in S23.chosen().items():
        if S23.evaluations(*spec[1:]) in by_cost:
            by_cost[S23.evaluations(*spec[1:])][0].append((name, spec))
    try:
        import s53_base_samplers as S53

        found = S53.chosen()
    except (ImportError, FileNotFoundError) as e:  # the study is not part of this copy of the code, or has not chosen yet
        found = {}
        print(f"no arms from study 53 ({type(e).__name__}: {e})", flush=True)
    for name, spec in found.items():
        if S53.evaluations(spec) in by_cost:
            by_cost[S53.evaluations(spec)][1].append((name, (S53.sample, spec)))  # the key carries the function that draws it
    arms = {}
    for cost, (old, new) in by_cost.items():
        for name, key in (old[:1] + new[:1] + old[1:] + new[1:])[:2]:
            assert name not in arms, f"two arms of the base model are called {name}"
            arms[name] = key
        print(f"at {cost} network evaluations: study 23 {', '.join(k for k, _ in old) or 'has none'}; study 53 {', '.join(k for k, _ in new) or 'has none'}", flush=True)
    if not by_cost[4][0]:
        raise ValueError("study 23 must select its equal-cost (4 NFE) arm on the first 200 development captions")
    return arms


def evaluations(arm: str) -> int:
    """Count both denoiser passes of guided steps, including partial-guidance schedules."""
    if arm == "ref_base25":
        return 50
    if arm == "base4_guided":
        return 8
    if arm.split("_")[0] not in ("ddim", "dpm", "unipc"):
        return STEPS
    if len(arm.split("_")) == 3:
        import s23_solvers as s23

        return s23.evaluations(*s23.spec(arm)[1:])
    import s53_base_samplers as s53

    return s53.evaluations(s53.grid()[arm])


def guided(n: int, block: int) -> None:
    import s23_solvers as S  # here, not above: the table needs no model

    items, root, tag, what = place(n)
    arms = base_arms()
    cache.register_images(root, items, HOSTS)
    print(f"the base model's arms on {what}: " + ", ".join(arms), flush=True)
    b = bench()

    def draw(item: dict, key: tuple) -> np.ndarray:
        return key[0](b, item, key[1]) if callable(key[0]) else S.guided(b, item, *key)

    draw.bench = b
    run_arms(root, tag, items, {name: (key, None, None) for name, key in arms.items()}, block, draw)


def caption_means(host: str) -> dict:
    """Study 40's means of one method, read from COCO items 10,000 to 10,063: {"on": the bias, "off": the remainder's own settled mean}."""
    path = STUDY / f"means_{host}_captions.pt"
    assert path.exists(), f"{path} is not there: job a/03 (s40_caption_means.py fit) writes it. This mode never fits, so that copies of it can run side by side"
    saved = torch.load(path)
    summary = saved.get("summary", {})
    # Earlier S40 caches put the calibration range in the report only. Require the same fit trace.
    report = config.RESULTS / "study" / "s40_caption_means.json"
    if "read_from" not in summary and report.exists():
        fit = json.loads(report.read_text()).get("fit", {})
        if fit.get(host, {}).get("moved_per_round") == summary.get("moved_per_round"):
            summary["read_from"] = fit.get("read_from")
    return saved


def trained_vector() -> dict:
    """Study 28's free vector of the cell g_to_4, layer -> steps x width. Refused unless it is the vector trained on at least
    VEC_CAPTIONS captions: the file's name does not say, and the pilot's file has the same name. The record that study 28 writes
    beside the vector says how many captions it saw, and it stays with the file. Without that record, study 28's result file is
    asked; nothing else stands in for a record, since the age of another file does not say what this one was trained on."""
    import s28_factorial as S28  # here, not above: only this arm needs study 28's record of a training

    path, record = STUDY / f"factorial_{VEC_CELL}.pt", RESULT.with_name("s28_factorial.json")
    without = "to go on without the trained vector: --arms '*_b64,*_nc64'"
    if not path.exists():
        raise SystemExit(f"{path} is not there: job b/02 (s28_factorial.py train) writes it; {without}")
    made = S28.record_of(path)
    if made is not None:
        seen, source = made.get("train_captions"), f"the record beside it ({path.with_suffix('.json').name})"
    else:
        seen = json.loads(record.read_text()).get("training", {}).get(VEC_CELL, {}).get("train_captions") if record.exists() else None
        source = f"study 28's result file ({record.name}); the vector has no record beside it"
    if seen is None or seen < VEC_CAPTIONS:
        raise SystemExit(f"{path.name} was trained on {seen} captions by {source}; {VEC} is to be the vector trained on {VEC_CAPTIONS:,} (job b/02); {without}")
    print(f"{VEC}: {path.name}, trained on {seen:,} captions by {source}", flush=True)
    return torch.load(path)


def bias_arms(b, hosts: list, parts: dict, means: dict, state: dict) -> dict:
    """The arms of the mode `bias` for run_arms, name -> (sampler, weight change, hook factory): per method the bias alone on the base
    weights, and the adapter installed with the mean of its own path subtracted. `parts` and `means` are per method: the adapter's
    factors, and the means {"on", "off"} per layer as steps x rank, or steps x 2 x rank where the layer reads the prompt."""
    arms = {}
    for h in hosts:
        f, m, sampler = parts[h], means[h], ADAPTERS[h].sampler
        settled = settled_fit(m.get("summary", {}))
        for key in (("on", "off") if settled else ("on",)):
            # A mean with more steps than the sampler takes would be used without complaint, its first entries only: the shapes are checked here.
            wrong = [n for n in f if n not in m[key] or tuple(m[key][n].shape) != (STEPS, *((2,) if reads_prompt(n) else ()), len(f[n][1]))]
            assert not wrong and len(m[key]) == len(f), f"the means of {h} ({key}) do not fit its factors at {STEPS} steps: {wrong[:3] or 'other layers'}"
        arms[f"{h}_b64"] = (sampler, None, lambda f=f, m=m: bias_hooks(b, f, m["on"], state))
        if settled:
            arms[f"{h}_nc64"] = (sampler, f, lambda f=f, m=m: bias_hooks(b, f, m["off"], state, sign=-1.0))
    return arms


def vector_arm(b, vec: dict, state: dict) -> tuple:
    """The trained vector as an arm for run_arms: on the base weights every layer adds its vector of the step (layer -> steps x width),
    through DDIM, as study 35's `vec_full` does."""
    for n, v in vec.items():
        width = b.unet.get_submodule(n).weight.shape[0]
        assert tuple(v.shape) == (STEPS, width), f"the trained vector at {n} is {tuple(v.shape)}, not {STEPS} steps x {width}"
    return ("ddim", None, lambda: [b.unet.get_submodule(n).register_forward_hook(lambda m, a, out, v=v.to(b.device): out + shaped(m, v[state["step"]])) for n, v in vec.items()])


def reference(arm: str) -> Path:
    """The image of the first caption of study 7 that an earlier job kept of the same object: study 40's for a bias or a remainder
    (job a/03), study 35's for the trained vector (job b/03)."""
    host, _, form = arm.rpartition("_")
    return (STUDY / "quality_captionmeans" / f"{host}_{BIAS_ARMS[form]}" if form in BIAS_ARMS else STUDY / "quality_samerecipe" / arm) / "00000.png"


def reproduce(arms: dict, draw, item: dict) -> dict:
    """Each arm's image of one caption against the image an earlier job kept of the same object: the mean pixel difference, of 255.
    A bias or a remainder that does not give study 40's image stops the mode, and so does a missing image of study 40. The trained
    vector is compared where study 35 left an image, and its image has to differ from the base model's in every case."""
    b, gaps = draw.bench, {}
    try:
        for name, (key, parts, hooks) in arms.items():
            ref = reference(name)
            assert name == VEC or ref.exists(), f"{ref} is not there, so {name} cannot be checked against job a/03's image before the run (s40_caption_means.py images keeps it)"
            b.install(parts)
            handles = hooks() if hooks else []
            try:
                image = draw(item, key).astype(int)
            finally:
                for h in handles:
                    h.remove()
            if ref.exists():
                gaps[name] = gap = float(np.abs(image - np.asarray(Image.open(ref).convert("RGB")).astype(int)).mean())
                print(f"check | {name:14s} against {ref.parent.parent.name}/{ref.parent.name}/{ref.name}: mean pixel difference {gap:.3f}", flush=True)
                assert gap < SAME, f"{name} does not give the image of {ref} (mean pixel difference {gap:.3f}): nothing was made"
            else:
                print(f"check | {name:14s} not compared with an image: {ref} is not there (job b/03 makes it)", flush=True)
            if name == VEC:
                b.install(None)
                away = float(np.abs(image - draw(item, key).astype(int)).mean())
                print(f"check | {name:14s} against the base model with the same sampler: mean pixel difference {away:.3f}", flush=True)
                assert away >= SAME, f"{name} gives the base model's image (mean pixel difference {away:.3f}): the trained vector does nothing"
    finally:
        b.install(None)
    return gaps


def bias(n: int, block: int, only_check: bool = False) -> None:
    """The secondary forms on the held-out captions, on a file of prompts (--tag) or on GenEval's prompts with one noise seed
    (--geneval K). With only_check the arms are built and checked against the earlier jobs' images, and nothing is made."""
    from s12_ablation import sample  # here, not above: the table needs no model

    seed = int(option("--geneval")) if option("--geneval") is not None else None
    items, root, tag, what = ([], None, None, "no caption: the check alone") if only_check else place(n, seed)
    # GenEval has a rule for the bias alone; the other two arms are made there only when they are asked for.
    patterns = (option("--arms") or ("*_b64" if seed is not None else "*")).split(",")
    wanted = [a for a in [*(f"{h}_{v}" for h in HOSTS for v in BIAS_ARMS), VEC] if any(fnmatch(a, p) for p in patterns)]
    assert wanted, f"no arm matches {patterns}"
    hosts = [h for h in HOSTS if any(a != VEC and a.rpartition("_")[0] == h for a in wanted)]
    means = {h: caption_means(h) for h in hosts}  # before the model is loaded: a missing file stops the mode at once
    vec = trained_vector() if VEC in wanted else None
    print(f"the secondary forms on {what}: " + ", ".join(wanted), flush=True)
    b = bench()
    state = {"step": 0}
    track = lambda step: state.update(step=step)  # noqa: E731
    arms = bias_arms(b, hosts, {h: load_factors(h) for h in hosts}, means, state)
    if vec is not None:
        arms[VEC] = vector_arm(b, vec, state)
    for arm in wanted:
        if arm not in arms:
            print(f"{arm} skipped. S40 convergence on 64 captions was not established.", flush=True)
    arms = {a: arms[a] for a in wanted if a in arms}
    if not arms:
        raise ValueError("no eligible arms after checking the S40 fits")

    def draw(item: dict, sampler: str) -> np.ndarray:
        return sample(b, item, sampler, before=track)

    draw.bench = b
    reproduce(arms, draw, coco_items(1)[0])
    if items:
        cache.register_images(root, items, HOSTS)
        for h in hosts:
            if f"{h}_nc64" in arms:
                summary = means[h]["summary"]
                fit = {k: summary[k] for k in ("read_from", "captions", "moved_per_round")}
                cache.record(root / f"{h}_nc64_fit.json", fit, f"{h}_nc64/*.png")
        run_arms(root, tag, items, arms, block, draw)


def passes(interval: dict) -> dict:
    return {f"within_{m:g}": bool(interval["lo"] > -m) for m in MARGINS}


def necessity(share: dict | None, gain: np.ndarray) -> dict:
    """The plan's reading of "is the constant needed" for the adapter without its bias: the share of the full adapter's gain it keeps
    (`share`, from kept()) is at most 25%, and the upper end of its interval at most 35%. `gain` is the full adapter's gain per
    caption; where its mean is within ROOM standard errors of zero the share means nothing and is not read."""
    gain = np.asarray(gain, dtype=np.float64)
    se = float(gain.std(ddof=1) / len(gain) ** 0.5) if len(gain) > 1 and np.isfinite(gain).all() else 0
    room = float(gain.mean() / se) if se > 0 and np.isfinite(se) else None
    if room is None or not room >= ROOM:  # a standard error of zero or one that is not a number has no room to speak of either
        return {"gain_in_standard_errors": room, "not_read": f"the full adapter's gain is within {ROOM} standard errors of zero" if room is not None else "the full adapter's gain has no usable standard error"}
    if share is None:
        return {"gain_in_standard_errors": room, "not_read": "no reliable gain share"}
    low, high = bool(share["share"] <= ACTS_AS[0]), bool(share["hi"] <= ACTS_AS[1])
    return {"share": share["share"], "upper_end": share["hi"], f"at_most_{100 * ACTS_AS[0]:.0f}": low, f"upper_end_at_most_{100 * ACTS_AS[1]:.0f}": high, "acts_as": low and high, "gain_in_standard_errors": room}


def score_margin(full_means: dict) -> dict:
    """The margin of a score that has none in points, from the methods' full-adapter means on the same captions (method -> mean): one sixth of their range."""
    out = {"margin": None, "full_means": full_means, "missing": [h for h in HOSTS if h not in full_means]}
    if set(full_means) != set(HOSTS):
        return {**out, "not_computed": "need all five full-adapter means"}
    if not np.isfinite(list(full_means.values())).all():
        return {**out, "not_computed": "a full-adapter mean of this score is not a finite number"}
    return {**out, "margin": (max(full_means.values()) - min(full_means.values())) / 6}


def reading(delta: np.ndarray, margin: float | None) -> dict:
    """A form minus the full adapter in one of the other scores, read against that score's margin: by the interval's lower end, and by the
    one-sided bootstrap p-value of "worse by the margin or more" (the share of bootstrap means at or below minus the margin)."""
    if margin is None:
        return {**paired_bootstrap(delta), "margin": None}
    d = paired_bootstrap(delta, at_or_below=-margin)
    return {"mean": d["mean"], "lo": d["lo"], "hi": d["hi"], "margin": margin, "within_margin": bool(d["lo"] > -margin), "p_worse_by_margin": d["share_at_or_below"]}


def holm(p: dict) -> dict:
    """Holm's correction of a family of p-values (name -> p): each one's corrected value, to be compared with the level as it stands.
    A family of one comes back unchanged."""
    out, worst = {}, 0.0
    for i, name in enumerate(sorted(p, key=p.get)):
        worst = max(worst, min(1.0, (len(p) - i) * p[name]))
        out[name] = worst
    return out


def distances(prefix: str, x: np.ndarray, y: np.ndarray) -> dict:
    """Keep the historical field, plus the paired and all-diagonal sensitivity estimates."""
    from s7_score import mmd_estimates

    estimates = mmd_estimates(x, y)
    return {prefix + ("" if key == "legacy" else "_" + key): float(v) if v is not None and np.isfinite(v) else None
            for key, v in estimates.items()}


def distance_ratios(row: dict, host: dict) -> dict:
    """The original comparison and the empirical-distance sensitivity, never a paired-null ratio."""
    out = {}
    for suffix in ("", "_with_diagonal"):
        value = row.get("cmmd_to_full" + suffix)
        scale = host.get("cmmd_between_two_seeds" + suffix)
        if scale is not None and np.isfinite(scale) and scale > 0 and value is not None and np.isfinite(value):
            ratio = float(value) / float(scale)
            if np.isfinite(ratio):
                out["cmmd_to_full_in_seed_distances" + suffix] = ratio
    return out


def distance_text(row: dict) -> str:
    value = row.get("cmmd_to_full")
    if value is None or not np.isfinite(value):
        return ""
    text = f" | CMMD to full {value:.4g}"
    if "cmmd_to_full_in_seed_distances" in row:
        text += f" ({row['cmmd_to_full_in_seed_distances']:.1f} legacy seed distances)"
    if row.get("cmmd_to_full_paired") is not None:
        text += f" | paired CMMD {row['cmmd_to_full_paired']:.4g}"
    if "cmmd_to_full_in_seed_distances_with_diagonal" in row:
        text += f" | including diagonals {row['cmmd_to_full_in_seed_distances_with_diagonal']:.1f}×"
    return text


def table() -> None:
    other = other_tag()
    tag = other or TAG
    load = lambda tag, kind: {p.stem.split("__")[1]: p for p in FEATS.glob(f"{tag}_{kind}__*.npy")}  # noqa: E731
    have = {kind: load(tag, kind) for kind in (*SCORES, "emb")}
    if not have["pick"]:
        raise ValueError(f"no scores under the tag {tag!r}: run the scorer first")
    manifest = cache.read_features(FEATS, tag, [kind for kind, paths in have.items() if paths])
    n = len(manifest["ids"])
    if n < 2:
        raise ValueError("need at least two matched captions")
    seed = {} if other else load(TAG_SEED, "emb")
    if seed and have["emb"]:
        cache.check_pair(manifest, cache.read_features(FEATS, TAG_SEED, ["emb"]))
    skipped = []
    for kind, paths in [*have.items(), ("seed1_emb", seed)]:
        for arm, path in list(paths.items()):
            x = np.load(path, mmap_mode="r")
            if x.ndim != (1 if kind in SCORES else 2) or len(x) != n or (kind in SCORES and not np.isfinite(x).all()):
                skipped.append(f"{kind}__{arm}")
                del paths[arm]
                print(f"left out {path.name}. Expected {n} matched rows and finite scores.", flush=True)

    def get(kind, arm):
        return np.load(have[kind][arm])

    results = {
        "n_captions": n, **({"prompts": other} if other else {"first_caption": HELD_OUT[0]}),
        "analysis_plan_commit": manifest["analysis_plan_commit"], "plan_sha256": manifest["plan_sha256"],
        "prompts_sha256": manifest["prompts_sha256"], "scorers": manifest["scorers"],
        "margins": list(MARGINS), "margin_that_decides": MARGINS[0], "one_sided_level": LEVEL, "margins_other_scores": {}, "scores_left_out": skipped,
        "network_evaluations": {arm: evaluations(arm) for arm in have["pick"] if arm != "real"},
        "methods": {}, "base_model": {}, "trained": {},
    }
    plan = results["analysis_plan_commit"]
    print("analysis plan: " + (f"commit {plan['commit']}" + (f" of {plan['date']}" if plan["date"] else "") if plan else f"its commit is not recorded, {PLAN_COMMIT} is not there"), flush=True)
    print(f"PickScore: the margin of {MARGINS[0]:g} points decides; the reading at {MARGINS[1]:g} is a sensitivity reading and decides nothing", flush=True)
    # The margins of the other scores are fixed here, from the full adapters alone: no reduced form has been read yet.
    margins = results["margins_other_scores"]
    for score in OTHER_SCORES:
        margins[score] = m = score_margin({h: float(get(score, f"{h}_full").mean()) for h in HOSTS if f"{h}_full" in have[score]})
        means = ", ".join(f"{h} {v:.4f}" for h, v in m["full_means"].items())
        print(f"{score}: " + (f"no margin, {m['not_computed']}" if m["margin"] is None else f"margin {m['margin']:.4g}, one sixth of the range of the full adapters' means") + (f" ({means})" if means else "") + (f"; not there: {', '.join(m['missing'])}" if m["missing"] else ""), flush=True)
    if all(m["margin"] is not None for m in margins.values()):
        print(f"{' and '.join(OTHER_SCORES)}: p is the share of bootstrap means at or below minus the margin. A form passes a score when that p, corrected by Holm's method over the two scores of its method, is at most {LEVEL:g} (one-sided)", flush=True)
    solver = sorted(a for a in have["pick"] if a.split("_")[0] in ("ddim", "dpm", "unipc"))
    for arm in ["ref_base25", *sorted(a for a in have["pick"] if a.startswith("none_")), *solver]:
        if arm in have["pick"]:
            results["base_model"][arm] = float(get("pick", arm).mean())
    for h in HOSTS:
        full, floor = f"{h}_full", f"none_{ADAPTERS[h].sampler}"
        if full not in have["pick"] or floor not in have["pick"]:
            continue
        x_full, x_floor = get("pick", full), get("pick", floor)
        results["methods"][h] = rows = {"none": float(x_floor.mean()), "full": float(x_full.mean()), "gain": paired_bootstrap(x_full - x_floor), "forms": {}, "against_the_base_model": {}}
        print(f"\n{h}: {n} {'prompts of ' + other if other else 'held-out captions'} | no adapter {x_floor.mean():.2f} | full {x_full.mean():.2f} | gain {rows['gain']['mean']:+.2f}", flush=True)
        rows["sampler"] = ADAPTERS[h].sampler
        ddim = get("pick", "none_ddim") if "none_ddim" in have["pick"] else None
        if ddim is not None:
            rows["gain_against_ddim"] = paired_bootstrap(x_full - ddim)
        if full in seed and full in have["emb"]:
            rows.update(distances("cmmd_between_two_seeds", get("emb", full), np.load(seed[full])))
            scale = rows["cmmd_between_two_seeds"]
            rows["seed_distance_usable"] = scale is not None and scale > 0
            if not rows["seed_distance_usable"]:
                print(f"  Unusable seed CMMD ({scale}). The original seed ratio is undefined.", flush=True)
        for form in FORMS:
            arm = f"{h}_{form}"
            if arm not in have["pick"]:
                continue
            rows["forms"][form] = r = {}
            if form == "nc64":
                fit_path = FEATS / f"{tag}_{arm}_fit.json"
                fit = json.loads(fit_path.read_text()) if fit_path.exists() else {}
                if not settled_fit(fit):
                    r["necessity"] = {"not_read": "S40 fit missing or did not converge below 1% on 64 captions"}
                    print(f"  {form} skipped. {r['necessity']['not_read']}", flush=True)
                    continue
                r["s40_fit"] = fit
            x = get("pick", arm)
            r["gain_kept"] = safe_kept(x, x_floor, x_full)
            if ddim is not None:
                r["gain_kept_against_ddim"] = r["gain_kept"] if floor == "none_ddim" else safe_kept(x, ddim, x_full)
            if form == "nc64":
                r["necessity"] = necessity(r["gain_kept"], x_full.astype(float) - x_floor)
                if ddim is not None:
                    r["necessity_against_ddim"] = necessity(r["gain_kept_against_ddim"], x_full.astype(float) - ddim)
            for score in SCORES:
                if arm in have[score] and full in have[score]:
                    delta = get(score, arm) - get(score, full)
                    if score in OTHER_SCORES:
                        r[f"{score}_minus_full"] = reading(delta, margins[score]["margin"])
                    else:
                        d = paired_bootstrap(delta)
                        r[f"{score}_minus_full"] = {**d, **(passes(d) if score == "pick" else {})}
            family = {score: r[f"{score}_minus_full"]["p_worse_by_margin"] for score in OTHER_SCORES if "p_worse_by_margin" in r.get(f"{score}_minus_full", {})}
            if len(family) == len(OTHER_SCORES):
                for score, q in holm(family).items():
                    r[f"{score}_minus_full"].update(p_holm=q, holm_over=len(family), passes_holm=bool(q <= LEVEL))
            if arm in have["emb"] and full in have["emb"]:
                r.update(distances("cmmd_to_full", get("emb", arm), get("emb", full)))
                r.update(distance_ratios(r, rows))
            p = r["pick_minus_full"]
            line = f"  {form:10s} pick minus full {p['mean']:+.3f} [{p['lo']:+.3f}, {p['hi']:+.3f}] | margin {MARGINS[0]:g}, which decides: {'passes' if p[f'within_{MARGINS[0]:g}'] else 'FAILS'}; margin {MARGINS[1]:g}, for sensitivity: {'passes' if p[f'within_{MARGINS[1]:g}'] else 'fails'}"
            line += f" | gain kept vs {floor} {share_text(r['gain_kept'])}"
            if floor != "none_ddim" and ddim is not None:
                line += f" | vs none_ddim {share_text(r['gain_kept_against_ddim'])}"
            if "acts_as" in r.get("necessity", {}):
                line += f", as the adapter without its bias: {'at most' if r['necessity']['acts_as'] else 'NOT at most'} {100 * ACTS_AS[0]:.0f}% with the upper end at most {100 * ACTS_AS[1]:.0f}%"
            elif "necessity" in r:
                line += f", not read as a share: {r['necessity']['not_read']}"
            for score in OTHER_SCORES:
                if f"{score}_minus_full" in r:
                    s = r[f"{score}_minus_full"]
                    line += f" | {score} {s['mean']:+.4f} [{s['lo']:+.4f}, {s['hi']:+.4f}]"
                    if "passes_holm" in s:
                        line += f", margin {s['margin']:.4g}: {'passes' if s['passes_holm'] else 'FAILS'} (p {s['p_worse_by_margin']:.4f}, {s['p_holm']:.4f} after Holm over {s['holm_over']}; by the interval alone it {'passes' if s['within_margin'] else 'fails'})"
            line += distance_text(r)
            print(line, flush=True)
        for arm in ["ref_base25", *solver]:
            if arm in have["pick"]:
                rows["against_the_base_model"][arm] = d = paired_bootstrap(x_full - get("pick", arm))
                print(f"  full minus {arm:14s} ({evaluations(arm)} NFE) {d['mean']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]", flush=True)
    # What was trained here and is no public adapter: reported against the base model and a public adapter with its sampler, without a verdict.
    for arm, (floor, public) in TRAINED.items():
        if arm not in have["pick"] or floor not in have["pick"]:
            continue
        x = get("pick", arm)
        results["trained"][arm] = t = {"pick": float(x.mean()), "none": float(get("pick", floor).mean()), f"gain_over_{floor}": paired_bootstrap(x - get("pick", floor))}
        g = t[f"gain_over_{floor}"]
        line = f"\n{arm}: pick {t['pick']:.2f} | gain over {floor} {g['mean']:+.3f} [{g['lo']:+.3f}, {g['hi']:+.3f}]"
        if public in have["pick"]:
            t[f"minus_{public}"] = d = paired_bootstrap(x - get("pick", public))
            line += f" | minus {public} {d['mean']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]"
        print(line + " | reported, no verdict", flush=True)
    (RESULT.with_name(f"s45_{other}.json") if other else RESULT).write_text(json.dumps(results, indent=1, allow_nan=False))


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "table"
    if mode == "table":
        table()
        return
    if mode == "prompts":
        take = int(sys.argv[sys.argv.index("--take") + 1]) if "--take" in sys.argv else 800
        write_prompts([a for a in sys.argv[2:] if not a.startswith("--") and a != str(take)], take)
        return
    assert mode in ("guided", "bias", "check"), mode
    args = sys.argv[2:]
    rest = [a for i, a in enumerate(args) if a.isdigit() and not (i and args[i - 1].startswith("--"))]  # a number after an option is that option's value
    n, block = int(rest[0]) if rest else HELD_OUT[1] - HELD_OUT[0], int(rest[1]) if len(rest) > 1 else 50
    with device_lock():
        if mode == "guided":
            guided(n, block)
        elif mode == "bias":
            bias(n, block)
        elif mode == "check":
            bias(0, block, only_check=True)


if __name__ == "__main__":
    main()
