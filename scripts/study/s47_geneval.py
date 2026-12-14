"""Study 47: do the reduced forms still put the right things in the picture? GenEval (plan 1.8, 2.1).

PickScore rates a whole image. A constant that is the same for every prompt could keep that score
and lose what the prompt asks for: the right objects, their number, colour and place. GenEval
(Ghosh et al., 2023) checks exactly that with an object detector, on 553 prompts in six tasks. The
images are made by study 7's script, so the arms are the same objects:

    python scripts/study/s7_quality.py 553 50 --prompts runs/study/geneval/prompts.jsonl --root quality_geneval_s0 --seed 0 \\
        --arms 'none_*,*_full,*_rank1,*_const,*_const2'
        ... and --root quality_geneval_s1 --seed 1, and so on: one folder per noise seed. The
        analysis plan asks for 4 seeds, and for 8 of the full adapters and their two-constant
        forms: seeds 4 to 7 are made with --arms '*_full,*_const2'.
    python scripts/study/s45_heldout.py bias 553 50 --geneval 0
        ... and so on for each seed: the bias of all ranks alone, <host>_b64, into the same folders.
    python scripts/study/s47_geneval.py layout
        Lays the images out the way GenEval's evaluator reads them, under runs/study/geneval/<arm>/:
        one folder per prompt with metadata.jsonl and samples/<seed>.png (links, nothing is copied).
        An arm takes the seed folders that hold it, so arms may have different numbers of seeds.
        Where images are added to an arm that was judged already, its results.jsonl is set aside
        (results.jsonl.old), so that the evaluator judges the arm again.
    python scripts/study/s47_geneval.py evaluator /path/to/evaluate_images.py /path/to/detector
        Before the first verdict, fingerprint the evaluator, its weights and the ordered prompts.
    (GenEval's own script, in its own environment, once per arm:)
        python evaluation/evaluate_images.py runs/study/geneval/<arm> --outfile runs/study/geneval/<arm>/results.jsonl --model-path <detector folder>
    python scripts/study/s47_geneval.py table
        Per arm: the share of correct images in each task and their mean over the six tasks
        (GenEval's overall score). Against the adapter's full version: the difference of the
        overall score with a bootstrap interval over prompts, a prompt's score being the share of
        its seeds that are correct. Both sides are read on the seeds they share, so the noise is
        the same: an arm with 4 seeds is compared with 4 seeds of the full adapter.
        Also pass@k for k = 1, 2, 4 and 8, as far as an arm has seeds: per prompt the chance that
        at least one of k of its images is correct, 1 - C(m - c, k) / C(m, k) from c correct of m
        images, averaged within a task and then over the tasks. A form that gives the adapter's
        score per image could still cover fewer prompts; pass@k at the largest k says whether it
        does. pass@1 is the overall score.

With --name sdxlgeneval the same for another set of image folders, as study 11 writes them for
SDXL (s11_sdxl.py 553 50 --prompts runs/study/geneval/prompts.jsonl --root quality_sdxlgeneval_s0):
the evaluator's folders are then runs/study/sdxlgeneval/<arm> and the table goes to
results/study/s47_sdxlgeneval.json.

prompts.jsonl is GenEval's prompts/evaluation_metadata.jsonl. Its repository, the detector's
weights and the evaluator's environment (mmdetection) are not part of this repository. Where this
was written the layout and the table were tried on empty image files and made-up verdicts; the
evaluator was not run.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from math import comb
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from wspd import config  # noqa: E402

STUDY = config.RUNS / "study"
NAME = sys.argv[sys.argv.index("--name") + 1] if "--name" in sys.argv else "geneval"
OUT = STUDY / NAME
PROMPTS = STUDY / "geneval" / "prompts.jsonl"
RESULT = config.RESULTS / "study" / f"s47_{NAME}.json"
FOLDERS = f"quality_{NAME}_s"  # runs/study/quality_geneval_s<seed>/<arm>/<prompt number>.png
KS = (1, 2, 4, 8)  # pass@k is read at these k, as far as an arm has seeds
RESAMPLES = 2000  # bootstrap resamples of the prompts


def seeds() -> dict:
    """Noise seed -> its image folder. A folder whose name does not end in a number alone (a quick pass's) is not one of them."""
    return {int(p.name[len(FOLDERS) :]): p for p in sorted(STUDY.glob(f"{FOLDERS}[0-9]*")) if p.is_dir() and p.name[len(FOLDERS) :].isdigit()}


def layout() -> None:
    lines = [line for line in PROMPTS.read_text().splitlines() if line.strip()]
    folders = seeds()
    assert folders, f"no folder {STUDY / FOLDERS}<seed>"
    if NAME == "geneval":
        from evaluation_cache import image_manifest

        items = [{"caption": json.loads(line)["prompt"], "image_id": i} for i, line in enumerate(lines)]
        for k, root in folders.items():
            image_manifest(root, items, k)
    arms = sorted({p.name for root in folders.values() for p in root.iterdir() if p.is_dir()})
    for arm in arms:
        own = {k: root for k, root in folders.items() if (root / arm).is_dir()}  # the seeds that hold this arm: some arms are made with more seeds than others
        made = new = 0
        for i, line in enumerate(lines):
            have = {k: root / arm / f"{i:05d}.png" for k, root in own.items()}
            if not all(p.exists() for p in have.values()):
                continue  # a prompt counts only when every seed of the arm has its image
            folder = OUT / arm / f"{i:05d}"
            (folder / "samples").mkdir(parents=True, exist_ok=True)
            (folder / "metadata.jsonl").write_text(line + "\n")
            for k, p in have.items():
                link = folder / "samples" / f"{k:04d}.png"
                if not link.exists() and not link.is_symlink():
                    link.symlink_to(os.path.relpath(p, link.parent))
                    new += 1
            made += 1
        judged = OUT / arm / "results.jsonl"
        again = bool(new) and judged.exists()
        if again:  # verdicts for fewer images than are there now: out of the way, so that the evaluator's loop takes the arm again
            os.replace(judged, judged.with_name("results.jsonl.old"))
        print(f"{arm:20s} {made} of {len(lines)} prompts, {len(own)} seeds each ({', '.join(str(k) for k in sorted(own))})" + (" | images were added: its earlier verdicts are set aside, the evaluator has to judge it again" if again else ""), flush=True)


def evaluator() -> None:
    """Record the external evaluator and detector before it produces or resumes judgments."""
    from evaluation_cache import record

    script, weights = (Path(x) for x in sys.argv[2:4])
    files = [p for p in sorted(weights.rglob("*")) if p.suffix in (".pth", ".pt", ".pkl", ".safetensors", ".bin")]
    if not script.is_file() or not files:
        raise ValueError("give the path to evaluate_images.py and the detector weights directory")

    def digest(path):
        h = hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(1024 * 1024), b""):
                h.update(block)
        return h.hexdigest()

    metadata = {"evaluator_sha256": digest(script), "prompts_sha256": digest(PROMPTS),
                "weights_sha256": {str(p.relative_to(weights)): digest(p) for p in files}}
    record(OUT / "evaluator.json", metadata, "*/results.jsonl")


def read(arm: str) -> tuple | None:
    """Per prompt, in the order of the prompts' folders: its folder's name, the share of its images that the detector found correct,
    its task, its counts (correct images, images), and each image's verdict under the name of its seed's file."""
    path = OUT / arm / "results.jsonl"
    if not path.exists():
        return None
    by_prompt, task = {}, {}
    for line in path.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            image = Path(r["filename"])
            # The prompt and the seed are read from the path the evaluator was given. Had it followed the link, the path would name
            # the seed's image folder and the arm, and every image would be counted under a wrong prompt without a word.
            assert image.parent.name == "samples", f"{path}: {r['filename']} is not <prompt>/samples/<seed>.png, the path the layout made"
            key = image.parent.parent.name  # the prompt's folder
            if image.stem in by_prompt.setdefault(key, {}):
                raise ValueError(f"{path} has a duplicate verdict for {key}/{image.name}")
            if key in task and task[key] != r["tag"]:
                raise ValueError(f"{path} has different tasks for {key}")
            by_prompt[key][image.stem] = bool(r["correct"])
            task[key] = r["tag"]
    if not by_prompt:  # the evaluator found no image: the arm has no verdicts, and the other arms' table goes on
        return None
    keys = sorted(by_prompt)
    counts = np.array([[sum(by_prompt[k].values()), len(by_prompt[k])] for k in keys])
    return keys, counts[:, 0] / counts[:, 1], [task[k] for k in keys], counts, [by_prompt[k] for k in keys]


def overall(score: np.ndarray, tasks: list) -> tuple:
    per = {t: float(score[[x == t for x in tasks]].mean()) for t in sorted(set(tasks))}
    return float(np.mean(list(per.values()))), per


def pass_at(c, m, k: int) -> np.ndarray:
    """Per prompt, the chance that at least one of k of its m images, drawn without putting any back, is correct when c of them are:
    1 - C(m - c, k) / C(m, k). k must not be larger than any m."""
    return np.array([1 - comb(int(mi - ci), k) / comb(int(mi), k) for ci, mi in zip(np.ravel(c), np.ravel(m))])


def resampled(score: np.ndarray, tasks: list, idx: np.ndarray) -> np.ndarray:
    """The overall score of every bootstrap resample of the prompts (idx: resamples x prompts), as overall() gives it for one: the mean
    within each task that the resample holds, then the mean over those tasks."""
    drawn, means = score[idx], []
    for t in sorted(set(tasks)):
        inside = np.array([x == t for x in tasks])[idx]
        with np.errstate(invalid="ignore", divide="ignore"):
            means.append((drawn * inside).sum(1) / inside.sum(1))  # not a number where the resample holds no prompt of the task
    return np.nanmean(np.array(means), axis=0)


def interval(a: np.ndarray, f: np.ndarray, tasks: list, idx: np.ndarray) -> dict:
    """An arm's overall score minus the full adapter's, per-prompt values on the same prompts, with a 95% bootstrap interval over prompts."""
    boot = resampled(a, tasks, idx) - resampled(f, tasks, idx)
    return {"mean": overall(a, tasks)[0] - overall(f, tasks)[0], "lo": float(np.percentile(boot, 2.5)), "hi": float(np.percentile(boot, 97.5))}


def seed_ids(rows: list) -> list | None:
    """The same seed files on every prompt, or None if counts or identities vary."""
    ids = sorted(rows[0])
    return ids if all(sorted(row) == ids for row in rows) else None


def table() -> None:
    arms = {p.name: read(p.name) for p in sorted(OUT.iterdir()) if p.is_dir()}
    arms = {a: r for a, r in arms.items() if r}
    assert arms, f"no results.jsonl under {OUT}: run GenEval's evaluator first"
    hosts = {a[: -len("_full")] for a in arms if a.endswith("_full")}
    results = {"arms": {}}
    if (OUT / "evaluator.json").exists():
        results["evaluator"] = json.loads((OUT / "evaluator.json").read_text())
        if PROMPTS.exists() and hashlib.sha256(PROMPTS.read_bytes()).hexdigest() != results["evaluator"]["prompts_sha256"]:
            raise ValueError("GenEval prompts changed since evaluation")
    rng = np.random.default_rng(0)
    for arm, (keys, score, tasks, counts, verdicts) in arms.items():
        total, per = overall(score, tasks)
        m = int(counts[:, 1].min())
        results["arms"][arm] = r = {"prompts": len(keys), "seeds": m, "overall": total, "tasks": per, "pass_at": {str(k): overall(pass_at(counts[:, 0], counts[:, 1], k), tasks)[0] for k in KS if k <= m}}
        # Counts alone cannot tell whether an interrupted run omitted some prompts or swapped seeds.
        r["prompts_in_order"] = keys == [f"{i:05d}" for i in range(len(keys))]
        r["seed_ids"] = seed_ids(verdicts)
        line = f"{arm:20s} {m} seeds | overall {total:.3f} | " + " | ".join(f"{t} {v:.2f}" for t, v in per.items()) + " | pass@k " + ", ".join(f"{k}: {v:.3f}" for k, v in r["pass_at"].items())
        laid = sum(1 for _ in (OUT / arm).glob("*/samples/*.png"))
        if laid != int(counts[:, 1].sum()):  # the layout has grown since the evaluator ran, or the evaluator stopped early
            r["images_laid_out"], r["images_judged"] = laid, int(counts[:, 1].sum())
            line += f" | {laid} images are laid out and {r['images_judged']} are judged: run the evaluator on this arm again"
        full = f"{arm.split('_')[0]}_full"
        fk, _, ft, _, fv = arms[full] if arm.split("_")[0] in hosts and arm != full else ([], None, None, None, [])
        at = {k: j for j, k in enumerate(fk)}
        # Both sides on the images whose noise they share: per prompt, the seeds that the arm and the full adapter both have.
        rows = [(i, sorted(set(verdicts[i]) & set(fv[at[k]]))) for i, k in enumerate(keys) if k in at]
        rows = [(i, shared) for i, shared in rows if shared]
        if rows:
            if any(tasks[i] != ft[at[keys[i]]] for i, _ in rows):
                raise ValueError(f"{arm} and {full} have different tasks on a shared prompt")
            r["prompts_with_full"] = len(rows)
            r["seed_ids_with_full"] = seed_ids([shared for _, shared in rows])
            t = [tasks[i] for i, _ in rows]
            c_arm = np.array([sum(verdicts[i][s] for s in shared) for i, shared in rows])
            c_full = np.array([sum(fv[at[keys[i]]][s] for s in shared) for i, shared in rows])
            shared_m = np.array([len(shared) for _, shared in rows])
            idx = rng.integers(0, len(rows), size=(RESAMPLES, len(rows)))
            r["seeds_with_full"] = int(shared_m.min())
            r["overall_minus_full"] = d = interval(c_arm / shared_m, c_full / shared_m, t, idx)
            r["pass_at_minus_full"] = {str(k): interval(pass_at(c_arm, shared_m, k), pass_at(c_full, shared_m, k), t, idx) for k in KS if k <= shared_m.min()}
            last = max(r["pass_at_minus_full"], key=int)
            line += f" | minus full on {r['seeds_with_full']} shared seeds {d['mean']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}] | pass@{last} minus full {r['pass_at_minus_full'][last]['mean']:+.3f} [{r['pass_at_minus_full'][last]['lo']:+.3f}, {r['pass_at_minus_full'][last]['hi']:+.3f}]"
        print(line, flush=True)
    RESULT.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    {"layout": layout, "table": table, "evaluator": evaluator}[sys.argv[1] if len(sys.argv) > 1 else "table"]()
