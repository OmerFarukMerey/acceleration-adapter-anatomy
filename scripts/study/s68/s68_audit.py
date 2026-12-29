"""Optional local StepX AN/WN audit. Never contacts raters or synthesizes ratings."""

from __future__ import annotations

import csv
import io
from pathlib import Path
import secrets

import numpy as np
from PIL import Image

from s63_plan import digest, publish, read, sha
from s68_plan import STATISTICS
from s68_stats import ARMS, TASKS, _cases, _index

SEED = STATISTICS["audit_seed"]
SAMPLE = (16, 8, 4, 4)
FIELDS = ("id", "prompt", "correct_A", "correct_B", "preference", "similarity")
CORRECT = ("yes", "no", "unsure")
CHOICE = ("A", "B", "tie")
GUIDE = """# Image audit

Copy template.csv to a separate ratings.csv. Keep the original template intact.
Each row identifies two images, <id>_A.png and <id>_B.png.

1. Does each image independently satisfy the full prompt? Fill correct_A and correct_B
   with yes, no or unsure. Either, both or neither image may be correct.
2. Which image would you prefer for this prompt overall? Fill preference with A, B or tie.
3. Only now open <id>_ref.png. Which image looks more like that reference?
   Fill similarity with A, B or tie, independent of correctness and preference.
   The reference itself may be incorrect.

Keep all rows, identifiers and prompts unchanged. Use one sheet for one reviewer.
"""


def _sample(cases):
    """Choose one direction and stream from each of 32 preselected scenes, blind to outputs."""
    grid = {(c["pair"], c["direction"], c["seed"]): c for c in cases if c["host"] == "stepx4"}
    rng = np.random.default_rng(SEED)
    result = []
    for task, n in zip(TASKS, SAMPLE):
        pairs = sorted({c["pair"] for c in grid.values() if c["task"] == task})
        for pair in rng.choice(pairs, n, replace=False):
            result.append(grid[pair, int(rng.integers(2)), int(rng.integers(2))])
    return result


def _roots(public_dir, private_dir):
    public, private = Path(public_dir).resolve(), Path(private_dir).resolve()
    if public.is_relative_to(private) or private.is_relative_to(public):
        raise ValueError("Keep the answer key outside the public review tree")
    return public, private


def _key(private, run_id, manifest_id=None):
    record = read(private / "key.json")
    key = record["key"]
    if (
        not run_id
        or key["run"] != run_id
        or record["sha256"] != digest(key)
        or (manifest_id is not None and key["manifest"] != manifest_id)
        or len(key["items"]) != sum(SAMPLE)
    ):
        raise ValueError("Audit key, run or manifest mismatch")
    return key


def _pixels(src):
    """Write RGB pixels only. Remove filenames and any image metadata."""
    with Image.open(src) as source:
        rgb = source.convert("RGB")
        out = io.BytesIO()
        Image.frombytes("RGB", rgb.size, rgb.tobytes()).save(out, "PNG")
        return out.getvalue()


def export(manifest, hosts, rows, public_dir, private_dir, *, run_id):
    """Mask the complete locked panel. A retry reuses the private randomization."""
    if not run_id or "stepx4" not in hosts:
        raise ValueError("Require a locked native StepX panel")
    public, private = _roots(public_dir, private_dir)
    _, _, _, cases = _cases(manifest, tuple(hosts), ARMS, False)
    index, coverage = _index(rows, tuple(hosts), ARMS, cases, False)
    if any(c["valid"] != c["planned"] for h in coverage.values() for c in h.values()):
        raise ValueError("Audit requires the full scored design")
    chosen = _sample(manifest["cases"])
    return _packet(chosen, index, public, private, digest(manifest), run_id)


def _packet(chosen, index, public, private, manifest_id, run_id):
    """Write question sheets, anonymized image triplets and a separate private receipt."""
    private.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not (private / "key.json").exists():
        if public.exists() and any(public.iterdir()):
            raise ValueError("Use a new empty public directory")
        # The public protocol fixes scene sampling, while the secret key protects
        # the order and side assignment even from readers of this code.
        rng = secrets.SystemRandom()
        order = ["AN", "WN"] * (len(chosen) // 2)
        rng.shuffle(order)
        items = []
        for c, arm in zip(chosen, order):
            items.append(
                dict(
                    id=secrets.token_hex(12),
                    case_id=c["id"],
                    prompt=c["target"],
                    task=c["task"],
                    A=arm,
                    B="WN" if arm == "AN" else "AN",
                )
            )
        rng.shuffle(items)
        key = dict(schema="s68-audit-v1", run=run_id, manifest=manifest_id, items=items)
        publish(private / "key.json", dict(key=key, sha256=digest(key)))
    key = _key(private, run_id, manifest_id)
    if {c["id"] for c in chosen} != {item["case_id"] for item in key["items"]}:
        raise ValueError("Audit sample changed")
    sheet = io.StringIO()
    writer = csv.writer(sheet, lineterminator="\n")
    writer.writerow(FIELDS)
    publish(public / "instructions.md", GUIDE.encode())
    files = ["instructions.md", "template.csv"]
    for item in key["items"]:
        writer.writerow([item["id"], item["prompt"], "", "", "", ""])
        for side, arm in [("A", item["A"]), ("B", item["B"]), ("ref", "F")]:
            name = f"{item['id']}_{side}.png"
            publish(public / name, _pixels(index[item["case_id"], arm]["image"]))
            files.append(name)
    publish(public / "template.csv", sheet.getvalue().encode())
    if set(public.iterdir()) != {public / name for name in files}:
        raise ValueError("Unexpected files in public directory")
    hashes = {name: sha(public / name) for name in files}
    receipt = dict(files=hashes, run=run_id, key_sha256=digest(key))
    publish(private / "receipt.json", receipt)
    return dict(
        run_id=run_id,
        sample_seed=SEED,
        cases=len(chosen),
        files=len(files),
        public_dir=str(public),
        private_dir=str(private),
        receipt_sha256=digest(receipt),
    )


def _analysis(items, ratings):
    """Count every sampled case, including all ties and unsure judgments."""

    def tally(values, names):
        values = list(values)
        counts = {k: values.count(k) for k in names}
        return dict(counts=counts, rates={k: c / len(items) for k, c in counts.items()})

    output = dict(cases=len(items))
    for question in ("preference", "similarity"):
        labels = (item.get(ratings[item["id"]][question], "tie") for item in items)
        output[question] = tally(labels, ("AN", "WN", "tie"))
    for side in ("AN", "WN"):
        labels = (ratings[i["id"]]["correct_A" if i["A"] == side else "correct_B"] for i in items)
        output[side + "_correct"] = tally(labels, CORRECT)
    return output


def analyze(public_dir, private_dir, ratings_file, *, run_id):
    """One sheet, conditional on these scenes and this rater. Do not pool raters as scenes."""
    public, private = _roots(public_dir, private_dir)
    if Path(ratings_file).resolve().is_relative_to(private):
        raise ValueError("Keep ratings separate from the answer key")
    key = _key(private, run_id)
    receipt = read(private / "receipt.json")
    if (
        receipt["key_sha256"] != digest(key)
        or receipt["run"] != run_id
        or len(receipt["files"]) != 3 * sum(SAMPLE) + 2
        or any(sha(public / name) != expected for name, expected in receipt["files"].items())
    ):
        raise ValueError("Changed audit inputs")
    items = {item["id"]: item for item in key["items"]}
    seen, valid = set(), {}
    with Path(ratings_file).open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != list(FIELDS):
            raise ValueError("Wrong ratings columns")
        for row in reader:
            code = row["id"]
            if (
                code not in items
                or code in seen
                or None in row
                or row["prompt"] != items[code]["prompt"]
                or None in row.values()
            ):
                raise ValueError("Duplicate or mismatched audit response")
            seen.add(code)
            if not any(row[k] for k in FIELDS[2:]):
                continue
            if any(row[k] not in CORRECT for k in FIELDS[2:4]) or any(
                row[k] not in CHOICE for k in FIELDS[4:]
            ):
                raise ValueError("Incomplete or invalid response")
            valid[code] = row
    result = dict(
        run_id=run_id,
        ratings_sha256=sha(ratings_file),
        receipt_sha256=digest(receipt),
        sampled=len(items),
        rated=len(valid),
        missing=len(items) - len(valid),
        complete=len(valid) == len(items),
        by_task={},
    )
    if result["complete"]:
        for task in ("all", *TASKS):
            subset = [i for i in items.values() if task == "all" or i["task"] == task]
            result["by_task"][task] = _analysis(subset, valid)
    return result
