"""Scores and external labels for the paired interventions (studies 63 onward).

No model is loaded on import. Records always refer to the recipient; `full_image`
is its full-adapter reference under the same stream. The GenEval executable runs
in its own environment on <export>/input, writing <export>/results.jsonl.
Only share <audit>/blind with the reviewer. Keep its sibling key.json private.
"""

from __future__ import annotations

import base64
import csv
import fcntl
import hashlib
import json
import os
import random
import subprocess
import threading
import time
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack, contextmanager
from importlib.metadata import version
from pathlib import Path

import numpy as np
from PIL import Image

# Model snapshots used in S45 (including the separate S46 DINO scorer manifest).
PINS = {
    "yuvalkirstain/PickScore_v1": "a4e4367c6dfa7288a00c550414478f865b875800",
    "laion/CLIP-ViT-H-14-laion2B-s32B-b79K": "1c2b8495b28150b8a4922ee1c8edee224c284c0c",
    "facebook/dinov2-large": "47b73eefe95e8d44ec3623f8890bd894b6ea2d6c",
}
SPATIAL = ("left of", "right of", "above", "below")
COLORS = ("black", "blue", "brown", "green", "orange", "pink", "purple", "red", "white", "yellow")
LABELS = ("target", "donor", "other", "ambiguous", "missing")
RESPONSES = {"color": COLORS, "count": ("1", "2", "3", "4"), "spatial": SPATIAL}


def scorer_versions(toy=False):
    if toy:
        return {"toy": True, "method": "synthetic-smoke-v1"}
    return {
        "toy": False,
        "models": PINS.copy(),
        "pick_tokens": 77,
        "dino_output": "pooler_output",
        **{pkg: version(pkg) for pkg in ("torch", "transformers", "pillow", "numpy")},
    }


def _unit(x):
    x = np.asarray(x, dtype=np.float64)
    length = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.all(np.isfinite(length) & (length > 0)):
        raise ValueError("invalid DINO embedding")
    return x / length


def decode_embedding(value):
    """First normalize after decoding to make same-seed and cross-seed distances comparable."""
    return _unit(np.frombuffer(base64.b64decode(value, validate=True), dtype="<f4"))


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _file_hash(path):
    with Path(path).open("rb") as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
        return h.hexdigest()


def _json(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


def _write(path, data):
    """Atomic small output, safe to retry after interruption."""
    part = path.with_name(f".{path.name}.{os.getpid()}.part")
    part.write_text(_json(data) + "\n", encoding="utf-8")
    os.replace(part, path)


def _rgb(path):
    with Image.open(path) as im:
        return im.convert("RGB")


def _validate_tokens(tokenizer, prompts):
    ids = tokenizer(prompts, padding=False, truncation=False)["input_ids"]
    if any(len(row) > 77 for row in ids):
        raise ValueError("PickScore would truncate a recipient caption at 77 tokens")


class Scorer:
    """Reuse two pinned models for the entire scoring job. Model failures are fatal."""

    def __init__(self, device, toy=False, batch_size=8):
        if batch_size < 1:
            raise ValueError("positive scoring batch size required")
        self.device, self.toy, self.batch_size = device, toy, batch_size
        self.versions = scorer_versions(toy)
        self.models = None

    def _load(self):
        if self.models is None:
            from transformers import AutoImageProcessor, AutoModel, AutoProcessor

            pick, proc, dino = PINS
            self.models = (
                AutoModel.from_pretrained(pick, revision=PINS[pick]).to(self.device).eval(),
                AutoProcessor.from_pretrained(proc, revision=PINS[proc]),
                AutoModel.from_pretrained(dino, revision=PINS[dino]).to(self.device).eval(),
                AutoImageProcessor.from_pretrained(dino, revision=PINS[dino]),
            )
        return self.models

    def _predict(self, images, prompts):
        # images is ordered: the first len(prompts) are recipients, then any extra references.
        if self.toy:
            x = np.array([np.asarray(im.resize((4, 4))).ravel() for im in images], dtype=float)
            return x[: len(prompts)].mean(1) / 255, np.c_[x / 255, np.ones(len(x))]
        import torch
        from torch.nn.functional import normalize
        from s7_score import feats

        pick, proc, dino, processor = self._load()
        _validate_tokens(proc.tokenizer, prompts)
        with torch.inference_mode():
            args = proc(
                images=images[: len(prompts)],
                text=prompts,
                padding="max_length",
                truncation=False,
                max_length=77,
                return_tensors="pt",
            ).to(self.device)
            im = normalize(feats(pick.get_image_features(pixel_values=args["pixel_values"])), dim=-1)
            tx = normalize(
                feats(
                    pick.get_text_features(input_ids=args["input_ids"], attention_mask=args["attention_mask"])
                ),
                dim=-1,
            )
            score = (pick.logit_scale.exp() * (im * tx).sum(-1)).float().cpu().numpy()
            vectors = []
            for i in range(0, len(images), self.batch_size):
                pixels = processor(images=images[i : i + self.batch_size], return_tensors="pt")[
                    "pixel_values"
                ]
                vectors.append(dino(pixel_values=pixels.to(self.device)).pooler_output.float().cpu().numpy())
        return score, np.concatenate(vectors)

    def score(self, records):
        """Return enriched records. Bad input images remain explicit errors, never semantic misses."""
        result = []
        for i in range(0, len(records), self.batch_size):
            batch = [
                dict(
                    r,
                    pick=None,
                    dino=None,
                    dino_embedding=None,
                    score_error=None,
                    synthetic=self.toy,
                    semantic=None,
                    foil_hit=None,
                    detector_error=None,
                )
                for r in records[i : i + self.batch_size]
            ]
            result.extend(batch)
            opened, valid = {}, []
            for r in batch:
                try:
                    for path in (r["image"], r["full_image"]):
                        if path not in opened:
                            opened[path] = _rgb(path)
                    valid.append(r)
                except OSError as exc:
                    r["score_error"] = str(exc)
            if not valid:
                continue
            paths = [r["image"] for r in valid]
            paths.extend(p for p in opened if p not in paths)
            scores, vectors = self._predict([opened[p] for p in paths], [r["target"] for r in valid])
            if len(scores) != len(valid) or len(vectors) != len(paths) or not np.isfinite(scores).all():
                raise ValueError("invalid scorer output")
            vectors = np.asarray(vectors, dtype="<f4")
            normalized = dict(zip(paths, _unit(vectors)))
            for r, score, v in zip(valid, scores, vectors):
                cosine = normalized[r["image"]] @ normalized[r["full_image"]]
                r.update(
                    pick=float(score),
                    dino=float(1 - np.clip(cosine, -1, 1)),
                    dino_embedding=base64.b64encode(v).decode("ascii"),
                )
                if self.toy and r["task"] in RESPONSES:
                    # Synthetic categories exercise all denominators even with identical images.
                    code = int(_digest(_json([r["id"], r["arm"]]).encode())[:8], 16) % 6
                    r.update(semantic=LABELS[code % 5], foil_hit=r["task"] == "color" and code == 2)
        return result


def detector_versions(evaluator, weights):
    """Fingerprint the actual GenEval program and weights, as in S47."""
    if not evaluator or not weights or not Path(evaluator).is_file():
        raise ValueError("need evaluate_images.py and the detector weights directory")
    root = Path(weights)
    files = {
        str(p.relative_to(root)): _file_hash(p)
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.suffix in {".pth", ".pt", ".pkl", ".safetensors", ".bin"}
    }
    if not files:
        raise ValueError("no detector weights found")
    return {"evaluator_sha256": _file_hash(evaluator), "weights_sha256": files}


def _identity(r):
    return tuple(r[k] for k in ("host", "pair", "direction", "seed", "id", "arm"))


def _eligible(records):
    seen = set()
    for r in sorted(records, key=_identity):
        key = _identity(r)
        if key in seen:
            raise ValueError(f"duplicate record {key}")
        seen.add(key)
        if r["task"] in RESPONSES:
            yield r
        elif r["task"] != "unrelated":
            raise ValueError(f"unknown semantic task {r['task']}")


def _requests(r):
    """GenEval predicates. Its prompt field is descriptive and never changes the recipient."""
    task, obj = r["task"], r["object"]
    attrs = [r["target_attribute"], r["donor_attribute"]]
    if task == "color":
        attrs.append(r["foil"])
    if len(set(attrs)) != len(attrs) or not set(attrs) <= set(RESPONSES[task]):
        raise ValueError(f"invalid target/donor/foil for {task}")
    for attr in SPATIAL if task == "spatial" else attrs:
        meta = {"prompt": r["target"], "include": [{"class": obj, "count": 1}]}
        if task == "color":
            meta["tag"] = "colors"
            meta["include"][0]["color"] = attr
        elif task == "count":
            # The counting task uses a different threshold. Require exactly n, not >= n.
            meta["tag"] = "counting"
            meta["include"][0]["count"] = int(attr)
            meta["exclude"] = [{"class": obj, "count": int(attr) + 1}]
        else:
            meta["tag"] = "position"
            meta["include"][0]["position"] = [attr, 0]
            meta["include"].insert(0, {"class": r["reference"], "count": 1})
        yield attr, meta


def _binding(records, detector, hashes=None):
    identities = [
        [
            _identity(r),
            r.get("record"),
            r["task"],
            r["target"],
            r["object"],
            r["reference"],
            r["target_attribute"],
            r["donor_attribute"],
            r["foil"],
            hashes[r["image"]] if hashes is not None else _file_hash(r["image"]),
        ]
        for r in records
    ]
    return _digest(_json([detector, identities]).encode())


def _input_digest(entries):
    """Bind each physical predicate to its metadata and actual input pixels at export."""
    index = {rel: _digest(_json([meta, checksum]).encode()) for rel, meta, checksum in entries}
    return _digest(_json(index).encode())


def query_count(records):
    return sum({"color": 3, "count": 2, "spatial": 4}[r["task"]] for r in _eligible(records))


def _layout(records, binding):
    """Group identical questions. Every filename is mapped back to its case and predicate."""
    groups = {}
    for i, r in enumerate(records):
        for attr, meta in _requests(r):
            # GenEval echoes the complete metadata. Bind every answer to the
            # exact batch of image bytes without altering the evaluated prompt.
            meta["s64_binding"] = binding
            key = _json(meta)
            if key not in groups:
                groups[key] = [len(groups), 0]
            folder, sample = groups[key]
            groups[key][1] += 1
            yield f"{folder:05d}/samples/{sample:04d}.png", i, attr, meta


@contextmanager
def _exclusive_detector(root):
    """One producer per destination. Children inherit the lock if their coordinator dies."""
    root.mkdir(parents=True, exist_ok=True)
    with (root / "detector.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"detector already running in {root}") from exc
        yield handle.fileno()


def export_detector(records, directory, *, evaluator=None, weights=None, toy=False):
    """Run evaluate_images.py <directory>/input --outfile <directory>/results.jsonl --model-path <weights>."""
    # Compute relative links in one canonical tree even under symlinked mounts.
    root = Path(directory).resolve()
    with _exclusive_detector(root):
        return _export_detector(records, root, evaluator, weights, toy)


def _export_detector(records, root, evaluator, weights, toy):
    rows = list(_eligible(records))
    if not rows:
        raise ValueError("no compatible images")
    detector = {"toy": True} if toy else detector_versions(evaluator, weights)
    hashes = {r["image"]: _file_hash(r["image"]) for r in rows}
    binding = _binding(rows, detector, hashes)
    manifest = {
        "version": 1,
        "binding": binding,
        "inputs": _input_digest(
            (rel, meta, hashes[rows[i]["image"]]) for rel, i, _, meta in _layout(rows, binding)
        ),
        "images": len(rows),
        "queries": query_count(rows),
        "detector": detector,
    }
    root.mkdir(parents=True, exist_ok=True)
    path = root / "manifest.json"
    if path.exists():
        if json.loads(path.read_text()) != manifest:
            raise ValueError("detector input or version changed; use a fresh export directory")
    elif (root / "results.jsonl").exists() or (root / "input").exists():
        raise ValueError("unbound detector output or inputs")
    _write(path, manifest)
    for rel, i, _, meta in _layout(rows, manifest["binding"]):
        link = root / "input" / rel
        link.parent.mkdir(parents=True, exist_ok=True)
        file = link.parent.parent / "metadata.jsonl"
        if link.name == "0000.png":
            _write(file, meta)
        source = Path(rows[i]["image"]).resolve(strict=True)
        if link.is_symlink():
            if link.resolve() != source:
                raise ValueError("stale GenEval image link")
        else:
            link.symlink_to(os.path.relpath(source, link.parent))
    return manifest


def _classify(r, answer):
    if answer in ("missing", "ambiguous"):
        return answer, False
    if answer == r["target_attribute"]:
        return "target", False
    if answer == r["donor_attribute"]:
        return "donor", False
    return "other", r["task"] == "color" and answer == r["foil"]


def _check_verdict(row, meta, key):
    if (
        row["prompt"] != meta["prompt"]
        or row["tag"] != meta["tag"]
        or json.loads(row["metadata"]) != meta
        or type(row["correct"]) is not bool
    ):
        raise ValueError(f"unexpected GenEval metadata {key}")
    details = json.loads(row["details"])
    if not isinstance(details, dict) or not all(isinstance(boxes, list) for boxes in details.values()):
        raise ValueError(f"malformed GenEval detection details {key}")
    absent = any(not details.get(obj["class"]) for obj in meta["include"])
    if absent and row["correct"]:
        raise ValueError(f"inconsistent detections {key}")
    return absent


def import_detector(records, directory, *, evaluator=None, weights=None):
    """Accept S47-format verdicts. Missing rows are scorer failures, never object misses."""
    root = Path(directory)
    manifest = json.loads((root / "manifest.json").read_text())
    rows = list(_eligible(records))
    if (
        manifest.get("version") != 1
        or len(rows) != manifest["images"]
        or manifest["binding"] != _binding(rows, manifest["detector"])
    ):
        raise ValueError("detector images or cases changed")
    if not manifest["detector"].get("toy") and manifest["detector"] != detector_versions(evaluator, weights):
        raise ValueError("detector version changed")
    if (root / "run.json").exists():
        # The direct external import bridge has no coordinator plan. For managed
        # jobs also require the receipt of a complete, validated merge.
        summary = root / "complete.json"
        if not summary.is_file():
            raise ValueError("incomplete managed detector run")
        receipt = json.loads(summary.read_text())
        if receipt["binding"] != manifest["binding"] or receipt["sha256"] != _file_hash(
            root / "results.jsonl"
        ):
            raise ValueError("changed combined detector output")
    expected = {rel: (i, attr, meta) for rel, i, attr, meta in _layout(rows, manifest["binding"])}
    if len(expected) != manifest["queries"]:
        raise ValueError("detector query count changed")
    hits = defaultdict(list)
    missing = {}
    with (root / "results.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            filename = Path(row["filename"])
            key = "/".join(filename.parts[-3:])
            if key not in expected:
                raise ValueError(f"unexpected or duplicate GenEval verdict {key}")
            i, attr, meta = expected.pop(key)
            if (root / "input" / key).resolve() != Path(rows[i]["image"]).resolve():
                raise ValueError(f"stale GenEval input {key}")
            absent = _check_verdict(row, meta, key)
            if missing.setdefault(i, absent) != absent:
                raise ValueError(f"inconsistent detections {key}")
            if row["correct"]:
                hits[i].append(attr)
    failed = {i for i, _, _ in expected.values()}
    verdicts = {}
    for i, r in enumerate(rows):
        if i in failed:
            label, foil, error = None, None, "incomplete GenEval verdicts"
        else:
            if missing[i]:
                answer = "missing"
            elif len(hits[i]) > 1 or (r["task"] == "spatial" and not hits[i]):
                answer = "ambiguous"
            else:
                answer = hits[i][0] if hits[i] else "other"
            label, foil = _classify(r, answer)
            error = None
        verdicts[_identity(r)] = dict(semantic=label, foil_hit=foil, detector_error=error)
    return [{**r, **verdicts.get(_identity(r), {})} for r in records]


def _blocks(root, manifest, limit, workers=1):
    """Keep each image's predicates together, in deterministic input order."""
    from s63_plan import detector_starts

    prompts = defaultdict(list)
    metadata = {}
    for folder in sorted((root / "input").iterdir()):
        meta = json.loads((folder / "metadata.jsonl").read_text())
        if meta["s64_binding"] != manifest["binding"]:
            raise ValueError("stale detector metadata")
        metadata[folder.name] = meta
        prompts[meta["prompt"]].append(folder)
    groups = []
    for folders in prompts.values():
        samples = [sorted(p.name for p in (folder / "samples").glob("*.png")) for folder in folders]
        if not samples[0] or any(s != samples[0] for s in samples):
            raise ValueError("incomplete detector question group")
        if len(folders) > min(limit, 4):
            raise ValueError("detector block too small for one complete question group")
        for name in samples[0]:
            groups.append([f"{f.name}/samples/{name}" for f in folders])
    if len(groups) != manifest["images"] or sum(map(len, groups)) != manifest["queries"]:
        raise ValueError("incomplete detector layout")

    # A caller can rerun the coordinator directly, after a link or its target
    # changed. Verify before reserving any device or reusing any receipt.
    def inputs():
        hashes = {}
        for group in groups:
            for rel in group:
                source = (root / "input" / rel).resolve(strict=True)
                if source not in hashes:
                    hashes[source] = _file_hash(source)
                yield rel, metadata[rel.split("/")[0]], hashes[source]

    if _input_digest(inputs()) != manifest["inputs"]:
        raise ValueError("stale detector inputs")
    if workers == 1:
        # Retain the serial packing convention.
        block = []
        for group in groups:
            if len(block) + len(group) > limit:
                yield block
                block = []
            block.extend(group)
        if block:
            yield block
        return
    # Round up to a full wave of launches, even for a small pilot. A cut
    # after an indivisible image can overshoot the target by at most three.
    total = manifest["queries"]
    count = min(len(groups), detector_starts(total, limit, workers))
    i = done = 0
    for j in range(1, count + 1):
        target = total * j // count
        block = []
        while i < len(groups) - (count - j) and (not block or done < target):
            block.extend(groups[i])
            done += len(groups[i])
            i += 1
        if not block or len(block) > limit:
            raise ValueError("invalid detector partition")
        yield block


def _validated_part(root, rels, out):
    """Verify every raw answer before checkpointing. Normalize only its temporary filename."""
    answers, metas, missing = {}, {}, {}
    expected = set(rels)
    with out.open() as stream:
        for line in stream:
            row = json.loads(line)
            key = "/".join(Path(row["filename"]).parts[-3:])
            if key not in expected:
                raise ValueError(f"unexpected or repeated detector answer {key}")
            expected.remove(key)
            folder, _, name = key.split("/")
            if folder not in metas:
                metas[folder] = json.loads((root / "input" / folder / "metadata.jsonl").read_text())
            meta = metas[folder]
            absent = _check_verdict(row, meta, key)
            if missing.setdefault((meta["prompt"], name), absent) != absent:
                raise ValueError(f"inconsistent detections {key}")
            answers[key] = _json(dict(row, filename="input/" + key))
    if expected:
        raise ValueError("incomplete detector block")
    return "".join(answers[key] + "\n" for key in rels).encode()


def _attempt(root, j, rels, binding, evaluator, weights, python, device, shard, lock_fd):
    # A fresh directory prevents GenEval silently reusing a partial outfile.
    block = root / "blocks" / f"{j:05d}"
    attempt = block / str(time.time_ns())
    inputs = attempt / "input"
    out = attempt / "results.jsonl"
    for rel in rels:
        sample = inputs / rel
        sample.parent.mkdir(parents=True, exist_ok=True)
        metadata = sample.parent.parent / "metadata.jsonl"
        if not metadata.exists():
            metadata.symlink_to(root / "input" / metadata.parent.name / metadata.name)
        sample.symlink_to(root / "input" / rel)
    command = [
        str(python),
        str(Path(evaluator).resolve()),
        str(inputs),
        "--outfile",
        str(out),
        "--model-path",
        str(Path(weights).resolve()),
    ]
    env = os.environ.copy()
    if device is not None:
        env["CUDA_VISIBLE_DEVICES"] = device
    started = time.monotonic()
    info = dict(block=j, device=device, shard=shard, queries=len(rels))
    try:
        with (attempt / "evaluator.log").open("wb") as log:
            subprocess.run(
                command, stdout=log, stderr=subprocess.STDOUT, check=True, env=env, pass_fds=(lock_fd,)
            )
        _validated_part(root, rels, out)
    except Exception as exc:
        _write(attempt / "error.json", dict(**info, seconds=time.monotonic() - started, error=str(exc)))
        raise
    _write(
        block / "receipt.json",
        dict(
            **info,
            binding=binding,
            seconds=time.monotonic() - started,
            attempt=attempt.name,
            sha256=_file_hash(out),
        ),
    )


def _dispatch(blocks, pending, devices, retries, callback, execute):
    """Reserve a block atomically with dequeue. Never retry a refused budget."""
    if not pending:
        return
    remaining = sum(len(blocks[j]) for j in pending)
    # Give each requested device work even on very small timing probes. For
    # longer queues the next available device picks up the next ready block.
    workers = min(len(devices), len(pending))
    initial = {shard: pending.popleft() for shard in range(workers)}
    mutex = threading.Lock()
    stop = threading.Event()
    failed = Counter()

    def worker(shard):
        nonlocal remaining
        while not stop.is_set():
            retryable = False
            try:
                with ExitStack() as charge:
                    with mutex:
                        if (shard not in initial and not pending) or stop.is_set():
                            return
                        j = initial[shard] if shard in initial else pending[0]
                        n = len(blocks[j])
                        if callback:
                            kw = (
                                dict(shard=shard, remaining_blocks=len(initial) + len(pending))
                                if len(devices) > 1
                                else {}
                            )
                            try:
                                charge.enter_context(callback(j, n, remaining, **kw))
                            except Exception:
                                # Set while holding the queue lock. No other
                                # worker can reserve after a budget refusal.
                                stop.set()
                                raise
                        if shard in initial:
                            del initial[shard]
                        else:
                            pending.popleft()
                        remaining -= n
                    try:
                        execute(j, shard)
                    except (subprocess.CalledProcessError, ValueError, FileNotFoundError):
                        retryable = True
                        raise
            except Exception:
                with mutex:
                    if not retryable or failed[j] >= retries:
                        stop.set()
                        raise
                    failed[j] += 1
                    remaining += n
                    pending.append(j)

    if len(devices) == 1:
        worker(0)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(worker, i) for i in range(workers)]
            try:
                for future in as_completed(futures):
                    future.result()
            finally:
                stop.set()


def run_detector(
    directory, evaluator, weights, *, python, block_size=4096, callback=None, devices=None, retries=0
):
    """Run one queue of predicate blocks with one isolated evaluator process per GPU.

    For multiple devices the budget callback also receives shard and remaining_blocks.
    Both remaining counts include the block being reserved and exclude in-flight work.
    """
    from s63_plan import CARD_COUNTS, validate_devices

    if type(retries) is not int or retries < 0 or type(block_size) is not int or block_size < 4:
        raise ValueError("invalid detector retry count or block size")
    if devices is None:
        devices = [None]
    else:
        if not isinstance(devices, (list, tuple)) or len(devices) not in CARD_COUNTS:
            raise ValueError("invalid detector devices")
        devices = validate_devices(devices)
    root = Path(directory).resolve()
    with _exclusive_detector(root) as lock_fd:
        manifest = json.loads((root / "manifest.json").read_text())
        if manifest["detector"] != detector_versions(evaluator, weights):
            raise ValueError("detector version changed")
        blocks = list(_blocks(root, manifest, block_size, len(devices)))
        plan = dict(manifest=manifest, block_size=block_size, python=str(python), cards=len(devices))
        config = root / "run.json"
        combined = root / "results.jsonl"
        if config.exists():
            if json.loads(config.read_text()) != plan:
                raise ValueError("detector block plan changed")
        elif combined.exists():
            raise ValueError("refusing to replace external detector output")
        else:
            _write(config, plan)

        bindings = [_digest(_json([plan, rels]).encode()) for rels in blocks]

        def receipt(j):
            block = root / "blocks" / f"{j:05d}"
            data = json.loads((block / "receipt.json").read_text())
            part = block / data["attempt"] / "results.jsonl"
            if (
                data["binding"] != bindings[j]
                or data["queries"] != len(blocks[j])
                or data["block"] != j
                or _file_hash(part) != data["sha256"]
            ):
                raise ValueError("stale detector block")
            return part, data

        pending = deque()
        for j in range(len(blocks)):
            if (root / "blocks" / f"{j:05d}" / "receipt.json").exists():
                receipt(j)
            else:
                pending.append(j)
        if pending and combined.exists():
            raise ValueError("missing detector receipt for existing output")

        def execute(j, shard):
            _attempt(
                root, j, blocks[j], bindings[j], evaluator, weights, python, devices[shard], shard, lock_fd
            )

        _dispatch(blocks, pending, devices, retries, callback, execute)
        timings = []
        tmp = combined.with_suffix(".part")
        with tmp.open("wb") as stream:
            for j, rels in enumerate(blocks):
                part, data = receipt(j)
                stream.write(_validated_part(root, rels, part))
                timings.append({k: data[k] for k in ("block", "device", "shard", "queries", "seconds")})
        checksum = _file_hash(tmp)
        if combined.exists() and _file_hash(combined) != checksum:
            raise ValueError("changed combined detector output")
        os.replace(tmp, combined)
        result = dict(
            blocks=len(blocks),
            queries=manifest["queries"],
            seconds=sum(r["seconds"] for r in timings),
            timings=timings,
            sha256=checksum,
            binding=manifest["binding"],
        )
        _write(root / "complete.json", result)
        return result


_RUBRIC = """For each image, record a single visible attribute of the named object in response.
For color, choose black, blue, brown, green, orange, pink, purple, red, white or yellow.
For count, enter 1, 2, 3 or 4. For spatial, locate object relative to reference
using left of, right of, above or below. Describe the image from the viewer's perspective.
Use other for an unlisted value, ambiguous for mixed or uncertain evidence, and
missing if a required object is absent. Leave unreviewed rows blank. Keep IDs and
the task, object and reference columns unchanged. Do not consult model labels.
"""


def _sampled(rows, n, seed):
    """Simple random sample without replacement and independent random blind IDs."""
    if type(n) is not int or n <= 0 or not rows:
        raise ValueError("need eligible images and a positive audit count")
    rng = random.Random(seed)
    return {f"{rng.getrandbits(96):024x}": r for r in rng.sample(rows, min(n, len(rows)))}


def _chart_row(code, r):
    return dict(id=code, task=r["task"], object=r["object"], reference=r["reference"])


def _key(rows, n, seed):
    chosen = _sampled(rows, n, seed)
    key = {
        code: dict(
            identity=_identity(r),
            record=r.get("record"),
            question=_chart_row(code, r),
            target=r["target_attribute"],
            donor=r["donor_attribute"],
            foil=r["foil"],
            image_sha256=_file_hash(r["image"]),
        )
        for code, r in chosen.items()
    }
    return dict(n=n, seed=seed, eligible=len(rows), selected=key), chosen


def export_audit(records, directory, *, n=100, seed=0):
    """Share the blind folder only. A retry must never erase an existing review."""
    root = Path(directory)
    blind = root / "blind"
    blind.mkdir(parents=True, exist_ok=True)
    rows = list(_eligible(records))
    key, chosen = _key(rows, n, seed)
    path = root / "key.json"
    ratings = blind / "ratings.csv"
    if path.exists():
        if _json(json.loads(path.read_text())) != _json(key):
            raise ValueError("audit sample changed")
    elif any(blind.iterdir()):
        raise ValueError("unbound blind directory")
    _write(path, key)
    for code, r in chosen.items():
        # Strip PNG text, EXIF and original paths. Share neither captions nor arm names.
        image = _rgb(r["image"])
        image.info.clear()
        image.save(blind / f"{code}.png")
    (blind / "instructions.txt").write_text(_RUBRIC)
    if not ratings.exists():
        with ratings.open("x", newline="") as stream:
            writer = csv.DictWriter(stream, ("id", "task", "object", "reference", "response"))
            writer.writeheader()
            writer.writerows(_chart_row(code, r) for code, r in chosen.items())
    return dict(
        eligible=len(rows),
        sampled=len(chosen),
        seed=seed,
        by_task=dict(Counter(r["task"] for r in chosen.values())),
    )


def import_audit(records, directory):
    """Report review and detector coverage separately. Never replace a model verdict."""
    root = Path(directory)
    key = json.loads((root / "key.json").read_text())
    rows = list(_eligible(records))
    expected, chosen = _key(rows, key["n"], key["seed"])
    if _json(key) != _json(expected):
        raise ValueError("audit sample or source changed")
    outcomes = []
    seen = set()
    with (root / "blind" / "ratings.csv").open(newline="") as f:
        for entry in csv.DictReader(f):
            code = entry["id"]
            if code in seen or code not in chosen:
                raise ValueError("duplicate or unknown blind ID")
            seen.add(code)
            r = chosen[code]
            shown = _rgb(root / "blind" / f"{code}.png")
            source = _rgb(r["image"])
            if shown.size != source.size or shown.tobytes() != source.tobytes():
                raise ValueError(f"changed blind audit image {code}")
            answer = entry.pop("response").strip().lower()
            if entry != _chart_row(code, r):
                raise ValueError("changed blind audit question")
            if not answer:
                continue
            if answer not in (*RESPONSES[r["task"]], "other", "missing", "ambiguous"):
                raise ValueError(f"invalid response at {code}")
            label, foil = _classify(r, answer)
            machine = r.get("semantic")
            if r.get("detector_error") or machine not in LABELS or type(r.get("foil_hit")) is not bool:
                machine = None
            mismatch = None if machine is None else (label, foil) != (machine, r["foil_hit"])
            outcomes.append(
                dict(
                    id=code,
                    task=r["task"],
                    host=r["host"],
                    arm=r["arm"],
                    human=label,
                    human_foil=foil,
                    detector=machine,
                    detector_foil=r.get("foil_hit"),
                    disagreement=mismatch,
                )
            )
    if set(chosen) != seen:
        raise ValueError("incomplete ratings sheet; leave unrated responses blank")

    def coverage(task):
        def keep(r):
            return task is None or task == r["task"]

        reviewed = [r for r in outcomes if keep(r)]
        compared = [r for r in reviewed if r["disagreement"] is not None]
        disagreements = sum(r["disagreement"] for r in compared)
        sampled = sum(map(keep, chosen.values()))
        eligible = sum(map(keep, rows))
        return dict(
            eligible=eligible,
            sampled=sampled,
            reviewed=len(reviewed),
            compared=len(compared),
            coverage=len(reviewed) / sampled if sampled else None,
            population_fraction=len(reviewed) / eligible if eligible else None,
            disagreements=disagreements,
            disagreement_rate=disagreements / len(compared) if compared else None,
        )

    result = dict(
        **coverage(None),
        by_task={task: coverage(task) for task in RESPONSES},
        seed=key["seed"],
        outcomes=outcomes,
    )
    _write(root / "audit_report.json", result)
    return result
