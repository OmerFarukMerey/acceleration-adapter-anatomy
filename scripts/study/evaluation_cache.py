"""Identity of the fresh S45 and SD 1.5 GenEval runs. No caption text in the manifests."""
from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

from wspd import config

STUDY = config.RUNS / "study"
PLAN = config.ROOT / "docs" / "ANALYSIS_PLAN.md"
PLAN_COMMIT = STUDY / "analysis_plan_commit.txt"
REPLICATES = {"heldout": 0, "heldouts1": 1, "nonphoto": 0, "specificmatched": 0}


def settled_fit(summary: dict) -> bool:
    """Eligibility of the recentered S40 mean for S45 generation and decision rules."""
    moved = summary.get("moved_per_round")
    return bool(summary.get("read_from") == [10000, 64] and summary.get("captions") == 64
                and isinstance(moved, list) and moved
                and all(isinstance(x, (float, int)) and math.isfinite(x) and x >= 0 for x in moved)
                and moved[-1] < 0.01)


def plan_commit() -> dict | None:
    text = PLAN_COMMIT.read_text().strip() if PLAN_COMMIT.exists() else ""
    commit, _, date = (text.splitlines()[0] if text else "").partition(" ")
    return {"commit": commit, "date": date.strip() or None} if commit else None


def evaluation_items(items: list[dict], replicate: int = 0) -> list[dict]:
    """Keep the initial seed used by the old samplers. Reserve a disjoint range for re-noising."""
    ids = [it["image_id"] for it in items]
    if not 0 <= replicate < 100 or len(set(ids)) != len(ids) or any(not 0 <= i < 1_000_000 for i in ids):
        raise ValueError("evaluation needs unique IDs below one million and a replicate in 0..99")
    offset = 1_000_000 * replicate
    return [dict(it, source_id=i, image_id=i + offset, scheduler_seed=i + offset + 100_000_000) for it, i in zip(items, ids)]


def identity(items: list[dict]) -> dict:
    return {
        "ids": [it["source_id"] for it in items],
        "prompts_sha256": hashlib.sha256(json.dumps([it["caption"] for it in items]).encode()).hexdigest(),
        "initial_seeds": [it["image_id"] for it in items],
        "scheduler_seeds": [it["scheduler_seed"] for it in items],
    }


def record(path: Path, data: dict, existing: str) -> None:
    """Publish only a complete file, without overwriting another worker's choice."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() and not any(path.parent.glob(existing)):
        tmp = path.with_suffix(f".part{os.getpid()}")
        try:
            tmp.write_text(json.dumps(data, sort_keys=True, allow_nan=False))
            try:
                os.link(tmp, path)
            except FileExistsError:
                pass
        finally:
            tmp.unlink(missing_ok=True)
    if not path.exists() or json.loads(path.read_text()) != data:
        raise ValueError(f"{path} missing or inconsistent with cached data. Use a fresh cache or restore the original run.")


def register_images(root: Path, items: list[dict], hosts: list[str], extra: dict | None = None) -> None:
    from adapters import ADAPTERS, BASE, BASE_REV

    tag = root.name.removeprefix("quality_")
    commit = plan_commit()
    if tag in ("heldout", "heldouts1") and not commit:
        raise ValueError("record the committed analysis plan before generating held-out images")
    data = {
        "tag": tag, "version": 1, **identity(items),
        "analysis_plan_commit": commit, "plan_sha256": hashlib.sha256(PLAN.read_bytes()).hexdigest(),
        "base": {"repo": BASE, "revision": BASE_REV}, "adapters": {h: asdict(ADAPTERS[h]) for h in hosts},
        "generation": {k: version(k) for k in ("torch", "diffusers", "transformers")},
    }
    if extra is not None:
        data["extra"] = extra
    record(root / "manifest.json", data, "*/*.png")
    # A resumed bias run consults the PickScore cache before generating any images.
    feats = root.parent / "quality_features"
    if any(feats.glob(f"{tag}_*__*.npy")):
        record(feats / f"{tag}_manifest.json", data, f"{tag}_*__*.npy")


def image_manifest(root: Path, items: list[dict], replicate: int) -> dict:
    data = json.loads((root / "manifest.json").read_text())
    expected = identity(evaluation_items(items, replicate))
    if data["tag"] != root.name.removeprefix("quality_") or any(data[k] != v for k, v in expected.items()):
        raise ValueError(f"{root} has different prompts, order, count or seeds from the scorer")
    return data


def register_features(root: Path, feats: Path, items: list[dict], tag: str) -> dict:
    data = image_manifest(root, items, REPLICATES[tag])
    record(feats / f"{tag}_manifest.json", data, f"{tag}_*__*.npy")
    for path in root.glob("*_nc64_fit.json"):
        record(feats / f"{tag}_{path.name}", json.loads(path.read_text()), f"{tag}_pick__{path.stem[:-4]}.npy")
    return data


def scorer(feats: Path, tag: str, kind: str, revisions: dict) -> None:
    record(feats / f"{tag}_{kind}_scorer.json", revisions, f"{tag}_{kind}__*.npy")


def read_features(feats: Path, tag: str, kinds: list[str]) -> dict:
    """A copied feature cache is sufficient to audit a table without opening a caption."""
    data = json.loads((feats / f"{tag}_manifest.json").read_text())
    ids = data["ids"]
    expected = evaluation_items([{"image_id": i} for i in ids], REPLICATES[tag])
    if data["tag"] != tag or any([it[k] for it in expected] != data[key] for k, key in (("image_id", "initial_seeds"), ("scheduler_seed", "scheduler_seeds"))):
        raise ValueError(f"{tag} has inconsistent seed metadata")
    data["scorers"] = {k: json.loads((feats / f"{tag}_{k}_scorer.json").read_text()) for k in kinds}
    return data


def check_pair(first: dict, second: dict, kind: str = "emb") -> None:
    for key in ("ids", "prompts_sha256", "analysis_plan_commit", "plan_sha256", "base", "adapters", "generation"):
        if first[key] != second[key]:
            raise ValueError(f"cannot pair seeds with different {key}")
    if first["scorers"][kind] != second["scorers"][kind]:
        raise ValueError("cannot pair embeddings from different scorers")


def hf_revision(repo: str, filename: str = "config.json") -> str:
    """Resolve a downloaded snapshot once and pass this exact commit to from_pretrained."""
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo, filename)).parent.name
