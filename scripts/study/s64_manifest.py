"""Deterministic S64 prompt pairs. No model, tokenizer, or dataset is loaded on import.

The pilot is the development split. One scene is used in only one pair. Its two
directions, all seeds and all hosts belong to one cluster. A random stream is
indexed by pair and seed, independently of the text and the host. Recreate
both generators from their recorded seeds for each draw, including replays.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


HOSTS = ("lcm", "hyper4", "flash", "tcd", "pcm")
COLORS = ("red", "blue", "yellow", "green", "purple", "orange", "pink", "black")
COUNTS = ("1", "2", "3", "4")
SPATIAL = ("left of", "right of", "above", "below")
TASKS = ("color",) * 4 + ("count",) * 2 + ("spatial", "unrelated")
# Number of pairs, seeds, hosts and fixed namespace for stream allocation.
DEFAULTS = {
    "pilot": (64, 2, 3, 1),
    "confirmation": (256, 4, 5, 2),
    "sanity": (8, 2, 3, 3),
    "calibration": (8, 2, 3, 4),
}

# Countable COCO classes, all with regular plurals. The scene is the object
# in its setting, before any attribute is applied. No setting crosses splits.
OBJECTS = (
    "backpack",
    "baseball bat",
    "baseball glove",
    "book",
    "bottle",
    "bowl",
    "cell phone",
    "clock",
    "cup",
    "fork",
    "frisbee",
    "handbag",
    "kite",
    "laptop",
    "skateboard",
    "spoon",
    "sports ball",
    "suitcase",
    "teddy bear",
    "tennis racket",
    "tie",
    "toaster",
    "umbrella",
    "vase",
    "donut",
)
LIVING = ("bird", "dog", "cat", "person")
SETTINGS = {
    "pilot": (
        "on a wooden deck",
        "in a shop window",
        "on a picnic blanket",
        "on a dock",
        "inside a tent",
        "on a stone ledge",
        "on a tiled floor",
        "in a museum display",
    ),
    "confirmation": (
        "on a sandy beach",
        "on a concrete sidewalk",
        "on a kitchen counter",
        "inside a garage",
        "on a lawn",
        "on a theater stage",
        "in a school hallway",
        "against a brick wall",
        "on a bedsheet",
        "in a camping cabin",
        "in an attic",
        "on a gravel path",
        "on a railway platform",
        "in a studio",
        "in a gym",
        "on a woven rug",
    ),
    "sanity": ("in a courtyard", "on a workbench", "inside a greenhouse", "in a library"),
    "calibration": ("on a balcony", "on a rooftop", "in a laundry room", "on a staircase"),
}


def _order(key, values):
    """Stable across processes and independent of global PRNG state."""
    return sorted(values, key=lambda x: hashlib.sha256(f"s64-v1/{key}/{x}".encode()).digest())


def _scenes(split):
    objects = _order(split, OBJECTS)
    settings = SETTINGS[split]
    for turn in range(len(settings)):
        for i, obj in enumerate(objects):
            yield obj, settings[(i + turn) % len(settings)]


def _colors(split, index):
    # An eight-edge cycle has each color once in each of the three roles.
    # The even edges come first so even a four-pair smoke block sees each
    # target color exactly once after expanding both directions.
    cycle, edge = divmod(index, 8)
    # Anchor the pilot's bus contrast at red / blue while preserving all roles.
    colors = COLORS if split == "pilot" and cycle == 0 else _order(f"{split}/colors/{cycle}", COLORS)
    i = (0, 2, 4, 6, 1, 3, 5, 7)[edge]
    return colors[i], colors[(i + 1) % 8], colors[(i + 3) % 8]


def _article(noun):
    return ("an " if noun[0] in "aeiou" else "a ") + noun


def _pairs(split, n):
    scenes = iter(_scenes(split))
    live = _order(split, [(a, s) for a in LIVING for s in SETTINGS[split]])
    for i in range(n):
        block, slot = divmod(i, 8)
        task = TASKS[slot]
        obj, setting = next(scenes)
        if split == "pilot" and i == 0:
            obj, setting = "bus", "on a country road"
        family = f"{obj} {setting}"
        objects = (obj, obj)
        foil = reference = ""
        if task == "color":
            a, b, foil = _colors(split, 4 * block + slot)
            texts = [f"one {color} {obj} {setting}" for color in (a, b)]
        elif task == "count":
            # The two pairs in a block cover all four counts. Over three
            # blocks every unordered contrast appears once.
            order = ("1234", "1324", "1423")[block % 3]
            a, b = order[:2] if slot == 4 else order[2:]
            words = dict(zip(COUNTS, ("one", "two", "three", "four")))
            texts = [f"{words[k]} {obj}{'' if k == '1' else 's'} {setting}" for k in (a, b)]
        elif task == "spatial":
            a, b = SPATIAL[:2] if block % 2 == 0 else SPATIAL[2:]
            reference = _order(f"{split}/{i}", set(OBJECTS) - {obj})[0]
            texts = [f"{_article(obj)} {pos} {_article(reference)} {setting}" for pos in (a, b)]
        else:
            # Contrast a portable object with a living subject in a different scene.
            # Avoid superficially unrelated pairs such as a fork and a spoon.
            other, background = next(x for x in live if x[1] != setting)
            live.remove((other, background))
            a, b = obj, other
            objects = (a, b)
            texts = [f"{_article(obj)} {setting}", f"{_article(other)} {background}"]
            family = " / ".join(sorted([family, f"{other} {background}"]))
        yield {
            "task": task,
            "family": family,
            "texts": [f"a photo of {s}" for s in texts],
            "labels": (a, b),
            "objects": objects,
            "reference": reference,
            "foil": foil,
        }


def _stream(split, index, seed):
    # Disjoint 32-bit ranges even for generators using only the low 32 bits.
    # Neither host, direction nor requested number of seeds changes a stream.
    latent = 100_000_000 * (1 + DEFAULTS[split][3]) + 4 * index + seed
    return {"latent": latent, "scheduler": latent + 50_000_000}


def max_pairs(split: str) -> int:
    # Per block we need eight unused object scenes and one living subject
    # outside the scene already assigned to the unrelated pair's first text.
    m = len(SETTINGS[split])
    return 8 * min(len(OBJECTS) * m // 8, len(LIVING) * (m - 1))


def make_manifest(
    split: str, pairs: int | None = None, seeds: int | None = None, hosts: list[str] | None = None
) -> dict:
    """Build a JSON-compatible manifest. Counts are before host/seed/direction expansion."""
    if split not in DEFAULTS:
        raise ValueError(f"unknown split {split!r}")
    n, k, h, _ = DEFAULTS[split]
    pairs = n if pairs is None else pairs
    seeds = k if seeds is None else seeds
    hosts = list(HOSTS[:h]) if hosts is None else list(hosts)
    limit = max_pairs(split)
    if type(pairs) is not int or pairs < 8 or pairs % 8 or pairs > limit:
        raise ValueError(f"pairs must be a multiple of 8 from 8 to {limit} for {split}")
    if type(seeds) is not int or seeds not in (2, 4):
        raise ValueError("seeds must be 2 or 4")
    allowed = HOSTS[:3] if split == "pilot" else HOSTS
    if not hosts or any(x not in allowed for x in hosts) or len(set(hosts)) != len(hosts):
        raise ValueError(f"expected distinct permitted hosts for {split}")
    seed_map = [s ^ 1 for s in range(seeds)]
    cases = []
    for i, scene in enumerate(_pairs(split, pairs)):
        pair = f"{split}-p{i:04d}"
        for host in hosts:
            for direction in (0, 1):
                other = 1 - direction
                prompt_id = f"{pair}-d{direction}"
                for seed, alt in enumerate(seed_map):
                    sample = f"{prompt_id}-s{seed}"
                    cases.append(
                        {
                            "id": f"{host}-{sample}",
                            "pair": pair,
                            "cluster": pair,
                            "family": scene["family"],
                            "task": scene["task"],
                            "host": host,
                            "direction": direction,
                            "seed": seed,
                            "target": scene["texts"][direction],
                            "partner": scene["texts"][other],
                            "object": scene["objects"][direction],
                            "reference": scene["reference"],
                            "target_attribute": scene["labels"][direction],
                            "donor_attribute": scene["labels"][other],
                            "foil": scene["foil"],
                            "prompt_id": prompt_id,
                            "partner_id": f"{pair}-d{other}",
                            "sample_id": sample,
                            "rng_id": f"{pair}-s{seed}",
                            "alternate_rng_id": f"{pair}-s{alt}",
                            "stream": _stream(split, i, seed),
                            "alternate": _stream(split, i, alt),
                        }
                    )
    return {
        "split": split,
        "hosts": hosts,
        "seeds": seeds,
        "pairs": pairs,
        "seed_map": seed_map,
        "cases": cases,
    }


def _check_tokens(texts, tokenizer):
    """Compare untruncated sequences with the actual SD 1.5 padded input."""
    limit = min(77, tokenizer.model_max_length)
    seen = set()
    for text in sorted(texts):

        def encode(**kwargs):
            data = tokenizer(text, **kwargs)
            return tuple(data.input_ids if hasattr(data, "input_ids") else data["input_ids"])

        raw = encode(truncation=False, padding=False)
        used = encode(truncation=True, padding="max_length", max_length=limit)
        if len(raw) > limit or used[: len(raw)] != raw:
            raise ValueError(f"tokenizer truncation: {text}")
        if used in seen:
            raise ValueError(f"duplicate tokenized prompt: {text}")
        seen.add(used)


def validate(manifest: dict, tokenizer=None) -> None:
    """Reject modified assignments, incomplete crossings and unintended reuse.

    Pass the native tokenizer for the final truncation and token-collision check.
    Without it this function performs only the offline structural checks.
    """
    validate_splits(manifest, tokenizer=tokenizer)


def validate_splits(*manifests: dict, tokenizer=None) -> None:
    """Validate jointly so no scene, prompt pair, caption or stream crosses splits."""
    families, texts, prompt_pairs, streams = set(), set(), set(), set()
    for manifest in manifests:
        required = ("split", "hosts", "pairs", "seeds", "cases", "seed_map")
        if not isinstance(manifest, dict) or not all(k in manifest for k in required):
            raise ValueError("incomplete S64 manifest")
        if (
            not isinstance(manifest["split"], str)
            or not isinstance(manifest["hosts"], list)
            or type(manifest["pairs"]) is not int
            or type(manifest["seeds"]) is not int
        ):
            raise ValueError("invalid S64 manifest parameters")
        expected = make_manifest(manifest["split"], manifest["pairs"], manifest["seeds"], manifest["hosts"])
        cases = manifest["cases"]
        if not isinstance(cases, list) or len(cases) != len(expected["cases"]):
            raise ValueError("incomplete case grid")
        if manifest["seed_map"] != expected["seed_map"] or any(
            type(i) is not int for i in manifest["seed_map"]
        ):
            raise ValueError("invalid alternate seed map")
        for row, plan in zip(cases, expected["cases"]):
            if not isinstance(row, dict):
                raise ValueError("invalid manifest case")
            for field, value in plan.items():
                if row.get(field) != value or type(row[field]) is not type(value):
                    raise ValueError(f"{plan['id']}: missing or incorrect {field}")
            for stream in (row["stream"], row["alternate"]):
                if any(type(x) is not int or not 0 <= x < 2**32 for x in stream.values()):
                    raise ValueError("invalid 32-bit generator seed")
            # Count each unique pair once, before its deliberate repetitions.
            if row["direction"] or row["host"] != manifest["hosts"][0]:
                continue
            for number in row["stream"].values():
                if number in streams:
                    raise ValueError("random stream collision")
                streams.add(number)
            if row["seed"]:
                continue
            key = frozenset((row["target"], row["partner"]))
            if len(key) != 2 or key in prompt_pairs:
                raise ValueError("duplicate or reversed prompt pair")
            if texts.intersection(key):
                raise ValueError("reused prompt")
            parts = row["family"].split(" / ")
            if families.intersection(parts):
                raise ValueError("repeated scene family")
            families.update(parts)
            texts.update(key)
            prompt_pairs.add(key)
    if tokenizer is not None:
        _check_tokens(texts, tokenizer)


def diagnostic() -> dict:
    """Original S57 Hyper-SD example. Never added to an S64 experiment."""
    source = Path(__file__).resolve().parents[2] / "results/study/s7_captions.json"
    items = json.loads(source.read_text())[:2]
    if [item.get("image_id") for item in items] != [355817, 371861]:
        raise ValueError("cannot verify the original S57 development pair")
    return {
        "id": "s57-bus-food",
        "host": "hyper4",
        "excluded_from_evaluation": True,
        "source": "results/study/s7_captions.json",
        "arm": "swap",
        "items": [
            {
                "prompt": x["caption"],
                "image_id": x["image_id"],
                "stream": {"latent": x["image_id"], "scheduler": x["image_id"] + 1},
            }
            for x in items
        ],
    }
