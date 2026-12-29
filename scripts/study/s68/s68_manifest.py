"""S68 v1. One hand-written setting and caption frame per scene, no historical reuse.

The two directions and two streams are repeated observations of a single pair.
Hosts and arms intentionally reuse exactly those observations. This module never
generates images, examines scores or imports a model.
"""

from __future__ import annotations

import csv
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re

from s63_plan import ROOT, canon, digest, read, sha
import s64_manifest as old

HERE = Path(__file__).resolve().parent
SCENES = HERE / "s68_scenes.csv"
HISTORY = HERE / "s68_history.json"
ARCHIVE = ROOT / "results/study"
S67 = ARCHIVE / "s63_67/s67/native"
VERSION = "s68-scenes-v1"
HOSTS = ("stepx4", "turbo4", "turbo4_matched", "stepx_learned")
TASKS = ("color", "count", "spatial", "unrelated")
SPLITS = {"confirmation": (64, 32, 16, 16), "qa": (1, 1, 1, 1), "synthetic": (1, 1, 1, 1)}
# Above all historical COCO, GenEval and S64 seed ranges, even on 32-bit backends.
BASES = {"confirmation": 1_200_000_000, "qa": 1_300_000_000, "synthetic": 1_400_000_000}
COCO = set(
    "airplane|apple|backpack|banana|baseball bat|baseball glove|bench|bicycle|bird|boat|book|"
    "bottle|bowl|bus|cake|car|carrot|cat|cell phone|chair|clock|couch|cow|cup|dog|donut|"
    "elephant|fire hydrant|fork|frisbee|giraffe|handbag|horse|keyboard|kite|knife|laptop|"
    "motorcycle|orange|pizza|potted plant|sandwich|skateboard|spoon|suitcase|surfboard|teddy bear|"
    "tennis racket|tie|toaster|toothbrush|train|truck|tv|umbrella|vase|zebra".split("|")
)
WORDS = dict(zip(old.COUNTS, ("one", "two", "three", "four")))


def calibration():
    """The only permitted historical reuse. Keep order and both seed fields."""
    m = read(S67 / "manifest.json")
    rows = m["calibration"]
    expected = read(S67 / "models/stepx4.json")["model"]["calibration"]
    if (
        digest(m) != read(S67 / "run.json")["manifest"]
        or expected != "161bdf246c5641c090fb69d6d3830768b72fb055af1c8bafaecdec18b867bc49"
        or digest(rows) != expected
        or len(rows) != 32
    ):
        raise ValueError("S67 calibration identity changed")
    return rows


def _sentence(template, subject):
    if template.count("{item}") != 1:
        raise ValueError("One labeled subject required per frame")
    sentence = template.format(item=subject)
    return sentence[0].upper() + sentence[1:]


def _scene(row, index):
    task, obj, ref = row["task"], row["object"], row["reference"]
    frame, other = row["template"], row["other_template"]
    if (
        obj not in COCO
        or (task in {"spatial", "unrelated"}) != bool(ref)
        or (ref and (ref == obj or ref not in COCO))
        or (task == "unrelated") != bool(other)
    ):
        raise ValueError("Invalid object, reference or setting")
    foil = ""
    objects = (obj, obj)
    if task == "color":
        # Eight rotations. Each color occurs eight times in each role. All
        # unordered contrasts occur and foil never equals either target.
        block, j = divmod(index, 8)
        # Classes recur in a second setting four blocks later. Rotate those
        # blocks so a class never reuses any of its first three colors.
        start = (0, 1, 2, 3, 5, 2, 4, 0)[block]
        i, jump = (3 * j + start) % 8, 1 + block % 7
        a, b, foil = (old.COLORS[(i + k) % 8] for k in (0, jump, 1 + (jump + 2) % 7))
        labels = (a, b)
        subjects = [f"one {c} {obj}" for c in labels]
    elif task == "count":
        block, j = divmod(index, 2)
        labels = ("1234", "1324", "1423")[block % 3][2 * j : 2 * j + 2]
        plural = obj + ("es" if obj.endswith(("s", "ch")) else "s")
        subjects = [f"{WORDS[n]} {obj if n == '1' else plural}" for n in labels]
    elif task == "spatial":
        labels = old.SPATIAL[:2] if index % 2 == 0 else old.SPATIAL[2:]
        subjects = [
            f"{old._article(obj)} {'to the ' if index % 2 == 0 else ''}{p} {old._article(ref)}"
            for p in labels
        ]
    else:
        labels = objects = (obj, ref)
        subjects = [old._article(noun) for noun in objects]
        ref = ""
    frames = (frame, other or frame)
    texts = [_sentence(f, s) for f, s in zip(frames, subjects)]
    family = (
        " / ".join(_sentence(f, n) for f, n in zip(frames, objects))
        if other
        else _sentence(frame, obj)
    )
    return dict(
        task=task,
        family=family,
        texts=texts,
        objects=objects,
        labels=labels,
        foil=foil,
        reference=ref,
        frames=frames,
    )


def _stream(split, i, seed):
    latent = BASES[split] + 2 * i + seed
    return {"latent": latent, "scheduler": latent + 50_000_000}


def make_manifest(split="confirmation", hosts=HOSTS[:2]):
    """All real designs use exactly 128 pairs. The smoke and QA inventories are separate."""
    if split not in SPLITS:
        raise ValueError(f"Unknown S68 split: {split}")
    if (
        not isinstance(hosts, (list, tuple))
        or not hosts
        or any(h not in HOSTS for h in hosts)
        or len(hosts) != len(set(hosts))
    ):
        raise ValueError("Expected distinct S68 hosts")
    counts, scenes = Counter(), []
    with SCENES.open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            if None in row or row["split"] not in SPLITS or row["task"] not in TASKS:
                raise ValueError("Invalid scene inventory")
            if row["split"] == split:
                task = row["task"]
                scenes.append(_scene(row, counts[task]))
                counts[task] += 1
    if counts != dict(zip(TASKS, SPLITS[split])):
        raise ValueError("Incomplete S68 scene inventory")
    cases = []
    for i, scene in enumerate(scenes):
        pair = f"s68-{split}-p{i:04d}"
        for host in hosts:
            for d in (0, 1):
                prompt = f"{pair}-d{d}"
                for seed in (0, 1):
                    sample = f"{prompt}-s{seed}"
                    cases.append(
                        dict(
                            id=f"{host}-{sample}",
                            host=host,
                            pair=pair,
                            cluster=pair,
                            family=scene["family"],
                            template=scene["frames"][d],
                            task=scene["task"],
                            direction=d,
                            seed=seed,
                            target=scene["texts"][d],
                            partner=scene["texts"][1 - d],
                            object=scene["objects"][d],
                            reference=scene["reference"],
                            target_attribute=scene["labels"][d],
                            donor_attribute=scene["labels"][1 - d],
                            foil=scene["foil"],
                            prompt_id=prompt,
                            partner_id=f"{pair}-d{1 - d}",
                            sample_id=sample,
                            rng_id=f"{pair}-s{seed}",
                            alternate_rng_id=f"{pair}-s{1 - seed}",
                            stream=_stream(split, i, seed),
                            alternate=_stream(split, i, 1 - seed),
                        )
                    )
    return dict(
        schema=VERSION,
        split=split,
        hosts=list(hosts),
        seeds=2,
        pairs=len(scenes),
        seed_map=[1, 0],
        cases=cases,
    )


def validate(manifest, tokenizer=None):
    """Canonical bytes also distinguish booleans or floats substituted for integer indices."""
    if not isinstance(manifest, dict) or "split" not in manifest or "hosts" not in manifest:
        raise ValueError("Incomplete S68 manifest")
    expected = make_manifest(manifest["split"], manifest["hosts"])
    if canon(expected) != canon(manifest):
        raise ValueError("Changed, duplicated, missing or reordered S68 case")
    if tokenizer is not None:
        old._check_tokens({r["target"] for r in manifest["cases"]}, tokenizer)


# Conservative lexical paraphrase screen. Word order, punctuation, articles,
# direction and attribute words do not make a new scene. Explicit synonyms
# catch common substitutions. This is not a semantic independence guarantee.
STOP = (
    set(
        "the a an this these those that with of from under near between at in into by for as beside to "
        "and along on next above below left right behind inside against over out up down front across "
        "one two three four single pair several many some another other close view photo picture photograph "
        "image shot there here scene featuring has have shown shows sits sitting standing stands resting "
        "placed is are was were be been can see seen looking looks s".split()
    )
    | set(old.COLORS)
    | {"brown", "white"}
)
ALIASES = {
    "bike": "bicycle",
    "cycle": "bicycle",
    "bag": "handbag",
    "purse": "handbag",
    "sofa": "couch",
    "plane": "airplane",
    "aeroplane": "airplane",
    "automobile": "car",
    "mobile": "cell",
    "smartphone": "phone",
    "television": "tv",
    "rucksack": "backpack",
    "buses": "bus",
    "children": "child",
    "leaves": "leaf",
    "lorries": "truck",
    "lorry": "truck",
    "benches": "bench",
    "sandwiches": "sandwich",
    "riding": "ride",
    "rides": "ride",
    "leans": "lean",
    "leaning": "lean",
    "gate": "gate",
    "path": "trail",
    "trailhead": "trail",
    "traveller": "traveler",
    "luggage": "suitcase",
    "doughnut": "donut",
    "canalside": "canal",
}


def _words(text):
    out = set()
    for word in re.findall("[a-z]+", text.lower()):
        if word in STOP:
            continue
        if word not in ALIASES and word.endswith("s") and len(word) > 3 and not word.endswith("ss"):
            word = word[:-1]
        out.add(ALIASES.get(word, word))
    return frozenset(out)


def _near(a, b):
    """Jaccard >= 2/3 or at least four shared terms covering 80% of the shorter signature."""
    shared = len(a & b)
    return shared > 0 and (
        shared * 3 >= 2 * (len(a) + len(b) - shared)
        or (shared >= 4 and shared * 5 >= 4 * min(len(a), len(b)))
    )


class _Screen:
    """Index only new scenes. Historical corpora are streamed through this index."""

    def __init__(self, designs):
        self.index = defaultdict(set)
        self.streams, self.ids = set(), set()
        frames, captions = set(), set()
        for manifest in designs:
            for r in manifest["cases"]:
                self.ids.update(r[k] for k in ("pair", "sample_id", "prompt_id", "rng_id"))
                if r["direction"] == 0:
                    self.check_stream(r["stream"].values())
                    self.streams.update(r["stream"].values())
                if r["seed"] != 0:
                    continue
                if r["target"] in captions:
                    raise ValueError("Duplicate or reversed caption")
                captions.add(r["target"])
                # Attribute pairs intentionally share one framing. Each unrelated
                # prompt has its own object, setting and independently written frame.
                if r["direction"] == 1 and r["task"] != "unrelated":
                    continue
                frame = _words(r["template"])
                if frame in frames:
                    raise ValueError("Repeated S68 template or setting")
                frames.add(frame)
                self.check_text(r["target"], r["prompt_id"])
                words = _words(r["target"])
                if len(words) < 4:
                    raise ValueError(f"Insufficiently specific scene {r['prompt_id']}")
                for word in words:
                    self.index[word].add((r["prompt_id"], words))
        self.counts = dict(scenes=len(frames), prompts=len(captions), rng_values=len(self.streams))

    def check_stream(self, seeds):
        if any((seed % 2**32) in self.streams for seed in seeds):
            raise ValueError("RNG stream collision")

    def check_text(self, text, source):
        words = _words(text)
        # The index avoids comparing every COCO caption against every scene.
        candidates = set()
        for token in words:
            candidates.update(self.index.get(token, ()))
        for prompt_id, other in candidates:
            if _near(words, other):
                raise ValueError(f"Duplicate or near-duplicate scene for {prompt_id} in {source}")

    def check_prior(self, manifest):
        tag = manifest["split"]
        for r in manifest["cases"]:
            if any(r[k] in self.ids for k in ("pair", "sample_id", "prompt_id", "rng_id")):
                raise ValueError(f"Historical id collision in {tag}")
            self.check_stream(r["stream"].values())
            if r["seed"] == 0:
                self.check_text(r["target"], tag)
                for scene in r["family"].split(" / "):
                    self.check_text(scene, tag)


def _builtins(screen):
    from wspd.splits import build_splits

    # Check the maximum S64 inventory (all four streams), covering reserved
    # confirmation, calibration, probes and QA, not just the observed pilot rows.
    s64 = {}
    for split in old.DEFAULTS:
        manifest = old.make_manifest(split, old.max_pairs(split), 4, ["lcm"])
        screen.check_prior(manifest)
        s64[split] = dict(pairs=manifest["pairs"], digest=digest(manifest))
    pilot = read(ARCHIVE / "s63_67/pilot/manifest.json")
    if digest(pilot) != digest(old.make_manifest("pilot")):
        raise ValueError("Archived SD1.5 pilot differs from S64")
    native = read(S67 / "manifest.json")
    screen.check_prior(native)
    for row in calibration():
        screen.check_text(row["target"], "S67 calibration")
        screen.check_stream(row["stream"].values())
    for row in old.diagnostic()["items"]:
        screen.check_text(row["prompt"], "S57")
        screen.check_stream(row["stream"].values())
    dev = read(ARCHIVE / "s7_scale_captions.json")
    if dev[:500] != read(ARCHIVE / "s7_captions.json"):
        raise ValueError("S7 development captions changed")
    for row in dev:
        screen.check_text(row["caption"], "S7")
    # evaluation_cache.evaluation_items reserves [0,2e8) for all 100
    # replicate offsets, including scheduler draws. S7 also used seed+1.
    if min(screen.streams) < 200_000_000:
        raise ValueError("Reserved evaluation stream range")
    split_items = [item for pool in build_splits().values() for item in pool]
    for item in split_items:
        screen.check_text(item.prompt, "development and held-out prompt pools")
        screen.check_stream((item.seed, item.seed + 1))
    return dict(
        s64=s64,
        s63_pilot=digest(pilot),
        s67_manifest=digest(native),
        s67_calibration=digest(calibration()),
        s7_development=digest(dev),
        prompt_pool=digest([vars(x) for x in split_items]),
        coco_heldout=read(ARCHIVE / "s45_heldout.json")["prompts_sha256"],
        nonphoto=read(ARCHIVE / "s45_nonphoto.json")["prompts_sha256"],
        geneval=read(ARCHIVE / "s47_geneval.json")["evaluator"]["prompts_sha256"],
    )


# Local files used only to recreate or verify the portable screen receipt.
# Paths are relative to the optional history root. No historical caption text
# or model outcomes are copied to that receipt.
SOURCES = {
    "study/coco/annotations/captions_val2014.json": "7da4cc45cb76ee1642d163e846e1e0a33feffac2e841c9c426d585ea499165a4",
    "pod2/study/geneval/prompts.jsonl": "5c48e0813e812e3c373fa5c8ed07a8f0a483be30272b4427b0559c8048e67c13",
    "pod2/study/prompts/nonphoto.jsonl": "0cd1da3b1d034f5e791e0cc88e4e6a2c30732976d4b697ed552898f88e5a8aa6",
    "pod2/study/subjects/dog/captions.jsonl": "315f95ad50bd406c005cdcaef4a67f186d18106644059ffe48a6fafb02671c8d",
    "pod2/study/subjects/backpack/captions.jsonl": "805329f6ab438797f593d2566f7f18af90ef1f9d2776cbc143d37f0d88b02905",
}


def _external(screen, root, prior):
    import numpy as np

    counts = {}
    for key, expected in SOURCES.items():
        path = root / key
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Historical source changed: {key}")
        if key.endswith(".json"):
            records = json.loads(data)["annotations"]
            first = {}
            for row in records:
                i = row["image_id"]
                if not 0 <= i < 1_000_000:
                    raise ValueError("COCO seed outside historical range")
                if i not in first or row["id"] < first[i][0]:
                    first[i] = (row["id"], row["caption"].strip())
                screen.check_text(row["caption"], "COCO val2014 annotations")
            ids = np.random.default_rng(0).permutation(sorted(first))
            prompts = [first[i][1] for i in ids]
            if prompts[:5000] != [x["caption"] for x in read(ARCHIVE / "s7_scale_captions.json")]:
                raise ValueError("COCO development order mismatch")
            if (
                hashlib.sha256(json.dumps(prompts[5000:10000]).encode()).hexdigest()
                != prior["coco_heldout"]
            ):
                raise ValueError("COCO evaluation order mismatch")
            counts[key] = len(records)
        else:
            texts = [json.loads(line)["prompt"] for line in data.splitlines() if line.strip()]
            if (
                key.endswith("nonphoto.jsonl")
                and hashlib.sha256(json.dumps(texts).encode()).hexdigest() != prior["nonphoto"]
            ):
                raise ValueError("S45 nonphoto order mismatch")
            if "geneval/" in key and expected != prior["geneval"]:
                raise ValueError("S47 GenEval inventory mismatch")
            for text in texts:
                screen.check_text(text, key)
            counts[key] = len(texts)
    return counts


SOURCE_COUNTS = dict(zip(SOURCES, (202654, 553, 800, 5, 6), strict=True))


def _screen(history=None):
    # Host selection cannot change which captions or streams are screened.
    plans = [make_manifest(split, ["stepx4"]) for split in SPLITS]
    screen = _Screen(plans)
    prior = _builtins(screen)
    if history is not None and _external(screen, Path(history), prior) != SOURCE_COUNTS:
        raise ValueError("Incomplete historical screen")
    return dict(
        schema=VERSION,
        screening_sha256=sha(Path(__file__)),
        inventory_sha256=sha(SCENES),
        designs={s["split"]: digest(s) for s in plans},
        screened=screen.counts,
        archive=prior,
        source_hashes=SOURCES,
        source_counts=SOURCE_COUNTS,
        collisions=0,
        method="Case-folded unordered content sets, noun aliases, attribute and direction masking. "
        "Flag Jaccard >= 2/3 or >=4 shared words covering >=80% of shorter set. "
        "Manual review required for paraphrases outside this lexical screen.",
    )


def disjointness(manifest, history=None, *, strict=False):
    """Recheck tracked inputs and verify the aggregate receipt, with optional full local replay.

    history is a local runs directory with the five pinned files in SOURCES.
    Replaying never replaces a receipt. Only a byte-identical canonical record
    permits strict validation. No private COCO prompt text is exported.
    """
    validate(manifest)
    missing = []
    if history is not None:
        missing.extend(k for k in SOURCES if not (Path(history) / k).is_file())
    if not HISTORY.is_file():
        missing.append(HISTORY.name)
    proof = _screen(None if missing else history)
    if HISTORY.is_file() and HISTORY.read_bytes() != canon(proof) + b"\n":
        raise ValueError("Changed S68 screening code, manifest, source or historical receipt")
    if strict and missing:
        raise ValueError(f"Cannot verify S68 history, missing {missing}")
    return dict(
        complete=not missing,
        missing=missing,
        manifest=digest(manifest),
        screening=digest(proof) if not missing else None,
        calibrated=proof["archive"]["s67_calibration"],
        design=proof["designs"][manifest["split"]],
        schema=VERSION,
    )
