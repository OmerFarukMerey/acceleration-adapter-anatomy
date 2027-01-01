"""Internal claim ledger. One row per estimate bundle, indexed by source selector.

Run from the repository root. No private run directory or model is needed.
The original S1–62 ledger is included verbatim. Each subsequent row identifies
a file and its revision, a lookup or calculation, the comparator and the unit.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import math
from pathlib import Path
from statistics import mean
import sys

import check68
import legacy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "paper/workshop"))
import derive  # noqa: E402

PILOT = "8085ac51070ad7736f30f594b9f083081671b19a"
DIAG = "95df66c58bbce24c76b5b61d3d98fcd55324f6cc"
RUN = "818f06a3d0188d43a72705c214e94ec4869d4cc3"
LOGS = "93e512b148d3e9a5448d26083c30ae0721bb883f"
ORIGINAL_ACCOUNT = "39162cfc1bf9a79ca3386307b2771ca0b09b1ea047b9d147b8adeafbb21fdefb"
DESIGN = "7de257008f98520a8bad2897ee6de47926deb0f4"
COMMAND = ".venv/bin/python -B paper/rankone/ledger.py --check"
PAIR = "scene pair, both directions and streams, task-stratified"
LOCAL = "local extract, identified by file SHA-256"
EARLY, NEW = derive.EARLY, derive.NEW
PAPER = "paper/rankone"
SCRIPT = PAPER + "/ledger.py"
digest, require = legacy.digest, legacy.require


class Record:
    def __init__(self, rows, number, split, status, script, revision=PILOT, unit=PAIR):
        self.defaults = dict(
            study=f"S{number}",
            split=split,
            status=status,
            original_analysis=script,
            summary_revision=revision,
            statistical_unit=unit,
            command=COMMAND,
        )
        self.rows = rows

    def __call__(
        self,
        file,
        key,
        value,
        metric,
        comparator="none",
        *,
        historical_sha=None,
        **changes,
    ):
        fields = self.defaults | changes
        self.rows.append(
            dict(
                **fields,
                metric=metric,
                source=file,
                key_or_formula=key,
                value_json=legacy.dump(value),
                comparator=comparator,
                source_sha256=historical_sha or digest(file),
                analysis_sha256=digest(fields["original_analysis"]),
            )
        )

    def fields(self, source, names, metric, **changes):
        data = derive.get(source)
        for field in names.split():
            value = data
            for k in field.split("."):
                value = value[k]
            self(source, field, value, metric, **changes)


def additions(rows):
    direct = derive.paired_direct()
    add = Record(
        rows,
        35,
        legacy.DEV500,
        "post-hoc paired reanalysis, fixed training fits",
        PAPER + "/derive.py",
        LOCAL,
        legacy.CAPTION,
    )
    for arm, *_ in legacy.TRAINING_ROWS:
        add(
            f"{PAPER}/data/samerecipe_pick__{arm}.npy",
            "all 500 in original COCO order",
            arm,
            "paired PickScore input",
        )
    add(
        PAPER + "/data/samerecipe_pick__ownr1_full.npy",
        "paired_bootstrap(ownr1_full - own_rank1, n=10000, seed=0), float32 arrays above",
        direct,
        "direct 1 minus truncated 1, paired PickScore 95% interval",
        "own_rank1",
    )
    src = PAPER + "/data/tcd.csv"
    add = Record(
        rows,
        47,
        legacy.TRIALS,
        "descriptive TCD flip counts",
        SCRIPT,
        LOCAL,
        "image trial, paired on prompt and seed",
    )
    table = list(csv.DictReader((ROOT / src).read_text().splitlines()))
    require(len({x["task"] for x in table}) == len(table) == 6, "GenEval tasks")
    for x in table:
        add(
            src,
            "task=" + x["task"],
            {k: int(x[k]) for k in ("trials", "lost", "gained")},
            "trials, losses, gains",
            "tcd_const2 versus tcd_full",
        )
    totals = {k: sum(int(x[k]) for x in table) for k in ("trials", "lost", "gained")}
    add(
        src,
        "column sums over six tasks",
        totals,
        "unweighted trials and flips",
        "tcd_const2 versus tcd_full",
    )
    require(totals == dict(trials=4424, lost=247, gained=280), "TCD counts")
    old = next(
        x
        for x in csv.DictReader((ROOT / "paper/geneval.csv").read_text().splitlines())
        if x["adapter"] == "tcd"
    )
    for col, label in (("lost", "loss"), ("gained", "gain")):
        rate = 100 * mean(int(r[col]) / int(r["trials"]) for r in table)
        legacy.close(rate, float(old["const2_" + label]), "TCD " + col)
        add(
            src,
            f"100*mean({col}/trials) across tasks",
            rate,
            "task-balanced %",
            "tcd_const2 versus tcd_full",
            statistical_unit=legacy.PROMPT,
        )
    src = "results/study/s60_full_students.json"
    add = Record(
        rows,
        60,
        legacy.DEV500,
        "descriptive, joint rule unavailable",
        "scripts/study/s60_full_students.py",
        legacy.ARCHIVE,
        legacy.CAPTION,
    )
    add.fields(src, "n_captions rule", "scope and joint decision")
    d = derive.get(src)
    for h in ("lightningunet", "dmd2unet"):
        add.fields(
            src,
            f"fit.{h}.settled fit.{h}.moved_per_round fit.{h}.read_from fit.{h}.revision",
            "recentering fit",
            statistical_unit="student checkpoint",
        )
        add.fields(
            src,
            " ".join(
                f"students.{h}.{k}" for k in ("floor", "none", "full", "arms.rest.pick")
            ),
            "PickScore levels",
        )
        arm = d["students"][h]
        retained = arm["arms"]["rest"]["gain_kept"]
        legacy.close(
            (arm["arms"]["rest"]["pick"] - arm["none"]) / (arm["full"] - arm["none"]),
            retained["share"],
            h,
        )
        add(
            src,
            f"students.{h}.arms.rest.gain_kept",
            retained,
            "fraction of full PickScore gain",
            arm["floor"],
            status="descriptive only"
            if d["fit"][h]["settled"]
            else "uninterpretable, fit failed",
        )


def pilot(rows):
    src = EARLY + "/pilot"
    for stage, number, names in (
        ("s63", 63, ("arm_means", "contrasts", "semantic_rates")),
        ("s65", 65, ("estimates",)),
        ("knockout", 65, ("estimates",)),
        ("s66", 66, ("estimates", "paired_controls")),
    ):
        folder = src + "/" + stage
        script = "scripts/study/" + (
            "s64_stats.py" if stage == "s63" else "s65_localize.py"
        )
        add = Record(
            rows,
            number,
            "SD1.5 development, " + stage,
            "exploratory, no holdout lock",
            script,
        )
        add.fields(
            folder + "/complete.json",
            "records eligible coverage synthetic",
            "output coverage",
            statistical_unit="image",
        )
        archive = folder + ("/report.json" if stage == "s63" else "/summary.json")
        if stage == "s63":
            add.fields(
                archive,
                "seed draws pairs seeds task_pairs method multiplicity confirmatory",
                "pilot design",
            )
        if stage == "s65":
            add.fields(
                archive,
                "prediction",
                "calibration predictor ranking",
                statistical_unit="restoration cell",
            )
        if stage == "s66":
            add.fields(
                src + "/rule.json",
                "algorithm hosts random_seeds budgets cells utility analysis",
                "development mask selection",
                statistical_unit="host and storage budget",
                original_analysis="scripts/study/s66.py",
            )
        for name in names:
            source = folder + "/" + name + ".csv"
            data = derive.get(archive)[name]
            for i, (r, saved) in enumerate(
                zip(
                    derive.workshop.rows(stage + "/" + name + ".csv"), data, strict=True
                ),
                2,
            ):
                require(
                    {k: v for k, v in r.items() if v}
                    == {
                        k: str(v) for k, v in saved.items() if v is not None and v != ""
                    },
                    f"{source}:{i}",
                )
                k = r.get("contrast", "")
                semantic = name == "semantic_rates" or k in (
                    "donor_change",
                    "donor_minus_foil",
                    "target_change",
                    "accuracy_interaction",
                )
                selector = ", ".join(
                    f"{a}={r[a]}"
                    for a in (
                        "host",
                        "task",
                        "arm",
                        "contrast",
                        "chosen",
                        "control",
                        "metric",
                    )
                    if a in r
                )
                metric = {
                    "arm_means": "absolute PickScore, DINO and diversity",
                    "semantic_rates": "eligible detector labels and rates",
                    "estimates": "storage in bytes, rank and paired intervention outcomes",
                    "paired_controls": "chosen minus control, paired 95% interval",
                    "contrasts": "detector contrast"
                    if semantic
                    else "paired "
                    + (
                        k.split("_")[0]
                        if k in ("dino_interaction", "diversity_interaction")
                        else "PickScore"
                    ),
                }[name]
                ref = "none, absolute values"
                if name == "estimates":
                    ref = "DINO to full, recovery from mean, differences versus named references"
                elif name == "paired_controls":
                    ref = r["control"]
                elif k.endswith("interaction"):
                    ref = "both + full − prompt_only − noise_only"
                elif k:
                    ref = (
                        "prompt_only versus full"
                        if semantic
                        else k.split("_minus_")[-1]
                    )
                add(
                    source,
                    f"row {i} ({selector})",
                    saved,
                    metric,
                    ref,
                    study="S64" if semantic else f"S{number}",
                )
                if (
                    name == "semantic_rates"
                    and saved["host"] == "pooled"
                    and saved["task"] == "color"
                ):
                    add(
                        source,
                        f"row {i} ({selector}), images × rate",
                        {
                            k: round(saved[k] * saved["images"])
                            for k in ("donor", "foil_hit")
                        },
                        "pooled donor and foil hits",
                        study="S64",
                        statistical_unit="image",
                    )
        if stage == "s66":
            chosen = [
                x
                for x in data
                if x["chosen"] == "chosen_1"
                and x["control"] == "svd"
                and x["metric"] == "dino"
            ]
            require(len(chosen) == 3, "S66 selected controls")
            add(
                source,
                "max(abs(control_minus_chosen_bytes)), chosen_1 vs svd, metric=dino",
                max(abs(x["control_minus_chosen_bytes"]) for x in chosen),
                "maximum byte mismatch",
                "SVD",
                statistical_unit="host",
            )


def reference(key):
    if key == "interaction":
        return "(WF − M) − (WL − F)"
    if "_minus_" in key:
        return key.rsplit("_minus_", 1)[-1]
    return "absolute, DINO to full and diversity between streams"


def survey(rows):
    root = EARLY + "/s67/"
    add = Record(
        rows,
        67,
        "SD3.5 development",
        "exploratory pilot",
        "scripts/study/s67_transformers.py",
    )
    add(
        root + "native/manifest.json",
        "len(calibration)",
        len(derive.get(root + "native/manifest.json")["calibration"]),
        "shared full-trajectory calibration prompts",
        statistical_unit="prompt",
    )
    for panel in ("native", "matched-stepx", "donor"):
        src = root + panel + "/summary.json"
        add.fields(
            src,
            "coverage eligible records draws bootstrap_seed run",
            "analysis and coverage",
            statistical_unit="panel",
        )
        add.fields(
            root + panel + "/run.json",
            "settings.base settings.hosts settings.rev settings.config_sha256 scores arms",
            "inference and evaluation",
            statistical_unit="panel",
        )
        for host, groups in derive.get(src)["by_checkpoint"].items():
            status = "exploratory pilot"
            if panel == "matched-stepx" and host == "stepx4":
                status = "duplicate of native, excluded"
            if panel != "donor":
                add.fields(
                    root + panel + "/models/" + host + ".json",
                    "model",
                    "calibration and operator receipt",
                    statistical_unit="host",
                )
            for task, g in groups.items():
                path = "by_checkpoint." + host + "." + task
                add(
                    src,
                    path + ".{pairs,per_arm}",
                    {k: g[k] for k in ("pairs", "per_arm")},
                    "denominators",
                    status=status,
                )
                for key, metrics in g["estimates"].items():
                    add(
                        src,
                        path + ".estimates." + key,
                        metrics,
                        "paired means and pointwise 95% intervals by metric",
                        reference(key),
                        status=status,
                    )
                    if key in derive.workshop.ARMS and "target" in metrics:
                        add(
                            src,
                            path + ".estimates." + key + ".target.mean × per_arm",
                            round(g["per_arm"] * metrics["target"]["mean"]),
                            "eligible target hits",
                            status=status,
                            statistical_unit="image",
                        )
    diag = derive.get(derive.ARCHIVE)
    check68.compare(derive.s68_archive.diagnostic(), diag)
    add = Record(
        rows,
        67,
        "S67 development and disjoint calibration",
        "post-hoc diagnostic",
        "scripts/study/s68/s68_archive.py",
        DIAG,
    )
    for src, expected in diag["inputs"].items():
        require(digest(src) == expected, src)
        add(
            src,
            "file SHA-256",
            expected,
            "pilot diagnostic input",
            summary_revision=PILOT,
            statistical_unit=PAIR if "pairs" in src else "site and step",
        )
    for panel, d in diag["panels"].items():
        prefix = "panels." + panel + "."
        for key, value in d["comparisons"].items():
            add(
                derive.ARCHIVE,
                prefix + "comparisons." + key,
                value,
                "sign counts and planning estimates",
                reference(key.removeprefix("pick_")),
            )
        for key, value in d["geometry"].items():
            add(
                derive.ARCHIVE,
                prefix + "geometry." + key,
                value,
                "squared-length geometry and sensitivity",
                "full mean energy",
                statistical_unit="site and step",
            )
        add(
            derive.ARCHIVE,
            prefix + "geometry.sites × 4",
            4 * d["geometry"]["sites"],
            "site-step count",
            statistical_unit="site and step",
        )
    bus = "paper/workshop/data/examples.json"
    examples = derive.get(bus)
    for file, sha in examples["sha256"].items():
        require(digest("paper/workshop/figures/" + file) == sha, file)
        add(
            bus,
            f"sha256[{file}], sample, prompt",
            dict(sha256=sha, sample=examples["sample"], prompt=examples["prompt"]),
            "bus illustration, first color pair/direction/stream",
            status="illustration, no inference",
            statistical_unit="image",
            original_analysis="paper/workshop/render.py",
            summary_revision=PILOT,
        )


def read_incident(file):
    lines = (ROOT / file).read_text().splitlines()
    if "coretest_" in file:
        cores = [line for line in lines if line.startswith("core ")]
        require(len(cores) == len({line.split()[1] for line in cores}) == 255, file)
        lines = [line for line in cores if "changed 0 " not in line]
    return dict(source=file, sha256=digest(file), lines=lines)


def incident_extract():
    return {
        name: read_incident(NEW + "/incident/" + name)
        for name in (
            "confirm.log",
            "confirm_analyze.log",
            "confirm2.log",
            "coretest_a.log",
            "coretest_b.log",
        )
    }


def score_replay(data, host, *, identical):
    """Audit row-level absolute score errors as well as embedding equality."""
    batches = data["batches"]
    require(data["host"] == host and len(batches) == 640, "replay panel")
    changed, narrow, dino_only = [], [], []
    for i, b in enumerate(batches):
        require(
            b["j"] == 8 * i and type(b["same"]) is int and 0 <= b["same"] <= 8,
            "replay coverage",
        )
        for metric in ("dino", "pick"):
            errors = b[metric + "_rows"]
            require(
                len(errors) == 8
                and all(math.isfinite(x) and x >= 0 for x in errors)
                and max(errors) == b[metric],
                f"replay errors {metric} at {b['j']}",
            )
        if b["same"] != 8 or b["pick"] != 0 or b["dino"] != 0:
            changed.append(b["j"])
            if b["same"] != 8 or b["pick"] != 0:
                narrow.append(b["j"])
            else:
                dino_only.append(b["j"])
    if identical:
        require(not changed, f"{host} rescoring differed")
    else:
        require(
            len(changed) == 14 and len(narrow) == 13 and dino_only == [3352],
            "first Turbo replay",
        )
    return dict(
        batches=len(batches),
        exact_batches=len(batches) - len(changed),
        any_difference=changed,
        embedding_or_pick=narrow,
        dino_only=dino_only,
    )


def followup(rows, summary):
    src = derive.SUMMARY
    add = Record(
        rows,
        68,
        "new authored scenes, native panels",
        "exploratory, pointwise",
        "scripts/study/s68/s68_stats.py",
        RUN,
    )
    registered = "sole primary, locked design with conditional delegated review"
    add.fields(
        src,
        "results.main.bootstrap results.main.coverage results.main.arms results.main.hosts",
        "design and coverage",
        status="locked",
        statistical_unit="panel",
    )
    add(
        src,
        "results.main.primary",
        summary["results"]["main"]["primary"],
        "native StepX AN minus WN PickScore, paired 95% interval",
        "WN",
        status=registered,
    )
    panel = summary["results"]["main"]["by_host"]["stepx4"]["all"]
    for key, counts in derive.stepx_counts(panel).items():
        add(
            derive.RECORDS,
            f"stepx4 {key}: positive PickScore differences before and after averaging over direction × seed",
            counts,
            "positive pair means and individual prompt-stream counts",
            reference(key),
            original_analysis=PAPER + "/derive.py",
            status="post-hoc description, no test",
            statistical_unit="scene pair of four aligned cases, cases nested within pair",
        )
    for host, groups in summary["results"]["main"]["by_host"].items():
        for task, g in groups.items():
            path = f"results.main.by_host.{host}.{task}."
            for key in (
                "pairs",
                "images_per_arm",
                "eligible_per_arm",
                "F_between_seed",
            ):
                add(src, path + key, g[key], key)
            for key, values in g["estimates"].items():
                if host == "stepx4" and task == "all" and key == "AN_minus_WN":
                    values = {k: v for k, v in values.items() if k != "pick"}
                add(
                    src,
                    path + "estimates." + key,
                    values,
                    "paired estimates and 95% intervals by metric",
                    reference(key),
                )
            for name in ("transitions", "labels"):
                for key, counts in (g.get(name) or {}).items():
                    add(
                        src,
                        path + name + "." + key,
                        counts,
                        "eligible detector " + name,
                        key.split("_minus_")[-1]
                        if name == "transitions"
                        else "requested target",
                        statistical_unit="image, descriptive counts and rates",
                    )
    add = Record(
        rows,
        68,
        "QA, design and retained execution",
        "verified archive",
        "scripts/study/s68/main.py",
        RUN,
        "study or release",
    )
    add.fields(
        src,
        "spec.preprocessing spec.statistics spec.panels spec.code lock qa_plan records files ledgers",
        "model, sampler, code, coverage and parity bindings",
    )
    add.fields(
        NEW + "/qa-plan.json",
        "assets.initialization assets.packages assets.prompt_tokens assets.detector.weights_sha256 assets.detector.evaluator_sha256",
        "model access, packages, tokens and detector",
    )
    add.fields(
        NEW + "/design.json",
        "screen confirmation.seeds confirmation.seed_map",
        "scene and stream design",
    )
    add.fields(
        NEW + "/lock.json",
        "reviewed candidate.limits candidate.qa_plan",
        "local lock scope",
    )
    add(
        "docs/S68_PROTOCOL.md",
        "Question and scope, Outcomes and statistical contract, Review, execution and amendments",
        {
            "primary": "native StepX AN minus WN, PickScore",
            "family": "all other intervals exploratory",
        },
        "prespecified inference",
        summary_revision=DESIGN,
        status="draft bound by local lock",
    )
    for host in check68.HOSTS:
        folder = f"{NEW}/qa/{host}"
        add.fields(
            src,
            " ".join(
                "qa." + host + "." + k
                for k in (
                    "component_status",
                    "means",
                    "tables",
                    "images",
                    "equal_norm_all",
                    "axes",
                )
            ),
            "calibration identity, table bytes and geometry",
        )
        for name in (
            folder + "/parity.json",
            f"{NEW}/confirmation/{host}/checks/000000.json",
        ):
            path = "body" if name.startswith(folder) else "body.receipt"
            receipt = derive.get(name)["body"]
            receipt = receipt["receipt"] if "receipt" in receipt else receipt
            for i, r in enumerate(receipt["parity"]):
                keys = (
                    "passed",
                    "image_mae_255",
                    "latent_relative_l2",
                    "prediction_relative_l2",
                    "sites",
                    "times",
                    "tolerances",
                )
                add(
                    name,
                    f"{path}.parity[{i}]",
                    {k: r[k] for k in keys},
                    "full parity errors and bounds",
                    "stock pipeline with PEFT",
                    statistical_unit="QA case",
                    original_analysis="scripts/study/s68/s68_parity.py",
                )
    incident = NEW + "/incident/"
    add(
        "docs/S68_RESULTS.md",
        "Departures from the protocol §§1–3",
        [
            "computation fault and full rerun",
            "conditional advance authorization for both gates",
            "diagnostic GPU checks outside ledger",
        ],
        "reported deviations",
        status="author account, no public registration",
        # The corrected documentation below supersedes a batch count. Keep
        # the original file bound to the run commit for build.py --history.
        historical_sha=ORIGINAL_ACCOUNT,
    )
    add(
        "docs/S68_RESULTS.md",
        "Departure 1, scoring replays",
        "14 batches with any difference, 13 with embedding or PickScore differences",
        "corrected documentary account, audited from both first-execution replays below",
        summary_revision=LOCAL,
        original_analysis=SCRIPT,
    )
    # The logs initially ignored by *.log were committed in 93e512b.
    evidence = PAPER + "/data/incident.json"
    subset = derive.get(evidence)
    require(incident_extract() == subset, "incident logs")
    add(
        evidence,
        "incident_extract(), hashes checked against the committed originals",
        {name: item["sha256"] for name, item in subset.items()},
        "execution and processor-test log digests",
        summary_revision="9716055e07972651a9b158db5425234b2bf8f702",
        original_analysis=SCRIPT,
    )
    for name, entry in subset.items():
        file = incident + name
        is_test = name.startswith("coretest")
        if is_test:
            require(
                sorted(int(line.split()[1]) for line in entry["lines"]) == [6, 134],
                name,
            )
        add(
            file,
            name,
            entry,
            "processor tests" if is_test else "sequence and processor affinity",
            original_analysis=incident + "coretest.py" if is_test else SCRIPT,
            summary_revision=LOGS,
            statistical_unit="execution log",
        )
    for host in check68.HOSTS:
        # The incident comparison counts null placeholders as label rows.
        labels_path = f"{NEW}/confirmation/{host}/labels.json"
        labels = derive.get(labels_path)["body"]["labels"]
        comparison = derive.get(incident + "compare_scores.json")[host]
        changed = comparison["label_changes"]
        eligible = sum(row != [None, None] for row in labels)
        require(
            len(labels) == comparison["labels"] == 5120
            and eligible == 4480
            and len(changed) == comparison["labels_different"]
            and len({row[0] for row in changed}) == len(changed)
            and all(
                a != b and a[0] is not None and b[0] is not None and labels[i] == b
                for i, _, a, b in changed
            ),
            "eligible detector decisions in the execution comparison",
        )
        add(
            labels_path,
            "body.labels excluding null pairs, joined to incident/compare_scores.json label_changes",
            dict(
                eligible=eligible,
                matched=eligible - len(changed),
                null=len(labels) - eligible,
            ),
            "detector decisions across executions",
            "first execution",
            statistical_unit="eligible image",
            original_analysis=SCRIPT,
        )
        add.fields(
            incident + "compare_scores.json",
            host,
            "score rows and labels changed",
            comparator="first execution",
            original_analysis=incident + "compare_scores.py",
        )
    add(
        incident + "compare_runs.txt",
        "lines 1–2",
        (ROOT / incident / "compare_runs.txt").read_text().splitlines()[:2],
        "changed PNGs",
        "first execution",
        original_analysis=incident + "compare_runs.py",
    )
    for host, passes in (("stepx4", "ab"), ("turbo4", "abc")):
        first_pass = None
        for suffix in passes:
            replay = f"{incident}rescore_compare_{host}_{suffix}.json"
            data = derive.get(replay)
            if suffix == "b":
                require(data == first_pass, f"{host} replay passes disagree")
            elif suffix == "a":
                first_pass = data
            counts = score_replay(
                data, host, identical=host == "stepx4" or suffix == "c"
            )
            add(
                replay,
                "all 640 batches, same == 8 and zero absolute errors for all PickScore and DINOv2 rows",
                counts,
                "scoring replay, differing batch offsets by criterion",
                "second execution" if suffix == "c" else "first execution",
                original_analysis=incident + "rescore_compare.py",
                statistical_unit="batch of eight scores",
            )
    records = derive.RECORDS
    with gzip.open(ROOT / records, "rt") as f:
        colors = [
            r
            for r in map(json.loads, f)
            if r["host"] == "stepx4" and r["task"] == "color"
        ]
    first = min(r["sample_id"] for r in colors)
    images = [r for r in colors if r["sample_id"] == first]
    require(len(images) == 10 and first == "s68-confirmation-p0000-d0-s0", first)
    for r in images:
        file = f"{PAPER}/figures/{r['arm']}.png"
        require(digest(file) == r["image_hash"], file)
        add(
            records,
            f"id={r['id']}, arm={r['arm']}",
            {k: r[k] for k in ("image_hash", "target", "stream")},
            "first StepX color pair/direction/stream, " + file,
            statistical_unit="image",
            original_analysis=SCRIPT,
            status="illustration selected by ID after evaluation",
        )


def verify_extracts():
    """Optional read-only identity check of the four arrays and task-level flip counts."""
    pod = ROOT / "runs/pod2/study"
    for arm, *_ in legacy.TRAINING_ROWS:
        file = f"samerecipe_pick__{arm}.npy"
        require(
            digest(HERE / "data" / file) == digest(pod / "quality_features" / file),
            file,
        )
    logs = pod / "geneval"
    prompts = [
        json.loads(line) for line in (logs / "prompts.jsonl").read_text().splitlines()
    ]
    full, static = (
        legacy.tcd_decisions(logs, arm, prompts) for arm in ("tcd_full", "tcd_const2")
    )
    table = csv.DictReader((HERE / "data/tcd.csv").read_text().splitlines())
    for row in table:
        keys = [k for k in full if prompts[k[0]]["tag"] == row["task"]]
        lost = sum(full[k] and not static[k] for k in keys)
        gained = sum(static[k] and not full[k] for k in keys)
        require(
            [len(keys), lost, gained]
            == [int(row[k]) for k in ("trials", "lost", "gained")],
            row["task"],
        )


def ledger():
    raw = (HERE / "legacy.csv").read_text()
    source = csv.DictReader(raw.splitlines())
    rows = list(source)
    for row in rows:
        require(
            row["source_sha256"] == digest(row["source"])
            and row["analysis_sha256"] == digest(row["original_analysis"]),
            row["source"],
        )
    tex, _, summary, _ = derive.data()
    require(tex == (HERE / "generated.tex").read_text(), "stale generated.tex")
    additions(rows)
    pilot(rows)
    survey(rows)
    followup(rows, summary)
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=source.fieldnames, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    require(stream.getvalue().startswith(raw), "changed early ledger rows")
    return stream.getvalue(), len(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument(
        "--raw-early",
        action="store_true",
        help="verify extracts against private S35/47 data",
    )
    options = parser.parse_args()
    if options.raw_early:
        verify_extracts()
        require(
            incident_extract() == derive.get(PAPER + "/data/incident.json"),
            "incident logs",
        )
    output, count = ledger()
    path = HERE / "claims.csv"
    if options.check:
        require(path.read_bytes() == output.encode(), "stale claims.csv")
    else:
        path.write_bytes(output.encode())
    print(f"{count} internal claim records, including the original legacy.csv rows")
