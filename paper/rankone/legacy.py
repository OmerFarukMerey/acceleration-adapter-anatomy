"""Rebuild the early-study tables and *internal* numerical claim ledger.

From the checkout root, use python3 paper/rankone/legacy.py [--check].
Pass --logs runs/pod2/study/geneval to recheck the archived TCD flip
rates against all raw decisions if available. With the project environment
and --s35-features runs/pod2/study/quality_features, reproduce S35's three
archived table intervals from cached PickScore arrays. No images are read.
The source summaries and their paired intervals are never rewritten.
"""
import argparse
import csv
from functools import lru_cache
import hashlib
import io
import json
import math
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HOSTS = {"lcm": "LCM", "tcd": "TCD", "pcm": "PCM", "hyper4": "Hyper", "flash": "Flash"}
STEMS = {
    4: "base_alignment", 20: "sd35_quality", 35: "same_recipe", 40: "caption_means",
    45: "heldout", 47: "geneval", 50: "consistency_training", 52: "rules",
    56: "bias_geometry", 58: "lora_pool", 59: "readings", 61: "planted",
}
# Last changes of the *summaries*, not supposed dates or SHAs of model training.
ARCHIVE = "54fe669c99bbdd979fff151c92c971c44af5748f"
REVISIONS = {
    4: "2b9a3ac532c34837c1e41548961e9121f6f424d9",
    "flips": "bfbc1b77f4a16460f1549dbb3f3d764ad0fa9072",
}
COMMAND = "python3 paper/rankone/legacy.py --check"
HOLDOUT = "COCO 5000–9999, one stream per caption"
CAPTION = "paired caption, conditional on fitted weights"
DEV500 = "COCO development 0–499"
DEV1000 = "COCO development 0–999"
TRIALS = "GenEval 553 prompts × 8 seeds"
PROMPT = "prompt, all seeds together, equal weight per task"
TRAINING_ROWS = [
    ("own_full", "Direct 64", None, None),
    ("own_rank1", r"$64\to1$", "own_full", "arms.own_rank1.minus_full"),
    ("ownr1_full", "Direct 1", "own_full", "comparisons.ownr1_full_minus_own_full"),
    ("ownr1_b64", "Fixed 1", "ownr1_full", "arms.ownr1_b64.minus_full"),
]


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def close(actual, expected, where):
    require(math.isclose(actual, expected, abs_tol=0.00001),
            f"{where}: {actual} differs from {expected}")


@lru_cache(None)
def digest(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


def dump(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)


class Study:
    def __init__(self, rows, number, split, unit=CAPTION, status="development"):
        self.rows = rows
        self.number = number
        self.split = split
        self.unit = unit
        self.status = status
        self.source = f"results/study/s{number}_{STEMS[number]}.json"
        name = "transformers" if number == 20 else STEMS[number]
        self.script = f"scripts/study/s{number}_{name}.py"
        self.data = json.loads((ROOT / self.source).read_bytes())

    def record(self, key, value, metric, comparator="none", *, status=None, split=None,
               unit=None, source=None, script=None, revision=None):
        source = source or self.source
        script = script or self.script
        self.rows.append({
            "study": f"S{self.number}", "metric": metric, "source": source, "key_or_formula": key,
            "value_json": dump(value), "comparator": comparator, "split": split or self.split,
            "statistical_unit": unit or self.unit, "summary_revision": revision or REVISIONS.get(self.number, ARCHIVE),
            "source_sha256": digest(source), "original_analysis": script, "analysis_sha256": digest(script),
            "command": COMMAND, "status": status or self.status,
        })
        return value

    def read(self, key, metric, comparator="none", **kwargs):
        value = self.data
        for name in key.split("."):
            value = value[int(name)] if isinstance(value, list) else value[name]
        return self.record(key, value, metric, comparator, **kwargs)

    def check(self, key, expected, **kwargs):
        actual = self.read(key, "design or integrity check", **kwargs)
        require(actual == expected, f"S{self.number} {key}: {actual} != {expected}")

    def contrast(self, key, comparator, metric="paired PickScore Δ, archived 95% interval"):
        value = self.read(key, metric, comparator)
        require(value["lo"] <= value["mean"] <= value["hi"], key)
        return value


def table(name, header, rows, layout):
    def line(items):
        require(len(items) == len(layout), name)
        return " & ".join(items) + r" \\"
    return "\n".join([
        r"\newcommand{" + "\\" + name + r"}{{\small\setlength{\tabcolsep}{1.7pt}%",
        r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}" + layout + r"@{}}",
        r"\toprule", line(header), r"\midrule", *map(line, rows),
        r"\bottomrule", r"\end{tabular*}}}", "",
    ])


def early(rows):
    s = Study(rows, 4, "base and adapter weights", "layer", "excluded, invalid rectangular reference")
    s.read("fraction", "fraction of singular vectors", "use k/d_out or k/d_in, layer by layer")
    s.record("summary.*.expected", "omitted", "isotropic reference",
             "script used k/min(d_out,d_in), individual layer weights and shapes absent from summary")
    s = Study(rows, 20, DEV500)
    s.record("dev_items(16) and fit_constants", 16, "fixed-arm calibration prompt count",
             "calibration follows live rank one", unit="prompt", split="development calibration",
             source=s.script, revision="fba1deab0446dd4e2b967cd26564a6839ad32ed5")
    s.check("n_captions", 500)
    for host in ("stepx4", "turbo4"):
        base = s.read(f"arms.{host}_full.pick", "full PickScore")
        for arm in ("rank1", "const_step"):
            key = f"arms.{host}_{arm}."
            score = s.read(key + "pick", "PickScore")
            delta = s.contrast(key + "pick_minus_full", host + "_full")
            close(score - base, delta["mean"], key)


def training(rows):
    s = Study(rows, 35, DEV500)
    s.check("n_captions", 500)
    s.record("paired_bootstrap", {"draws": 10000, "seed": 0, "percentiles": [2.5, 97.5]},
             "S35 paired interval defaults", source="src/wspd/metrics.py",
             revision="fba1deab0446dd4e2b967cd26564a6839ad32ed5")
    for key, rank, lr in (("lora", 64, 3e-5), ("lora_r1", 1, 3e-4)):
        for name, value in {"rank": rank, "lr": lr, "layers": 278, "epochs": 2,
                            "seed": 0, "train_captions": 1936, "train_items": [10064, 12000]}.items():
            s.check(f"training.{key}.{name}", value, split="training", unit="one fitted model per rank")
        s.check(f"means.{key}.read_from", [10000, 64], split="calibration", unit="caption")
    scores, body = {}, []
    for arm, label, baseline, contrast in TRAINING_ROWS:
        scores[arm] = s.read(f"arms.{arm}.pick", "PickScore")
        ref, ci = "---", "---"
        if baseline:
            d = s.contrast(contrast, baseline)
            close(scores[arm] - scores[baseline], d["mean"], contrast)
            ref = "64" if baseline == "own_full" else "1"
            ci = rf"\({d['mean']:+.3f}\,[{d['lo']:+.3f},{d['hi']:+.3f}]\)"
        body.append([label, f"{scores[arm]:.3f}", ref, ci])
    s.record("arms.ownr1_full.pick - arms.own_rank1.pick", scores["ownr1_full"] - scores["own_rank1"],
             "direct 1 minus truncated 1 PickScore", "own_rank1", status="arithmetic only, no interval")
    return table("TrainingTable", ["Arm", "Score", "vs.", r"$\Delta$ [95\% CI]"], body, "lrrr")


def verify_training(features):
    """Optional local cross-check. Keep the paper based on archived contrasts."""
    import numpy as np
    from wspd.metrics import paired_bootstrap

    saved = Study([], 35, DEV500)
    scores = {}
    for arm, _, baseline, key in TRAINING_ROWS:
        values = np.load(features / f"samerecipe_pick__{arm}.npy", allow_pickle=False)
        require(values.shape == (500,) and np.isfinite(values).all(), arm)
        close(float(values.mean()), saved.data["arms"][arm]["pick"], arm)
        scores[arm] = values
        if baseline:
            actual = paired_bootstrap(values - scores[baseline])
            expected = saved.contrast(key, baseline)
            for statistic in ("mean", "lo", "hi"):
                close(actual[statistic], expected[statistic], f"{arm} {statistic}")
    print("Reproduced S35 means and caption intervals from all 500 paired scores per arm")


def restoration(rows):
    s = Study(rows, 40, DEV1000, status="development, descriptive controls")
    s.check("n_captions", 1000)
    s.check("fit.read_from", [10000, 64], split="mean calibration", unit="caption")
    s.check("controls.rescue_read_from", [10128, 64], split="rescue calibration", unit="caption")
    s.check("controls.rotation_degrees", 90, unit="site, step and token part")
    for host in HOSTS:
        for form in ("b64c", "nc64c", "nc64o", "nrot64c", "rescue64c"):
            s.contrast(f"hosts.{host}.arms.{host}_{form}.minus_full", host + "_full")


def heldout(rows):
    s = Study(rows, 45, HOLDOUT, status="held out for earlier SD1.5 comparisons only")
    s.check("first_caption", 5000)
    s.check("n_captions", 5000)
    s.read("analysis_plan_commit", "archived plan revision", unit="analysis plan")
    s.record("bench(n_prompts=16)", 16, "static calibration prompts",
             source="scripts/study/adapters.py", script="scripts/study/s7_quality.py",
             revision="b179b99e2bfac3aef06dda9e7dd5c01fccb0d9f0", unit="prompt",
             split="development calibration", status="static calibration, separate from COCO holdout")
    s.record("fit_constants, token_constants, shift_hooks, arms.*_const2",
             "leading component, static across steps, text keys and values split start vs remaining tokens",
             "static calibration procedure", "stepwise full-path means in S40",
             source="scripts/study/s7_quality.py", revision="ebc7519954d646c2f502ccd6d5ec9266abb155e7",
             unit="site", split="development calibration", status="static shift design")
    body = []
    for host, label in HOSTS.items():
        prefix = f"methods.{host}."
        base = s.read(prefix + "none", "same-sampler base PickScore")
        full = s.read(prefix + "full", "full PickScore")
        require(full > base, host)
        shares, diffs = {}, {}
        for form in ("const2", "b64", "nc64", "rank1"):
            key = prefix + f"forms.{form}."
            diffs[form] = s.contrast(key + "pick_minus_full", host + "_full")["mean"]
            share = s.read(key + "gain_kept", "fraction of full PickScore gain",
                           f"({host}_{form} - none) / ({host}_full - none), same sampler")
            shares[form] = 100 * share["share"]
            close(1 + diffs[form] / (full - base), share["share"], key)
        if host in ("lcm", "hyper4"):
            s.check(prefix + "seed_distance_usable", False, unit="image set")
        body.append([label, f"{base:.3f}", f"{full:.3f}", rf"\({diffs['const2']:+.3f}\)",
                     f"{shares['b64']:.1f}", f"{shares['nc64']:.1f}"])
    rules = Study(rows, 52, HOLDOUT, "rule 2.1", "original joint indeterminate, amendment proposed")
    rules.record("Deviations, lines 387–401 and 473–479", "14 December 2026",
                 "PickScore-only proposal, owner proceeded before advisor discussion",
                 "original joint rule", source="docs/ANALYSIS_PLAN.md",
                 revision="363940048d383fc1eda60c67ee08076e2a25035c")
    rules.read("reading", "status of proposed amendment")
    for i in (30, 31):
        rules.check(f"rules.{i}.plan", "2.1")
        rules.check(f"rules.{i}.numbers.original_joint", "indeterminate")
        values = rules.read(f"rules.{i}.numbers", "original and proposed readings", "same-sampler full")
        require(values["worse_by_0.1"] == ["flash"], "unexpected rule 2.1 exceptions")
    return table("HoldoutTable", ["Release", "Base", "Full", r"Static $\Delta$", r"Mean \%", r"Rest \%"],
                 body, "lrrrrr")


def consistency(rows):
    s = Study(rows, 50, DEV1000, status="one latent consistency training comparison")
    s.check("captions", 1000)
    s.record("lora_hooks, lines 176–200", "position groups centered, singleton groups zeroed",
             "local restriction", "uncentered LoRA", source="scripts/study/s35_same_recipe.py",
             revision="fba1deab0446dd4e2b967cd26564a6839ad32ed5", unit="site and token group",
             split="training and inference")
    for variant in ("lora", "centred", "bias", "bias_t"):
        searched = variant.startswith("bias")
        tags = {"split": "training", "unit": "fitted model"}
        for key, value in {"learning_rate": 1e-3 if searched else 1e-4, "lr_searched": searched,
                           "updates": 3000, "photos": 4000, "first_photo": 10000, "batch": 12}.items():
            s.check(f"training.{variant}.{key}", value, **tags)
        if searched:
            s.read(f"training.{variant}.lr_search", "rate search", **tags)
            s.check(f"training.{variant}.lr_search_updates", 200, **tags)
    for contrast in s.data["comparisons"]:
        arm, baseline = contrast.split("_minus_")
        result = s.contrast("comparisons." + contrast, baseline)
        close(s.data["arms"][arm]["pick"] - s.data["arms"][baseline]["pick"], result["mean"], contrast)
    for arm in s.data["arms"]:
        s.read(f"arms.{arm}.pick", "PickScore")


def geometry(rows):
    s = Study(rows, 56, DEV500, status="within-host decomposition, secondary control failed")
    s.check("n_captions", 500)
    s.check("rule.hosts", ["lcm", "tcd", "pcm", "hyper4"])
    s.check("rule.works_on", ["lcm", "tcd", "pcm"])
    s.check("rule.controls.within", False)
    s.read("rule.thresholds", "geometry and control thresholds")
    s.read("rule.controls.shares", "control fraction of PickScore gain", "same-sampler full minus base")
    body = []
    for host in s.data["rule"]["hosts"]:
        values = [HOSTS[host]]
        for arm in ("parx", "perpx"):
            share = s.read(f"rule.shares.{host}.{arm}", "fraction of full PickScore gain",
                           f"({host}_{arm} - none) / ({host}_full - none), same sampler")
            close(share, s.data["hosts"][host]["arms"][arm]["gain_kept"]["share"], host)
            values.append(rf"\({100 * share:.1f}\)")
        body.append(values)
    return table("SharedTable", ["Release", r"Shared \%", r"Orthogonal \%"], body, "lrr")


def tables(rows):
    return ("% Generated by legacy.py from archived summaries.\n" +
            training(rows) + heldout(rows) + geometry(rows))


def tcd_decisions(logs, arm, prompts):
    outcomes = {}
    with (logs / arm / "results.jsonl").open() as stream:
        for line in stream:
            value = json.loads(line)
            path = Path(value["filename"])
            i, seed = int(path.parents[1].name), int(path.stem)
            require(path.parents[2].name == arm and (i, seed) not in outcomes, path)
            require(0 <= i < len(prompts) and 0 <= seed < 8, path)
            require(all(value[key] == prompts[i][key] for key in ("tag", "prompt")), path)
            require(type(value["correct"]) is bool, path)
            outcomes[i, seed] = value["correct"]
    require(len(outcomes) == len(prompts) * 8, "incomplete TCD logs")
    return outcomes


def verify_flips(logs, lost, gained):
    prompts = [json.loads(line) for line in (logs / "prompts.jsonl").read_text().splitlines()]
    tags = sorted({row["tag"] for row in prompts})
    require(len(prompts) == 553 and len(tags) == 6, "GenEval design")
    full, fixed = (tcd_decisions(logs, arm, prompts) for arm in ("tcd_full", "tcd_const2"))
    for direction, expected in [(True, lost), (False, gained)]:
        flips = [k for k in full if full[k] == direction and fixed[k] != full[k]]
        rates = [sum(prompts[i]["tag"] == tag for i, _ in flips) /
                 (8 * sum(p["tag"] == tag for p in prompts)) for tag in tags]
        close(100 * mean(rates), expected, "GenEval task-balanced TCD flip rate")
        print("TCD raw", "loss" if direction else "gain", f"{len(flips)}/{len(full)}",
              f"(task-balanced {100 * mean(rates):.4f}%)")


def geneval(rows, logs):
    s = Study(rows, 47, TRIALS, PROMPT, "descriptive detector decisions")
    for arm in ("tcd_full", "tcd_const2"):
        s.check(f"arms.{arm}.prompts", 553)
        s.check(f"arms.{arm}.seeds", 8)
        s.read(f"arms.{arm}.overall", "GenEval task-balanced success")
    delta = s.contrast("arms.tcd_const2.overall_minus_full", "tcd_full",
                       "task-balanced change in detector success probability")
    with (ROOT / "paper/geneval.csv").open() as stream:
        results = [row for row in csv.DictReader(stream) if row["adapter"] == "tcd"]
    require(len(results) == 1, "need one TCD row")
    lost, gained = (float(results[0][f"const2_{key}"]) for key in ("loss", "gain"))
    close(gained - lost, 100 * delta["mean"], "TCD net success")
    for key, value, metric in [
        ("const2_loss", lost, "success to failure, % of all trials"),
        ("const2_gain", gained, "failure to success, % of all trials"),
        ("const2_loss + const2_gain", lost + gained, "disagreement, % of all trials"),
        ("const2_gain - const2_loss", gained - lost, "net success, percentage points"),
    ]:
        s.record(f"adapter=tcd, {key}", value, metric, "tcd_const2 vs tcd_full",
                 source="paper/geneval.csv", script="paper/paired.py", revision=REVISIONS["flips"])
    if logs:
        verify_flips(logs, lost, gained)


def other_checks(rows):
    s = Study(rows, 58, "archived SD1.5 file pool", "adapter or adapter pair",
              "descriptive, WaDi-style threshold failed for PCM")
    s.check("pool.methods", [*HOSTS, "yoso"])
    s.record("len(pool.files)", len(s.data["pool"]["files"]), "pool file count")
    s.read("rule.pool.methods_out_median", "output alignment median", "pool pairs")
    s.read("rule.pool.pool_out_p95", "output alignment 95th percentile")
    s.check("rule.thresholds.wadi_ratio", 5.0)
    ratios = s.read("rule.wadi.ratios", "direction / norm change", "5× criterion")
    require([h for h, v in ratios.items() if v < 5] == ["pcm"], "WaDi ratio")
    s.check("rule.wadi.direction_not_norm", False)
    s = Study(rows, 59, HOLDOUT, status="descriptive fidelity, distinguish means from medians")
    for host in HOSTS:
        for arm in ("b64", "const2", "rank1"):
            prefix = f"hosts.{host}.heldout.{host}_{arm}.dino."
            s.check(prefix + "captions", 5000)
            for stat in ("mean", "median"):
                s.read(prefix + "to_full." + stat, "DINOv2 cosine distance " + stat,
                       host + "_full, same caption and stream")
            if "seed_floor" in s.data["hosts"][host]["heldout"][host + "_" + arm]["dino"]:
                s.read(prefix + "seed_floor.median", "between-seed DINOv2 median",
                       host + "_full, seed 0 vs seed 1", split="held-out captions with paired seeds")
    s = Study(rows, 61, "COCO 11064–11263, no images generated", "one student per planted teacher",
              "failed identification")
    s.check("items.read", [11064, 11264])
    s.read("rule.thresholds", "planted recovery criteria")
    for case in ("a", "b", "c"):
        s.check("rule.cases." + case + ".captions", 200)
        s.read("rule.cases." + case, "alignment and recovery diagnostics", "teacher " + case)
    s.check("rule.a_and_b_pass", {"a": False, "b": False})
    s.check("rule.outcome", "not calibrated")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="read-only comparison to generated artifacts")
    parser.add_argument("--logs", type=Path, help="optional raw GenEval log directory")
    parser.add_argument("--s35-features", type=Path, help="optional S35 PickScore array directory")
    args = parser.parse_args()
    rows = []
    tex = tables(rows)
    early(rows)
    restoration(rows)
    consistency(rows)
    geneval(rows, args.logs)
    if args.s35_features:
        verify_training(args.s35_features)
    other_checks(rows)
    ledger = io.StringIO()
    writer = csv.DictWriter(ledger, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(sorted(rows, key=lambda r: int(r["study"][1:])))
    for filename, value in (("legacy.tex", tex), ("legacy.csv", ledger.getvalue())):
        path = HERE / filename
        if args.check:
            require(path.read_bytes() == value.encode(), f"stale {filename}")
        else:
            path.write_bytes(value.encode())
    print(f"Early studies: {len(rows)} ledger records, 3 tables")


if __name__ == "__main__":
    main()
