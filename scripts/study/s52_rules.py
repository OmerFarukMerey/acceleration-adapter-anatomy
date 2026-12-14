"""Study 52: every rule of the paper plan read against the result files (no model, no image).

The paper plan names, for each test and before it is run, the result that would convince. This
script reads the result files that are there and says, rule by rule, what came out; a rule whose
file is not there yet is listed as not run. It is the last step of a run: one table instead of
twenty.

The rules are those of docs/ANALYSIS_PLAN.md, agreed on 10 December 2026, with its sections "Added
on 12 December 2026" and "Added on 13 December 2026" (studies 60 to 62, optional). A margin of 0.1
PickScore points decides; the reading at 0.2 is printed beside it as a sensitivity reading. A file
whose caption count is below the run at scale is named as a pilot, and its rule is marked as one.

A rule holds only on what it names (the plan's "Added on 14 December 2026"). Where a method, a
control or a partner study is missing, or the table has fewer captions than the run at scale, the
outcome is "incomplete"; where the distance between two seeds is not positive, so that nothing can
be read in its units, it is "indeterminate". A failure that no further row could mend is "fails"
on any table.

After the rule table the plan's own readings are printed from the rules' numbers, with the numbers
that set each one:
  flags      the three outcomes that count against the main track ("mostly guidance", "not
             specific", "a guided solver catches up"); a flag whose rule is not run is
             undetermined, and the job that would make the missing file is named
  venue      two or three flags set: "workshop and a later venue"; none or one, every flag
             determined: "the main track is not excluded by the plan"; otherwise undetermined
  guidance   "mostly guidance", "small" or "mixed", as the plan's "Guidance or fewer steps?"
  verb       the table "Is the constant needed?" read on four of five methods, and whether the
             stronger "are" is allowed, each of its four conditions with its state
  framing    the rows of the paper plan's table "Sonuca göre çerçeve", each met, not met or
             undetermined, with its numbers
  sizes      numbers per form for each method, from the cached factor files only: the LoRA, its
             top direction, the bias per step, one and two constants
All of it goes into s52_rules.json under `verdict` and `sizes`. The script does not decide what
the paper says: the plan's decision is taken by the author and the advisor.

    python scripts/study/s52_rules.py [--results FOLDER]
    Reads results/study/ (or FOLDER, for results brought back from a rented machine that are not
    copied in yet) and writes s52_rules.json there. The size table reads runs/study/factors_*.pt.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from evaluation_cache import settled_fit  # noqa: E402
from wspd import config  # noqa: E402

FOLDER = Path(sys.argv[sys.argv.index("--results") + 1]) if "--results" in sys.argv else config.RESULTS / "study"
FACTORS = config.RUNS / "study"  # where load_factors caches an adapter's factors; only the size table reads it
RULES = []
SEEN = {}  # result file -> its caption count, for the files the rule being read opened
# The job of runs/pod/queue_dec that writes each result file the verdict reads (make_jobs.py, 12 December 2026).
JOBS = {"s22_necessity": "a/02", "s40_caption_means": "a/03", "s23_solvers": "a/05", "s26_fidelity": "a/11", "s53_base_samplers": "a/14", "s24_specificity": "b/01 (other kinds of LoRA: wait/12, wait/17)", "s28_factorial": "b/02", "s29_margins": "b/07", "s44_guidance_outside": "wait/02", "s47_geneval": "wait/05", "s45_heldout": "wait/06", "s45_nonphoto": "wait/08", "s20_sd35_quality": "wait/16", "s55_guidance_time": "b/09", "s60_full_students": "wait/20", "s61_planted": "wait/22", "s62_bias_transfer": "wait/23"}
# Captions of the run at scale, for the files that write n_captions at their top: below it a file is a pilot.
PLANNED = {"s22_necessity": 1000, "s40_caption_means": 1000, "s26_fidelity": 200, "s28_factorial": 500, "s36_yoso": 500, "s39_with_guidance": 500, "s44_guidance_outside": 1000, "s45_heldout": 5000, "s45_nonphoto": 800, "s60_full_students": 500, "s62_bias_transfer": 500}
GUIDED_SETTINGS = {"pcmn4g3": ("pcm_normal4", 4, 3.0), "hyper8cg5": ("hyper8_cfg", 8, 5.0)}
GENEVAL_PROMPTS = 553
GENEVAL_SEEDS = {"full": 8, "const": 4, "const2": 8, "b64": 8}
HOSTS = ("lcm", "tcd", "pcm", "hyper4", "flash")  # the five methods of the main test
STEPS = 4  # the main test's steps, for the size of the bias per step


def rule(item: str, text: str):
    def add(fn):
        RULES.append((item, text, fn))
        return fn
    return add


def get(name: str) -> dict:
    d = json.loads((FOLDER / f"{name}.json").read_text())
    SEEN[name] = d.get("n_captions") if isinstance(d, dict) else None
    return d


def pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def span(values, fmt=pct) -> str:
    values = list(values)
    return f"{fmt(min(values))} to {fmt(max(values))}" if len(values) > 1 else fmt(values[0])


def verdict(ok: bool) -> str:
    return "holds" if ok else "fails"


NECESSITY = "keeps at most 25% of the gain, upper end of the interval at most 35% (means read from COCO captions; a fit that had not settled is not read)"
READ_FROM, SETTLED = [10_000, 64], 0.01  # the captions a remainder's mean has to be read from, and what a fit's last round may still move it by
ROOM = 10  # a share is not read where the gain it divides by is within this many standard errors of zero (the plan's "References and shares")
SEEDED = ("lcm", "hyper4")  # the methods whose full adapter has a second seed on the held-out captions: the set distance is read on them
DDIM_HOSTS = ("pcm", "hyper4")  # the methods that sample with DDIM: their floor is the plan's one reference, the base model at 4 DDIM steps
UNDECIDED = ("not run", "incomplete", "indeterminate", "not read", "no setting counts")


def finite(value) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(value)


def decided(r: dict | None) -> bool | None:
    """True or False where a rule holds or does not; None where its outcome says nothing yet."""
    return None if r is None or r["outcome"] in UNDECIDED or r.get("pilot") else r["outcome"] == "holds"


def against_ddim(hosts: dict, arm: str) -> dict:
    """An arm's share of the gain against the base model at 4 DDIM steps, the plan's one reference, per method, from a
    table's means (no interval). The studies divide by the gain over the method's own sampler; the two differ for the
    methods that do not sample with DDIM. The floor is that of a method that does, on the same captions."""
    if any("none_ddim" in row or "gain_kept_against_ddim" in row["arms"].get(f"{h}_{arm}", {}) for h, row in hosts.items()):
        return arm_shares(hosts, arm, "gain_kept_against_ddim")
    # Historical pilot files only, before the paired DDIM gains were recorded.
    floors = [hosts[h]["none"] for h in DDIM_HOSTS if "none" in hosts.get(h, {})]
    if not floors:
        return {}
    floor = sum(floors) / len(floors)
    rows = {h: (r["arms"].get(f"{h}_{arm}", {}).get("pick"), r.get("full")) for h, r in hosts.items()}
    return {h: (x - floor) / (full - floor) for h, (x, full) in rows.items() if x is not None and full is not None and full != floor and hosts[h]["arms"][f"{h}_{arm}"].get("gain_kept")}


def usable(g: dict | None) -> bool:
    # Older pilot files predate the standard-error field. An explicit null is never usable.
    return bool(g and finite(g.get("share")) and finite(g.get("gain_in_standard_errors", ROOM)) and g.get("gain_in_standard_errors", ROOM) >= ROOM)


def arm_shares(hosts: dict, arm: str, field: str = "gain_kept") -> dict:
    shares = {h: r["arms"].get(f"{h}_{arm}", {}).get(field) for h, r in hosts.items() if h in HOSTS}
    return {h: g["share"] for h, g in shares.items() if usable(g)}


def remainders(rows: dict) -> tuple:
    """The necessity rule on one study's remainders. rows: setting -> (its fit's summary, the share
    of the gain its remainder keeps). A file whose means were not read from COCO items 10,000 to
    10,063 is not this rule's and counts as not run. A fit whose last round still moved the mean by
    1% or more of its size is named, and its remainder is left out of the verdict."""
    if not rows:
        raise KeyError("no scored remainder")
    for k, (fit, _) in rows.items():
        if fit["read_from"] != READ_FROM or not fit["moved_per_round"]:
            raise ValueError(f"{k}: means read from {fit['read_from']}, {len(fit['moved_per_round'])} rounds")
    moved = {k: fit["moved_per_round"][-1] for k, (fit, _) in rows.items()}
    # A share whose denominator is within ROOM standard errors of zero is not read (a file from before that number was kept has none).
    thin = [k for k, (_, g) in rows.items() if not usable(g) or not finite(g.get("hi"))]
    read = {k: g for k, (_, g) in rows.items() if finite(moved[k]) and 0 <= moved[k] < SETTLED and k not in thin}
    flagged = [k for k in rows if k not in read]
    unsettled = [k for k in flagged if k not in thin]
    notes = ["no settled fit for " + ", ".join(unsettled)] if unsettled else []
    notes += ["weak or invalid gain or interval for " + ", ".join(thin)] if thin else []
    note = "; ".join(notes)
    numbers = {"kept": read, "moved_in_the_last_round": moved, "not_read": flagged}
    if not read:
        return "indeterminate", note, numbers
    ok = all(g["share"] <= 0.25 and g["hi"] <= 0.35 for g in read.values())
    outcome = "indeterminate" if flagged and ok else verdict(ok)
    return outcome, ", ".join(f"{k} {pct(g['share'])} (up to {pct(g['hi'])})" for k, g in read.items()) + (f"; {note}" if note else ""), numbers


@rule("0.1", "two constants are not worse than the full adapter by 0.1 points on four methods")
def margins():
    hosts = get("s29_margins")["hosts"]
    inside = {m: [h for h, r in hosts.items() if r["forms"]["const2"]["not_worse_by"][m]] for m in ("0.1", "0.2")}
    one = {m: [h for h, r in hosts.items() if r["forms"]["const"]["not_worse_by"][m]] for m in ("0.1", "0.2")}
    return verdict(len(inside["0.1"]) >= 4), f"margin 0.1: {len(inside['0.1'])} of {len(hosts)} methods; margin 0.2: {len(inside['0.2'])}. One constant: {len(one['0.1'])} and {len(one['0.2'])}", {"two_constants": inside, "one_constant": one}


@rule("0.9a, 1.1", "study 40's remainder, the adapter without its bias, on each of the five methods " + NECESSITY + "; study 22's controls keep at most 10%")
def necessity():
    d22 = get("s22_necessity")
    own = arm_shares(d22["hosts"], "nc64")
    required = ("flip2", "rand2", "shuf2")
    controls = {f"{h}_{a}": value for a in required for h, value in arm_shares(d22["hosts"], a).items()}
    absent_controls = [f"{h}_{a}" for h in HOSTS for a in required if f"{h}_{a}" not in controls]
    beside = f"study 22's remainder (means from the 16 development prompts) {span(own.values()) if own else 'not scored'}, its controls at most {pct(max(controls.values())) if controls else 'not run'} ({d22['n_captions']} captions)"
    numbers = {"study22_without_bias": own, "controls": controls}
    try:
        d = get("s40_caption_means")
    except FileNotFoundError:
        # Study 22's means come from the development prompts, which understate the remainder: they are printed, never read in its place.
        return "not run", f"s40_caption_means.json is not there (job {JOBS['s40_caption_means']}); {beside}", {**numbers, "missing": "s40_caption_means"}
    fit = lambda h: {"read_from": d["fit"]["read_from"], "moved_per_round": d["fit"][h]["moved_per_round"]}  # noqa: E731
    outcome, detail, read = remainders({h: (fit(h), r["arms"][f"{h}_nc64c"]["gain_kept"]) for h, r in d["hosts"].items() if f"{h}_nc64c" in r["arms"]})
    alone = arm_shares(d["hosts"], "b64c")
    if outcome in ("holds", "fails"):
        outcome = verdict(outcome == "holds" and (not controls or max(controls.values()) <= 0.10))
    # The rule asks each of the five methods, with the controls: a method without a scored remainder is named, and the
    # rule cannot hold on fewer than five or without a scored control. That a remainder is too large shows on any number.
    absent = [h for h in HOSTS if f"{h}_nc64c" not in d["hosts"].get(h, {}).get("arms", {})]
    if absent:
        detail += f"; no scored remainder for {', '.join(absent)}"
    if absent_controls:
        detail += "; missing or unusable controls " + ", ".join(absent_controls)
    if outcome == "holds" and (absent or absent_controls):
        outcome = "incomplete"
        detail += "; the rule needs all five methods and study 22's controls"
    fixed = arm_shares(d["hosts"], "nc64o")
    if fixed:
        detail += f"; with the very vector of the bias-alone arm taken out, not measured again: {span(fixed.values())}"
    ddim = {"without_bias": against_ddim(d["hosts"], "nc64c"), "bias_alone": against_ddim(d["hosts"], "b64c")}
    if ddim["without_bias"]:
        detail += f"; against the base model at 4 DDIM steps for every method: without its bias {span(ddim['without_bias'].values())}, the bias alone {span(ddim['bias_alone'].values()) if ddim['bias_alone'] else 'not scored'}"
    matched = {key: arm_shares(d["hosts"], key) for key in ("rot64c", "nrot64c", "rescue64c", "nconst2")}
    for key, shares in matched.items():
        if shares:
            detail += f"; {key} {span(shares.values())} on {len(shares)} methods"
    numbers = {**numbers, "fixed_removal": fixed, "against_the_ddim_base": ddim, "matched_controls": matched}
    return outcome, f"without its bias {detail}; the bias alone {span(alone.values()) if alone else 'not scored'} ({d['n_captions']} captions). Beside it: {beside}", {**numbers, "without_bias": read["kept"], "moved_in_the_last_round": read["moved_in_the_last_round"], "not_read": read["not_read"], "bias_alone": alone}


@rule("0.9b, 1.2", "the base model's best arm at 8 network evaluations is at least 0.4 points below the adapters, on four methods (the smaller lead of studies 23 and 53)")
def solvers():
    d = get("s23_solvers")
    tables = {"23": d}
    try:
        tables["53"] = get("s53_base_samplers")
    except FileNotFoundError:  # study 53 came later: without it the rule is read on study 23 alone, and says so
        pass
    smaller = lambda cost, h: min(t["hosts"][h]["against"][cost]["full_minus_base"]["mean"] for t in tables.values() if cost in t["hosts"].get(h, {}).get("against", {}))  # noqa: E731
    lead = {h: min(r["against"]["8"]["full_minus_base"]["mean"], smaller("8", h)) for h, r in d["hosts"].items()}
    at16 = {h: smaller("16", h) for h, r in d["hosts"].items() if "16" in r["against"]}
    arms = ", ".join(f"study {k} {t['best']['8']}" for k, t in tables.items() if "8" in t["best"]) + ("" if "53" in tables else "; study 53 is not run")
    # Study 53 can only lower a lead: without it a lead that is too small already fails the rule, one that is large enough decides nothing yet.
    outcome = verdict(sum(v >= 0.4 for v in lead.values()) >= 4)
    outcome = "incomplete" if outcome == "holds" and "53" not in tables else outcome
    return outcome, f"at 8 evaluations ({arms}) the adapters lead by {span(lead.values(), lambda x: f'{x:.2f}')} points" + (f"; at 16 by {span(at16.values(), lambda x: f'{x:+.2f}')}" if at16 else ""), {"lead_at_8": lead, "lead_at_16": at16, "studies": list(tables)}


@rule("1.2 (study 53)", "on captions 200 to 999, against the better of study 23's and study 53's best arms at 8 network evaluations, the adapter leads by 0.4 points or more with the lower end above 0.2 on four methods; the rule fails if that arm is within 0.2 points of two methods")
def base_samplers():
    r = get("s53_base_samplers")["rule"]
    if not r["both_studies"]:
        raise KeyError("the arms that studies 23 and 53 chose at 8 evaluations, scored on these captions" + (f" (without a score: {', '.join(r['missing'])})" if r.get("missing") else ""))
    if r["captions"] != [200, 1000]:
        raise KeyError(f"captions 200 to 999 (the table has {r['captions'][0]} to {r['captions'][1] - 1})")
    lead = r["lead"]
    ahead = [h for h, d in lead.items() if d["mean"] >= 0.4 and d["lo"] > 0.2]
    near = [h for h, d in lead.items() if d["mean"] <= 0.2]
    outcome = "holds" if len(ahead) >= 4 else "fails" if len(near) >= 2 else "between"
    detail = f"against {r['arm']} (study {r['study']}) the adapters lead by " + ", ".join(f"{h} {d['mean']:+.2f} [{d['lo']:+.2f}, {d['hi']:+.2f}]" for h, d in lead.items()) + f"; by the rule's margin on {len(ahead)} of {len(lead)}, within 0.2 on {len(near)}"
    return outcome, detail, {"arm": r["arm"], "study": r["study"], "captions": r["captions"], "lead": lead, "ahead": ahead, "near": near}


@rule("0.5", "all ten pairs of methods are above the 99th percentile of an activation null in the layers that hold 90% of the weight")
def nulls():
    pairs = get("s27_nulls")["pairs"]
    above = {p: r["centred"]["heavy_layers_above_p99"] for p, r in pairs.items()}
    pooled = {p: r["centred"]["seen_in_sd_above_null"] for p, r in pairs.items() if "seen_in_sd_above_null" in r["centred"]}
    return verdict(min(above.values()) >= 1.0), f"share of those layers above it, per pair: {span(above.values())}" + (f"; as a mean over layers every pair is {span(pooled.values(), lambda x: f'{x:.1f}')} standard deviations above the null" if pooled else ""), {"heavy_layers_above_p99": above, "pooled_sd_above_null": pooled}


@rule("0.7", "at the network's output the bias explains at least 70% of the adapter's change at every step; a random control is near zero")
def fidelity():
    d = get("s26_fidelity")
    missing = [h for h in HOSTS if len(d["hosts"].get(h, {}).get("b64", {}).get("explained", [])) != STEPS]
    if missing:
        return "incomplete", "missing per-step fidelity for " + ", ".join(missing), {"missing": missing}
    low = {h: min(r["b64"]["explained"]) for h, r in d["hosts"].items()}
    rand = {h: r["rand2"]["explained_all_steps"] for h, r in d["hosts"].items() if "rand2" in r}
    ok = min(low.values()) >= 0.70 and all(abs(v) <= 0.2 for v in rand.values())
    without = [h for h in d["hosts"] if h not in rand]
    outcome = "incomplete" if ok and without else verdict(ok)  # it cannot hold without the control it names; a failure shows without it
    detail = ("no random control for " + ", ".join(without) + "; " if without else "") + f"lowest step per method {span(low.values())}; static random control {span(rand.values(), lambda x: f'{100 * x:+.0f}%') if rand else 'not run'} ({d['n_captions']} captions)"
    # Retain the original rule. Report the matched rotations only beside the corresponding COCO mean.
    paired = {}
    for h in HOSTS:
        rows = d["hosts"][h]
        arms = ("b64c", "rot64c", "nc64o", "nrot64c")
        values = {a: rows.get(a, {}).get("explained_all_steps") for a in arms}
        if all(finite(v) for v in values.values()):
            paired[h] = values
    if paired:
        detail += f"; matched replay on {len(paired)} methods, b64c {span(r['b64c'] for r in paired.values())}, rotated {span(r['rot64c'] for r in paired.values())}"
    return outcome, detail, {"lowest_step": low, "random": rand, "matched_replay": paired}


@rule("2.6", "at 2 steps the bias keeps at least 85% of the gain on three of four methods")
def step_counts():
    s = get("s25_step_counts")["settings"]
    two = {k: r["arms"]["b1"]["gain_kept"]["share"] for k, r in s.items() if r["steps"] == 2}
    rest = {k: r["arms"]["b1"]["gain_kept"]["share"] for k, r in s.items() if r["steps"] != 2}
    # The verdict stays on the top direction's bias, the form the rule was written on; the bias of
    # all ranks (the paper's bias, an arm added later) is printed beside it where it was scored.
    whole = {k: r["arms"]["b64"]["gain_kept"]["share"] for k, r in s.items() if "b64" in r["arms"]}
    more = f"; the bias of all ranks: {', '.join(f'{k} {pct(v)}' for k, v in whole.items())} ({sum(v >= 0.85 for k, v in whole.items() if s[k]['steps'] == 2)} of {sum(s[k]['steps'] == 2 for k in whole)} at 2 steps reach 85%)" if whole else ""
    return verdict(sum(v >= 0.85 for v in two.values()) >= 3), f"at 2 steps: {', '.join(f'{k} {pct(v)}' for k, v in two.items())}; at other counts: {', '.join(f'{k} {pct(v)}' for k, v in rest.items())}{more}", {"two_steps": two, "other": rest, "all_ranks": whole}


@rule("1.1, s25", "at 1, 2 and 8 steps the top direction without its bias " + NECESSITY)
def remainder_step_counts():
    s = get("s25_step_counts")["settings"]
    return remainders({k: ({"read_from": r["read_from"], "moved_per_round": r["remainder_mean_moved_per_round"]}, r["arms"]["nc1"]["gain_kept"]) for k, r in s.items()})


@rule("1.1, s33", "on SDXL the adapter without its bias " + NECESSITY)
def remainder_sdxl():
    d = get("s33_sdxl_necessity")
    return remainders({h: (d["fit"][h], r["arms"][f"{h}_nc64"]["gain_kept"]) for h, r in d["hosts"].items()})


@rule("1.1, s35", "a LoRA trained with study 35's recipe (every variant but the centred one), without its bias, " + NECESSITY)
def remainder_same_recipe():
    d = get("s35_same_recipe")
    variant = {"own": "lora", "own1": "lora_s1", "ownu": "lora_u", "ownh0": "lora_h0", "ownh1": "lora_h1", "ownr1": "lora_r1", "ownr256": "lora_r256"}
    return remainders({h: (d["means"][v], d["arms"][f"{h}_nc64"]["gain_kept"]) for h, v in variant.items() if f"{h}_nc64" in d["arms"]})


@rule("1.1, s36", "YOSO without its bias " + NECESSITY)
def remainder_yoso():
    d = get("s36_yoso")
    return remainders({k: (d["means"][k], r["arms"][f"{k}_nc64"]["gain_kept"]) for k, r in d["settings"].items() if f"{k}_nc64" in r["arms"]})


@rule("1.1, s39", "with guidance 1.5 and 2 the adapter without its bias " + NECESSITY)
def remainder_with_guidance():
    d = get("s39_with_guidance")
    return remainders({k: (d["means"][k], r["arms"][f"{k}_nc64"]["gain_kept"]) for k, r in d["settings"].items() if f"{k}_nc64" in r["arms"]})


def guidance_panel(d: dict, arm: str) -> tuple:
    """Screen both planned settings on 200 captions. Only eligible settings enter a comparison."""
    selected, missing, gains = {}, [], {}
    for key, spec in GUIDED_SETTINGS.items():
        r = d.get("settings", {}).get(key, {})
        room = r.get("room", {})
        gain = room.get("gain", {}).get("mean")
        if (r.get("adapter"), r.get("steps"), r.get("guidance")) != spec:
            missing.append(f"{key} missing or different setting")
        elif room.get("captions") != 200 or not finite(gain) or room.get("counts") is not (gain >= 0.5):
            missing.append(f"{key} needs the gain on the first 200 captions")
        elif r.get("captions") != PLANNED["s44_guidance_outside"]:
            missing.append(f"{key} needs 1,000 captions")
        elif gain >= 0.5:
            share = r.get("arms", {}).get(arm, {}).get("gain_kept")
            if arm in r.get("arms", {}) and not usable(share):
                return {}, ("indeterminate", f"{key} has no usable gain for a share", {"arm": arm})
            share = share or {}
            if not all(finite(share.get(k)) for k in ("share", "lo", "hi")):
                missing.append(f"{key} missing usable {arm} scores")
            elif not finite(share.get("gain_in_standard_errors")) or share["gain_in_standard_errors"] < ROOM:
                return {}, ("indeterminate", f"{key} has too small a gain for a share", {"arm": arm})
            else:
                selected[key] = r
        gains[key] = gain
    if missing:
        return {}, ("incomplete", ", ".join(missing), {"missing": missing})
    if not selected:
        return {}, ("no setting counts", "gain over the base model with the same guidance " + ", ".join(f"{k} {g:+.2f}" for k, g in gains.items()), {"gains": gains})
    return selected, None


@rule("1.1, s44", "where it has room, an adapter that leaves guidance outside, without its bias, " + NECESSITY)
def remainder_guidance_outside():
    d = get("s44_guidance_outside")
    room, issue = guidance_panel(d, "nc64")
    if issue:
        return issue
    rows = {k: (d["means"][k]["r64"], r["arms"]["nc64"]["gain_kept"]) for k, r in room.items()}
    outcome, detail, numbers = remainders(rows)
    if numbers["not_read"]:
        return "indeterminate", detail, numbers
    return outcome, detail, numbers


@rule("0.3", "the adapters that leave guidance outside are one direction too, and agree with their twins at 0.5 or more")
def guidance_weights():
    d = get("s43_guidance_weights")
    expected = {("pcm_normal4", "pcm"), ("pcm_normal8", "pcm_small8"), ("hyper8_cfg", "hyper8")}
    present = {(r.get("guidance_outside"), r.get("guidance_stored")) for r in d["pairs"].values()}
    if present != expected:
        return "incomplete", "need the PCM 4/8 and Hyper-SD 8 comparisons from study 43", {"missing": sorted(expected - present)}
    twins = {name: r["out_cos_weighted"] for name, r in d["pairs"].items()}
    top = {r["guidance_outside"]: d["adapters"][r["guidance_outside"]]["top1_energy_share"] for r in d["pairs"].values()}
    return verdict(min(twins.values()) >= 0.5), f"with their twins {span(twins.values(), lambda x: f'{x:.2f}')}; top direction holds {span(top.values())} of their energy", {"twins": twins, "top1_energy_share": top}


@rule("1.3", "where the adapter has room (a gain of 0.5 points), its constants keep at least 90% of the gain, lower bound 80%")
def guidance_outside():
    room, issue = guidance_panel(get("s44_guidance_outside"), "const2")
    if issue:
        return issue
    kept = {k: r["arms"]["const2"]["gain_kept"] for k, r in room.items()}
    passes = {k: r["arms"]["b64pp"]["gain_kept"]["share"] for k, r in room.items() if r["arms"].get("b64pp", {}).get("gain_kept")}
    ok = all(v["share"] >= 0.9 and v["lo"] >= 0.8 for v in kept.values())
    return verdict(ok), "two constants keep " + ", ".join(f"{k} {pct(v['share'])} (from {pct(v['lo'])})" for k, v in kept.items()) + ("; a bias per pass " + ", ".join(f"{k} {pct(v)}" for k, v in passes.items()) if passes else ""), {"two_constants": kept, "bias_per_pass": passes}


@rule("1.4", "fewer steps alone gains at least 0.6 points with and without guidance outside; the guidance-only bias gives under 40% of the gain at 4 steps")
def factorial():
    data = get("s28_factorial")
    r = data["readings"]
    steps = {k: r[k]["gain"]["mean"] for k in ("fewer steps only, no guidance", "fewer steps only, guidance outside") if k in r}
    transfer = r.get("guidance-only bias moved to 4 steps", {})
    moved = transfer.get("share")
    required = {"g_to_4": 2000, "u_to_4": 2000, "g_to_20": 500, "g_to_4g": 1000}
    short = [k for k, n in required.items() if data.get("training", {}).get(k, {}).get("train_captions") != n]
    if short or data.get("n_captions") != PLANNED["s28_factorial"] or len(steps) != 2 or not all(map(finite, (*steps.values(), moved))) or transfer.get("of") != "g_to_4":
        return "incomplete", "both fewer-step readings and the guidance-only transfer relative to g_to_4 on 500 captions are required" + (f", training size missing or different for {', '.join(short)}" if short else ""), {"fewer_steps": steps, "training_incomplete": short}
    ok = min(steps.values()) >= 0.6 and moved < 0.40
    note = " (at 70% or more the plan calls it a guidance paper)" if moved >= 0.70 else ""
    return verdict(ok), "; ".join(f"{k} {v:+.2f}" for k, v in steps.items()) + f"; the guidance-only bias at 4 steps gives {pct(moved)} of the trained g_to_4 gain{note}", {"fewer_steps": steps, "guidance_only_share": moved, "of": transfer["of"]}


# Where the few-step adapters' share left without the bias is read in study 24's table, and the
# arm of the other LoRAs read in the same measure with means of the same kind: reading -> (the
# few-step runs and arms in order of preference, the other LoRAs' arm).
SPECIFIC = {"development prompts": ((("necessity500", "nc64s"), ("necessity", "nc64")), "ncall"), "COCO captions": ((("captionmeans", "nc64c"),), "ncallpc")}


def family(key: str) -> str:
    """The kind of one of study 24's LoRAs, from the adapter key its table writes."""
    return "style" if key.startswith("style_") else "preference" if key.startswith("pref_") else "subject" if key.endswith("_trained") else "listed"


def apart(few: dict, families: dict) -> dict:
    """family -> where its range of the share left without the bias lies against the few-step
    adapters' range: 'apart' (wholly above it), 'overlaps', or 'below' (it keeps less)."""
    lo, hi = min(few.values()), max(few.values())
    return {f: "apart" if min(v.values()) > hi else "below" if max(v.values()) < lo else "overlaps" for f, v in families.items() if v}


@rule("1.5", "family ranges under their original sampling conditions, descriptive only")
def specificity():
    d = get("s24_specificity")
    left = {name: r["arms"]["ncall"]["consistent_shift_kept"]["share"] for name, r in d["loras"].items() if "ncall" in r["arms"]}
    alone = {name: r["arms"]["ball"]["consistent_shift_kept"]["share"] for name, r in d["loras"].items() if "ball" in r["arms"]}
    readings = {}
    for reading, (runs, arm) in SPECIFIC.items():
        few = {}
        for h, r in d.get("few_step", {}).items():
            got = [r[tag]["arms"][a]["consistent_shift_kept"]["share"] for tag, a in runs if a in r.get(tag, {}).get("arms", {})]
            if got:
                few[h] = got[0]
        kinds = {}
        for name, r in d["loras"].items():
            if arm in r["arms"]:
                kinds.setdefault(family(r["adapter"]), {})[name] = r["arms"][arm]["consistent_shift_kept"]["share"]
        if few and kinds:
            readings[reading] = {"few_step": few, "families": kinds, "where": apart(few, kinds)}
    more = "".join(f"; means from {k}: the few-step adapters leave {span(r['few_step'].values())}, " + ", ".join(f"{f} {span(v.values())} ({r['where'][f]})" for f, v in r["families"].items()) for k, r in readings.items())
    return "reported", f"other LoRAs: the bias alone keeps {span(alone.values()) if alone else 'not scored'} of the consistent shift, without the bias {span(left.values()) if left else 'not scored'} is left ({', '.join(left)}){more or '; no few-step row in the same table'}", {"bias_alone": alone, "without_bias": left, "family": {name: family(r["adapter"]) for name, r in d["loras"].items()}, "readings": readings}


@rule("1.6", "on top of 25 guided steps the constants add less than 0.3 points")
def many_steps():
    arms = get("s30_many_steps")["arms"]
    add = {a: r["minus_base_same_guidance"]["mean"] for a, r in arms.items() if a.endswith("_const2_g7.5")}
    return verdict(max(add.values()) < 0.3), ", ".join(f"{a} {v:+.2f}" for a, v in add.items()), {"added": add}


def geneval_grid(forms: tuple, coverage: bool = False) -> tuple:
    """Require the complete prompt/seed grid for this rule, including the paired full arms."""
    arms = get("s47_geneval")["arms"]
    problems, rows = [], {}
    for h in HOSTS:
        for form in ("full", *forms):
            name = f"{h}_{form}"
            r = arms.get(name, {})
            n = GENEVAL_SEEDS[form]
            seeds = [f"{i:04d}" for i in range(n)]
            if r.get("prompts") != GENEVAL_PROMPTS or not r.get("prompts_in_order") or r.get("images_laid_out") != r.get("images_judged"):
                problems.append(f"{name} needs all 553 judged prompts")
            elif r.get("seeds") != n or r.get("seed_ids") != seeds:
                problems.append(f"{name} needs seeds 0 to {n - 1} on every prompt")
            elif form != "full":
                if r.get("prompts_with_full") != GENEVAL_PROMPTS or r.get("seeds_with_full") != n or r.get("seed_ids_with_full") != seeds:
                    problems.append(f"{name} needs all 553 prompts and {n} seeds paired with full")
                    continue
                diff = r.get("pass_at_minus_full", {}).get("8", {}) if coverage else r.get("overall_minus_full", {})
                if not all(finite(diff.get(k)) for k in ("mean", "lo", "hi")):
                    problems.append(f"{name} missing paired {'pass@8' if coverage else 'overall'} interval")
                    continue
                rows[name] = diff
    return rows, problems


def geneval_overall(forms: tuple) -> tuple:
    below, missing = geneval_grid(forms)
    if missing:
        return "incomplete", "; ".join(missing), {"missing": missing}
    detail = ", ".join(f"{a} {v['mean']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}]" for a, v in below.items())
    return verdict(min(v["mean"] for v in below.values()) >= -0.03), detail, {"overall_minus_full": below, "prompts": GENEVAL_PROMPTS, "seeds": {f: GENEVAL_SEEDS[f] for f in forms}}


@rule("1.8, 2.1", "on GenEval the constants are at most 0.03 below the full adapter")
def geneval():
    return geneval_overall(("const", "const2"))


@rule("1.8, 2.1", "secondary: on GenEval the bias of all ranks alone is at most 0.03 below the full adapter")
def geneval_bias():
    return geneval_overall(("b64",))


@rule("1.8, 2.1", "secondary: on GenEval pass@8, two constants and the bias alone are at most 0.03 below the full adapter on four methods")
def geneval_coverage():
    forms = ("const2", "b64")
    rows, missing = geneval_grid(forms, coverage=True)
    if missing:
        return "incomplete", "; ".join(missing), {"missing": missing}
    out, inside = {}, {}
    for form in forms:
        out[form] = {h: {"k": 8, **rows[f"{h}_{form}"]} for h in HOSTS}
        inside[form] = [h for h, v in out[form].items() if v["mean"] >= -0.03]
    detail = "; ".join(f"{form}: {len(inside[form])} of {len(out[form])} methods (" + ", ".join(f"{h} {v['mean']:+.3f} at k = 8" for h, v in out[form].items()) + ")" for form in forms)
    return verdict(all(len(v) >= 4 for v in inside.values())), detail, {"pass_at_minus_full": out, "inside": inside, "prompts": GENEVAL_PROMPTS}


def shares(name: str, form: str = "const") -> dict:
    """host -> (gain of the full adapter, share of it a form keeps), from a scorer's table of means."""
    arms = get(name)["arms"]
    out = {}
    for a in arms:
        if a.endswith("_full") and f"{a[:-5]}_none" in arms and f"{a[:-5]}_{form}" in arms:
            h = a[:-5]
            gain = arms[a]["pick"] - arms[f"{h}_none"]["pick"]
            out[h] = (gain, (arms[f"{h}_{form}"]["pick"] - arms[f"{h}_none"]["pick"]) / gain)
    return out


@rule("1.9", "on SD3 Medium with T5 the adapters gain at least 1.5 points and the constant keeps at least 85%")
def sd3():
    s = shares("s20_sd3t5_quality")
    ok = all(g >= 1.5 and k >= 0.85 for g, k in s.values())
    return verdict(ok), ", ".join(f"{h}: gain {g:+.2f}, constant {pct(k)}" for h, (g, k) in s.items()) + " (from means; no interval)", {h: {"gain": g, "kept": k} for h, (g, k) in s.items()}


@rule("20 split", "on SD3 Medium with T5, on two of three hosts the adapter without its bias keeps at most 25% of the gain (upper end at most 35%), the bias of all ranks alone at least 85% (lower end at least 75%) and a random direction at the bias's size at most 10%; over 50% without the bias on two hosts fails it. A host counts if its adapter gains at least 0.5 points and the remainder's mean settled")
def sd3_split():
    d = get("s20_sd3split")
    hosts = d["hosts"]
    kept = lambda r, arm: r["arms"][arm]["gain_kept"]  # noqa: E731
    counted = {h: r for h, r in hosts.items() if r["gain"]["mean"] >= 0.5 and r["settled"] is True}
    passing = [h for h, r in counted.items() if all(a in r["arms"] for a in ("b64", "nc64", "rand64")) and kept(r, "nc64")["share"] <= 0.25 and kept(r, "nc64")["hi"] <= 0.35 and kept(r, "b64")["share"] >= 0.85 and kept(r, "b64")["lo"] >= 0.75 and kept(r, "rand64")["share"] <= 0.10]
    over = [h for h, r in counted.items() if "nc64" in r["arms"] and kept(r, "nc64")["share"] > 0.50]
    if len(passing) >= 2:
        outcome = verdict(True)
    elif len(over) >= 2:
        outcome = verdict(False)
    else:
        outcome = "too few hosts" if len(counted) < 2 else "neither"

    def line(h: str, r: dict) -> str:
        arms = ", ".join(f"{a} {pct(kept(r, a)['share'])} [{pct(kept(r, a)['lo'])}, {pct(kept(r, a)['hi'])}]" for a in ("b64", "nc64", "rand64") if a in r["arms"])
        note = "" if h in counted else " (not counted: gain under 0.5 points)" if r["gain"]["mean"] < 0.5 else " (not counted: the remainder's mean " + ("did not settle)" if r["settled"] is False else "has no fit summary)")
        return f"{h}: gain {r['gain']['mean']:+.2f}, {arms or 'no arm scored'}{note}"

    detail = "; ".join(line(h, r) for h, r in hosts.items()) + f" ({d['n_captions']} captions)"
    numbers = {"counted": list(counted), "passing": passing, "remainder_over_half": over, "hosts": {h: {"gain": r["gain"], "settled": r["settled"], **{a: kept(r, a) for a in r["arms"]}} for h, r in hosts.items()}}
    return outcome, detail, numbers


@rule("1.10", "a LoRA trained with the same recipe is within 0.2 points of the free vector")
def same_recipe():
    d = get("s35_same_recipe")["comparisons"]["own_full_minus_vec_full"]
    return verdict(abs(d["mean"]) <= 0.2), f"LoRA minus free vector {d['mean']:+.2f} [{d['lo']:+.2f}, {d['hi']:+.2f}]", d


@rule("2.7", "two training seeds of one recipe agree at 0.8 or more; the centred LoRA is clearly worse or builds the same shift another way")
def seeds():
    d = get("s35_same_recipe")
    two = d["anatomy"]["output_direction_cos"]["own_lora|own_lora_s1"]["cos_weighted"]
    extra = ""
    if "comparisons" in d and "ctr_full_minus_own_full" in d["comparisons"]:
        extra += f"; centred minus plain {d['comparisons']['ctr_full_minus_own_full']['mean']:+.2f} points"
    if "shift" in d and "own|ctr" in d["shift"]["pairs"]:
        extra += f"; their shifts of the block means agree at {d['shift']['pairs']['own|ctr']['cos']:+.2f}"
    return verdict(two >= 0.8), f"two seeds {two:.2f}{extra}", {"two_seeds": two}


@rule("study 35, rank 256", "with study 35's recipe at rank 256: the task's bias if the bias alone keeps at least 90% of that LoRA's gain, the remainder at most 25%, and the biases of rank 1 and rank 256 agree at 0.8 or more; the parameterisation's if the remainder keeps over 35%, the bias under 75%, or PickScore rises by over 0.2 points from rank 64 while the bias's share falls")
def rank_ladder():
    d = get("s35_same_recipe")
    arms, cmp, cos = d["arms"], d["comparisons"], d["anatomy"]["ladder"]["bias_cos"]
    bias, rest, rise = arms["ownr256_b64"]["gain_kept"], arms["ownr256_nc64"]["gain_kept"], cmp["ownr256_full_minus_own_full"]
    at64 = arms["own_b64"]["gain_kept"]["share"]
    agree = cos["r1|r256"]["cos_weighted"]
    seeds = cos["r64|r64s1"]["cos_weighted"] if "r64|r64s1" in cos else None  # the ceiling: two seeds of rank 64
    falls = bias["share"] < at64
    task = bias["share"] >= 0.90 and rest["share"] <= 0.25 and agree >= 0.8
    parameterisation = rest["share"] > 0.35 or bias["share"] < 0.75 or (rise["mean"] > 0.2 and falls)
    outcome = {(True, False): "the task's bias", (False, True): "the parameterisation's", (True, True): "mixed", (False, False): "between"}[(task, parameterisation)]
    ceiling = "not read" if seeds is None else f"{seeds:+.2f}"
    detail = f"rank 256: the bias keeps {pct(bias['share'])} [{pct(bias['lo'])}, {pct(bias['hi'])}] (rank 64: {pct(at64)}), the remainder {pct(rest['share'])} [{pct(rest['lo'])}, {pct(rest['hi'])}]; {rise['mean']:+.2f} [{rise['lo']:+.2f}, {rise['hi']:+.2f}] points over rank 64; the biases of rank 1 and 256 agree at {agree:+.2f} (two seeds of rank 64: {ceiling})"
    return outcome, detail, {"bias_kept": bias, "remainder_kept": rest, "rise_from_rank64": rise, "bias_kept_rank64": at64, "cos_r1_r256": agree, "cos_two_seeds": seeds, "task": task, "parameterisation": parameterisation}


@rule("study 35, rank 1", "a LoRA of rank 1 trained with study 35's recipe is not worse than the rank-64 one by 0.1 points (lower end of the interval above -0.1): sufficient in training as well as at inference, for this recipe")
def rank_one():
    d = get("s35_same_recipe")["comparisons"]["ownr1_full_minus_own_full"]
    return verdict(d["lo"] > -0.1), f"rank 1 minus rank 64 {d['mean']:+.2f} [{d['lo']:+.2f}, {d['hi']:+.2f}]; at a margin of 0.2 {'not worse' if d['lo'] > -0.2 else 'worse'}", d


@rule("study 35, halves", "two LoRAs on the two halves of study 35's training captions (both without the 64 the means are read from): how far they agree, beside two seeds on all of them (reported; no threshold was set)")
def halves():
    d = get("s35_same_recipe")
    h = d["anatomy"]["halves"]
    bias, out = h["bias_cos"]["h0|h1"]["cos_weighted"], h["output_direction_cos"]["h0|h1"]["cos_weighted"]
    seeds = {k: h[k]["r64|r64s1"]["cos_weighted"] for k in ("bias_cos", "output_direction_cos") if "r64|r64s1" in h[k]}
    score = d["comparisons"].get("ownh0_full_minus_ownh1_full")
    text = f"the halves' biases agree at {bias:+.2f}, their top output directions at {out:.2f}"
    if seeds:
        text += " (two seeds: " + ", ".join(f"{'biases' if k == 'bias_cos' else 'directions'} {v:+.2f}" for k, v in seeds.items()) + ")"
    if score is not None:
        text += f"; first half minus second half {score['mean']:+.2f} [{score['lo']:+.2f}, {score['hi']:+.2f}] points"
    return "reported", text, {"bias_cos": bias, "output_direction_cos": out, "two_seeds": seeds, "first_minus_second": score}


@rule("2.4", "a fitted bias lifts Flash Diffusion to 95% of its gain or more")
def fitted():
    hosts = get("s34_fitted")["hosts"]
    kept = {h: r["arms"][f"{h}_bfit"]["gain_kept"]["share"] for h, r in hosts.items() if f"{h}_bfit" in r["arms"]}
    return verdict(kept["flash"] >= 0.95), ", ".join(f"{h} {pct(v)}" for h, v in kept.items()), {"fitted_bias_keeps": kept}


@rule("2.5", "on SDXL two constants are not worse than the full adapter by 0.1 points on at least three methods")
def sdxl():
    arms = get("s11_sdxl_quality")["arms"]
    low = {a[: -len("_const2")]: r["pick_minus_full"]["lo"] for a, r in arms.items() if a.endswith("_const2") and "pick_minus_full" in r}
    inside = {m: [h for h, v in low.items() if v > -m] for m in (0.1, 0.2)}
    return verdict(len(inside[0.1]) >= 3), f"margin 0.1: {len(inside[0.1])} of {len(low)} methods; margin 0.2: {len(inside[0.2])} ({', '.join(low)})", {"lower_end_of_two_constants_minus_full": low}


@rule("2.1", "primary PickScore on held-out captions, two constants within 0.1 points on four methods. CMMD, the original joint test and other scores are shown separately")
def heldout():
    outcome, detail, numbers, form = margin_rule("s45_heldout", "const2", seeds=True)
    short = {s: m["missing"] for s, m in get("s45_heldout").get("margins_other_scores", {}).items() if m.get("missing")}
    # The other two scores are read with their own margins and Holm's correction, as study 45 writes them; they do not enter the verdict.
    other = {s: {h: {k: f[f"{s}_minus_full"][k] for k in ("passes_holm", "within_margin")} for h, f in form.items() if "passes_holm" in f.get(f"{s}_minus_full", {})} for s in ("hps", "ir")}
    said = "".join(f"; {label} inside its margin after Holm: " + ", ".join(f"{h} {'yes' if v['passes_holm'] else 'no'}" for h, v in other[s].items()) + f" (without the correction on {sum(v['within_margin'] for v in other[s].values())} of {len(other[s])})" for s, label in (("hps", "HPS v2.1"), ("ir", "ImageReward")) if other[s])
    said += "".join(f"; no planned margin for {s}, missing {', '.join(m)}" for s, m in short.items())
    return outcome, detail + said, {**numbers, "other_scores": other, "margins_without": short}


def set_distance(methods: dict, form: dict) -> tuple:
    """The distance of a form's image set to the full adapter's, in distances between two seeds of the full adapter,
    on the methods that have a second seed: (state, words, the distances). "fails" where one is beyond 1.5,
    "incomplete" where a second seed or a distance is missing, "indeterminate" where the two seeds are not a positive
    distance apart (the estimator leaves the diagonal out and scatters around zero: such a number has no units to
    offer, and a negative one would turn a far set into a near one), "holds" otherwise."""
    far, missing, unusable = {}, [], {}
    for h in SEEDED:
        r, f = methods.get(h, {}), form.get(h, {})
        seeds = r.get("cmmd_between_two_seeds")
        if "cmmd_between_two_seeds" not in r or "cmmd_to_full" not in f:
            missing.append(h)
        elif not finite(seeds) or seeds <= 0 or not finite(f.get("cmmd_to_full")) or not finite(f.get("cmmd_to_full_in_seed_distances")):
            unusable[h] = seeds
        else:
            far[h] = f["cmmd_to_full_in_seed_distances"]
    words = [f"{h} {v:.1f} seed distances" for h, v in far.items()]
    words += [f"{h} has no usable CMMD ratio (seed estimate {v})" for h, v in unusable.items()]
    words += [f"no second seed or no distance for {h}" for h in missing]
    state = "fails" if any(v > 1.5 for v in far.values()) else "indeterminate" if unusable else "incomplete" if missing else "holds"
    return state, "; ".join(words), far


def margin_rule(name: str, key: str, seeds: bool) -> tuple:
    """A form of one of study 45's tables read as the main test reads: not worse than the full adapter by 0.1 PickScore
    points on at least four of the five methods. With `seeds`, retain the original joint reading separately. The rule
    holds only on a whole table: five methods and the captions of the run at scale. A table that falls short is
    "incomplete", unless two methods are already outside the margin, which no further row can mend.
    Returns the outcome, the words, the numbers and the form's rows."""
    d = get(name)
    methods = d["methods"]
    form = {h: methods[h]["forms"][key] for h in HOSTS if key in methods.get(h, {}).get("forms", {})}
    if not form:
        return "incomplete", f"no usable {key} rows", {"methods": [], "pickscore": "incomplete"}, {}
    inside = {m: [h for h, f in form.items() if f["pick_minus_full"][f"within_{m}"]] for m in ("0.1", "0.2")}
    outside = [h for h in form if h not in inside["0.1"]]
    problems = [f"no score of this form for {h}" for h in HOSTS if h not in form]
    if d.get("n_captions") != PLANNED[name]:
        problems.append(f"{d.get('n_captions')} captions, where the rule is read on {PLANNED[name]:,}")
    points = "fails" if len(outside) >= 2 else "incomplete" if problems else "holds"
    detail = f"margin 0.1: {len(inside['0.1'])} of {len(form)} methods; margin 0.2: {len(inside['0.2'])}"
    numbers = {"methods": list(form), "within": inside, "worse_by_0.1": outside, "pickscore": points, "seed_distances": {}}
    if seeds:
        state, words, far = set_distance(methods, form)
        joint = "fails" if "fails" in (points, state) else points if points != "holds" else state
        detail += f"; descriptive CMMD ({state} under the 1.5 rule) {words}; original joint test {joint}"
        numbers.update(seed_distances=far, set_distance=state, original_joint=joint)
    if problems:
        detail += "; " + "; ".join(problems)
    return points, detail, numbers, form


def bias_alone(name: str) -> tuple:
    """The bias of all ranks alone in one of study 45's tables, read as rule 2.1 reads the two constants: PickScore on four methods, and the set distance where two seeds were made."""
    outcome, detail, numbers, form = margin_rule(name, "b64", seeds=name == "s45_heldout")
    other = {s: {h: f[f"{s}_minus_full"]["passes_holm"] for h, f in form.items() if "passes_holm" in f.get(f"{s}_minus_full", {})} for s in ("hps", "ir")}
    detail += "".join(f"; {label} inside its margin after Holm on {sum(v.values())} of {len(v)}" for label, v in (("HPS v2.1", other["hps"]), ("ImageReward", other["ir"])) if v)
    return outcome, detail, {**numbers, "other_scores_pass": other}


def without_bias(name: str) -> tuple:
    """The adapter without its bias in one of study 45's tables, read as the plan's "Is the constant needed?": at most 25% of the gain, upper end at most 35%, on four methods."""
    d = get(name)
    methods = d["methods"]
    need = {h: methods[h]["forms"]["nc64"]["necessity"] for h in HOSTS if "necessity" in methods.get(h, {}).get("forms", {}).get("nc64", {})}
    if not need:
        raise KeyError("nc64")
    for h in need:
        if "not_read" not in need[h] and not settled_fit(methods[h]["forms"]["nc64"].get("s40_fit", {})):
            need[h] = {"not_read": "missing or unsettled S40 fit"}
    read = {h: v for h, v in need.items() if "not_read" not in v and usable(v) and finite(v.get("upper_end"))}
    acts = [h for h, v in read.items() if v["acts_as"]]
    problems = [f"no remainder scored for {h}" for h in HOSTS if h not in need]
    if d.get("n_captions") != PLANNED[name]:
        problems.append(f"{d.get('n_captions')} captions, where the rule is read on {PLANNED[name]:,}")
    detail = f"at most 25% with the upper end at most 35% on {len(acts)} of {len(need)} methods: " + ", ".join(f"{h} {pct(v['share'])} (up to {pct(v['upper_end'])})" for h, v in read.items())
    skipped = {h: v.get("not_read", "invalid gain or interval") for h, v in need.items() if h not in read}
    detail += "".join(f"; {h} skipped ({why})" for h, why in skipped.items())
    detail += "".join(f"; {x}" for x in problems)
    # Two read methods that keep too much decide against it on any table; it holds only on a whole one.
    outcome = "fails" if len(read) - len(acts) >= 2 else "incomplete" if problems else "indeterminate" if skipped else verdict(len(acts) >= 4)
    return outcome, detail, {"acts_as": acts, "share": {h: v["share"] for h, v in read.items()}, "upper_end": {h: v["upper_end"] for h, v in read.items()}, "not_read": list(skipped), "reasons": skipped}


@rule("2.1", "secondary PickScore on held-out captions, bias alone within 0.1 points on four methods. CMMD and the original joint test are shown separately")
def heldout_bias():
    return bias_alone("s45_heldout")


@rule("2.1, 1.1", "secondary: on the held-out captions the adapter without its bias keeps at most 25% of the gain, upper end at most 35%, on four methods")
def heldout_without_bias():
    return without_bias("s45_heldout")


@rule("2.1", "secondary: on the prompts that are not photo captions two constants are not worse than the full adapter by 0.1 points on four methods; worse on two or more limits the claim to photo prompts")
def nonphoto():
    outcome, detail, numbers, _ = margin_rule("s45_nonphoto", "const2", seeds=False)
    return outcome, detail + ("; worse by 0.1 on two or more methods: the claim is limited to photo prompts" if len(numbers["worse_by_0.1"]) >= 2 else ""), numbers


@rule("2.1", "secondary: on the prompts that are not photo captions the bias of all ranks alone is not worse by 0.1 points on four methods")
def nonphoto_bias():
    outcome, detail, numbers = bias_alone("s45_nonphoto")
    return outcome, detail + ("; it fails on two or more methods: the claim is limited to photo prompts" if len(numbers["worse_by_0.1"]) >= 2 else ""), numbers


@rule("2.1, 1.1", "secondary: on the prompts that are not photo captions the adapter without its bias keeps at most 25% of the gain, upper end at most 35%, on four methods")
def nonphoto_without_bias():
    return without_bias("s45_nonphoto")


@rule("2.1, 1.10", "reported: the trained free vector on captions and prompts that nothing was chosen on, against the base model at 4 DDIM steps and against Hyper-SD's full adapter")
def trained_vector():
    out = {}
    for name, label in (("s45_heldout", "held-out captions"), ("s45_nonphoto", "non-photo prompts")):
        try:
            out[label] = get(name)["trained"]["vec_full"]
        except (FileNotFoundError, KeyError):
            continue
    if not out:
        get("s45_heldout")["trained"]["vec_full"]  # raises what is the matter: no file, or a file without the arm
    span3 = lambda d: f"{d['mean']:+.2f} [{d['lo']:+.2f}, {d['hi']:+.2f}]"  # noqa: E731
    detail = "; ".join(f"{label}: gain {span3(t['gain_over_none_ddim'])}" + (f", minus Hyper-SD {span3(t['minus_hyper4_full'])}" if "minus_hyper4_full" in t else "") for label, t in out.items())
    return "reported", detail, out


@rule("0.4", "models trained for preference alone agree with the shared direction at the level of a style LoRA, 0.10 at most")
def preference():
    models = get("s48_weight_map")["models"]
    cos = {k: r["with"]["shared direction"]["out_cos_weighted"] for k, r in models.items()}
    return verdict(max(cos.values()) <= 0.10), ", ".join(f"{k} {v:.3f}" for k, v in cos.items()), {"with_shared_direction": cos}


@rule("1.7", "losses that have nothing to do with few steps stay at 0.15 or below with the shared direction")
def control_gradients():
    losses = get("s49_control_gradients")["losses"]
    cos = {k: r["pairs"]["shared"]["out_cos_weighted"] for k, r in losses.items()}
    controls = [cos[k] for k in ("denoise", "style") if k in cos]
    return verdict(bool(controls) and max(controls) <= 0.15), ", ".join(f"{losses[k]['name']} {v:.3f}" for k, v in cos.items()), {"with_shared_direction": cos}


@rule("2.2", "on SD3.5 Medium the constant keeps at least 90% for few-step LoRAs and at most 80% for a LoRA trained with a reward")
def sd35():
    from s8_other_models import SD35

    s = shares("s20_sd35_quality")
    family = {h: SD35["hosts"].get(h, {}).get("family", "") for h in s}
    few = {h: k for h, (g, k) in s.items() if family[h] == "few-step"}
    reward = {h: k for h, (g, k) in s.items() if family[h] == "reward"}
    ok = bool(few) and min(few.values()) >= 0.90 and bool(reward) and max(reward.values()) <= 0.80
    note = " (at 85% or more for the reward LoRA the plan turns the paper into a joint statement)" if reward and max(reward.values()) >= 0.85 else ""
    return verdict(ok), f"few-step: {', '.join(f'{h} {pct(v)}' for h, v in few.items()) or 'none'}; reward: {', '.join(f'{h} {pct(v)}' for h, v in reward.items()) or 'none'}{note} (from means; no interval)", {"few_step": few, "reward": reward, "gains": {h: g for h, (g, k) in s.items()}}


@rule("2.3", "a bias trained with the consistency loss is within 0.15 points of a LoRA trained the same way: the lower end of the 95% interval of bias minus LoRA above -0.15 for one of the two kinds of bias")
def consistency():
    d = get("s50_consistency_training")
    c, training = d["comparisons"], d.get("training", {})
    bias = {k: c[f"{k}_full_minus_lcdlora_full"] for k in ("lcdbias", "lcdbiast") if f"{k}_full_minus_lcdlora_full" in c}
    if not bias:
        raise KeyError("lcdbias_full_minus_lcdlora_full")
    ok = max(v["lo"] for v in bias.values()) > -0.15
    gaining = {k: c[f"{k}_full_minus_{k}_at1000"] for k in bias if f"{k}_full_minus_{k}_at1000" in c}  # still gaining between 1,000 updates and the end?
    rates = {v: (r["learning_rate"], bool(r.get("lr_at_end"))) for v, r in training.items() if r.get("lr_searched")}
    detail = ", ".join(f"{k} minus lcdlora {v['mean']:+.2f} [{v['lo']:+.2f}, {v['hi']:+.2f}]" for k, v in bias.items())
    detail += "".join(f"; {k} at the end minus at 1,000 updates {v['mean']:+.2f} [{v['lo']:+.2f}, {v['hi']:+.2f}]" for k, v in gaining.items())
    detail += "".join(f"; {v} rate {lr:g}" + (" (at an end of the search)" if end else "") for v, (lr, end) in rates.items())
    if not ok and any(v["lo"] > 0 for v in gaining.values()):
        detail += "; a bias was still gaining when training stopped"
    return verdict(ok), detail, {"bias_minus_lora": bias, "end_minus_1000_updates": gaining, "rates": {v: lr for v, (lr, _) in rates.items()}, "rates_at_end_of_search": [v for v, (_, end) in rates.items() if end]}


@rule("study 54", "the gain is not global colour, tone or sharpness: the base image given the adapter image's colour statistics and spectrum keeps at most 20% of the PickScore gain and the adapter's image given the base image's keeps at least 85%, each on four of five methods; the sham within 0.02 points of the base arm")
def tone_null():
    r = get("s54_tone_null")["rule"]
    numbers = {k: r[k] for k in ("sham_minus_none", "tonespec", "untone", "tonefix", "specfix", "fixed")}
    detail = f"tonespec keeps {span(r['tonespec'].values())}, untone {span(r['untone'].values())}, the larger fixed arm {span(r['fixed'].values())}; the sham is {max(abs(v) for v in r['sham_minus_none'].values()):.3f} points from the base arm at most ({r['captions']} captions)"
    if not r["complete"]:
        return "incomplete", f"{detail}; the rule is read on 1,000", numbers
    # "per image": tonespec keeps much, the fixed arms do not; "between": the null's row goes into the main table
    return (verdict(r["outcome"] == "holds") if r["outcome"] in ("holds", "fails") else r["outcome"]), detail, numbers


@rule("study 55 (a)", "outside the layers: every prompt-independent correction of the base model (the caption-averaged guidance difference or a fitted offset at the output, a fitted timestep, a moved start latent) gives under 30% of the adapter's gain over the base model on at least four of five methods; the rule fails with an arm at 50% or more on three methods or within 0.3 points of two adapters")
def guidance_time_outside():
    o = get("s55_guidance_time")["outside"]
    arms = {a: r for a, r in o["arms"].items() if a != "base_text"}
    if not arms:
        raise KeyError("a base_ arm with a score")
    share = {a: {h: v["share"] for h, v in r["of"].items()} for a, r in arms.items()}
    near = {a: [h for h, v in r["minus_full"].items() if v["mean"] >= -0.3] for a, r in arms.items()}
    below = {a: sum(v < 0.30 for v in s.values()) for a, s in share.items()}
    above = {a: sum(v >= 0.50 for v in s.values()) for a, s in share.items()}
    missing = [a for a in ("base_gcout3", "base_gcout5", "base_gcout7.5", "base_gcoutc5", "base_tmap", "base_tscale", "base_outfit", "base_leak") if a not in arms] + [h for h in ("lcm", "tcd", "pcm", "hyper4", "flash") if h not in o["full"]]
    best = max(share, key=lambda a: sum(share[a].values()) / len(share[a]))
    if any(above[a] >= 3 or len(near[a]) >= 2 for a in arms):
        outcome = "fails"
    elif missing:
        outcome = "incomplete"
    else:
        outcome = "holds" if all(below[a] >= 4 for a in arms) else "between"
    yard = o.get("yardstick", {}).get("g_to_4")
    detail = f"best arm {best}: " + ", ".join(f"{h} {pct(v)}" for h, v in share[best].items()) + f" of the adapter's gain; highest share of any arm {pct(max(max(s.values()) for s in share.values()))}" + (f"; study 28's g_to_4 vector, trained with the same loss: {span(v['share'] for v in yard['of'].values())}" if yard and yard["of"] else "") + (f"; not scored: {', '.join(missing)}" if missing else "") + f" ({o['captions']} captions)"
    return outcome, detail, {"best": best, "share": share, "within_0.3_of": near, "methods_below_30": below, "methods_at_50": above, "missing": missing}


@rule("study 55 (b)", "at the layers: the bias is the base model's caption-averaged guidance vector if the share of its energy along G is 0.5 or more and 3 times that of exchanged layers on four of five methods; it is not at 0.15 or below, or under twice the exchanged layers', on four of five; read only if study 28's guidance-only vector is 0.2 or more above its fewer-steps-only vector")
def guidance_time_layers():
    d = get("s55_guidance_time")
    s = d["read"]["subjects"]
    known = {k: s[k]["cos2_g"] for k in ("g_to_20", "u_to_4", "g_to_4") if k in s}
    apart = known["g_to_20"] - known["u_to_4"]
    hosts = {h: {"cos2_g": s[h]["cos2_g"], "null": s[h]["null"]["cos2_g"]} for h in ("lcm", "tcd", "pcm", "hyper4", "flash") if h in s}
    if len(hosts) < 4:
        raise KeyError("the reading of four of the five methods")
    yes = [h for h, r in hosts.items() if r["cos2_g"] >= 0.5 and r["cos2_g"] >= 3 * r["null"]]
    no = [h for h, r in hosts.items() if r["cos2_g"] <= 0.15 or r["cos2_g"] < 2 * r["null"]]
    parts = {h: {a: r["arms"][a]["gain_kept"]["share"] for a in ("projg", "residg")} for h, r in d.get("hosts", {}).items() if "projg" in r["arms"] and "residg" in r["arms"]}
    idle = [h for h, r in parts.items() if r["residg"] >= 0.90 and r["projg"] <= 0.30]
    outcome = "not usable" if apart < 0.2 else "guidance vector" if len(yes) >= 4 else "not the guidance vector" if len(no) >= 4 else "between"
    kept_by = lambda a: ", ".join(f"{h} {pct(r[a])}" for h, r in parts.items())  # noqa: E731
    detail = "share of the bias along G: " + ", ".join(f"{h} {r['cos2_g']:.2f} (exchanged layers {r['null']:.2f})" for h, r in hosts.items()) + "; known cases: " + ", ".join(f"{k} {v:.2f}" for k, v in known.items()) + (f"; images: the bias without that part keeps {kept_by('residg')} of the gain, the part alone {kept_by('projg')} (the part along G is not what works on {len(idle)} of {len(parts)})" if parts else "; no image of the two parts yet")
    return outcome, detail, {"hosts": hosts, "known": known, "guidance_only_minus_fewer_steps_only": apart, "at_0.5_and_3_nulls": yes, "at_0.15_or_under_2_nulls": no, "parts": parts, "part_along_g_idle": idle}


@rule("study 55 (c)", "at the output (reported): the cosine of the bias's change with its own caption's guidance direction minus that with the next caption's, and the size of prompted minus unprompted output under the bias against the base model's at the first step")
def guidance_time_output():
    out = {h: r["b64"] for h, r in get("s55_guidance_time")["read"]["output"].items()}
    if not out:
        raise KeyError("output")
    numbers = {h: {"own_minus_next": r["own_minus_next"], "cos_own_first_step": r["cos_own"][0], "prompt_effect_first_step": r["prompt_effect"][0]} for h, r in out.items()}
    detail = "the bias's change of the output, cosine with its caption's guidance minus the next caption's: " + ", ".join(f"{h} {r['own_minus_next']['mean']:+.2f} [{r['own_minus_next']['lo']:+.2f}, {r['own_minus_next']['hi']:+.2f}]" for h, r in numbers.items()) + "; prompted minus unprompted under the bias against the base model's at the first step: " + ", ".join(f"{h} {r['prompt_effect_first_step']:.2f}" for h, r in numbers.items())
    return "reported", detail, numbers


@rule("study 55 (text)", "a trained constant shift of the text embedding gives at most 30% of the gain of study 28's g_to_4 vector over the base model (a constant change of the conditioning does not do what a constant per layer does); at 70% or more the bias can be moved into the text input")
def guidance_time_text():
    t = get("s55_guidance_time")["text"]
    share = t["of_vector_gain"]
    outcome = "does not" if share["share"] <= 0.30 else "can be moved into the text" if share["share"] >= 0.70 else "between"
    return outcome, f"the trained shift of the text embedding gives {pct(share['share'])} [{pct(share['lo'])}, {pct(share['hi'])}] of the g_to_4 vector's gain over the base model; shift minus vector {t['minus_vector']['mean']:+.2f} [{t['minus_vector']['lo']:+.2f}, {t['minus_vector']['hi']:+.2f}] ({t['captions']} captions)", {"of_vector_gain": share, "minus_vector": t["minus_vector"], "captions": t["captions"]}


def _bias_geometry() -> dict:
    """Study 56's own reading of its rule, once the four methods have the four arms on 500 captions."""
    r = get("s56_bias_geometry")["rule"]
    if not r["complete"]:
        raise KeyError(f"the four arms of the four methods on {r['thresholds']['captions']} captions (the table has {len(r['hosts'])} methods on {r['captions']})")
    return r


@rule("study 56", "the part of a bias that lies in the span of the other methods' biases, at the bias's size, keeps at least 70% of the gain and the rest at most 35%; the adapter keeps at most 50% without that part and at least 80% without the rest; on three of four methods. It fails if the rest is within 15 points of the shared part, or the adapter without the rest is not above the adapter without the shared part, on three")
def bias_geometry():
    r = _bias_geometry()
    s = r["shares"]
    detail = "; ".join(f"{h}: shared part {pct(v['parx'])}, rest {pct(v['perpx'])}, without the shared part {pct(v['ncpar'])}, without the rest {pct(v['ncperp'])}" for h, v in s.items())
    detail += f". Works on {len(r['works_on'])} of {len(s)}; the rest within 15 points on {len(r['rest_close_on'])}; without the rest not above on {len(r['without_rest_not_above_on'])} ({r['captions']} captions)"
    return r["outcome"], detail, {"shares": s, "works_on": r["works_on"], "rest_close_on": r["rest_close_on"], "without_rest_not_above_on": r["without_rest_not_above_on"]}


@rule("study 56, controls", "a bias turned by 90 degrees, flipped, or replaced by a style LoRA's bias at its size keeps at most 10% of the gain on the four methods; over 25% on two of them, the direction is not what matters at that size")
def bias_geometry_controls():
    c = _bias_geometry()["controls"]
    if not c["complete"]:
        raise KeyError("the three controls on the four methods")
    worst = {a: max(v.values()) for a, v in c["shares"].items()}
    note = "; over 25% on two methods (" + ", ".join(f"{a}: {', '.join(v)}" for a, v in c["over"].items() if len(v) >= 2) + "): the direction is not what matters at that size" if c["direction_is_not_what_matters"] else ""
    return verdict(c["within"]), "at most " + ", ".join(f"{a} {pct(v)}" for a, v in worst.items()) + note, {"shares": c["shares"], "over_25": c["over"]}


@rule("study 56, reported", "the angle at which half of what the bias keeps is lost, read against the cosines between the methods' biases (+0.22 to +0.79); the first step's bias alone at 70% or more with the later steps' at 50% or less would make the bias mostly a first-step correction")
def bias_geometry_reported():
    r = _bias_geometry()
    half, steps = r["half_gain_angle"], r["first_step"]
    angles = ", ".join(f"{h} {'not by 90' if v is None else f'{v:.0f}'}" for h, v in half.items())
    detail = f"half is lost at (degrees) {angles or 'not run'}; the first step alone / the later steps alone: " + (", ".join(f"{h} {pct(v['first'])} / {pct(v['later'])}" for h, v in steps["shares"].items()) or "not run")
    detail += f"; mostly a first-step correction on {', '.join(steps['mostly_first_step_on']) or 'none'}"
    return "reported", detail, {"half_gain_angle": half, "first_step": steps}


@rule("study 57", "the adapter whose branch output in every layer and step is the other image's of a pair (another caption, another noise) keeps at least 90% of the gain on four of five methods; under 75% on two or more, 'independent of the prompt' holds only in the mean; between, reported beside the bias alone (b64c). The exchange 10 points or more below the move by half the map says the other image's layout does harm")
def resample():
    r = get("s57_resample")["rule"]
    if not r["complete"]:
        raise KeyError(f"the exchange on all five methods on {r['thresholds']['captions']} captions (the table has {len(r['swap'])} methods, at least {r['captions']} captions)")
    detail = "; ".join(f"{h}: exchanged {pct(v)}, moved {pct(r['roll'][h]) if h in r['roll'] else 'not run'}, without the prompt layers {pct(r['swapnp'][h]) if h in r['swapnp'] else 'not run'}, bias alone {pct(r['b64c'][h]) if h in r['b64c'] else 'not run'}" for h, v in r["swap"].items())
    detail += f". At least 90% on {len(r['at_least_holds'])}, under 75% on {len(r['below_fails'])}; 10 points or more below the move on {', '.join(r['swap_below_roll']) or 'none'} ({r['captions']} captions)"
    return r["outcome"], detail, {k: r[k] for k in ("swap", "roll", "swapnp", "b64c", "at_least_holds", "below_fails", "swap_below_roll")}


@rule("study 57, style LoRAs", "reported: the share of the consistent shift kept when a style LoRA's branch outputs are exchanged (on LCM-LoRA, 4 steps); specific to few-step adapters only if every style LoRA's share is at least 15 points below the lowest few-step share in the same measure")
def resample_styles():
    c = get("s57_resample")["contrast"]
    if c["specific"] is None:
        raise KeyError("the exchange's consistent shift for the style LoRAs and the few-step adapters")
    detail = f"style LoRAs {', '.join(f'{k} {pct(v)}' for k, v in c['style_swap_consistent'].items())}; few-step adapters {span(c['few_step_swap_consistent'].values())} (gain kept {span(c['few_step_swap_gain_kept'].values())}); specific: {'yes' if c['specific'] else 'no'}"
    return "reported", detail, {k: c[k] for k in ("style_swap_consistent", "few_step_swap_consistent", "few_step_swap_gain_kept", "specific")}


@rule("study 58", "the median pair of few-step adapters lies above the 95th percentile of the pairs of unrelated public LoRAs of SD 1.5 in top output directions and in signed bias cosine, and projecting out the pool's four most shared output directions keeps at least 80% of it on the layers that two or more pool files change; fails if the pairs of one kind of LoRA reach 0.29 at their 75th percentile")
def lora_pool():
    d = get("s58_lora_pool")["pool"]
    s, kept = d["summary"], d["projection"]["kept"]
    m_out, p_out = s["methods"]["out"]["median"], s["pool"]["all"]["out"]["p95"]
    m_bias, p_bias = s["methods"]["bias"]["median"], s["pool"]["all"]["bias"]["p95"]
    p75 = {k: s["pool"][k]["out"]["p75"] for k in ("style", "subject", "concept") if k in s["pool"] and s["pool"][k]["out"]["n"]}
    fails = any(v >= 0.29 for v in p75.values())
    holds = m_out > p_out and m_bias > p_bias and kept >= 0.8
    outcome = "fails" if fails else ("holds" if holds else "open")
    detail = f"methods' median pair {m_out:.3f} against the pool's 95th percentile {p_out:.3f}; biases {m_bias:+.3f} against {p_bias:+.3f}; the projection keeps {pct(kept)}; 75th percentile per kind " + ", ".join(f"{k} {v:.3f}" for k, v in p75.items()) + f" ({s['pool']['all']['out']['n']} pool pairs)"
    return outcome, detail, {"methods_out_median": m_out, "pool_out_p95": p_out, "methods_bias_median": m_bias, "pool_bias_p95": p_bias, "projection_kept": kept, "kind_out_p75": p75}


@rule("study 58, groups", "a new few-step group agrees with study 8's groups of its base model: each of its pairs at 0.10 or more and at three times its mismatched-layer control")
def lora_groups():
    g = get("s58_lora_pool")["groups"]
    new = {k: v for base in g.values() for k, v in base.get("new", {}).items() if v.get("read") and v.get("compared")}
    if not new:
        raise KeyError("no new few-step file was read and compared")
    ext = {k: v["extends"] for k, v in new.items()}
    low = {k: v["min_out"] for k, v in new.items()}
    return verdict(all(ext.values())), ", ".join(f"{k} {'extends' if ext[k] else 'does not extend'} (lowest pair {'none' if low[k] is None else f'{low[k]:.3f}'})" for k in new), {"extends": ext, "lowest_pair": low}


@rule("study 58, WaDi", "WaDi's statistics of the five few-step adapters (reported); 'direction, not norm' if the direction change is 5 or more times the norm change on all five")
def lora_wadi():
    h = get("s58_lora_pool")["wadi"]["hosts"]
    five = {k: h[k]["ratio"] for k in ("lcm", "tcd", "pcm", "hyper4", "flash")}
    ok = min(five.values()) >= 5.0
    top = {k: h[k]["residual_top_energy"] for k in five}
    return "reported", "direction over norm change " + ", ".join(f"{k} {v:.1f}" for k, v in five.items()) + ("; direction, not norm" if ok else "; not on all five") + f"; the residual's top 30% of singular values hold {span(top.values())} of its energy", {"ratios": five, "direction_not_norm": ok, "residual_top_energy": top}


@rule("study 59a", "in DINOv2's embedding the bias alone is at most 0.5 seed-to-seed distances from the full adapter's image on four of five methods (at 1.0 or more on four: the same score, not the same images; between: reported)")
def readings_images():
    bias = get("s59_readings")["bias"]
    ratio = {h: r["dino"]["ratio"]["ratio"] for h, r in bias.items() if "dino" in r}
    if not ratio:
        raise KeyError("no DINOv2 embedding of the bias alone with both seeds of the full adapter")
    clip = {h: r["emb"]["ratio"]["ratio"] for h, r in bias.items() if "emb" in r}
    random = {f"{h}_{name}": v["dino"]["ratio"] for h, r in bias.items() for name, v in r.get("null", {}).items() if "dino" in v}
    inside, outside = [h for h, v in ratio.items() if v <= 0.5], [h for h, v in ratio.items() if v >= 1.0]
    two = lambda x: f"{x:.2f}"  # noqa: E731
    detail = f"the bias alone at {span(ratio.values(), two)} of the seed-to-seed distance ({len(ratio)} methods read: {len(inside)} at 0.5 or less, {len(outside)} at 1.0 or more)"
    detail += (f"; in CLIP's embedding {span(clip.values(), two)}" if clip else "") + (f"; a random constant of the same size {span(random.values(), two)}" if random else "")
    return verdict(True) if len(inside) >= 4 else verdict(False) if len(outside) >= 4 else "reported", detail, {"dino": ratio, "clip": clip, "random_constant": random, "inside": inside, "outside": outside}


@rule("study 59b", "the bias alone is within 0.02 of the full adapter in mean luminance (0 to 1) and within 10% of it in high-frequency share, on four of five methods")
def readings_look():
    bias = get("s59_readings")["bias"]
    look = {h: r["look"] for h, r in bias.items() if "high_frequency_ratio" in r.get("look", {})}
    if not look:
        raise KeyError("no brightness and high-frequency share of the bias alone and the full adapter")
    light, fine = {h: r["brightness_minus_full"]["mean"] for h, r in look.items()}, {h: r["high_frequency_ratio"] for h, r in look.items()}
    inside = [h for h in look if abs(light[h]) <= 0.02 and abs(fine[h] - 1) <= 0.10]
    # Five methods are asked for: with two outside, four of five cannot be reached; with fewer read and fewer outside, nothing is decided yet.
    outcome = verdict(True) if len(inside) >= 4 else verdict(False) if len(look) - len(inside) >= 2 else "reported"
    detail = f"mean luminance minus the full adapter's {span(light.values(), lambda x: f'{x:+.3f}')}; high-frequency share {span(fine.values(), lambda x: f'{x:.2f}')} times the full adapter's ({len(inside)} of {len(look)} methods read are inside both)"
    return outcome, detail, {"brightness_minus_full": light, "high_frequency_ratio": fine, "inside": inside}


# The section "Added on 13 December 2026" of the analysis plan: three optional studies.
@rule("study 60", "a fully fine-tuned 4-step SDXL student (SDXL-Lightning, DMD2) acts as its mean shift if the mean shifts alone on the base weights keep at least 85% of its PickScore gain over the 4-step base model (lower end at least 75%), the student without them at most 25% (upper end at most 35%) and the shifts in random directions at most 10%, on both students; the shifts under 50% or the student without them over 50% on both: a property of the LoRA; otherwise a difference of degree, reported beside the LoRA twins")
def full_students():
    d = get("s60_full_students")
    rows, fits = d["students"], d["fit"]
    numbers, readings = {}, {}
    for k in ("lightningunet", "dmd2unet"):
        s, f = rows[k], fits[k]
        if f["read_from"] != READ_FROM or not f["moved_per_round"]:
            raise ValueError(f"{k}: mean shifts read from {f['read_from']}, {len(f['moved_per_round'])} rounds")
        g = {a: s["arms"][a]["gain_kept"] for a in ("bias", "rest", "rand")}
        twin = {v: r["gain_kept"]["share"] for v, r in s.get("twin", {}).get("arms", {}).items()}
        numbers[k] = {"bias": g["bias"]["share"], "bias_lo": g["bias"]["lo"], "rest": g["rest"]["share"], "rest_hi": g["rest"]["hi"], "rand": g["rand"]["share"], "gain": s["gain"], "moved_in_the_last_round": f["moved_per_round"][-1], "captions": s["captions"], "twin": twin}
        if f["moved_per_round"][-1] >= SETTLED or s["gain"]["lo"] <= 0:
            readings[k] = "not read"
        elif g["bias"]["share"] >= 0.85 and g["bias"]["lo"] >= 0.75 and g["rest"]["share"] <= 0.25 and g["rest"]["hi"] <= 0.35 and g["rand"]["share"] <= 0.10:
            readings[k] = "mean shift"
        elif g["bias"]["share"] < 0.5 or g["rest"]["share"] > 0.5:
            readings[k] = "LoRA property"
        else:
            readings[k] = "degree"
    values = set(readings.values())
    outcome = "not read" if "not read" in values else verdict(True) if values == {"mean shift"} else verdict(False) if values == {"LoRA property"} else "reported"
    said = {"holds": "the claim is written for step distillation", "fails": "a property of the LoRA: 'LoRAs' stays in the title", "reported": "a difference of degree", "not read": "a remainder's mean had not settled or a student's gain was not above zero"}[outcome]
    detail = "; ".join(f"{k}: shifts alone {pct(v['bias'])} (from {pct(v['bias_lo'])}), without them {pct(v['rest'])} (up to {pct(v['rest_hi'])}), random directions {pct(v['rand'])}, {readings[k]}" + (f" (LoRA twin: bias {pct(v['twin']['b64'])}, without it {pct(v['twin']['nc64'])})" if {"b64", "nc64"} <= set(v["twin"]) else "") for k, v in numbers.items())
    return outcome, f"{detail} ({min(v['captions'] for v in numbers.values())} captions): {said}", {"readings": readings, "students": numbers}


@rule("study 61", "the split is calibrated if, for rank-64 LoRAs distilled from teachers with a planted constant (a: LCM-LoRA's bias; b: a constant of its size per layer and step, turned by 90 degrees), the student's bias has a signed cosine of at least 0.9 with the planted vector (as one vector), explains at least 90% of the student's change at the output (study 26's measure) and the student holds at least 93% of its energy in its top direction, and for a teacher whose change has no mean (c: LCM-LoRA at 3 times its strength without its mean per image) the bias explains at most 25%. c at 80% or more in its top direction with a bias that explains over 50%: the split over-reports, and c's share is the floor beside every bias share. c is dropped if its teacher's change at the output is under a tenth of a's")
def planted_teacher():
    r = get("s61_planted")["rule"]
    if not r["complete"]:
        raise KeyError(f"the three planted cases trained and read (read: {', '.join(r['cases']) or 'none'})")
    c = r["cases"]
    learnt = ", ".join(f"{k} {pct(v['learned'])}" for k, v in c.items())
    detail = "; ".join(f"{k}: cosine with the planted vector {c[k]['cos']:+.2f}, bias explains {pct(c[k]['explained'])}, top direction {pct(c[k]['top'])}" for k in ("a", "b"))
    detail += f"; c: bias explains {pct(c['c']['explained'])}, top direction {pct(c['c']['top'])}, its teacher's change {r['c_loss_against_a']:.2f} of a's" + (" (dropped)" if r["c_dropped"] else "")
    detail += f"; the students learnt {learnt} of their teacher's change ({c['a']['captions']} captions)"
    outcome = {"calibrated": verdict(True), "not calibrated": verdict(False)}.get(r["outcome"], r["outcome"])
    return outcome, detail, {"cases": c, "outcome": r["outcome"], "floor": r["floor"], "c_dropped": r["c_dropped"], "over_reports": r["over_reports"]}


@rule("study 62", "on DreamShaper 8 and on Counterfeit V2.5 the base model's bias (study 40's b64c, read from COCO items 10,000 to 10,063) keeps at least 85% of the adapter's gain on that model, and its difference to the full adapter is at most 0.2 points below the same difference on the base model, on four of five methods on both models; under 70% on two or more methods of a model on which the bias read again on that model keeps at least 85% says the bias belongs to the checkpoint")
def bias_transfer():
    r = get("s62_bias_transfer")["rule"]
    if not r["complete"]:
        raise KeyError(f"both fine-tunes, the five methods' three arms and study 40's side on {r['thresholds']['captions']} captions")
    parts = []
    for model, v in r["models"].items():
        worse = v["worse_than_on_the_base_model"]
        parts.append(f"{model} ({v['captions']} captions): the base model's bias keeps {span(v['b64'].values())}, the bias read on {model} {span(v['b64ft'].values())}, the adapter without the bias {span(v['nc64on'].values())}; "
                     f"further below the full adapter than on the base model by {span(worse.values(), lambda x: f'{x:+.2f}')} points; carries over on {len(v['carries_over'])} of {len(v['b64'])} ({', '.join(v['carries_over']) or 'none'}); the checkpoint's on {', '.join(v['checkpoint']) or 'none'}")
    numbers = {model: {k: v[k] for k in ("b64", "b64ft", "nc64on", "worse_than_on_the_base_model", "carries_over", "checkpoint")} for model, v in r["models"].items()}
    return r["outcome"], "; ".join(parts), numbers


def ran(r: dict | None) -> bool:
    return r is not None and r["outcome"] != "not run"


def job(r: dict | None, stem: str) -> str:
    """The missing file of a rule that is not run, and the job that would write it."""
    stem = (r or {}).get("missing") or stem
    return f"{stem}.json, job {JOBS.get(stem, 'outside the queue')}"


def state(value: bool | None) -> str:
    return "undetermined" if value is None else "set" if value else "not set"


def guidance_flag(rules: dict) -> dict:
    """'Mostly guidance': rule 1.4's guidance-only bias gives 70% or more of the gain at 4 steps, or,
    where a setting of rule 1.3 counts, two constants keep less than 70% there."""
    f, g, o = rules.get("factorial"), rules.get("guidance_outside"), rules.get("guidance_time_outside")
    why, jobs, numbers, seen, open_ = [], [], {}, False, False
    if decided(f) is not None:
        numbers["guidance_only_share"] = s = f["numbers"]["guidance_only_share"]
        seen |= s >= 0.70
        why.append(f"rule 1.4: the guidance-only bias gives {pct(s)} of the trained g_to_4 gain")
    else:
        open_ = True
        jobs.append(job(f, "s28_factorial"))
        why.append("rule 1.4 has no complete factorial comparison")
    if decided(g) is not None and g["numbers"].get("two_constants"):
        numbers["two_constants"] = kept = {k: v["share"] for k, v in g["numbers"]["two_constants"].items()}
        low = [k for k, v in kept.items() if v < 0.70]
        seen |= bool(low)
        why.append("rule 1.3: two constants keep " + ", ".join(f"{k} {pct(v)}" for k, v in kept.items()) + (f" (under 70%: {', '.join(low)})" if low else ""))
    else:
        open_ = True
        jobs.append(job(g, "s44_guidance_outside"))
        why.append("rule 1.3 has no eligible setting" if g and g["outcome"] == "no setting counts" else "rule 1.3 lacks a complete comparison")
    if ran(o) and o["numbers"].get("share"):
        best = o["numbers"]["best"]
        numbers["study55_best_outside"] = {"arm": best, "share": o["numbers"]["share"][best]}
        why.append(f"beside it, not deciding: study 55 (a) {o['outcome']}, its best arm {best} gives {span(o['numbers']['share'][best].values())} of the gain")
    return {"state": state(True if seen else None if open_ else False), "why": "; ".join(why), "numbers": numbers, "jobs": jobs}


@rule("1.5", "consistent CLIP shift left in each family on the same unguided four-step DDIM captions")
def matched_specificity():
    from s24_matched import CONTROL, PROTOCOL

    data = get("s24_matched")
    protocol = data.get("manifest", {}).get("extra", {}).get("protocol")
    if protocol != PROTOCOL or data.get("n_captions") != PROTOCOL["captions"]:
        return "incomplete", "need the common DDIM protocol on 200 captions", {}
    rows = data.get("rows", {})
    names = [*HOSTS, *(name for group in CONTROL.values() for name in group)]
    shares = {}
    for name in names:
        row = rows.get(name, {})
        g, moved = row.get("consistent_shift_kept"), row.get("moved_per_round")
        if (usable(g) and finite(g.get("gain_in_standard_errors")) and moved and
                all(finite(v) and v >= 0 for v in moved) and moved[-1] < SETTLED):
            shares[name] = g["share"]
    missing = [name for name in names if name not in shares]
    if missing:
        return "incomplete", "missing or unreliable matched shifts for " + ", ".join(missing), {"unavailable": missing}
    few = {h: shares[h] for h in HOSTS}
    families = {family: {name: shares[name] for name in group} for family, group in CONTROL.items()}
    where = apart(few, families)
    detail = f"accelerators {span(few.values())}, " + ", ".join(f"{k} {span(v.values())} ({where[k]})" for k, v in families.items())
    return verdict(all(v == "apart" for v in where.values())), detail, {"few_step": few, "families": families, "where": where}


def specificity_flag(rules: dict) -> dict:
    """Only compare rows sharing a metric, caption set, calibration, sampler, steps and guidance."""
    sp = rules.get("matched_specificity")
    if not sp or sp.get("outcome") not in ("holds", "fails"):
        return {"state": "undetermined", "why": "no complete matched S24 CLIP panel", "numbers": {}, "jobs": ["s24_matched.py after S48 and S51"]}
    return {"state": state(sp["outcome"] == "fails"), "why": sp["detail"], "numbers": sp["numbers"], "jobs": []}


def solver_flag(rules: dict) -> dict:
    """'A guided solver catches up': the smaller lead at 8 network evaluations over studies 23 and 53
    is below 0.2 points on two or more methods."""
    s, b = rules.get("solvers"), rules.get("base_samplers")
    if not ran(s):
        return {"state": "undetermined", "why": "rule 0.9b is not run", "numbers": {}, "jobs": [job(s, "s23_solvers")]}
    lead = s["numbers"]["lead_at_8"]
    near = [h for h, v in lead.items() if v < 0.2]
    why = f"the smaller lead at 8 evaluations ({'studies 23 and 53' if '53' in s['numbers']['studies'] else 'study 23'}) " + ", ".join(f"{h} {v:+.2f}" for h, v in lead.items()) + f"; below 0.2 on {len(near)} methods" + (f"; beside it, rule 1.2 (study 53) {b['outcome']}" if ran(b) else "")
    if len(near) >= 2:
        return {"state": "set", "why": why, "numbers": {"lead_at_8": lead, "below_0.2": near}, "jobs": []}
    # Study 53 can only lower a lead, so without it the flag is open, not cleared.
    if "53" not in s["numbers"]["studies"]:
        return {"state": "undetermined", "why": why + "; study 53 is not run", "numbers": {"lead_at_8": lead, "below_0.2": near}, "jobs": [job(None, "s53_base_samplers")]}
    return {"state": "not set", "why": why, "numbers": {"lead_at_8": lead, "below_0.2": near}, "jobs": []}


BANDS = ("act as", "the main route", "only suffices")
WORDS = {4: "four", 5: "five"}


def band(share: float, hi: float) -> int:
    """The row of the plan's table "Is the constant needed?" that a share and its upper end fall in."""
    return 0 if share <= 0.25 and hi <= 0.35 else 1 if share <= 0.50 else 2


def verb(rules: dict) -> dict:
    """The verb, read on rule 0.9a's remainders as the main test reads, on four of five methods:
    each method gets the band its share and its upper end reach together, and the verb is the band
    that at least four methods reach. A method in a weaker band is named as the exception; a
    control over 10% leaves the verb undetermined."""
    n = rules.get("necessity")
    if decided(n) is None:
        return {"verb": "undetermined", "why": "rule 0.9a lacks a complete comparison", "exceptions": [], "numbers": {}, "jobs": [job(n, "s40_caption_means")]}
    kept, controls = n["numbers"].get("without_bias", {}), n["numbers"].get("controls", {})
    if len(controls) != 3 * len(HOSTS):
        return {"verb": "undetermined", "why": "missing or unusable controls", "exceptions": [], "numbers": {}, "jobs": [job(n, "s22_necessity")]}
    over = {k: v for k, v in controls.items() if v > 0.10}
    if over:
        return {"verb": "undetermined (controls)", "why": "controls over 10%: " + ", ".join(f"{k} {pct(v)}" for k, v in over.items()), "exceptions": [], "numbers": {"controls_over_10": over}, "jobs": []}
    if len(kept) < 4:
        return {"verb": "undetermined", "why": f"rule 0.9a reads {len(kept)} methods ({n['outcome']}); four are needed", "exceptions": [], "numbers": {}, "jobs": [job(n, "s40_caption_means")]}
    # A method's share and upper end are read together, so that two methods each out on one of the
    # two numbers cannot leave the verb with only three methods in its band. The fourth best band,
    # whether four or five methods were read.
    bands = {h: band(v["share"], v["hi"]) for h, v in kept.items()}
    k = sorted(bands.values())[3]
    inside = [h for h, b in bands.items() if b <= k]
    weaker = {h: BANDS[b] for h, b in bands.items() if b > k}
    share, hi = max(kept[h]["share"] for h in inside), max(kept[h]["hi"] for h in inside)
    why = f"{WORDS.get(len(inside), len(inside))} of {WORDS.get(len(kept), len(kept))} methods reach it, the share at most {pct(share)} and the upper end at most {pct(hi)}" + ("; controls " + ("not run" if not controls else f"at most {pct(max(controls.values()))}"))
    why += "".join(f"; {k}.json is a pilot of {v:,} captions" for k, v in n.get("pilot", {}).items())
    why += "".join(f"; the exception: {h} ({pct(kept[h]['share'])}, up to {pct(kept[h]['hi'])}: {w})" for h, w in weaker.items())
    return {"verb": BANDS[k], "why": why, "exceptions": list(weaker), "numbers": {"share": share, "upper_end": hi, "by_method": {h: BANDS[band(v["share"], v["hi"])] for h, v in kept.items()}}, "jobs": []}


def are(rules: dict, flags: dict, said: dict) -> dict:
    """Whether the stronger 'are' is allowed: the verb is 'act as', rule 0.7 holds, and neither the
    guidance flag nor the specificity flag is set."""
    fid = rules.get("fidelity")
    flag = lambda k: None if flags[k]["state"] == "undetermined" else flags[k]["state"] == "not set"  # noqa: E731
    conditions = {"the verb is 'act as'": None if said["verb"].startswith("undetermined") else said["verb"] == "act as", "rule 0.7 holds": decided(fid), "not mostly guidance": flag("mostly guidance"), "specific": flag("not specific")}
    allowed = "no" if False in conditions.values() else "undetermined" if None in conditions.values() else "yes"
    return {"allowed": allowed, "conditions": {k: "undetermined" if v is None else "yes" if v else "no" for k, v in conditions.items()}}


def guidance(rules: dict, flags: dict) -> dict:
    """The plan's "Guidance or fewer steps?": 'mostly guidance' as the flag; 'small' when fewer steps
    alone gain at least 0.6 points at fixed guidance and two constants keep at least 90% where a
    setting of study 44 counts; 'mixed' otherwise."""
    f, g, flag = rules.get("factorial"), rules.get("guidance_outside"), flags["mostly guidance"]
    if flag["state"] != "not set":
        return {"reading": "mostly guidance" if flag["state"] == "set" else "undetermined", "why": flag["why"], "numbers": flag["numbers"]}
    steps = f["numbers"]["fewer_steps"]
    fewer = len(steps) == 2 and min(steps.values()) >= 0.6
    kept = {k: v["share"] for k, v in g["numbers"].get("two_constants", {}).items()}
    outside = bool(kept) and min(kept.values()) >= 0.90
    why = "fewer steps alone gains " + (", ".join(f"{k} {v:+.2f}" for k, v in steps.items()) or "nothing read") + "; " + ("two constants keep " + ", ".join(f"{k} {pct(v)}" for k, v in kept.items()) if kept else "no setting of study 44 counts, so its part of 'small' has nothing to be read on") + f"; the guidance-only bias gives {pct(f['numbers']['guidance_only_share'])} of the trained g_to_4 gain"
    return {"reading": "small" if fewer and outside else "mixed", "why": why, "numbers": {"fewer_steps": steps, "two_constants": kept, "guidance_only_share": f["numbers"]["guidance_only_share"]}}


def framing(rules: dict, flags: dict, said: dict, allowed: dict, reading: dict) -> list:
    """The rows of the paper plan's table 'Sonuca göre çerçeve', each with its condition read from the
    rules' numbers: met, not met or undetermined; a row whose condition the files cannot give is
    'decided by hand'."""
    r = rules.get
    rows = []

    def row(name: str, paper: str, met: bool | None, why: str, numbers: dict | None = None, jobs: list | None = None) -> None:
        rows.append({"row": name, "paper": paper, "state": "undetermined" if met is None else "met" if met else "not met", "why": why, "numbers": numbers or {}, "jobs": jobs or []})

    h, dev = r("heldout"), r("margins")
    row("default: sufficiency holds", "'A bias per layer suffices: what few-step distillation LoRAs have in common' (LoRAs, not adapters: full fine-tunes and the one-step adapter are out of scope)", decided(h), f"rule 2.1 {h['outcome'] if h else 'not run'}" + (f"; the development reading, rule 0.1, {dev['outcome']}" if ran(dev) else ""), jobs=[] if ran(h) else [job(h, "s45_heldout")])
    row("necessity holds too", "the verb becomes 'act as'; if the output, guidance and specificity conditions also hold, 'Few-step LoRAs are biases in disguise'", None if said["verb"].startswith("undetermined") else said["verb"] == "act as", f"verb {said['verb']}; 'are' {allowed['allowed']}", {"verb": said["verb"], "are": allowed["allowed"]}, said["jobs"])
    row("the guidance ratio is mixed", "Report transfer from 20 to four steps and the gains at fixed guidance separately. A transfer ratio cannot identify the causes of a public adapter's gain.", None if reading["reading"] == "undetermined" else reading["reading"] == "mixed", f"guidance reading {reading['reading']}: {reading['why']}", reading["numbers"])
    for flag, name, paper in (("mostly guidance", "guidance control meets the plan threshold", "Describe the guidance control and its denominator. Check the matched S28 interactions before interpreting the mechanism."), ("a guided solver catches up", "a guided solver comes within 0.2 points at 8 network evaluations", "Report the measured gap at 8 evaluations and the separate 4-evaluation reference. Timing needs its own measurement."), ("not specific", "families overlap or reverse order", "Report the matched CLIP ranges on ordinary captions and avoid a family-specific claim.")):
        f = flags[flag]
        row(name, paper, None if f["state"] == "undetermined" else f["state"] == "set", f"flag '{flag}' {f['state']}: {f['why']}", f["numbers"], f["jobs"])
    ge, ge_b, np_, np_b = r("geneval"), r("geneval_bias"), r("nonphoto"), r("nonphoto_bias")
    comparisons = {"GenEval, constants": ge, "non-photo prompts, two constants": np_, "GenEval, the bias alone": ge_b, "non-photo prompts, the bias alone": np_b}
    loss = {k: None if decided(v) is None else v["outcome"] == "fails" for k, v in comparisons.items()}
    met = True if any(loss.values()) else None if None in loss.values() else False
    jobs = [job(x, s) for x, s in ((ge, "s47_geneval"), (ge_b, "s47_geneval"), (np_, "s45_nonphoto"), (np_b, "s45_nonphoto")) if decided(x) is None]
    row("a margin missed on GenEval or non-photo prompts", "Limit the claim to quality on photo prompts and report the differences and intervals.", met, "; ".join(f"{k}: {'undetermined' if v is None else 'margin missed' if v else 'within margin'}" for k, v in loss.items()), {"loss": loss}, list(dict.fromkeys(jobs)))
    sd = r("sd35")
    reward = sd["numbers"].get("reward", {}) if ran(sd) else {}
    row("LoRAs trained with a reward reduce the same way", "a joint statement with arXiv 2611.26627; what is new is the agreement across methods and the necessity", max(reward.values()) >= 0.85 if reward else None, "rule 2.2: the reward LoRA's constant keeps " + (", ".join(f"{k} {pct(v)}" for k, v in reward.items()) if reward else "not read"), {"reward": reward}, [] if reward else [job(sd, "s20_sd35_quality")])
    row("SD3.5 Medium does not run or does not hold", "UNet models and SD3 Medium; the contrast with reward training is written as one between papers", sd["outcome"] != "holds" if sd else True, f"rule 2.2 {sd['outcome'] if sd else 'not run'}" + ("" if ran(sd) else f" ({job(sd, 's20_sd35_quality')}): met while it is not run"), {})
    # The section "Added on 13 December 2026": a row for each optional study whose rule says what the paper then writes.
    fs, pt, bt = r("full_students"), r("planted_teacher"), r("bias_transfer")
    read = ran(fs) and fs["outcome"] != "not read"
    row("full few-step students are their mean shift too", "the claim is written for few-step distillation, not only for LoRAs, and 'LoRAs' can leave the title; where it is a property of the LoRA, 'LoRAs' stays, with study 60's number", fs["outcome"] == "holds" if read else None, f"study 60 {fs['outcome'] if fs else 'not run'}" + (f": {fs['detail']}" if ran(fs) else ""), fs["numbers"] if ran(fs) else {}, [] if ran(fs) else [job(fs, "s60_full_students")])
    floor = None if not ran(pt) or pt["numbers"]["c_dropped"] else pt["numbers"]["over_reports"]
    row("the split finds a bias where the teacher's change has no mean", "the share that c's student gives its bias is stated as a floor beside every bias share", floor, f"study 61 {pt['outcome'] if pt else 'not run'}" + (f": {pt['detail']}" if ran(pt) else ""), {"floor": pt["numbers"]["floor"], "c_dropped": pt["numbers"]["c_dropped"]} if ran(pt) else {}, [] if ran(pt) else [job(pt, "s61_planted")])
    row("the bias belongs to the checkpoint", "the bias is read again on each fine-tuned checkpoint; carrying over to fine-tunes is said of the adapter, not of its bias", bt["outcome"] == "belongs to the checkpoint" if ran(bt) else None, f"study 62 {bt['outcome'] if bt else 'not run'}" + (f": {bt['detail']}" if ran(bt) else ""), bt["numbers"] if ran(bt) else {}, [] if ran(bt) else [job(bt, "s62_bias_transfer")])
    return rows


def flags_of(rules: dict) -> dict:
    return {"mostly guidance": guidance_flag(rules), "not specific": specificity_flag(rules), "a guided solver catches up": solver_flag(rules)}


def venue(flags: dict) -> str:
    states = [f["state"] for f in flags.values()]
    return "workshop and a later venue" if states.count("set") >= 2 else "the main track is not excluded by the plan" if "undetermined" not in states else "undetermined"


def sizes() -> dict:
    """Numbers per form for each method, from the factor files load_factors cached (u, s, vh per
    layer): the LoRA as stored (rank times rows plus columns), its top direction, the bias per step
    (two means in the layers that read the prompt), one constant per layer, two constants (two in
    the layers that read the prompt). A method without a cached file is left out."""
    import torch  # here: only the size table needs it, and only where factor files are cached

    out = {}
    for h in HOSTS:
        p = FACTORS / f"factors_{h}.pt"
        if not p.exists():
            continue
        try:
            f = torch.load(p, map_location="cpu", weights_only=True)
        except Exception as e:  # noqa: BLE001  a cache cut short by a killed process leaves only its row out
            print(f"  {p.name} is not read ({type(e).__name__}: {e}); its row is left out of the size table", flush=True)
            continue
        rows = sum(u.shape[0] for u, s, vh in f.values())
        prompt = sum(u.shape[0] for n, (u, s, vh) in f.items() if n.endswith(("attn2.to_k", "attn2.to_v")))
        out[h] = {"layers": len(f), "rank": max(len(s) for u, s, vh in f.values()), "lora": sum(len(s) * (u.shape[0] + vh.shape[1]) for u, s, vh in f.values()), "top_direction": sum(u.shape[0] + vh.shape[1] for u, s, vh in f.values()), "bias_per_step": STEPS * (rows + prompt), "one_constant": rows, "two_constants": rows + prompt}
    return out


def say(rules: dict, flags: dict, said: dict, allowed: dict, reading: dict, rows: list, table: dict, where: str) -> None:
    print("\nWhat the outcomes decide (the analysis plan's section of that name):", flush=True)
    for name, f in flags.items():
        print(f"  {name:28s} {f['state'].upper():13s} {f['why']}" + (f" [missing: {'; '.join(f['jobs'])}]" if f["jobs"] else ""), flush=True)
    print(f"  venue: {where}", flush=True)
    print(f"\nGuidance or fewer steps: {reading['reading']} ({reading['why']})", flush=True)
    print(f"Verb: {said['verb']} ({said['why']})" + (f" [missing: {'; '.join(said['jobs'])}]" if said["jobs"] else ""), flush=True)
    print(f"'are' allowed: {allowed['allowed']} (" + ", ".join(f"{k}: {v}" for k, v in allowed["conditions"].items()) + ")", flush=True)
    print("\nRows of the paper plan's table 'Sonuca göre çerçeve':", flush=True)
    for x in rows:
        print(f"  {x['state'].upper():15s} {x['row']}: {x['paper']}\n{'':18s}{x['why']}" + (f" [missing: {'; '.join(x['jobs'])}]" if x["jobs"] else ""), flush=True)
    if table:
        print("\nSizes (numbers per form, from the cached factor files):", flush=True)
        print(f"  {'method':8s} {'layers':>6s} {'rank':>5s} {'LoRA':>12s} {'top direction':>14s} {'bias per step':>14s} {'one constant':>13s} {'two constants':>14s}", flush=True)
        for h, s in table.items():
            print(f"  {h:8s} {s['layers']:6d} {s['rank']:5d} {s['lora']:12,d} {s['top_direction']:14,d} {s['bias_per_step']:14,d} {s['one_constant']:13,d} {s['two_constants']:14,d}", flush=True)
    print("\nThis script prints what the rules give; the plan's decision is taken by the author and the advisor on the day, not by this script.", flush=True)


def main() -> None:
    results = {"read_from": str(FOLDER), "rules": [], "reading": "Proposed pre-run amendment. Rule 2.1 also records the original joint reading."}
    by_name = {}
    for item, text, fn in RULES:
        SEEN.clear()
        missing = None
        try:
            outcome, detail, numbers = fn()
        except FileNotFoundError as e:
            missing = Path(e.filename).stem
            outcome, detail, numbers = "not run", f"{Path(e.filename).name} is not there", {}
        except (KeyError, ValueError, ZeroDivisionError) as e:
            outcome, detail, numbers = "not run", f"its file is there without what the rule reads ({type(e).__name__}: {e})", {}
        missing = missing or (numbers.get("missing") if outcome == "not run" and isinstance(numbers, dict) else None)
        pilots = {k: n for k, n in SEEN.items() if k in PLANNED and isinstance(n, int) and n < PLANNED[k]}
        if pilots and outcome != "not run":
            detail += "; " + ", ".join(f"{k}.json is a pilot of {n:,} captions (the run at scale has {PLANNED[k]:,})" for k, n in pilots.items())
        entry = {"plan": item, "rule": text, "outcome": outcome, "detail": detail, "numbers": numbers, "name": fn.__name__, "missing": missing, "pilot": pilots}
        results["rules"].append(entry)
        by_name[fn.__name__] = entry
        print(f"{item:10s} {(outcome + (' (pilot)' if pilots and outcome != 'not run' else '')).upper():18s} {text}\n{'':29s} {detail}", flush=True)
    counts = {k: sum(r["outcome"] == k for r in results["rules"]) for k in ("holds", "fails", "not run")}
    on_pilots = sum(1 for r in results["rules"] if r["outcome"] == "holds" and r["pilot"])
    print(f"\n{counts['holds']} hold" + (f" ({on_pilots} of them on pilots, which decide nothing)" if on_pilots else "") + f", {counts['fails']} fail, {counts['not run']} not run, {len(RULES) - sum(counts.values())} other, of {len(RULES)} rules; read from {FOLDER}", flush=True)
    # The rule table is written before the readings below, so that a failure there does not cost it.
    (FOLDER / "s52_rules.json").write_text(json.dumps(results, indent=1))
    flags = flags_of(by_name)
    said = verb(by_name)
    allowed = are(by_name, flags, said)
    reading = guidance(by_name, flags)
    where = venue(flags)
    rows = framing(by_name, flags, said, allowed, reading)
    table = sizes()
    say(by_name, flags, said, allowed, reading, rows, table, where)
    results["verdict"] = {"flags": flags, "venue": where, "guidance": reading, "verb": said, "are": allowed, "framing": rows, "decided_by": "the author and the advisor on the day; this script only prints"}
    results["sizes"] = table
    (FOLDER / "s52_rules.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
