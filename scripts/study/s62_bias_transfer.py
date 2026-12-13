"""Study 62: does the base model's bias keep the adapter's gain on a fine-tuned checkpoint, as the adapter itself does?

Public few-step adapters are trained on the base model and then used on community fine-tunes of
it. Study 18 carried rank 1, the constants and the leave-one-out adapter over to five fine-tunes;
the bias of all ranks and the adapter without it were not run there. Here they are, on two of
study 18's fine-tunes: DreamShaper 8 (`ds8`) and Counterfeit V2.5 (`cf25`), 4 steps without
guidance, each host's sampler, the first COCO captions of study 7 with its seeds (seed 0).

The bias is study 40's: the mean of the coefficient with the adapter running, read on the base
model from COCO items 10,000 to 10,063 (`means_<host>_captions.pt`, job a/03), and the remainder's
own mean read there too. On each fine-tune the bias is read once more, from the same captions with
the adapter on the fine-tune's weights: if the base model's bias fails there and this one does not,
the bias belongs to the checkpoint rather than to the adapter. Nothing else is fitted on a
fine-tune. Arms per host, all on the fine-tune's weights:
  <host>_full     the adapter as released (a reference, made here)
  <host>_b64      the base model's bias alone (study 40's b64c)
  <host>_nc64on   the adapter with the base model's remainder mean subtracted (study 40's nc64c)
  <host>_b64ft    the bias read again on the fine-tune itself, alone
  none_<sampler>  the fine-tune without an adapter, with each sampler the hosts use (a reference)
The base model's side of the comparison is study 40's own arms (b64c, nc64c against full) on the
same captions and seed, read per caption from its cached scores.

    python scripts/study/s62_bias_transfer.py fit <model> [--hosts lcm,tcd]
        Checks that the fine-tune's UNet is the one study 18 measured, checks the base model's means
        against the adapters' layers, and reads the bias on the fine-tune. Into
        runs/study/s62_means_<model>_<host>.pt and results/study/s62_bias_transfer.json.
    python scripts/study/s62_bias_transfer.py images [n_captions] [block] <model> [--hosts lcm,tcd]
        The arms above into runs/study/quality_ftbias<model>; the model's name may stand anywhere.
    python scripts/study/s7_score.py --no-fid --ftbias<model> --pruned
    python scripts/study/s62_bias_transfer.py table
        Both models, the base model's side from study 40's scores, and the rule; no model is loaded.

<model> is `ds8` or `cf25` (study 18's FINETUNES). WSP_SMOKE=1 is a quick pass through every code
path (the bias on the fine-tune read from two captions; the queue asks for two images per arm), with
files of its own that the scorer does not know. Nothing of this could be tried where it was written: the table and its rule were run on
made-up scores, the hooks and the fine-tune check on a small stand-in network.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from adapters import ADAPTERS, BASE, BASE_REV, bench, load_factors  # noqa: E402
from s7_quality import STEPS, coco_items  # noqa: E402
from s12_ablation import sample  # noqa: E402
from s18_finetunes import FINETUNES  # noqa: E402
from s22_necessity import FEATS, HOSTS, bias_hooks, energy, kept, link_references, measure, reads_prompt, run_arms  # noqa: E402
from s22_necessity import READ as READ_ALL  # noqa: E402
from s40_caption_means import apart, dot  # noqa: E402

from wspd import config  # noqa: E402
from wspd.metrics import paired_bootstrap  # noqa: E402
from wspd.store import device_lock  # noqa: E402

STUDY = config.RUNS / "study"
SMOKE = "_smoke" if os.environ.get("WSP_SMOKE") else ""  # a quick pass through every code path, kept apart from the real run
RESULT = (STUDY if SMOKE else config.RESULTS / "study") / f"s62_bias_transfer{SMOKE}.json"
MODELS = ("ds8", "cf25")  # keys of study 18's FINETUNES
READ = (READ_ALL[0], 2 if SMOKE else READ_ALL[1])  # COCO items 10,000 to 10,063, the captions study 40 read the base model's means from
ARMS = ("b64", "nc64on", "b64ft")
BASE_TAG = "captionmeans"  # study 40's feature tag: the base model's b64c, nc64c, full and none on the same captions and seed
BASE_ARMS = {"b64": "b64c", "nc64on": "nc64c"}  # this study's arm -> study 40's arm with the same construction on the base model
DISTANCE = config.RESULTS / "study" / "s18_distance.json"  # study 18's measure of how far each fine-tune's UNet is from the base
KEPT, WORSE, OF, LOW, CHECKPOINT_OF = 0.85, 0.2, 4, 0.70, 2  # the rule's numbers, see reading()
RULE_CAPTIONS = 500  # captions the rule needs on both models and on the base model's side


def root(model: str) -> Path:
    return STUDY / f"quality_ftbias{model}{SMOKE}"  # the scorer looks for runs/study/quality_<tag>


def tag(model: str) -> str:
    return f"ftbias{model}smoke" if SMOKE else f"ftbias{model}"


def samplers(hosts: list) -> list:
    return sorted({ADAPTERS[h].sampler for h in hosts})


def files() -> list:
    """The hub files bench() loads for each fine-tune, as fetch.py's (repo, revision, file, what needs it).
    The tokenizer and the noise schedule are the base model's."""
    out = []
    for m in MODELS:
        repo, rev, variant = FINETUNES[m]
        v = f".{variant}" if variant else ""
        for sub, weights in (("unet", f"diffusion_pytorch_model{v}.safetensors"), ("vae", f"diffusion_pytorch_model{v}.safetensors"), ("text_encoder", f"model{v}.safetensors")):
            out += [(repo, rev, f"{sub}/config.json", f"fine-tune {m} (study 62)"), (repo, rev, f"{sub}/{weights}", f"fine-tune {m} (study 62)")]
    return out


def base_means(host: str, parts: dict) -> dict:
    """Study 40's means of the base model, checked against the adapter's layers and ranks. Never
    made here: study 40's cache name carries no model, and made on a fine-tune it would pass for the
    base model's in every later study."""
    cache = STUDY / f"means_{host}_captions.pt"
    if not cache.exists():
        raise SystemExit(f"{cache} is missing: study 40's fit (job a/03) reads it on the base model")
    m = torch.load(cache)
    check_means(parts, m["on"], f"{host}'s bias on the base model")
    check_means(parts, m["off"], f"{host}'s remainder mean on the base model")
    return m


def check_means(parts: dict, mean: dict, what: str) -> None:
    """A mean has one entry per layer of the adapter: steps x rank, or steps x 2 x rank in a layer that reads the prompt."""
    assert set(mean) == set(parts), f"{what}: {len(set(mean) ^ set(parts))} layers differ from the adapter's"
    for n, (_, s, _) in parts.items():
        want = (STEPS, 2, len(s)) if reads_prompt(n) else (STEPS, len(s))
        assert tuple(mean[n].shape) == want, f"{what}: {n} has shape {tuple(mean[n].shape)}, not {want}"


def relative_change(unet, base_weights) -> float:
    """How far a UNet is from the base model over LCM-LoRA's layers, as study 18's distance() measures it.
    base_weights(name) gives the base model's weight of a layer."""
    change = size = 0.0
    for n in load_factors("lcm"):
        w0, w1 = base_weights(n).float(), unet.get_submodule(n).weight.detach().float().cpu()
        change += float((w1 - w0).pow(2).sum())
        size += float(w0.pow(2).sum())
    return (change / size) ** 0.5


def check_checkpoint(b, model: str) -> float:
    """Stops unless the loaded UNet is the fine-tune study 18 measured: a wrong revision or a fallback
    to the base model would otherwise run every arm on the wrong weights."""
    from huggingface_hub import hf_hub_download  # here: only this check reads the base model's file
    from safetensors import safe_open

    with safe_open(hf_hub_download(BASE, "unet/diffusion_pytorch_model.safetensors", revision=BASE_REV), "pt") as base:
        r = relative_change(b.unet, lambda n: base.get_tensor(f"{n}.weight"))
    known = json.loads(DISTANCE.read_text()).get(model, {}).get("relative_change") if DISTANCE.exists() else None
    if known is not None:
        assert abs(r - known) <= 1e-3 * known, f"{model}: relative change of the UNet {r:.5f}, study 18 measured {known:.5f}"
    else:
        assert r > 0.01, f"{model}: the UNet is within {r:.5f} of the base model's"
    print(f"{model}: relative change of the UNet against the base model {r:.4f}" + (f" (study 18: {known:.4f})" if known is not None else ""), flush=True)
    return r


def own_means(b, model: str, host: str, base: dict) -> dict:
    """The bias read again on the fine-tune: the mean of the coefficient with the adapter running on
    the fine-tune's weights, from the captions the base model's was read from (study 40's procedure
    for its "on")."""
    cache = STUDY / f"s62_means_{model}_{host}{SMOKE}.pt"  # a name of this study's own: the means_ names are shared
    if cache.exists():
        return torch.load(cache)
    f = load_factors(host)
    read = coco_items(READ[0] + READ[1])[READ[0] :]
    run = lambda it, before: sample(b, it, ADAPTERS[host].sampler, before=before)  # noqa: E731
    t0 = time.time()
    on = measure(b, f, None, read, run, check=True)
    check_means(f, on, f"{host}'s bias on {model}")
    size = lambda a: dot(f, a, a) ** 0.5  # noqa: E731
    summary = {
        "captions": list(READ),
        "against_the_base_models_bias": apart(f, on, base["on"]),
        "size_against_the_base_models_bias": (energy(f, on) / energy(f, base["on"])) ** 0.5,
        "cosine_with_the_base_models_bias": dot(f, on, base["on"]) / (size(on) * size(base["on"])),
    }
    out = {"on": on, "summary": summary}
    print(f"{model} {host:7s} | bias on the fine-tune against the base model's: difference {summary['against_the_base_models_bias']:.3f} of its size, size {summary['size_against_the_base_models_bias']:.3f} times, cosine {summary['cosine_with_the_base_models_bias']:+.3f} | {time.time() - t0:4.0f} s", flush=True)
    part = cache.with_name(f"{cache.name}.part{os.getpid()}")  # a killed run leaves no half file
    torch.save(out, part)
    os.replace(part, cache)
    results = json.loads(RESULT.read_text()) if RESULT.exists() else {}
    results.setdefault("fit", {}).setdefault(model, {})[host] = summary
    RESULT.write_text(json.dumps(results, indent=1))
    return out


def fit(model: str, hosts: list) -> None:
    repo, rev, variant = FINETUNES[model]
    b = bench(model=repo, revision=rev, variant=variant)
    relative = check_checkpoint(b, model)
    results = json.loads(RESULT.read_text()) if RESULT.exists() else {}
    results.setdefault("checkpoints", {})[model] = {"repository": repo, "revision": rev, "relative_change": relative}
    RESULT.write_text(json.dumps(results, indent=1))
    for h in hosts:
        own_means(b, model, h, base_means(h, load_factors(h)))


def arms_for(b, model: str, hosts: list, state: dict) -> dict:
    """name -> (sampler, weight change, hook factory), the references first so that a block has them
    before the arms that are compared with them."""
    arms = {f"none_{s}": (s, None, None) for s in samplers(hosts)}
    for h in hosts:
        f, s = load_factors(h), ADAPTERS[h].sampler
        m = base_means(h, f)
        own = own_means(b, model, h, m)
        arms[f"{h}_full"] = (s, f, None)
        arms[f"{h}_b64"] = (s, None, lambda f=f, m=m: bias_hooks(b, f, m["on"], state))
        arms[f"{h}_nc64on"] = (s, f, lambda f=f, m=m: bias_hooks(b, f, m["off"], state, sign=-1.0))
        arms[f"{h}_b64ft"] = (s, None, lambda f=f, own=own: bias_hooks(b, f, own["on"], state))
    return arms


def images(model: str, n: int, block: int, hosts: list) -> None:
    repo, rev, variant = FINETUNES[model]
    items = coco_items(n)
    b = bench(model=repo, revision=rev, variant=variant)
    check_checkpoint(b, model)  # every process loads the checkpoint again, and a few seconds buy certainty that it is the right one
    state = {"step": 0}
    track = lambda step: state.update(step=step)  # noqa: E731
    arms = arms_for(b, model, hosts, state)
    # Only the photos' features are copied: every arm, the references too, is made on the fine-tune.
    link_references(root(model), tag(model), [], n)

    def draw(item: dict, sampler: str) -> np.ndarray:
        return sample(b, item, sampler, before=track)

    draw.bench = b
    run_arms(root(model), tag(model), items, arms, block, draw)


def scores(t: str) -> dict:
    """arm -> per-caption PickScores cached under a feature tag."""
    return {p.stem.split("__")[1]: p for p in FEATS.glob(f"{t}_pick__*.npy")}


def base_side(h: str, n: int) -> dict | None:
    """Study 40's arms on the base model on the first n captions (fewer if it has fewer): per caption,
    each arm minus the full adapter, and the arm's share of the gain."""
    have = scores(BASE_TAG)
    need = [f"none_{ADAPTERS[h].sampler}", f"{h}_full", *(f"{h}_{a}" for a in BASE_ARMS.values())]
    if not all(a in have for a in need):
        return None
    m = min(n, *(len(np.load(have[a], mmap_mode="r")) for a in need))
    if m < 50:
        return None
    floor, full = (np.load(have[a])[:m] for a in need[:2])
    out = {"captions": m, "none": float(floor.mean()), "full": float(full.mean()), "arms": {}}
    for ours, theirs in BASE_ARMS.items():
        x = np.load(have[f"{h}_{theirs}"])[:m]
        out["arms"][ours] = {"arm": f"{h}_{theirs}", "per_caption_minus_full": x - full, "minus_full": paired_bootstrap(x - full), "gain_kept": kept(x, floor, full)}
    return out


def model_rows(model: str) -> dict | None:
    """One fine-tune's rows per host, on the captions every scored arm of its folder covers."""
    have = scores(tag(model))
    hosts = [h for h in HOSTS if f"{h}_full" in have and f"none_{ADAPTERS[h].sampler}" in have]
    if not hosts:
        return None
    used = [a for a in have if a != "real" and (a.startswith("none_") or a.split("_")[0] in hosts)]
    n = min(len(np.load(have[a], mmap_mode="r")) for a in used)
    if n < 50:
        return None
    load = lambda arm: np.load(have[arm])[:n]  # noqa: E731
    out = {"captions": n, "hosts": {}}
    print(f"\n{model}: {n} captions", flush=True)
    for h in hosts:
        floor, full = load(f"none_{ADAPTERS[h].sampler}"), load(f"{h}_full")
        rows = {"none": float(floor.mean()), "full": float(full.mean()), "gain": paired_bootstrap(full - floor), "arms": {}}
        g = rows["gain"]
        print(f"  {h}: no adapter {floor.mean():.2f} | full {full.mean():.2f} | gain {g['mean']:+.2f} [{g['lo']:+.2f}, {g['hi']:+.2f}]", flush=True)
        base = base_side(h, n)
        if base is not None:
            rows["base_model"] = {"captions": base["captions"], "none": base["none"], "full": base["full"], "arms": {a: {k: v for k, v in r.items() if k != "per_caption_minus_full"} for a, r in base["arms"].items()}}
        for a in ARMS:
            if f"{h}_{a}" not in have:
                continue
            x = load(f"{h}_{a}")
            rows["arms"][a] = r = {"pick": float(x.mean()), "minus_full": paired_bootstrap(x - full), "gain_kept": kept(x, floor, full)}
            line = f"    {a:7s} pick {r['pick']:.2f} | minus full {r['minus_full']['mean']:+.2f} [{r['minus_full']['lo']:+.2f}, {r['minus_full']['hi']:+.2f}] | gain kept {100 * r['gain_kept']['share']:5.1f}% [{100 * r['gain_kept']['lo']:.0f}, {100 * r['gain_kept']['hi']:.0f}]"
            if base is not None and a in base["arms"]:
                # Same captions and seeds on both models: the per-caption difference to the full adapter
                # here minus the same difference on the base model, on the captions both have.
                m, theirs = base["captions"], base["arms"][a]
                here = (x - full)[:m]
                r["against_the_base_model"] = c = {
                    "captions": m, "arm": theirs["arm"], "minus_full_here": float(here.mean()), "minus_full_base": float(theirs["per_caption_minus_full"].mean()),
                    "here_minus_base": paired_bootstrap(here - theirs["per_caption_minus_full"]), "gain_kept_base": theirs["gain_kept"],
                }
                line += f" | base model ({theirs['arm']}, {m} captions): minus full {c['minus_full_base']:+.2f}, gain kept {100 * c['gain_kept_base']['share']:5.1f}% | here minus base {c['here_minus_base']['mean']:+.2f} [{c['here_minus_base']['lo']:+.2f}, {c['here_minus_base']['hi']:+.2f}]"
            print(line, flush=True)
        if "b64" in rows["arms"] and "b64ft" in rows["arms"]:
            rows["b64_minus_b64ft"] = d = paired_bootstrap(load(f"{h}_b64") - load(f"{h}_b64ft"))
            print(f"    the base model's bias minus the one read on {model}: {d['mean']:+.2f} [{d['lo']:+.2f}, {d['hi']:+.2f}]", flush=True)
        out["hosts"][h] = rows
    return out


def reading(models: dict) -> dict:
    """The plan's reading. A host's bias carries over to a fine-tune when it keeps at least KEPT of
    the adapter's gain there and its difference to the full adapter is at most WORSE points below
    the same difference on the base model (study 40's b64c, same captions). Holds when it carries
    over on OF of five methods on both models. 'Belongs to the checkpoint' when, on a model, the
    base model's bias keeps under LOW on CHECKPOINT_OF or more methods on which the bias read on the
    fine-tune keeps at least KEPT. Otherwise it fails."""
    out = {"thresholds": {"kept": KEPT, "worse_by_at_most": WORSE, "of": OF, "low": LOW, "checkpoint_of": CHECKPOINT_OF, "captions": RULE_CAPTIONS}, "models": {}}
    complete = all(m in models for m in MODELS)
    for model in MODELS:
        if model not in models:
            continue
        hosts = models[model]["hosts"]
        share = lambda a: {h: r["arms"][a]["gain_kept"]["share"] for h, r in hosts.items() if a in r["arms"]}  # noqa: E731
        b64, b64ft, nc64on = share("b64"), share("b64ft"), share("nc64on")
        worse = {h: r["arms"]["b64"]["against_the_base_model"]["minus_full_base"] - r["arms"]["b64"]["against_the_base_model"]["minus_full_here"] for h, r in hosts.items() if "against_the_base_model" in r["arms"].get("b64", {})}
        base_captions = min((r["arms"]["b64"]["against_the_base_model"]["captions"] for h, r in hosts.items() if h in worse), default=0)
        out["models"][model] = {
            "captions": models[model]["captions"], "base_captions": base_captions,
            "b64": b64, "b64ft": b64ft, "nc64on": nc64on, "worse_than_on_the_base_model": worse,
            "carries_over": [h for h in worse if b64[h] >= KEPT and worse[h] <= WORSE],
            "checkpoint": [h for h in b64 if h in b64ft and b64[h] < LOW and b64ft[h] >= KEPT],
        }
        # All three arms of every method: the rule's sentence names the adapter without the bias too.
        complete = complete and all(h in worse and h in b64ft and h in nc64on for h in HOSTS) and models[model]["captions"] >= RULE_CAPTIONS and base_captions >= RULE_CAPTIONS
    out["complete"] = complete
    m = out["models"]
    if m and all(model in m and len(m[model]["carries_over"]) >= OF for model in MODELS):
        out["outcome"] = "holds"
    elif any(len(r["checkpoint"]) >= CHECKPOINT_OF for r in m.values()):
        out["outcome"] = "belongs to the checkpoint"
    else:
        out["outcome"] = "fails"
    return out


def table() -> None:
    results = json.loads(RESULT.read_text()) if RESULT.exists() else {}
    models = {m: r for m in MODELS if (r := model_rows(m)) is not None}
    if not models:
        print("no scored arms yet", flush=True)
        return
    results["models"] = models
    results["n_captions"] = min(r["captions"] for r in models.values())
    results["rule"] = r = reading(models)
    print("\nThe rule" + ("" if r["complete"] else " (not complete: both models, five methods, all three arms and the base model's side on 500 captions are needed)"), flush=True)
    for model, v in r["models"].items():
        print(f"  {model}: carries over on {len(v['carries_over'])} of {len(v['b64'])} ({', '.join(v['carries_over']) or 'none'}) | base model's bias under {pct(LOW)} while the fine-tune's own keeps {pct(KEPT)} on {', '.join(v['checkpoint']) or 'none'}", flush=True)
    print(f"  outcome: {r['outcome']}", flush=True)
    RESULT.write_text(json.dumps(results, indent=1))


def pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "table"
    hosts = sys.argv[sys.argv.index("--hosts") + 1].split(",") if "--hosts" in sys.argv else HOSTS
    if mode == "table":
        table()
        return
    # chunks appends EXTRA after the two numbers, so the model's name is looked for anywhere.
    model = next((a for a in sys.argv[2:] if a in MODELS), None)
    if model is None:
        raise SystemExit(f"name the model: one of {', '.join(MODELS)}")
    with device_lock():
        if mode == "fit":
            fit(model, hosts)
        else:
            assert mode == "images", mode
            rest = [a for a in sys.argv[2:] if a.isdigit()]
            n, block = (int(rest[0]) if rest else 500), (int(rest[1]) if len(rest) > 1 else 50)
            images(model, n, block, hosts)


if __name__ == "__main__":
    main()
