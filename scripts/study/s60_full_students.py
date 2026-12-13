"""Study 60: is a fully fine-tuned few-step student of SDXL its mean shift too, as its LoRA twin is?

Study 9 compared fully fine-tuned students with the adapters in weight space only, and study 33
splits the SDXL LoRAs into their bias and the remainder. Two methods were also released as a whole
4-step UNet: SDXL-Lightning and DMD2. Here the base model and the student run side by side (two
half-precision UNets on the card). Every module whose weights differ (convolution, linear layer,
normalisation) is hooked on the student, and what it adds is read as the student module's output
minus the base module's output on the same input, on the student's own sampling path. Its mean
over positions (the start token and the other 76 tokens apart where the layer reads the prompt)
and over 64 COCO captions that no table scores (items 10,000 to 10,063 of the fixed order, as in
studies 33 and 40) is the module's mean shift, per step. Each student runs with exactly its LoRA
twin's sampler in study 33 (Euler on trailing time points for SDXL-Lightning, the LCM sampler on
time points 999, 749, 499, 249 for DMD2), 1024 px, 4 steps, no guidance, saved at 512 px.

Arms per student, on study 7's first COCO captions and seeds:
  <s>_full    the student as released
  <s>_bias    the base weights with every module's mean shift added to its output
  <s>_rest    the student with the mean shifts subtracted; the mean is measured again on this
              remainder's own path and subtracted, three to six times over, until a round moves
              it by less than 1% of its size (study 33's rule)
  <s>_rand    the base weights with the mean shifts turned to one random direction per module,
              each step's shift at its own size
The students are lightningunet (twin: study 33's lightning4) and dmd2unet (twin: dmd2). The base
model's 4-step images and the twins' rows (<twin>_full, _b64, _nc64) are study 33's, read from
its scores (tag sdxlnec): none_euler for SDXL-Lightning and none_lcm (study 33's LCM sampler with
its own default time points) for DMD2. If this machine does not draw study 33's first base image
again, the base model's arm is made here instead. SDXL-Lightning's UNet was trained further from
its merged LoRA, so that pair is not two separate trainings.

    python scripts/study/s60_full_students.py weights [--students lightningunet,dmd2unet]
        Weights only: per student the spectra of student minus base (study 9's profile), the share
        of each change's energy in its top 64 directions, and the relative change per kind.
    python scripts/study/s60_full_students.py fit [--students ...]
        The mean shifts, into runs/study/shift_sdxl_<student>.pt (taken up where it stopped).
    python scripts/study/s60_full_students.py images [n_captions] [block] [--students ...]
    python scripts/study/s7_score.py --no-fid --sdxlfull --pruned
    python scripts/study/s60_full_students.py table

Every mode that loads a student first checks every key and shape of its file against the base
UNet and loads it with strict=True; nothing runs before that. The fit checks, on its first
caption, that the hooked difference agrees with the module's change computed from the weights.
The two files (FILES below, for fetch.py's group full_twins) are 5.14 GB each; DMD2's is under a
non-commercial licence. WSP_SMOKE=1 is a quick pass: 2 captions and one round for the fit, and
`images 1 1` for one image per arm, with folders, caches and results of its own.
Nothing of this could be tried with the model where it was written: the hooks, the fit, the arms
and the table were tried on a small stand-in network and on made-up scores.
"""
from __future__ import annotations

import copy
import json
import os
import sys
import time
import zlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
import s33_sdxl_necessity as S33  # noqa: E402
from s7_quality import coco_items  # noqa: E402
from s8_other_models import MODELS  # noqa: E402
from s22_necessity import FEATS, kept, link_references, reads_prompt, run_arms  # noqa: E402

from wspd import config  # noqa: E402
from wspd.metrics import paired_bootstrap  # noqa: E402
from wspd.model import best_device  # noqa: E402
from wspd.store import device_lock  # noqa: E402

STUDY = config.RUNS / "study"
SMOKE = "_smoke" if os.environ.get("WSP_SMOKE") else ""  # a quick pass through every code path, kept apart from the real run
ROOT = STUDY / f"quality_sdxlfull{SMOKE}"  # the scorer looks for runs/study/quality_<tag>
TAG = "sdxlfullsmoke" if SMOKE else "sdxlfull"
RESULT = (STUDY if SMOKE else config.RESULTS / "study") / f"s60_full_students{SMOKE}.json"
READ = (10_000, 2 if SMOKE else 64)  # the captions the mean shifts are read from: never below item 10,000
ROUNDS, SETTLED, MAX_ROUNDS = (1, 0.01, 1) if SMOKE else (3, 0.01, 6)  # study 33's rule for the remainder's own mean
STEPS = S33.STEPS
ARMS = ("bias", "rest", "rand")
TOP = 64  # directions per layer whose share of a change's energy is reported: the rank of the twins' LoRAs
CHECK = 0.05  # largest median relative error of the hooked mean shift against the one computed from the weights
SMALL = 1e-3  # a module whose mean change is below this share of its mean output's size is not part of that check
# student -> (repository, revision or None, file, licence), for fetch.py. DMD2's UNet came in a later commit than the
# revision its LoRA is pinned at, which could not be checked: no revision, and the snapshot used is written into the result.
FILES = {
    "lightningunet": ("ByteDance/SDXL-Lightning", MODELS["sdxl"]["lightning4"].rev, "sdxl_lightning_4step_unet.safetensors", "CreativeML Open RAIL++-M (metadata: openrail++)"),
    "dmd2unet": ("tianweiy/DMD2", None, "dmd2_sdxl_4step_unet_fp16.safetensors", "cc-by-nc-4.0 in the metadata, CC BY-NC-SA 4.0 in the card's text: non-commercial"),
}
SIZE_GB = 5.14  # each file, as the hub listed them on 13 December 2026
TWINS = {"lightningunet": "lightning4", "dmd2unet": "dmd2"}  # student -> its LoRA in study 33
# The reading of the selection, per student: shares of the student's PickScore gain over the 4-step base model.
RULE = {"bias": 0.85, "bias_lo": 0.75, "rest": 0.25, "rest_hi": 0.35, "rand": 0.10, "lora": 0.50}


def snapshot(path: str) -> str | None:
    """The commit of the hub cache's snapshot folder a downloaded file lies in."""
    parts = Path(path).parts
    return parts[parts.index("snapshots") + 1] if "snapshots" in parts[:-1] else None


def student_file(key: str) -> tuple[str, str | None]:
    """The local path of a student's UNet file and its snapshot; stops in plain words if it is not on the machine."""
    from huggingface_hub import hf_hub_download  # here: only the modes that use a model need it

    repo, rev, file, _ = FILES[key]
    try:
        path = hf_hub_download(repo, file, revision=rev)
    except Exception as e:  # whatever the hub library raises here, the file is not on the machine
        at = f"at revision {rev}" if rev else "at the newest revision the cache knows"
        raise SystemExit(f"{key}: {repo}/{file} {at} is not on this machine ({type(e).__name__}: {e}). It needs a yes to the download ({SIZE_GB} GB), then: fetch.py get full_twins") from e
    return path, snapshot(path)


def check_keys(shapes: dict, reference: dict, what: str) -> None:
    """Stops unless a file holds exactly the reference's keys with the reference's shapes (name -> shape tuple)."""
    missing = sorted(set(reference) - set(shapes))
    extra = sorted(set(shapes) - set(reference))
    wrong = sorted(k for k in set(shapes) & set(reference) if tuple(shapes[k]) != tuple(reference[k]))
    if missing or extra or wrong:
        show = lambda xs: ", ".join(xs[:5]) + (" ..." if len(xs) > 5 else "")  # noqa: E731
        raise SystemExit(f"{what} does not fit the base UNet: {len(missing)} keys missing ({show(missing)}), {len(extra)} unknown ({show(extra)}), {len(wrong)} of another shape ({show(wrong)}). It has to hold diffusers' key names.")
    print(f"{what}: all {len(reference)} keys and shapes agree with the base UNet", flush=True)


def changed(student, base) -> list:
    """The modules with weights of their own whose weights differ between the two networks."""
    ms, mb = dict(student.named_modules()), dict(base.named_modules())
    assert ms.keys() == mb.keys(), "the two networks are not built alike"
    out = []
    for n, m in ms.items():
        own = dict(m.named_parameters(recurse=False))
        if not own:
            continue
        other = dict(mb[n].named_parameters(recurse=False))
        if any(not torch.equal(p, other[k]) for k, p in own.items()):
            # A module with weights and children would count its children's change twice.
            assert not list(m.children()), f"{n} has weights of its own and modules inside it"
            out.append(n)
    return out


def exact_change(ms, mb, x: torch.Tensor):
    """The student module's output minus the base module's on input x, from the weights in single
    precision (each of these is linear in its weights), or None for a kind of module it does not know."""
    d = lambda a, c: None if a is None else a.float() - c.float()  # noqa: E731
    w, bias, x = d(ms.weight, mb.weight), d(getattr(ms, "bias", None), getattr(mb, "bias", None)), x.float()
    if isinstance(ms, torch.nn.Conv2d) and ms.padding_mode == "zeros":
        return F.conv2d(x, w, bias, ms.stride, ms.padding, ms.dilation, ms.groups)
    if isinstance(ms, torch.nn.Linear):
        return F.linear(x, w, bias)
    if isinstance(ms, torch.nn.GroupNorm):
        return F.group_norm(x, ms.num_groups, w, bias, ms.eps)
    if isinstance(ms, torch.nn.LayerNorm):
        return F.layer_norm(x, ms.normalized_shape, w, bias, ms.eps)
    return None


def reduce(n: str, out: torch.Tensor) -> torch.Tensor:
    """Mean over batch and positions in single precision: width, or 2 x width where the layer reads
    the prompt (start token, the other tokens). The output's rank says where the channels are."""
    if out.dim() == 4:  # convolutions and group norms: batch x channels x height x width
        return out.mean((0, 2, 3), dtype=torch.float32)
    if out.dim() == 3:  # tokens: batch x positions x channels
        return torch.stack([out[:, 0].mean(0, dtype=torch.float32), out[:, 1:].mean((0, 1), dtype=torch.float32)]) if reads_prompt(n) else out.mean((0, 1), dtype=torch.float32)
    assert out.dim() == 2, f"{n}: output of rank {out.dim()}"
    return out.mean(0, dtype=torch.float32)  # one vector per sample, as the time embedding


def shift_hooks(net, vectors: dict, state: dict, sign: float = 1.0) -> list:
    """Hooks that add (sign -1: subtract) a vector per module and step to its output: vectors are
    steps x width, or steps x 2 x width where the layer reads the prompt."""
    p = next(net.parameters())
    handles = []
    for n, vec in vectors.items():
        v = (vec * sign).to(p.device, p.dtype)
        if reads_prompt(n):
            def hook(m, a, out, v=v):
                t = v[state["step"]]
                return out + torch.cat([t[:1], t[1:].expand(out.shape[1] - 1, -1)])[None]
        else:
            def hook(m, a, out, v=v):
                t = v[state["step"]]
                return out + (t[:, None, None] if out.dim() == 4 else t)
        handles.append(net.get_submodule(n).register_forward_hook(hook))
    return handles


def module_shift(b, student, base, names: list, items: list, run, minus: dict | None = None, check: bool = False) -> dict:
    """Per module and step, the mean over positions and items of the student module's output minus
    the base module's output on the same input, on the student's path with `minus` (if given)
    subtracted from every module's output. run(item) samples one image through the student and
    keeps b.state["step"] current. With check, the first item's difference is compared with the
    one computed from the weights: that guards the reading (another hook ahead of it would change
    what it reads), not which network is the base."""
    assert student is not base, "the student and the base model have to be two networks"
    total = {n: None for n in names}
    calls = {n: [0] * STEPS for n in names}
    errors, first = {}, {"on": check}
    twins = {n: base.get_submodule(n) for n in names}

    def record(n):
        twin = twins[n]

        def hook(module, args, kwargs, out):
            k = b.state["step"]
            mean = reduce(n, out) - reduce(n, twin(*args, **kwargs))
            if total[n] is None:
                total[n] = torch.zeros(STEPS, *mean.shape, device=mean.device)
            total[n][k] += mean
            calls[n][k] += 1
            if first["on"] and n not in errors and args:
                exact = exact_change(module, twin, args[0])
                if exact is not None:
                    want = reduce(n, exact)
                    # In half precision a mean change far below the output's own size is lost in rounding:
                    # such a module is counted, not checked.
                    big = float(want.norm()) >= SMALL * float(reduce(n, out.abs()).norm())
                    errors[n] = float((mean - want).norm() / want.norm().clamp_min(1e-12)) if big else None
        return hook

    handles = [student.get_submodule(n).register_forward_hook(record(n), with_kwargs=True) for n in names]
    if minus is not None:  # after the reading hooks, so that they see the student's own output
        handles += shift_hooks(student, minus, b.state, sign=-1.0)
    try:
        for it in items:
            run(it)
            first["on"] = False
    finally:
        for h in handles:
            h.remove()
    missed = [n for n in names if min(calls[n]) == 0]
    assert not missed, f"{len(missed)} modules were not called at every step, e.g. {missed[:3]}"
    if check:
        read = {n: v for n, v in errors.items() if v is not None}
        assert read, "no module could be checked against its weights"
        e = np.array(list(read.values()))
        worst = max(read, key=read.get)
        print(f"   hooked difference against the weights' change on {len(e)} modules ({len(errors) - len(read)} too small to check): median relative error {np.median(e):.1e}, largest {e.max():.1e} ({worst})", flush=True)
        assert np.median(e) < CHECK, f"the hooked difference disagrees with the weights' change: median relative error {np.median(e):.3f}"
    return {n: (total[n] / torch.tensor(calls[n], dtype=torch.float32, device=total[n].device).view(-1, *[1] * (total[n].dim() - 1))).cpu() for n in names}


def size(vectors: dict, other: dict | None = None) -> float:
    """Summed squared size of the mean shifts over modules and steps (of the difference of two if
    `other` is given), the start token weighted 1/77 where a layer reads the prompt."""
    out = 0.0
    for n, v in vectors.items():
        sq = (v - (other[n] if other else 0)).double().pow(2).sum(-1)
        out += float((sq * torch.tensor([1 / 77, 76 / 77], dtype=torch.float64)).sum()) if reads_prompt(n) else float(sq.sum())
    return out


def random_like(vectors: dict) -> dict:
    """The mean shifts turned to one random direction per module (drawn from the module's name), each
    step's (and token group's) vector at its own size."""
    out = {}
    for n, v in vectors.items():
        r = torch.randn(v.shape[-1], generator=torch.Generator().manual_seed(zlib.crc32(n.encode())))
        out[n] = v.norm(dim=-1, keepdim=True) * (r / r.norm())
    return out


def pair(b) -> SimpleNamespace:
    """The base UNet of the bench and a second copy of it that the students are loaded into. The
    bench counts steps with a hook on its UNet; the copy gets a counter of its own."""
    student = copy.deepcopy(b.unet)
    student._forward_hooks.clear()  # the copied counter is replaced by one registered here, so that it is surely counted once
    student.register_forward_hook(lambda m, a, out: b.state.update(step=min(b.state["step"] + 1, STEPS - 1)))
    return SimpleNamespace(base=b.unet, student=student)


def use(b, net) -> None:
    b.pipe.unet = net


def load(b, nets, key: str) -> tuple[list, dict]:
    """Loads one student into the copy after checking its file; returns the changed modules and what was loaded."""
    from safetensors.torch import load_file  # here: only the modes that use a model need it

    t0 = time.time()
    path, snap = student_file(key)
    state = load_file(path)
    check_keys({k: tuple(v.shape) for k, v in state.items()}, {k: tuple(v.shape) for k, v in nets.base.state_dict().items()}, f"{key} ({Path(path).name})")
    nets.student.load_state_dict(state, strict=True)
    del state
    bad = [n for n, p in nets.student.named_parameters() if not bool(torch.isfinite(p).all())]
    assert not bad, f"{key}: weights that are not finite in {bad[:3]}"
    names = changed(nets.student, nets.base)
    assert names, f"{key}: the file equals the base UNet"
    kinds = {}
    for n in names:
        t = type(nets.student.get_submodule(n)).__name__
        kinds[t] = kinds.get(t, 0) + 1
    readers = sum(reads_prompt(n) for n in names)
    repo, rev, file, licence = FILES[key]
    info = {"repo": repo, "revision": rev, "snapshot": snap, "file": file, "licence": licence, "modules": len(names), "by_type": kinds, "reads_prompt": readers}
    print(f"{key}: snapshot {snap} | {len(names)} modules differ ({', '.join(f'{k} {v}' for k, v in sorted(kinds.items()))}; {readers} read the prompt) | {time.time() - t0:4.0f} s", flush=True)
    if str(b.device) == "mps":
        torch.mps.empty_cache()
    return names, info


def done(moved: list) -> bool:
    return len(moved) >= MAX_ROUNDS or (len(moved) >= ROUNDS and moved[-1] < SETTLED)


def fit(b, nets, key: str, names: list, info: dict) -> dict:
    """The mean shifts on the student's path ("on") and on the remainder's own path ("off"), saved
    after every round, so that a stopped run goes on from its last round."""
    cache = STUDY / f"shift_sdxl_{key}{SMOKE}.pt"
    out = torch.load(cache) if cache.exists() else None
    if out:
        assert out["summary"]["snapshot"] == info["snapshot"], f"{cache.name} was fitted on snapshot {out['summary']['snapshot']}, the file now is {info['snapshot']}: delete the cache"
        assert sorted(out["on"]) == sorted(names), f"{cache.name} holds other modules than the student now differs in: delete the cache"
        if done(out["summary"]["moved_per_round"]):
            results = json.loads(RESULT.read_text()) if RESULT.exists() else {}
            if results.get("fit", {}).get(key) != out["summary"]:  # a result file written again or lost still gets the fit the rule reads
                results.setdefault("fit", {})[key] = out["summary"]
                RESULT.write_text(json.dumps(results, indent=1))
            return out
    sampler, extra = S33.HOSTS[TWINS[key]]
    read = coco_items(READ[0] + READ[1])[READ[0] :]

    def run(it):
        use(b, nets.student)
        b.sample(it["caption"], it["image_id"], sampler, extra)

    t0 = time.time()
    if out:
        on, seq, moved = out["on"], [out["off"]], list(out["summary"]["moved_per_round"])
    else:
        on = module_shift(b, nets.student, nets.base, names, read, run, check=True)
        seq, moved = [on], []
    while not done(moved):
        seq.append(module_shift(b, nets.student, nets.base, names, read, run, minus=seq[-1], check=True))
        moved.append((size(seq[-1], seq[-2]) / size(seq[-2])) ** 0.5)
        summary = {**info, "read_from": [READ[0], len(read)], "moved_per_round": moved, "settled": moved[-1] < SETTLED, "off_against_on": (size(seq[-1], on) / size(on)) ** 0.5, "seconds": time.time() - t0}
        out = {"on": on, "off": seq[-1], "summary": summary}
        part = cache.with_name(f"{cache.name}.part{os.getpid()}")  # written under another name first: a killed run leaves no half file
        torch.save(out, part)
        os.replace(part, cache)
        print(f"{key}: round {len(moved)} moved the remainder's mean by {moved[-1]:.3f} of its size | own-path shift against the student's {summary['off_against_on']:.3f} | {time.time() - t0:4.0f} s", flush=True)
    use(b, nets.base)
    results = json.loads(RESULT.read_text()) if RESULT.exists() else {}
    results.setdefault("fit", {})[key] = out["summary"]
    results.get("students", {}).pop(key, None)  # its rows were made with an earlier mean: the table writes them again from the scores
    RESULT.write_text(json.dumps(results, indent=1))
    return out


def weights(keys: list) -> None:
    """Per student: study 9's profile of the spectra of student minus base, the share of each
    change's energy in its top TOP directions, and the median relative change per kind of tensor."""
    from huggingface_hub import hf_hub_download  # here: only this mode reads the base model's file itself
    from safetensors import safe_open
    from s9_full_models import profile  # here: that study builds SD 1.5's layer names, which this one does not need

    device = best_device()
    base_file = hf_hub_download(S33.S.BASE, "unet/diffusion_pytorch_model.fp16.safetensors")
    results = json.loads(RESULT.read_text()) if RESULT.exists() else {}
    for key in keys:
        t0 = time.time()
        path, snap = student_file(key)
        f, rel, unchanged, e_top, e_all = {}, {}, 0, 0.0, 0.0
        with safe_open(path, framework="pt") as fs, safe_open(base_file, framework="pt") as fb:
            check_keys({k: tuple(fs.get_slice(k).get_shape()) for k in fs.keys()}, {k: tuple(fb.get_slice(k).get_shape()) for k in fb.keys()}, f"{key} ({Path(path).name})")
            for k in sorted(fs.keys()):
                w = fb.get_tensor(k).to(device).float()
                delta = fs.get_tensor(k).to(device).float() - w
                if not bool(delta.any()):
                    unchanged += 1
                    continue
                kind = "bias" if k.endswith(".bias") else {4: "conv", 2: "linear", 1: "norm"}.get(delta.dim(), "other")
                rel.setdefault(kind, []).append(float(delta.norm() / w.norm().clamp_min(1e-12)))
                if delta.dim() >= 2:
                    s = torch.linalg.svdvals(delta.flatten(1)).double().cpu()
                    f[k] = (None, None, None, s, float(w.norm()))
                    e_top += float(s[:TOP].pow(2).sum())
                    e_all += float(s.pow(2).sum())
        out = {"snapshot": snap, "tensors_changed": sum(len(v) for v in rel.values()), "tensors_unchanged": unchanged, "profile": profile(f), f"top{TOP}_energy_share": e_top / e_all, "relative_change_median": {k: float(np.median(v)) for k, v in rel.items()}}
        results.setdefault("weights", {})[key] = out
        p = out["profile"]
        print(f"{key}: {out['tensors_changed']} tensors changed, {unchanged} not | top-1 energy {p['top1_energy_share']:.3f} (median layer {p['top1_share_median_layer']:.3f}) | top {TOP} {out[f'top{TOP}_energy_share']:.3f} | 90% energy needs {p['share_of_rank_for_90pct_energy_median']:.2f} of the rank | relative change " + ", ".join(f"{k} {v:.4f}" for k, v in out["relative_change_median"].items()) + f" | {time.time() - t0:4.0f} s", flush=True)
        RESULT.write_text(json.dumps(results, indent=1))


def images(n: int, block: int, keys: list) -> None:
    from PIL import Image  # here: only this mode saves pictures

    items = coco_items(n)
    b = S33.bench()
    nets = pair(b)
    state = b.state

    def draw(item: dict, how: tuple) -> np.ndarray:  # how: (which network, sampler, extra arguments of the pipeline call)
        use(b, nets.student if how[0] == "student" else nets.base)
        return np.asarray(b.sample(item["caption"], item["image_id"], how[1], how[2]).resize((512, 512), Image.LANCZOS))

    draw.bench = b
    if not SMOKE:  # the photos' features that study 7 cached, under this folder's tag; a quick pass is never scored
        link_references(ROOT, TAG, [], n)
    # Does this machine still draw study 33's base model? If so its scores are the floor; if not, the floor is made here.
    floors = {}
    for s in sorted({S33.HOSTS[TWINS[k]][0] for k in keys}):
        t0 = time.time()
        again = np.asarray(draw(items[0], ("base", s, {}))).astype(float)  # study 33 draws none_<sampler> with no extra arguments
        stored = S33.ROOT / f"none_{s}" / "00000.png"
        diff = float(np.abs(again - np.asarray(Image.open(stored).convert("RGB")).astype(float)).mean()) if stored.exists() else float("inf")
        # A floor begun here is finished here: the table prefers it, so stopping it after the first chunk would cut every row to that chunk.
        floors[s] = diff < 2.0 and (FEATS / f"{S33.TAG}_pick__none_{s}.npy").exists() and not (ROOT / f"none_{s}").is_dir()
        print(f"check against study 33's none_{s} image 0: mean pixel difference {diff:.3f} | {time.time() - t0:.1f} s for the image" + ("" if floors[s] else f" | none_{s} is made here"), flush=True)
    made = {f"none_{s}": (("base", s, {}), None, None) for s, ok in floors.items() if not ok}
    if made:
        run_arms(ROOT, TAG, items, made, block, draw)
    for key in keys:
        names, info = load(b, nets, key)
        m = fit(b, nets, key, names, info)
        how = S33.HOSTS[TWINS[key]]
        on, off, rand = m["on"], m["off"], random_like(m["on"])
        arms = {
            f"{key}_full": (("student", *how), None, None),
            f"{key}_bias": (("base", *how), None, lambda: shift_hooks(nets.base, on, state)),
            f"{key}_rest": (("student", *how), None, lambda: shift_hooks(nets.student, off, state, sign=-1.0)),
            f"{key}_rand": (("base", *how), None, lambda: shift_hooks(nets.base, rand, state)),
        }
        run_arms(ROOT, TAG, items, arms, block, draw)
        del m, on, off, rand, arms
    use(b, nets.base)


def reading(arms: dict) -> str:
    """The selection's reading for one student from the shares its arms keep."""
    bias, rest, rand = (arms[a] for a in ARMS)
    if bias["share"] >= RULE["bias"] and bias["lo"] >= RULE["bias_lo"] and rest["share"] <= RULE["rest"] and rest["hi"] <= RULE["rest_hi"] and rand["share"] <= RULE["rand"]:
        return "mean shift"
    if bias["share"] < RULE["lora"] or rest["share"] > RULE["lora"]:
        return "LoRA property"
    return "degree"


def table() -> None:
    results = json.loads(RESULT.read_text()) if RESULT.exists() else {}
    load_ = lambda tag, arm: np.load(FEATS / f"{tag}_pick__{arm}.npy") if (FEATS / f"{tag}_pick__{arm}.npy").exists() else None  # noqa: E731
    results["students"] = out = {}
    for key, twin in TWINS.items():
        sampler = S33.HOSTS[twin][0]
        own_floor = load_(TAG, f"none_{sampler}")
        floor, full = own_floor if own_floor is not None else load_(S33.TAG, f"none_{sampler}"), load_(TAG, f"{key}_full")
        here = {a: x for a in ARMS if (x := load_(TAG, f"{key}_{a}")) is not None}
        if floor is None or full is None or not here:
            continue
        n = min(len(x) for x in [floor, full, *here.values()])
        floor, full = floor[:n], full[:n]
        out[key] = rows = {"captions": n, "floor": f"none_{sampler} " + ("made here" if own_floor is not None else "of study 33"), "none": float(floor.mean()), "full": float(full.mean()), "gain": paired_bootstrap(full - floor), "arms": {}}
        g = rows["gain"]
        print(f"\n{key}: {n} captions | base model {floor.mean():.2f} | student {full.mean():.2f} | gain {g['mean']:+.2f} [{g['lo']:+.2f}, {g['hi']:+.2f}]", flush=True)
        for a, x in here.items():
            x = x[:n]
            rows["arms"][a] = r = {"pick": float(x.mean()), "minus_full": paired_bootstrap(x - full), "gain_kept": kept(x, floor, full)}
            p = FEATS / f"{TAG}_lpips_full__{key}_{a}.npy"
            if p.exists():
                r["lpips_full"] = float(np.load(p)[:n].mean())
            k, d = r["gain_kept"], r["minus_full"]
            print(f"  {a:5s} pick {r['pick']:.2f} | minus the student {d['mean']:+.2f} [{d['lo']:+.2f}, {d['hi']:+.2f}] | gain kept {100 * k['share']:5.1f}% [{100 * k['lo']:.0f}, {100 * k['hi']:.0f}]" + (f" | LPIPS to the student {r['lpips_full']:.3f}" if "lpips_full" in r else ""), flush=True)
        # The LoRA twin's rows of study 33, on the same captions, against its own full adapter and study 33's base model.
        tf, tfloor = load_(S33.TAG, f"{twin}_full"), load_(S33.TAG, f"none_{sampler}")
        if tf is not None and tfloor is not None and min(len(tf), len(tfloor)) >= n:
            tf, tfloor = tf[:n], tfloor[:n]
            rows["twin"] = t = {"name": twin, "full": float(tf.mean()), "student_minus_twin": paired_bootstrap(full - tf), "arms": {}}
            for v in ("b64", "nc64"):
                x = load_(S33.TAG, f"{twin}_{v}")
                if x is not None and len(x) >= n:
                    t["arms"][v] = {"pick": float(x[:n].mean()), "gain_kept": kept(x[:n], tfloor, tf)}
            d = t["student_minus_twin"]
            print(f"  twin {twin}: student minus LoRA {d['mean']:+.2f} [{d['lo']:+.2f}, {d['hi']:+.2f}]" + "".join(f" | {v} keeps {100 * r['gain_kept']['share']:.1f}% of the LoRA's gain" for v, r in t["arms"].items()), flush=True)
    if not out:
        results.pop("rule", None)
        results.pop("n_captions", None)
        print("no student with its base model, its full arm and one more arm scored yet", flush=True)
    else:
        results["n_captions"] = min(r["captions"] for r in out.values())
        results["rule"] = outcome_of(results)
        print(f"\nrule: {results['rule']['outcome']} | " + ", ".join(f"{k}: {v}" for k, v in results["rule"]["readings"].items()), flush=True)
    RESULT.write_text(json.dumps(results, indent=1))


def outcome_of(results: dict) -> dict:
    """The selection's rule on both students, as study 52 reads it: a student whose remainder's mean
    had not settled, or whose gain over the base model is not above zero, is not read."""
    readings = {}
    for key in TWINS:
        rows, fit_ = results.get("students", {}).get(key), results.get("fit", {}).get(key)
        if not rows or not fit_ or not all(a in rows["arms"] for a in ARMS):
            readings[key] = "not scored"
        elif not fit_["settled"] or rows["gain"]["lo"] <= 0:
            readings[key] = "not read"
        else:
            readings[key] = reading({a: rows["arms"][a]["gain_kept"] for a in ARMS})
    values = set(readings.values())
    outcome = "not run" if values & {"not scored", "not read"} else "holds" if values == {"mean shift"} else "fails" if values == {"LoRA property"} else "reported"
    return {"thresholds": RULE, "readings": readings, "outcome": outcome}


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "table"
    keys = sys.argv[sys.argv.index("--students") + 1].split(",") if "--students" in sys.argv else list(FILES)
    if mode == "table":
        table()
        return
    unknown = [k for k in keys if k not in FILES]
    assert not unknown, f"unknown students {unknown}: this study knows {list(FILES)}"  # before the model is loaded
    assert mode in ("weights", "fit", "images"), f"unknown mode {mode}"
    with device_lock():
        if mode == "weights":
            weights(keys)
        elif mode == "fit":
            b = S33.bench()
            nets = pair(b)
            for key in keys:
                fit(b, nets, key, *load(b, nets, key))
        else:
            rest = [a for a in sys.argv[2:] if a.isdigit()]
            images(int(rest[0]) if rest else 500, int(rest[1]) if len(rest) > 1 else 50, keys)


if __name__ == "__main__":
    main()
