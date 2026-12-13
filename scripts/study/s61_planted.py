"""Study 61: does the split find a constant that was planted, and does it say so when there is none?

Study 22's split reads, per layer and step, the mean of what an adapter adds to a layer's output
and calls it the bias. It could find a bias in anything. Here the answer is known beforehand: a
teacher is made from the base model by a known change in the 278 layers that LCM-LoRA touches, a
LoRA of LCM-LoRA's shape (rank 64 on those layers, one set of weights for all steps) is distilled
from it, and the split is read on that LoRA as on a public adapter. Stable Diffusion 1.5, the four
DDIM timesteps of study 28's student (4 steps, no guidance); no image is made.

  a   the base model plus LCM-LoRA's bias per layer and step, as study 40's arm lcm_b64c builds it
      (LCM-LoRA's factors and its means from COCO items 10,000 to 10,063, job a/03)
  b   the base model plus a constant of a's size per layer, step and token part, turned by 90
      degrees from a towards a centred row of the layer's own output on the base model (study
      56's rot90 control, drawn by study 56's functions): a constant that is not LCM-LoRA's
  c   LCM-LoRA at 3 times its strength with its coefficient's mean over positions taken out in
      every forward pass (study 32's arm nc64_img_x3, run as study 35's centred hooks): a change
      that has no mean by construction

The student's loss is the squared difference of its network output and the teacher's on the same
input and prompt, at the four student timesteps, on the base model's own 20-step paths without
guidance (study 28's teacher cache, job b/02). It trains on 1,000 captions from item 10,064 on, or
on what the cache holds, in 2 passes, with the learning rate searched as in study 35; no student
trains on items 10,000 to 10,063, from which its bias is read. The base model stays frozen.

Each student is then read as the public adapters are: its bias with study 40's procedure (the mean
coefficient with the student running, from COCO items 10,000 to 10,063, and the mean of the
remainder on its own path, measured until a round moves it by less than 1%); on 200 further
captions (items 11,064 to 11,263) its own sampling path, on which study 26's measure says how much
of its change at the network's output its bias (b64), its remainder (nc64, nc64own), its top
direction (rank1) and the teacher's own change explain; and from the weights, the share of its
energy in its top direction and the signed cosine of its bias with the planted vector.

    python scripts/study/s61_planted.py train [a b c]
        Makes the planted vectors (runs/study/planted_vectors.pt), then trains each case not yet
        stored and keeps it factorized per layer in half precision (factors_planted_<case>.pt).
        Before any training: the student's timesteps lie on the teacher's grid, the cache's first
        training example is item 10,064 (its noise and its prompt), and for c the centred hooks
        give what LCM-LoRA installed at 3 times its strength with study 32's hooks gives.
    python scripts/study/s61_planted.py read [a b c]
        Each trained student's means (means_planted_<case>_captions.pt) and the readings above,
        into results/study/s61_planted.json. Replaying the student's own path must give back
        its outputs before anything else is read.
    python scripts/study/s61_planted.py table
        No model: the rows and the rule's outcome.

The rule (docs/ANALYSIS_PLAN.md): the split is calibrated if a and b each give a signed cosine of
the student's bias with the planted vector of at least 0.9 (as one vector over layers and steps),
a bias that explains at least 90% of the student's change at the output and at least 93% of the
student's energy in its top direction, and c's bias explains at most 25%. If c's student has 80% or
more of its energy in its top direction and a bias that explains over 50%, the split over-reports,
and the paper states c's share as a floor beside every bias share. c is not read if its teacher's
change at the output (the base model's loss against the teacher) is under a tenth of a's.

S61_TRAIN (1000) and S61_EPOCHS (2) set the training captions and the passes. WSP_SMOKE=1 is a
quick pass through every code path: 2 training captions (study 28's teacher paths of the first 4
items, teacher_g1_s20_from10000_n4.pt, made by study 28's code if it is not there), one pass, 2
captions for the means and 2 for the reading,
and files of their own (planted_vectors_smoke.pt, factors_planted_<case>_smoke.pt,
means_planted_<case>_captions_smoke.pt, runs/study/s61_planted_smoke.json). The training loop, the
stored factors, the planted vectors, the teachers, the reading and the table were tried on a small
stand-in network and on made-up numbers; nothing of this study has run on the model.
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
import s28_factorial as S28  # noqa: E402
import s56_bias_geometry as S56  # noqa: E402
from adapters import ADAPTERS, bench, load_factors, rank1  # noqa: E402
from s7_quality import STEPS as SAMPLED_STEPS  # noqa: E402
from s7_quality import coco_items  # noqa: E402
from s10_train_shift import neighbour  # noqa: E402
from s12_ablation import sample  # noqa: E402
from s22_necessity import MAX_ROUNDS, READ, ROUNDS, SETTLED, bias_hooks, bias_vectors, energy, measure, read_items, vector_hooks  # noqa: E402
from s26_fidelity import path_of, replay  # noqa: E402
from s32_dose import image_mean_hooks  # noqa: E402
from s35_same_recipe import factors_of, lora_hooks, product_error  # noqa: E402

from wspd import config  # noqa: E402
from wspd.store import device_lock  # noqa: E402

STUDY = config.RUNS / "study"
SMOKE = "_smoke" if os.environ.get("WSP_SMOKE") else ""  # a quick pass through every code path, kept apart from the real run
RESULT = (STUDY if SMOKE else config.RESULTS / "study") / f"s61_planted{SMOKE}.json"
CASES = ("a", "b", "c")
RANK, STEPS = 64, 4  # LCM-LoRA's rank, and the student's steps on study 28's grid
N_TRAIN, EPOCHS = int(os.environ.get("S61_TRAIN", 1000)), int(os.environ.get("S61_EPOCHS", 2))
SMOKE_TRAIN = 2  # training captions of a quick pass
SEARCH = 100  # training captions of the search for the learning rate; the loss against the base model is read on the same ones
LRS = (3e-5, 1e-4, 3e-4)  # study 35's list; it grows while the best value is at an end
WIDEN = 7  # values the list may grow to
STRENGTH = 3.0  # case c: LCM-LoRA at this strength, as study 32's nc64_img_x3
# The first captions of study 28's cache are the ones the means are read from: no student trains on them (study 35's rule).
SKIP = (2 if SMOKE else READ[1]) if READ[0] == S28.FIRST else 0
READ_FIRST = S28.FIRST + SKIP + (SMOKE_TRAIN if SMOKE else N_TRAIN)  # the reading's captions start after every training caption
N_READ = 2 if SMOKE else 200  # captions of the reading
DDIM_HOST = "hyper4"  # study 26's path_of takes its sampler from a host: Hyper-SD's is DDIM, the student's
TOLERANCE = 1e-4  # how far the stored factors' product may be from the trained up @ down, relative to its size
SAME = 1e-2  # how far two computations of one change may be apart, relative to its size
REPLAYED = 0.999  # what replaying the student's own path must explain of its own change
RULE = {"cos_at_least": 0.90, "explained_at_least": 0.90, "top_at_least": 0.93, "c_explained_at_most": 0.25, "over_top_at_least": 0.80, "over_explained_over": 0.50, "c_dropped_below": 0.10}


def stored(case: str) -> Path:
    return STUDY / f"factors_planted_{case}{SMOKE}.pt"


def means_file(case: str) -> Path:
    return STUDY / f"means_planted_{case}_captions{SMOKE}.pt"


def vectors_file() -> Path:
    return STUDY / f"planted_vectors{SMOKE}.pt"


def load_planted(case: str) -> dict:
    """A trained student as (u, s, vh) per layer. The file holds half precision."""
    return {n: tuple(t.float() for t in parts) for n, parts in torch.load(stored(case)).items()}


def save(out, cache: Path) -> None:
    part = cache.with_name(f"{cache.name}.part{os.getpid()}")  # written under another name first: a killed run leaves no half file
    torch.save(out, part)
    os.replace(part, cache)


def record(keys: tuple, value) -> None:
    results = json.loads(RESULT.read_text()) if RESULT.exists() else {}
    at = results
    for k in keys[:-1]:
        at = at.setdefault(k, {})
    at[keys[-1]] = value
    RESULT.write_text(json.dumps(results, indent=1))


def build(a: dict, rows: dict) -> dict:
    """Case b's vectors from case a's: a turned by 90 degrees towards the rows (study 56's rotate,
    after its usable), checked to have a's size and to be orthogonal to it per layer, step and token part."""
    turn, replaced = S56.usable(rows, a)
    b = S56.rotate(a, turn, 90)
    size_gap, cos_gap = 0.0, 0.0
    for n in a:
        x, y = a[n].double(), b[n].double()
        na, nb = x.norm(dim=-1), y.norm(dim=-1)
        there = na > 0
        if bool(there.any()):
            size_gap = max(size_gap, float(((nb - na).abs()[there] / na[there]).max()))
            cos_gap = max(cos_gap, float(((x * y).sum(-1).abs()[there] / (na * nb)[there].clamp_min(1e-30)).max()))
    assert size_gap < 1e-4, f"case b's vectors do not have case a's size: {size_gap:.1e}"
    assert cos_gap < 1e-4, f"case b's vectors are not orthogonal to case a's: {cos_gap:.1e}"
    together = S56.cosine(b, a)
    summary = {"layers": len(a), "rows_replaced": replaced, "largest_size_gap": size_gap, "largest_cosine": cos_gap, "cos_b_with_a": together["cos_as_one_vector"], "size": S56.size2(a) ** 0.5}
    return {"a": a, "b": b, "summary": summary}


def planted(b, lcm: dict, row_items: list) -> dict:
    """The vectors of cases a and b per layer (steps x width, or steps x 2 x width where the layer
    reads the prompt), cached. a is LCM-LoRA's bias read by study 40; b's rows are read on the base
    model with LCM-LoRA's sampler from `row_items`, as study 56 reads them for LCM-LoRA."""
    cache = vectors_file()
    if cache.exists():
        return torch.load(cache)
    source = STUDY / "means_lcm_captions.pt"  # the real file in a quick pass too: it is only read
    if not source.exists():
        raise FileNotFoundError(f"{source} is not there: study 40 reads LCM-LoRA's means (job a/03)")
    mean = torch.load(source)
    a = bias_vectors(lcm, mean["on"])
    for n, x in a.items():  # a wrong file would plant the wrong shapes for ever
        assert x.shape[0] == STEPS and x.shape[-1] == b.unet.get_submodule(n).weight.shape[0], f"{n}: planted vector of shape {tuple(x.shape)}"
    t0 = time.time()
    run = lambda it, before: sample(b, it, ADAPTERS["lcm"].sampler, before=before)  # noqa: E731
    rows, how = S56.sample_rows(b, sorted(a), row_items, run)
    out = build(a, rows)
    out["summary"].update(rows=how, a_read_from=mean.get("summary", {}).get("captions"), row_captions=len(row_items))
    s = out["summary"]
    print(f"planted vectors | {s['layers']} layers, size {s['size']:.2f} | b: {s['rows_replaced']} rows replaced, cosine with a {s['cos_b_with_a']:+.1e}, largest size gap {s['largest_size_gap']:.1e} | {time.time() - t0:4.0f} s", flush=True)
    save(out, cache)
    record(("planted",), s)
    return out


def lora_parts(b, f: dict) -> tuple[dict, dict]:
    """Stored factors in the form study 35's lora_hooks takes: down (rank, *the weight's other sides) and up (out, rank)."""
    down = {n: vh.view(len(s), *b.unet.get_submodule(n).weight.shape[1:]).to(b.device) for n, (u, s, vh) in f.items()}
    return down, {n: (u * s).to(b.device) for n, (u, s, vh) in f.items()}


def teacher_hooks(b, case: str, vectors: dict, lcm: dict, state: dict):
    """A function without arguments that registers the hooks that make the base model this case's
    teacher and returns their handles. a and b add their vector of the step in state["step"]."""
    if case in ("a", "b"):
        v = {n: x.to(b.device) for n, x in vectors[case].items()}
        return lambda: vector_hooks(b, v, state)
    down, up = lora_parts(b, {n: (u, s * STRENGTH, vh) for n, (u, s, vh) in lcm.items()})
    return lambda: lora_hooks(b, down, up, True)


def check_centred(b, lcm: dict, z: torch.Tensor, t, cond: torch.Tensor) -> float:
    """Case c's hooks against study 32's arm nc64_img_x3 (LCM-LoRA installed at 3 times its strength,
    its mean per image subtracted by study 32's hooks) on one input: the gap between the two changes
    of the output, relative to their size. Stops if they differ."""
    more = {n: (u, s * STRENGTH, vh) for n, (u, s, vh) in lcm.items()}
    # TF32 (on by default for cuDNN convolutions) rounds the base weight and the changed one apart, an
    # error of the whole output's size; against the change alone it could exceed the limit (study 20).
    tf32 = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    try:
        base = b.unet(z, t, encoder_hidden_states=cond).sample
        handles = teacher_hooks(b, "c", {}, lcm, {"step": 0})()
        try:
            mine = b.unet(z, t, encoder_hidden_states=cond).sample
        finally:
            for h in handles:
                h.remove()
        b.install(more)
        handles = image_mean_hooks(b, more, sign=-1.0)
        try:
            theirs = b.unet(z, t, encoder_hidden_states=cond).sample
        finally:
            for h in handles:
                h.remove()
            b.install(None)
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf32
    gap = float((mine - theirs).norm() / (theirs - base).norm().clamp_min(1e-30))
    assert gap < SAME, f"case c's centred hooks are {gap:.1e} away from study 32's arm"
    return gap


def examples(b) -> tuple[list, int, int]:
    """The training examples, study 28's teacher paths without guidance less the first SKIP, and
    their first and end item (the end not included). The smallest cache that holds the captions is
    taken, else the largest there is if it leaves at least SEARCH captions to train on; otherwise
    study 28's code makes one of what is asked for. (A quick pass's cache of 4 captions lies there
    too: it must never be the one a real run trains on.)"""
    want = SKIP + (SMOKE_TRAIN if SMOKE else N_TRAIN)
    n = want
    if not SMOKE:
        have = sorted(int(k) for p in STUDY.glob(f"teacher_g1_s{S28.GRID}_from{S28.FIRST}_n*.pt") if (k := p.stem.rsplit("_n", 1)[1]).isdigit())
        fits = [k for k in have if k >= want]
        if fits:
            n = min(fits)
        elif have and max(have) - SKIP >= min(SEARCH, want - SKIP):
            n = max(have)
    data = S28.teacher(b, 1.0, n)
    hi = min(len(data), want)
    if hi - SKIP < 2:
        raise ValueError(f"{len(data)} teacher paths leave too few after the {SKIP} the means are read from")
    return data[SKIP:hi], S28.FIRST + SKIP, S28.FIRST + hi


def check_examples(b, data: list, first: int) -> None:
    """The first training example is the path of item `first`: study 7's noise of its seed, its prompt."""
    item = coco_items(first + 1)[first]
    noise = torch.randn((1, 4, 64, 64), generator=torch.Generator("cpu").manual_seed(item["image_id"]))
    assert torch.equal(data[0]["states"][0], noise[0].half()), f"the first training example does not start at the noise of item {first}"
    cond = b.encode(item["caption"]).cpu()
    gap = float((data[0]["cond"].float() - cond).norm() / cond.norm())
    assert gap < 1e-3, f"the first training example's prompt is not item {first}'s caption ({gap:.1e})"


def targets(b, data: list, timesteps, teacher, state: dict, stride: int, base_n: int) -> tuple[list, float]:
    """The teacher's output per example and student timestep (steps x the output's shape, on the
    CPU), and the mean squared difference between it and the base model's output on the first
    base_n examples: the loss of a student that has learnt nothing."""
    device, out, gap = b.device, [], []
    handles = teacher()
    try:
        for ex in data:
            cond, per = ex["cond"].to(device), []
            for k in range(STEPS):
                state["step"] = k
                per.append(b.unet(ex["states"][k * stride][None].float().to(device), timesteps[k], encoder_hidden_states=cond).sample[0].cpu())
            out.append(torch.stack(per))
    finally:
        for h in handles:
            h.remove()
    for j, ex in enumerate(data[:base_n]):
        cond = ex["cond"].to(device)
        for k in range(STEPS):
            y = b.unet(ex["states"][k * stride][None].float().to(device), timesteps[k], encoder_hidden_states=cond).sample
            gap.append(float((y - out[j][k][None].to(device)).pow(2).mean()))
    return out, float(np.mean(gap))


def train(b, case: str, data: list, timesteps, teacher, state: dict, layers: list, items: list) -> dict | None:
    """Trains one case's student on the teacher's outputs and stores it (restartable: a stored case is
    not trained again). The factors are checked against the trained up @ down before they are stored."""
    if stored(case).exists():
        print(f"case {case}: already trained", flush=True)
        return None
    device, stride, epochs = b.device, S28.GRID // STEPS, 1 if SMOKE else EPOCHS
    search_n = min(SEARCH, len(data))
    t0 = time.time()
    goal, loss_base = targets(b, data, timesteps, teacher, state, stride, search_n)
    print(f"case {case}: teacher's outputs for {len(data)} captions | loss of the base model against the teacher {loss_base:.6f} | {time.time() - t0:5.0f} s", flush=True)
    mods = {n: b.unet.get_submodule(n) for n in layers}
    down = {n: torch.empty(RANK, *mods[n].weight.shape[1:], device=device).requires_grad_(True) for n in layers}
    up = {n: torch.zeros(mods[n].weight.shape[0], RANK, device=device, requires_grad=True) for n in layers}
    params = [*down.values(), *up.values()]
    handles = lora_hooks(b, down, up, False)

    def fit(lr: float, n: int, epochs: int, log: bool) -> list:
        """Trains on the first n examples from study 35's start (seed 0) and returns the loss per caption."""
        gen = torch.Generator().manual_seed(0)
        for name in layers:  # the usual LoRA start: down uniform within 1 / sqrt(fan-in), up zero
            bound = 1 / down[name][0].numel() ** 0.5
            down[name].copy_(((torch.rand(down[name].shape, generator=gen) * 2 - 1) * bound).to(device))
            up[name].zero_()
        opt, order, losses = torch.optim.Adam(params, lr=lr), np.random.default_rng(0), []
        for epoch in range(epochs):
            for count, j in enumerate(order.permutation(n)):
                ex = data[j]
                cond, total = ex["cond"].to(device), 0.0
                for k in range(STEPS):
                    z = ex["states"][k * stride][None].float().to(device)
                    target = goal[j][k][None].to(device)
                    opt.zero_grad()
                    with torch.enable_grad():
                        loss = (b.unet(z, timesteps[k], encoder_hidden_states=cond).sample - target).pow(2).mean()
                        loss.backward()
                    opt.step()
                    total += float(loss)
                losses.append(total / STEPS)
                if log and (count + 1) % 25 == 0:
                    print(f"case {case} epoch {epoch} {count + 1:4d}/{n} | loss {np.mean(losses[-25:]):.6f} | {time.time() - t0:5.0f} s", flush=True)
        return losses

    def loss_on(n: int) -> float:
        """The student's loss as it is now on the first n examples, without training."""
        out = []
        for j, ex in enumerate(data[:n]):
            cond = ex["cond"].to(device)
            for k in range(STEPS):
                y = b.unet(ex["states"][k * stride][None].float().to(device), timesteps[k], encoder_hidden_states=cond).sample
                out.append(float((y - goal[j][k][None].to(device)).pow(2).mean()))
        return float(np.mean(out))

    try:
        grid, search = sorted(LRS), {}
        todo = list(grid)
        while todo:
            a = todo.pop(0)
            tail = float(np.mean(fit(a, search_n, 1, False)[-50:]))
            search[f"{a:g}"] = tail if np.isfinite(tail) else None
            print(f"case {case} learning rate {a:g} | loss on the last {min(50, search_n)} of {search_n} captions {tail:.6f} | {time.time() - t0:5.0f} s", flush=True)
            if todo:
                continue
            lr = min((a for a in grid if search[f"{a:g}"] is not None), key=lambda a: search[f"{a:g}"])
            if lr in (grid[0], grid[-1]) and len(grid) < WIDEN and not SMOKE:  # the best value is at an end: look one further
                todo.append(neighbour(lr, up=lr == grid[-1]))
                grid = sorted(grid + todo)
        print(f"case {case} learning rate chosen: {lr:g}", flush=True)
        t1 = time.time()
        losses = fit(lr, len(data), epochs, True)
        seconds = time.time() - t1
        loss_end = loss_on(search_n)
    finally:
        for h in handles:
            h.remove()
    exact = {n: factors_of(up[n].detach().cpu(), down[n].detach().cpu()) for n in layers}
    # A wrong file would be taken as trained for ever, so a factorization that does not give back the
    # trained change stops here, before anything is stored.
    error = max(product_error(exact[n], up[n], down[n]) for n in layers)
    if not error <= TOLERANCE:
        raise RuntimeError(f"case {case}: the stored factors are {error:.1e} away from the trained LoRA; nothing was stored")
    save({n: tuple(t.half() for t in exact[n]) for n in layers}, stored(case))
    updates = len(data) * epochs * STEPS
    rec = {
        "rank": RANK, "layers": len(layers), "train_captions": len(data), "train_items": items, "epochs": epochs, "updates": updates, "stored_error": error,
        "lr": lr, "lr_search": search, "seconds": time.time() - t0, "seconds_per_update": seconds / updates, "parameters": int(sum(p.numel() for p in params)),
        "loss_base": loss_base, "loss_end": loss_end, "learned": 1 - loss_end / loss_base, "read_on_captions": search_n,
        "loss_first_25": float(np.mean(losses[:25])), "loss_last_25": float(np.mean(losses[-25:])), "loss_curve": [float(np.mean(losses[i : i + 25])) for i in range(0, len(losses), 25)],
    }
    record(("training", case), rec)
    print(f"case {case} done | loss {rec['loss_first_25']:.6f} -> {rec['loss_last_25']:.6f} | on the first {search_n} captions: base model {loss_base:.6f}, student {loss_end:.6f} ({100 * rec['learned']:.0f}% of the teacher's change learnt) | {rec['seconds_per_update']:.3f} s per update | {rec['seconds']:5.0f} s", flush=True)
    del down, up, params, goal
    if str(device) == "mps":
        torch.mps.empty_cache()
    return rec


def means(b, case: str, f: dict, items: list) -> dict:
    """Study 40's procedure on a student, as study 35 runs it: the mean coefficient per layer and
    step with the student running ("on", the bias) and the mean of the remainder on its own path
    ("off"), measured again at least ROUNDS times and then until a round moves it by less than 1%
    of its size (at most MAX_ROUNDS rounds), on its own DDIM path over `items`."""
    cache = means_file(case)
    # The file carries the student's summed squared singular values: a student trained again after
    # its means were read must not be read with the old student's means.
    mark = top_direction(f)["energy"]
    if cache.exists():
        old = torch.load(cache)
        if abs(old["summary"].get("student_energy", -1.0) - mark) <= 1e-6 * mark:
            return old
        print(f"case {case}: {cache.name} was read for another student; read again", flush=True)
    run = lambda it, before: sample(b, it, "ddim", before=before)  # noqa: E731
    t0 = time.time()
    seq, moved = [measure(b, f, None, items, run, check=True)], []
    while len(moved) < (ROUNDS if SMOKE else MAX_ROUNDS) and (len(moved) < ROUNDS or moved[-1] >= SETTLED):
        seq.append(measure(b, f, seq[-1], items, run))
        moved.append((energy(f, seq[-1], seq[-2]) / energy(f, seq[-2])) ** 0.5)
    out = {"on": seq[0], "off": seq[-1], "summary": {"read_from": [READ[0], len(items)], "moved_per_round": moved, "off_against_on": (energy(f, seq[-1], seq[0]) / energy(f, seq[0])) ** 0.5, "student_energy": mark}}
    print(f"case {case} means | moved per round {', '.join(f'{m:.3f}' for m in moved)} | own-path remainder's mean against the bias {out['summary']['off_against_on']:.3f} | {time.time() - t0:4.0f} s", flush=True)
    save(out, cache)
    record(("means", case), out["summary"])
    return out


def rate(got: list, full: list, base: list) -> dict:
    """Study 26's measure: how much of the change `full` makes to the network's output (against
    `base`) the change `got` makes, per step and over all steps, as ratios of sums over captions.
    Each argument is a list over captions of lists over steps of outputs."""
    steps = len(full[0])
    err, dot, ee, aa = (np.zeros(steps) for _ in range(4))
    for mine, ref, zero in zip(got, full, base):
        for s in range(steps):
            want = (ref[s] - zero[s]).double().flatten()
            have = (mine[s] - zero[s]).double().flatten()
            err[s] += float((have - want).pow(2).sum())
            dot[s] += float(have @ want)
            ee[s] += float(want.pow(2).sum())
            aa[s] += float(have.pow(2).sum())
    return {
        "explained": [float(1 - err[s] / ee[s]) for s in range(steps)],
        "cosine": [float(dot[s] / max((ee[s] * aa[s]) ** 0.5, 1e-30)) for s in range(steps)],
        "size": [float((aa[s] / ee[s]) ** 0.5) for s in range(steps)],
        "explained_all_steps": float(1 - err.sum() / ee.sum()),
    }


def top_direction(f: dict) -> dict:
    """The share of a LoRA's energy (summed squared singular values) in its top direction per layer."""
    top, total = sum(float(s[0] ** 2) for _, s, _ in f.values()), sum(float(s.pow(2).sum()) for _, s, _ in f.values())
    per = [float(s[0] ** 2 / s.pow(2).sum().clamp_min(1e-30)) for _, s, _ in f.values()]
    return {"energy_share": top / total, "median_share_per_layer": float(np.median(per)), "energy": total}


def read_case(b, case: str, f: dict, mean: dict, teacher, state: dict, items: list, timesteps, plant: dict | None, lcm_bias: dict | None) -> dict:
    """The readings of one student: study 26's measure of each form on the student's own DDIM path
    over `items`, its top direction's share, and its bias against the planted vector (`plant`, a
    and b) and against LCM-LoRA's bias (`lcm_bias`)."""
    t0 = time.time()
    b.install(f)
    try:
        path = path_of(b, DDIM_HOST, items)
    finally:
        b.install(None)
    seen = [int(t) for _, t, _ in path[0][1]]
    assert seen == [int(t) for t in timesteps], f"the reading's timesteps {seen} are not the training's"
    base = replay(b, path, state)
    full = [[row[2] for row in rows] for _, rows in path]
    forms = {  # name -> (weight change, hook factory)
        "full": (f, None),
        "b64": (None, lambda: bias_hooks(b, f, mean["on"], state)),
        "nc64": (f, lambda: bias_hooks(b, f, mean["on"], state, sign=-1.0)),
        "nc64own": (f, lambda: bias_hooks(b, f, mean["off"], state, sign=-1.0)),
        "rank1": (rank1(f), None),
        "teacher": (None, teacher),
    }
    rows, kept = {}, {}
    for name, (parts, hooks) in forms.items():
        b.install(parts)
        handles = hooks() if hooks else []
        try:
            got = replay(b, path, state)
        finally:
            for h in handles:
                h.remove()
            b.install(None)
        rows[name] = rate(got, full, base)
        print(f"case {case} {name:8s} explained " + " ".join(f"{x:+.3f}" for x in rows[name]["explained"]) + f" (all {rows[name]['explained_all_steps']:+.3f}) | cosine " + " ".join(f"{x:.3f}" for x in rows[name]["cosine"]) + " | size " + " ".join(f"{x:.2f}" for x in rows[name]["size"]), flush=True)
        if name == "full":  # the student run again on its own inputs: anything else would make every row below wrong
            assert rows[name]["explained_all_steps"] >= REPLAYED, f"replaying the student's path explains only {rows[name]['explained_all_steps']:.4f} of its change"
        if name in ("b64", "nc64", "teacher"):
            kept[name] = got
    # The two parts' changes added: what they leave unexplained is their interaction in the network.
    rows["b64+nc64"] = rate([[x + y - z for x, y, z in zip(pb, pr, pz)] for pb, pr, pz in zip(kept["b64"], kept["nc64"], base)], full, base)
    out = {"captions": len(items), "forms": rows, "student_explains_teacher": rate(full, kept["teacher"], base), "top_direction": top_direction(f)}
    mine = bias_vectors(f, mean["on"])
    out["bias_size"] = S56.size2(mine) ** 0.5
    if plant is not None:
        out["bias_against_planted"] = {**S56.cosine(mine, plant), "size_ratio": (S56.size2(mine) / S56.size2(plant)) ** 0.5}
    if lcm_bias is not None:
        out["bias_against_lcm_bias"] = {**S56.cosine(mine, lcm_bias), "size_ratio": (S56.size2(mine) / S56.size2(lcm_bias)) ** 0.5}
    against = out.get("bias_against_planted", out.get("bias_against_lcm_bias"))
    print(f"case {case} | b64+nc64 explains {rows['b64+nc64']['explained_all_steps']:+.3f} | the student explains {out['student_explains_teacher']['explained_all_steps']:+.3f} of the teacher's change | top direction {100 * out['top_direction']['energy_share']:.1f}% of the energy | bias against the {'planted vector' if plant is not None else 'LCM-LoRA bias'}: cosine {against['cos_as_one_vector']:+.3f} (per layer {against['cos_weighted']:+.3f}, layers mismatched {against['mismatched_cos_weighted']:+.3f}), size {against['size_ratio']:.2f} | {time.time() - t0:4.0f} s", flush=True)
    return out


def judge(training: dict, read: dict) -> dict:
    """The rule read on the three cases: not complete until each is trained and read."""
    cases = {}
    for c in CASES:
        if c not in training or c not in read:
            continue
        r, t = read[c], training[c]
        cases[c] = {"cos": r["bias_against_planted"]["cos_as_one_vector"] if c != "c" else None, "explained": r["forms"]["b64"]["explained_all_steps"], "top": r["top_direction"]["energy_share"], "loss_base": t["loss_base"], "learned": t["learned"], "captions": r["captions"]}
    out = {"complete": all(c in cases for c in CASES), "cases": cases, "thresholds": RULE}
    if not out["complete"]:
        return out
    ab = {c: cases[c]["cos"] >= RULE["cos_at_least"] and cases[c]["explained"] >= RULE["explained_at_least"] and cases[c]["top"] >= RULE["top_at_least"] for c in ("a", "b")}
    c = cases["c"]
    dropped = c["loss_base"] < RULE["c_dropped_below"] * cases["a"]["loss_base"]
    c_ok = not dropped and c["explained"] <= RULE["c_explained_at_most"]
    over = not dropped and c["top"] >= RULE["over_top_at_least"] and c["explained"] > RULE["over_explained_over"]
    if over:
        outcome = "over-reports"
    elif all(ab.values()) and c_ok:
        outcome = "calibrated"
    elif dropped and all(ab.values()):
        outcome = "c dropped, a and b pass"
    else:
        outcome = "not calibrated"
    out.update(a_and_b_pass=ab, c_dropped=dropped, c_within=c_ok, over_reports=over, floor=None if dropped else c["explained"], c_loss_against_a=c["loss_base"] / cases["a"]["loss_base"], outcome=outcome)
    return out


def table() -> None:
    if not RESULT.exists():
        print(f"{RESULT} is not there: nothing trained or read yet", flush=True)
        return
    results = json.loads(RESULT.read_text())
    training, read = results.get("training", {}), results.get("read", {})
    for c in CASES:
        if c in training:
            t = training[c]
            print(f"case {c} trained on items {t['train_items'][0]:,} to {t['train_items'][1] - 1:,} ({t['epochs']} passes, learning rate {t['lr']:g}) | loss against the base model {t['loss_base']:.6f}, at the end {t['loss_end']:.6f}: {100 * t['learned']:.0f}% learnt", flush=True)
        if c in read:
            r = read[c]
            line = f"case {c} | bias explains {100 * r['forms']['b64']['explained_all_steps']:.1f}% of the student's change, remainder {100 * r['forms']['nc64']['explained_all_steps']:.1f}%, top direction {100 * r['forms']['rank1']['explained_all_steps']:.1f}%, teacher {100 * r['forms']['teacher']['explained_all_steps']:.1f}% | energy in the top direction {100 * r['top_direction']['energy_share']:.1f}%"
            if "bias_against_planted" in r:
                p = r["bias_against_planted"]
                line += f" | bias against the planted vector: cosine {p['cos_as_one_vector']:+.3f} (per layer {p['cos_weighted']:+.3f}), size {p['size_ratio']:.2f}"
            print(line + f" ({r['captions']} captions)", flush=True)
    results["rule"] = r = judge(training, read)
    if r["complete"]:
        print(f"\nrule: {r['outcome']} | a and b pass: {', '.join(f'{k} {v}' for k, v in r['a_and_b_pass'].items())} | c's loss against the base model {r['c_loss_against_a']:.2f} of a's{' (c dropped)' if r['c_dropped'] else ''} | c's bias explains {100 * r['cases']['c']['explained']:.1f}%, top direction {100 * r['cases']['c']['top']:.1f}%", flush=True)
    else:
        print(f"\nrule: not complete ({', '.join(r['cases']) or 'no case'} read)", flush=True)
    RESULT.write_text(json.dumps(results, indent=1))


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "table"
    if mode == "table":
        table()
        return
    cases = sys.argv[2:] or list(CASES)
    if mode not in ("train", "read") or any(c not in CASES for c in cases):  # before the model is loaded
        sys.exit(f"usage: s61_planted.py train|read [{' '.join(CASES)}] or table; got {' '.join(sys.argv[1:])}")
    assert ADAPTERS[DDIM_HOST].sampler == "ddim" and SAMPLED_STEPS == STEPS, "the reading's path must be the student's: DDIM, 4 steps"
    mean_items = read_items()[:2] if SMOKE else read_items()
    # Against the captions the means are read from in this pass: a quick pass reads them from two.
    assert S28.FIRST + SKIP >= READ[0] + len(mean_items), "no student may train on the captions its means are read from"
    assert READ_FIRST >= READ[0] + len(mean_items), "the reading's captions must not be the means'"
    row_items = coco_items(sum(S56.ROWS))[S56.ROWS[0] :]
    with device_lock():
        b = bench()
        b.unet.requires_grad_(False)
        lcm = load_factors("lcm")
        layers = sorted(lcm)
        vectors = planted(b, lcm, row_items)
        timesteps, _ = S28.grid(b, STEPS)
        stride = S28.GRID // STEPS
        assert all(int(timesteps[k]) == int(S28.grid(b, S28.GRID)[0][k * stride]) for k in range(STEPS)), "the teacher's grid must contain the student's timesteps"
        record(("items",), {"means": [READ[0], READ[0] + len(mean_items)], "train": [S28.FIRST + SKIP, READ_FIRST], "read": [READ_FIRST, READ_FIRST + N_READ], "rows_of_b": [S56.ROWS[0], sum(S56.ROWS)], "note": "first item and end item, the end not included; train is the most a student may use, its own range is under training"})
        if mode == "train":
            todo = [c for c in cases if not stored(c).exists()]
            if not todo:
                print("every case asked for is trained", flush=True)
                return
            # On the laptop's GPU one update of a rank-64 LoRA on 278 layers needs checkpointing (study 35);
            # a 24 GB card does without it and is faster.
            if not torch.cuda.is_available():
                b.unet.enable_gradient_checkpointing()
            data, lo, hi = examples(b)
            check_examples(b, data, lo)
            print(f"training on {len(data)} captions, items {lo:,} to {hi - 1:,}", flush=True)
            for case in todo:
                state = {"step": 0}
                if case == "c":
                    ex = data[0]
                    gap = check_centred(b, lcm, ex["states"][0][None].float().to(b.device), timesteps[0], ex["cond"].to(b.device))
                    print(f"case c: centred hooks against study 32's arm nc64_img_x3, gap {gap:.1e}", flush=True)
                train(b, case, data, timesteps, teacher_hooks(b, case, vectors, lcm, state), state, layers, [lo, hi])
            return
        results = json.loads(RESULT.read_text()) if RESULT.exists() else {}
        items = coco_items(READ_FIRST + N_READ)[READ_FIRST:]
        for case in cases:
            if not stored(case).exists():
                print(f"case {case}: not trained, not read", flush=True)
                continue
            used = results.get("training", {}).get(case, {}).get("train_items")
            assert used is None or used[1] <= READ_FIRST, f"case {case} trained on items up to {used[1] - 1}, which the reading would use"
            f = load_planted(case)
            state = {"step": 0}
            out = read_case(b, case, f, means(b, case, f, mean_items), teacher_hooks(b, case, vectors, lcm, state), state, items, timesteps, vectors.get(case) if case != "c" else None, vectors["a"] if case != "a" else None)
            record(("read", case), out)


if __name__ == "__main__":
    main()
