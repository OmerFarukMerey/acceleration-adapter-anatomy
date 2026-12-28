"""Offline synthetic scoring, GenEval bridge and independent blind reviews."""

import csv
import json
import sys
from contextlib import contextmanager
from pathlib import Path

import pytest
from PIL import Image
from PIL.PngImagePlugin import PngInfo


@pytest.fixture
def metrics(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts/study"))
    import s64_metrics

    return s64_metrics


@pytest.fixture
def records(metrics, tmp_path):
    from s64_manifest import make_manifest

    cases = make_manifest("sanity", hosts=["lcm"])["cases"]
    rows = []
    for ix, task in enumerate(
        (
            "color",
            "color",
            "color",
            "color",
            "color",
            "color",
            "count",
            "spatial",
            "spatial",
            "spatial",
            "unrelated",
        )
    ):
        c = next(r for r in cases if r["task"] == task)
        image = tmp_path / f"secret-{ix}.png"
        info = PngInfo()
        info.add_text("prompt", c["target"])
        Image.new("RGB", (6, 6), color=(ix * 20, 5, 5)).save(image, pnginfo=info)
        rows.append(dict(**c, arm=f"custom{ix}", image=str(image), full_image=str(tmp_path / "secret-0.png")))
    return rows


def test_scoring_recipient_and_errors(metrics, records, monkeypatch):
    scorer = metrics.Scorer("cpu", toy=True, batch_size=3)
    seen = []
    predict = scorer._predict

    def watched(images, prompts):
        seen.extend(prompts)
        return predict(images, prompts)

    monkeypatch.setattr(scorer, "_predict", watched)
    result = scorer.score(records + [dict(records[0], image="absent.png")])
    assert seen == [r["target"] for r in records]
    assert result[0]["dino"] == pytest.approx(0)
    assert result[2]["dino"] > 0 and result[2]["synthetic"]
    assert all(metrics.decode_embedding(r["dino_embedding"]).shape == (49,) for r in result[:-1])
    assert result[-2]["semantic"] is None  # unrelated
    assert result[-1]["score_error"] and result[-1]["pick"] is None
    assert metrics.Scorer("cpu").models is None
    assert all(len(rev) == 40 for rev in metrics.PINS.values())
    with pytest.raises(ValueError, match="truncate"):
        metrics._validate_tokens(lambda *a, **kw: {"input_ids": [[1] * 78]}, ["long caption"])


def _verdicts(root, rows):
    sources = {Path(r["image"]): (i, r) for i, r in enumerate(rows)}
    for image in sorted((root / "input").glob("*/samples/*.png")):
        i, row = sources[image.resolve()]
        meta = json.loads((image.parent.parent / "metadata.jsonl").read_text())
        details = {row["object"]: [[0, 0, 2, 2, 0.99]]} if i != 5 else {}
        if row["reference"]:
            details[row["reference"]] = [[4, 0, 6, 2, 0.99]]
        pred = meta["include"][-1]
        if row["task"] == "color":
            correct = (
                pred["color"]
                in {
                    0: [row["target_attribute"]],
                    1: [row["donor_attribute"]],
                    2: [row["foil"]],
                    3: [],
                    4: [row["donor_attribute"], row["foil"]],
                    5: [],
                }[i]
            )
        elif row["task"] == "count":
            assert meta["exclude"][0]["count"] == pred["count"] + 1
            correct = pred["count"] == int(row["donor_attribute"])
        else:
            assert meta["include"][0]["class"] == row["reference"]
            assert pred["position"][1] == 0
            correct = pred["position"][0] in {7: [row["target_attribute"]], 8: [], 9: ["above"]}[i]
        yield dict(
            filename=str(image),
            prompt=meta["prompt"],
            tag=meta["tag"],
            metadata=json.dumps(meta),
            details=json.dumps(details),
            correct=correct,
            reason="",
        )


def test_detector_and_denominators(metrics, records, tmp_path):
    root = tmp_path / "detector"
    manifest = metrics.export_detector(records, root, toy=True)
    assert manifest["queries"] == metrics.query_count(records) == 6 * 3 + 2 + 3 * 4
    assert manifest["images"] == len(records) - 1
    assert manifest == metrics.export_detector(records[::-1], root, toy=True)
    answer = list(_verdicts(root, records))

    def write(rows):
        (root / "results.jsonl").write_text("".join(json.dumps(a) + "\n" for a in rows))

    write(answer[::-1])
    labels = metrics.import_detector(records, root)
    assert [r.get("semantic") for r in labels] == [
        "target",
        "donor",
        "other",
        "other",
        "ambiguous",
        "missing",
        "donor",
        "target",
        "ambiguous",
        "other",
        None,
    ]
    assert [i for i, r in enumerate(labels) if r.get("foil_hit")] == [2]
    write(answer[1:])
    assert sum(bool(r.get("detector_error")) for r in metrics.import_detector(records, root)) == 1
    write(answer + answer[:1])
    with pytest.raises(ValueError, match="duplicate"):
        metrics.import_detector(records, root)
    write(answer)
    Image.new("RGB", (3, 4), "white").save(records[0]["image"])
    with pytest.raises(ValueError, match="images or cases"):
        metrics.import_detector(records, root)
    second = tmp_path / "second"
    metrics.export_detector(records, second, toy=True)
    (second / "results.jsonl").write_text((root / "results.jsonl").read_text())
    with pytest.raises(ValueError, match="metadata"):
        metrics.import_detector(records, second)


def test_timed_external_bridge_and_resume(metrics, records, tmp_path):
    program = tmp_path / "evaluate_images.py"
    program.write_text("""
import json, sys
from pathlib import Path
assert sys.argv[2] == "--outfile" and sys.argv[4] == "--model-path"
with Path(sys.argv[3]).open("w") as f:
    for path in Path(sys.argv[1]).glob("*/samples/*.png"):
        meta = json.loads((path.parent.parent / "metadata.jsonl").read_text())
        q = dict(filename=str(path), prompt=meta["prompt"], tag=meta["tag"], metadata=json.dumps(meta),
                 details="{}", correct=False, reason="absent")
        print(json.dumps(q), file=f)
""")
    weights = tmp_path / "weights"
    weights.mkdir()
    (weights / "model.pth").write_text("fixture")
    root = tmp_path / "detector"
    metrics.export_detector(records, root, evaluator=program, weights=weights)
    calls = []

    @contextmanager
    def charge(block, queries, remaining):
        calls.append((block, queries, remaining))
        if len(calls) == 2:
            raise RuntimeError("budget")
        yield

    def run():
        return metrics.run_detector(
            root, program, weights, python=sys.executable, block_size=7, callback=charge
        )

    with pytest.raises(RuntimeError, match="budget"):
        run()
    assert calls[0] == (0, 6, 32)
    assert not (root / "results.jsonl").exists()
    result = run()
    assert calls[1] == calls[2] and all(n <= 7 for _, n, _ in calls)
    assert result["queries"] == 32 and len(calls) == result["blocks"] + 1
    assert run() == result and len(calls) == result["blocks"] + 1
    labels = metrics.import_detector(records, root, evaluator=program, weights=weights)
    assert all(r["semantic"] == "missing" for r in labels[:-1])
    (weights / "model.pth").write_text("different")
    with pytest.raises(ValueError, match="version"):
        run()


def test_audit_is_blind_and_reports_disagreements(metrics, records, tmp_path):
    rows = [dict(r, semantic="target", foil_hit=False) for r in records]
    root = tmp_path / "audit"
    stats = metrics.export_audit(rows, root, n=6, seed=27)
    assert (stats["eligible"], stats["sampled"]) == (10, 6)
    ids = json.loads((root / "key.json").read_text())["selected"]
    sheet = root / "blind" / "ratings.csv"
    with sheet.open() as f:
        questions = list(csv.DictReader(f))
    for q in questions:
        assert set(q) == {"id", "task", "object", "reference", "response"}
        assert q["id"] in ids
        with Image.open(root / "blind" / (q["id"] + ".png")) as image:
            assert not image.info
    assert "custom" not in sheet.read_text() and "secret" not in sheet.read_text()
    questions[0]["response"] = ids[questions[0]["id"]]["target"]
    questions[1]["response"] = "missing"
    with sheet.open("w", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=questions[0].keys())
        w.writeheader()
        w.writerows(questions)
    assert metrics.export_audit(rows[::-1], root, n=6, seed=27) == stats
    reviewed = metrics.import_audit(rows, root)
    assert reviewed["coverage"] == pytest.approx(2 / 6)
    assert reviewed["compared"] == 2 and reviewed["disagreement_rate"] == 0.5
    assert reviewed["population_fraction"] == 0.2
    deferred = metrics.import_audit([dict(r, semantic=None) for r in rows], root)
    assert deferred["compared"] == 0 and deferred["disagreement_rate"] is None
    with pytest.raises(ValueError, match="sample changed"):
        metrics.export_audit(rows, root, n=6, seed=28)
    image = root / "blind" / (questions[0]["id"] + ".png")
    Image.new("RGB", (3, 2), "white").save(image)
    with pytest.raises(ValueError, match="changed blind audit image"):
        metrics.import_audit(rows, root)
    metrics.export_audit(rows, root, n=6, seed=27)
    with sheet.open("a") as f:
        f.write(sheet.read_text().splitlines()[1] + "\n")
    with pytest.raises(ValueError, match="duplicate"):
        metrics.import_audit(rows, root)


@pytest.fixture
def parallel_detector(metrics, records, tmp_path):
    """Run short CPU processes with the same argument layout as the external evaluator."""
    evaluator = tmp_path / "check.py"
    evaluator.write_text("""
import json, os, sys, time
from pathlib import Path

inputs, output, control = map(Path, sys.argv[1::2])
device = os.environ["CUDA_VISIBLE_DEVICES"]
assert device and "," not in device
block = inputs.parent.parent.name
(control / ("device." + device)).touch()
if (control / "barrier").exists():
    start = time.monotonic()
    while len(list(control.glob("device.*"))) < 4:
        if time.monotonic() - start > 10:
            raise RuntimeError("the four processes did not overlap")
        time.sleep(.01)
if block == "00000":
    if (control / "fail-once").exists() and not (control / "crashed").exists():
        (control / "crashed").touch()
        raise SystemExit(2)
    if (control / "incomplete").exists():
        output.touch()
        raise SystemExit(0)
    time.sleep(.03)  # allow later blocks to finish first
with output.open("w") as stream:
    for sample in sorted(inputs.glob("*/samples/*.png"), reverse=True):
        q=json.loads((sample.parent.parent / "metadata.jsonl").read_text())
        row=dict(filename=str(sample),prompt=q["prompt"],tag=q["tag"],metadata=json.dumps(q),
                 details="{}",correct=False,reason="absent")
        print(json.dumps(row), file=stream)
""")
    weights = tmp_path / "weights"
    weights.mkdir()
    (weights / "model.pth").write_text("fixture")
    root = tmp_path / "parallel"
    metrics.export_detector(records, root, evaluator=evaluator, weights=weights)
    return root, evaluator, weights


def test_detector_benchmark_uses_two_complete_four_worker_grids(records, parallel_detector, monkeypatch):
    import vast_bench
    from s63_plan import rates, read

    root, evaluator, weights = parallel_detector
    devices = ["2", "4", "8", "9"]
    (weights / "barrier").touch()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", ",".join(devices))
    monkeypatch.setattr(vast_bench, "timing_rows", lambda *args: records[:-1])
    spec = dict(
        stage_dir=str(root),
        stage="s63",
        cards=4,
        ledger=str(root / "test-ledger"),
        usd=5,
        rates=rates(rate=0.3165),
        evaluator=str(evaluator),
        weights=str(weights),
        detector_python=sys.executable,
    )
    result = vast_bench.detector(spec, root / "test-probes")
    assert result["query"] >= spec["rates"]["query"]
    short, long = result["probes"]
    assert short["queries"] == 32 and long["queries"] >= 432
    for probe in (short, long):
        assert [r["device"] for r in probe["timings"]] == devices
    ledger = read(root / "test-ledger/ledger.json")
    assert ledger["blocks"] == 8 and not ledger["open"] and not ledger["errors"]


def test_four_parallel_devices_ordered_merge_and_resume(metrics, records, parallel_detector, monkeypatch):
    root, evaluator, weights = parallel_detector
    devices = ["2", "4", "8", "9"]
    (weights / "barrier").touch()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", ",".join(devices))
    reservations = []

    @contextmanager
    def reserve(j, queries, remaining, *, shard, remaining_blocks):
        reservations.append((j, queries, remaining, shard, remaining_blocks))
        yield

    def run():
        return metrics.run_detector(
            root, evaluator, weights, python=sys.executable, devices=devices, callback=reserve
        )

    with metrics._exclusive_detector(root):
        with pytest.raises(RuntimeError, match="already running"):
            run()
        with pytest.raises(RuntimeError, match="already running"):
            metrics.export_detector(records, root, evaluator=evaluator, weights=weights)
    assert not reservations
    done = run()
    assert metrics.os.environ["CUDA_VISIBLE_DEVICES"] == ",".join(devices)
    assert done["blocks"] == 4 and done["queries"] == 32
    assert [timing["device"] for timing in done["timings"]] == devices
    assert {timing["shard"] for timing in done["timings"]} == set(range(4))
    assert all(t["seconds"] > 0 for t in done["timings"])
    assert sum(t["seconds"] for t in done["timings"]) == done["seconds"]
    assert [a[4] for a in reservations] == [4, 3, 2, 1]
    remaining = 32
    sources = {}
    for j, n, r, shard, _ in reservations:
        assert r == remaining and n == done["timings"][j]["queries"]
        assert shard == done["timings"][j]["shard"]
        remaining -= n
        for file in (root / "blocks" / f"{j:05d}").glob("*/input/*/samples/*.png"):
            assert sources.setdefault(file.resolve(), j) == j
    assert remaining == 0 and len(sources) == 10
    labels = metrics.import_detector(records, root, evaluator=evaluator, weights=weights)
    assert [r["semantic"] for r in labels[:-1]] == ["missing"] * 10
    assert run() == done and len(reservations) == 4
    # The same predicates in serial and on four devices yield the same bytes,
    # including when later blocks finish first and the evaluator reverses rows.
    (weights / "barrier").unlink()
    other = root.parent / "serial"
    metrics.export_detector(records, other, evaluator=evaluator, weights=weights)
    one = metrics.run_detector(other, evaluator, weights, python=sys.executable, devices=["2"])
    assert one["sha256"] == done["sha256"]
    with (root / "results.jsonl").open("a") as stream:
        stream.write("{}\n")
    with pytest.raises(ValueError, match="changed combined"):
        metrics.import_detector(records, root, evaluator=evaluator, weights=weights)
    with pytest.raises(ValueError, match="changed combined"):
        run()


def test_parallel_detector_recovers_bounded_failures(metrics, parallel_detector):
    root, evaluator, weights = parallel_detector
    failures = []

    @contextmanager
    def reserve(j, n, remaining, **kwargs):
        try:
            yield
        except Exception:
            failures.append(j)
            raise

    def run():
        return metrics.run_detector(
            root,
            evaluator,
            weights,
            python=sys.executable,
            devices=["1", "0"],
            block_size=9,
            callback=reserve,
            retries=1,
        )

    (weights / "incomplete").touch()
    with pytest.raises(ValueError, match="incomplete detector block"):
        run()
    assert failures == [0, 0] and not (root / "results.jsonl").exists()
    assert not (root / "complete.json").exists()
    previous = {path: path.read_bytes() for path in root.glob("blocks/*/receipt.json")}
    assert previous
    (weights / "incomplete").unlink()
    (weights / "fail-once").touch()
    done = run()
    assert failures == [0, 0, 0] and done["queries"] == 32
    assert len(list(root.glob("blocks/*/*/error.json"))) == 3
    assert all(path.read_bytes() == data for path, data in previous.items())
    # Select a verified successful attempt (failed partial files are never reused).
    receipt = next(iter(previous))
    result = receipt.parent / json.loads(receipt.read_text())["attempt"] / "results.jsonl"
    result.write_text("corrupt")
    with pytest.raises(ValueError, match="stale detector block"):
        run()


def test_no_detector_retries_on_budget_rejection(metrics, parallel_detector):
    root, evaluator, weights = parallel_detector
    attempts = []

    @contextmanager
    def no_funds(*args, **kwargs):
        attempts.append(args[0])
        raise RuntimeError("allowance exhausted")
        yield

    with pytest.raises(RuntimeError, match="allowance exhausted"):
        metrics.run_detector(
            root,
            evaluator,
            weights,
            python=sys.executable,
            devices=list(range(4)),
            retries=5,
            callback=no_funds,
        )
    assert len(attempts) == 1 and not list(weights.glob("device.*"))
    for devices in ([], ["0", "0"], ["0,1", "3"], ["-1"], "0123", ["0", "1", "2"]):
        with pytest.raises(ValueError):
            metrics.run_detector(root, evaluator, weights, python=sys.executable, devices=devices)


def test_detector_partitions_never_split_image_predicates(metrics, parallel_detector):
    root, _, _ = parallel_detector
    manifest = json.loads((root / "manifest.json").read_text())
    for n in (1, 2, 4):
        for size in range(4, 36):
            blocks = list(metrics._blocks(root, manifest, size, n))
            assert len(blocks) >= n and max(map(len, blocks)) <= size
            seen = {}
            for j, block in enumerate(blocks):
                for rel in block:
                    assert seen.setdefault((root / "input" / rel).resolve(), j) == j
            assert len(seen) == 10 and sum(map(len, blocks)) == 32


@pytest.mark.parametrize("field", ["pixels", "predicate"])
def test_changed_detector_inputs_block_launch(metrics, parallel_detector, field):
    root, evaluator, weights = parallel_detector
    image = next(root.glob("input/*/samples/*.png"))
    if field == "pixels":
        Image.new("RGB", (4, 4), "white").save(image.resolve())
    else:
        path = image.parent.parent / "metadata.jsonl"
        meta = json.loads(path.read_text())
        meta["include"][0]["class"] = "car"
        path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="stale detector inputs"):
        metrics.run_detector(root, evaluator, weights, python=sys.executable, devices=list(range(4)))
    assert not list(weights.glob("device.*"))
    assert not (root / "results.jsonl").exists()


def test_detector_links_survive_symlinked_mount(metrics, records, tmp_path):
    physical = tmp_path / "nested" / "persistent"
    physical.mkdir(parents=True)
    mounted = tmp_path / "short"
    mounted.symlink_to(physical, target_is_directory=True)
    metrics.export_detector(records, mounted / "detector", toy=True)
    links = list((physical / "detector/input").glob("*/samples/*.png"))
    assert {p.resolve(strict=True) for p in links} == {Path(r["image"]).resolve() for r in records[:-1]}
