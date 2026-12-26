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
