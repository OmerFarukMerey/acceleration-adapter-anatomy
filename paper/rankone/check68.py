"""Read-only verification of the S68 evidence used by the workshop revision.

Run with -B. The default uses only committed evidence. --receipts checks
private score receipts and historical manifests, --raw also requires every
retained PNG and sidecar. Neither option writes to the execution trees.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.util
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "results/study/s68"
TOKEN = "398a88b6bf160ba201ac5a66f15295d8baa0b3879d72159fe3dcb72589519d74"
SUMMARY = "06b7188a3bba22d5123a506bfecb37a72d9e66e2b2237872b4a7092212d4ec9c"
HOSTS = ["stepx4", "turbo4"]

# Use precisely the study entry point's offline settings and import paths.
spec = importlib.util.spec_from_file_location(
    "rankone_s68", ROOT / "scripts/study/s68/main.py"
)
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)
from s68_pipeline import unseal, s68_parity  # noqa: E402


def require(condition, context):
    if not condition:
        raise ValueError(f"S68 evidence mismatch at {context}")


def compare(actual, expected, context="statistics"):
    """Allow BLAS rounding, but reject any missing keys, rows, NaNs or infinities."""
    if isinstance(expected, dict):
        require(actual.keys() == expected.keys(), context)
        for k, v in expected.items():
            compare(actual[k], v, f"{context}/{k}")
    elif isinstance(expected, list):
        for i, (a, b) in enumerate(zip(actual, expected, strict=True)):
            compare(a, b, f"{context}/{i}")
    elif type(expected) is float:
        require(
            math.isfinite(actual)
            and math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-10),
            context,
        )
    else:
        require(type(actual) is type(expected) and actual == expected, context)


def check_panel(panel, summary, rows, plan):
    host = panel.host
    proof = summary["qa"][host]
    binding = study.digest([summary["qa_plan"], "qa", host, False])
    require(unseal(panel.qadir / "complete.json", binding) == plan["qa"][host], host)
    require(proof == plan["qa"][host]["proof"] and proof["images"] == 160, "QA")
    geo = unseal(panel.qadir / "geometry.json", binding)
    require(
        study.digest(geo) == proof["geometry"]
        and geo["axes"] == proof["axes"]
        and geo["equal_norm_all"]
        and proof["equal_norm_all"],
        "geometry",
    )
    for axis in proof["axes"].values():
        require(
            axis["site_steps"] == 4 * study.settings(host)[2]["sites"], "site coverage"
        )
        for k in ("undefined", "near_zero", "zero_mean"):
            require(axis[k]["count"] == 0, k)
    require(study.sha(panel.qadir / "labels.json") == proof["labels"], "QA labels")
    reference = panel._reference()
    require(unseal(panel.qadir / "parity.json", binding) == reference, "QA parity")
    require(
        reference["means"] == proof["means"] == study.settings(host)[2]["means"],
        "S67 calibration",
    )
    require(
        reference["table_files"] == proof["tables"]
        and len({f["bytes"] for f in proof["tables"].values()}) == 1,
        "static tables",
    )
    s68_parity.validate(
        reference,
        reference,
        host=host,
        toy=False,
        qa_cases=[panel.checks[0], panel.checks[-1]],
        calibration=panel.design["calibration"],
    )

    # Each retained panel has exactly one generation invocation. Check its
    # numerical gate and bind the batch, target image and corresponding F image.
    path = panel.path / "checks/000000.json"
    require(list(path.parent.glob("*.json")) == [path], "invocations")
    receipt = unseal(path, panel.binding)
    require(receipt["context"] == panel._context(0, 0, None, reference), "context")
    panel._validate_parity(receipt["receipt"], reference)
    parity = study.sha(path)
    info = summary["files"][host]
    trail = info["generation_parity"]
    require(
        trail
        == dict(
            generated=5120,
            grid=panel.grid_hash,
            batch_size=8,
            invocations=[
                dict(
                    invocation=0,
                    first_index=0,
                    batches=640,
                    images=5120,
                    sha256=parity,
                    path=str(path.relative_to(ARCHIVE)),
                )
            ],
        ),
        "generation parity",
    )
    require(
        info["records"] == info["generated"] == len(rows) == 5120
        and study.dataset_digest(rows) == info["dataset"],
        "dataset",
    )
    labels = unseal(panel.path / "labels.json", panel.binding)
    require(
        labels["rows"]
        == study.dataset_digest([dict(r, semantic=None, foil_hit=None) for r in rows]),
        "detector inputs",
    )
    full = {r["id"]: r for r in rows if r["arm"] == "F"}
    for i, ((case, arm), r, label) in enumerate(
        zip(panel.grid, rows, labels["labels"], strict=True)
    ):
        cid = case["id"]
        require(
            case == {k: r[k] for k in case}
            and r["case_id"] == cid
            and r["arm"] == arm
            and r["synthetic"] is False,
            cid,
        )
        require(
            label == [r["semantic"], r["foil_hit"]]
            and r["semantic"] == r["label"]
            and r["score_error"] is None
            and r["detector_error"] is None,
            cid,
        )
        require(
            r["generation"] == dict(batch=i // 8, invocation=0, parity_sha256=parity)
            and r["full_generation"] == full[cid]["generation"],
            cid,
        )
        require(
            r["record"]
            == study.digest(
                [
                    panel._key(case, arm),
                    r["image_hash"],
                    r["generation"],
                    panel._key(case, "F"),
                    full[cid]["image_hash"],
                    r["full_generation"],
                ]
            ),
            cid,
        )


def check_inventories():
    # The original machine inventories are for cross-execution comparison only.
    def images(run):
        out = {}
        with gzip.open(ARCHIVE / f"machine/md5_{run}_execution.txt.gz", "rt") as f:
            for line in f:
                if (
                    "  ./confirmation/" in line
                    and line.rstrip().endswith(".png")
                    and "/images/" in line
                ):
                    checksum, path = line.strip().split(maxsplit=1)
                    require(path not in out, "duplicate image in inventory")
                    out[path] = checksum
        return out

    first, second = images("first"), images("second")
    require(first.keys() == second.keys() and len(first) == 10240, "image inventories")
    for host, expected in zip(HOSTS, (0, 60), strict=True):
        paths = [k for k in first if k.startswith(f"./confirmation/{host}/images/")]
        require(
            len(paths) == 5120
            and sum(first[k] != second[k] for k in paths) == expected,
            f"{host} image differences",
        )


def check_tables(folder):
    """Independently recover A by direct SVD and check the serialized FP32 corrections."""
    import numpy as np
    from safetensors.numpy import load_file

    files = {
        a: load_file(folder / f"{a}.safetensors")
        for a in ("means", "AF", "AN", "WF", "WN")
    }
    geometry = study.read(folder / "geometry.json")["body"]
    tol = geometry["tolerances"]["length_rtol"]
    for name in geometry["by_site"]:
        # S67 stores full and independently averaged weight projections in slots 0 and 1.
        saved = np.stack([files["means"][f"{name}/{j}"] for j in range(4)]).astype(
            float
        )
        means = saved[:, 0, :]
        lengths = np.linalg.norm(means, axis=1)
        leading = np.linalg.svd(means, full_matrices=False)[2][0]
        for k in "AW":
            fixed, repaired = files[k + "F"], files[k + "N"]
            axis = fixed[name + "/axis"]
            natural = fixed[name + "/coefficients"]
            signed = repaired[name + "/coefficients"]
            require(np.array_equal(axis, repaired[name + "/axis"]), name)
            require(abs(np.linalg.norm(axis.astype(float)) - 1) <= tol, name)
            require(np.array_equal(np.sign(means @ axis), np.sign(signed)), name)
            require(np.all(np.abs(natural - means @ axis) <= tol * lengths), name)
            actual = np.linalg.norm((signed[:, None] * axis).astype(float), axis=1)
            require(np.allclose(actual, lengths, atol=0, rtol=tol), name)
            if k == "A":
                require(abs(abs(leading @ axis) - 1) <= tol, name)
            else:
                error = np.linalg.norm(natural[:, None] * axis - saved[:, 1, :], axis=1)
                require(np.all(error <= 1e-6 + 1e-4 * lengths), name)


def check_private(summary, rows, raw):
    """Keep the failed execution out of all estimates. Use it only for the incident audit."""
    first, second = (
        ROOT / "runs/pod4" / name / "real" for name in ("s68-v1", "s68-v1-run2")
    )
    for run in (first, second):
        for filename in ("design.json", "qa-plan.json", "candidate.json", "lock.json"):
            require(
                study.sha(run / filename) == study.sha(ARCHIVE / filename), filename
            )
    design = study.design_at(second, ROOT / "runs")
    qa = study.check_plan(second, design)
    plan = study.locked(second, design, qa, TOKEN)
    require(
        study.sha(second / "results/records.jsonl") == summary["records"]
        and study.sha(second / "results/summary.json") == SUMMARY,
        "raw summary",
    )
    require(
        study.ledger_receipts(second, "confirmation", TOKEN, plan["limits"])
        == summary["ledgers"],
        "ledger",
    )
    for panel in study.panels(second, design, qa, plan, TOKEN):
        check_tables(panel.qadir)
        expected = [r for r in rows if r["host"] == panel.host]
        changes = 0
        for path, key, batch in panel._score_groups(expected):
            values = unseal(path, key)["metrics"]
            old = study.read(first / path.relative_to(second))["body"]["metrics"]
            for r, m, previous in zip(batch, values, old, strict=True):
                require(
                    m["record"] == r["record"]
                    and m["pick"] == r["pick"]
                    and m["dino"] == r["dino"]
                    and study.digest([key, m]) == r["score_key"],
                    r["id"],
                )
                changes += m != previous
        labels_path = panel.path / "labels.json"
        labels = unseal(labels_path, panel.binding)
        require(
            study.sha(labels_path)
            == study.sha(ARCHIVE / labels_path.relative_to(second))
            and labels["files"] == panel._detector_hashes(),
            "raw detector files",
        )
        old = unseal(first / labels_path.relative_to(second), panel.binding)
        flips = sum(
            a != b for a, b in zip(labels["labels"], old["labels"], strict=True)
        )
        require(
            (changes, flips) == ((0, 0) if panel.host == "stepx4" else (219, 3)),
            "execution differences",
        )
        if not raw:
            continue
        changed = sum(
            study.sha(
                first
                / "confirmation"
                / panel.host
                / "images"
                / r["id"]
                / (r["arm"] + ".png")
            )
            != r["image_hash"]
            for r in expected
        )
        require(
            changed == (0 if panel.host == "stepx4" else 60), "cross-run PNG hashes"
        )
        trail = {}
        actual, _ = panel.joined(audit=trail)
        require(trail == summary["files"][panel.host]["generation_parity"], "raw trail")
        for a, b in zip(actual, expected, strict=True):
            # Compare paths relative to the run root after local transfer.
            for k in ("image", "full_image"):
                require(b[k].endswith("/" + str(Path(a[k]).relative_to(second))), k)
                a[k] = b[k]
            del a["dino_embedding"]
            compare(a, b, b["id"])


def load(*, raw=False, receipts=False):
    """Return the original native summary only after replaying the locked analysis."""
    path = ARCHIVE / "results/summary.json"
    require(study.sha(path) == SUMMARY, "summary fingerprint")
    summary = study.read(path)
    design = study.design_at(ARCHIVE)
    qa = study.check_plan(ARCHIVE, design)
    lock = study.read(ARCHIVE / "lock.json")
    plan = study.read(ARCHIVE / "candidate.json")
    require(
        lock["candidate"] == plan
        and lock["reviewed"] == study.digest(plan)
        and lock["author"].strip()
        and study.digest(lock) == TOKEN == summary["lock"],
        "lock",
    )
    require(
        summary["spec"] == plan["spec"] == qa["spec"]
        and summary["qa_plan"] == plan["qa_plan"] == study.digest(qa),
        "plan",
    )
    require(
        design["hosts"] == HOSTS
        and design["screen"]["complete"]
        and summary["synthetic"] is False
        and summary["status"] == "experiment complete",
        "scope",
    )
    for rec in (plan["qa_ledgers"]["main"], summary["ledgers"]["main"]):
        require(study.sha(ARCHIVE / rec["path"]) == rec["sha256"], "ledger")
    data = gzip.decompress((ARCHIVE / "results/records.jsonl.gz").read_bytes())
    require(
        hashlib.sha256(data).hexdigest() == summary["records"], "record fingerprint"
    )
    rows = [json.loads(line) for line in data.splitlines()]
    require(len(rows) == 10240, "record count")
    for panel in study.panels(ARCHIVE, design, qa, plan, TOKEN):
        check_panel(panel, summary, [r for r in rows if r["host"] == panel.host], plan)
    check_inventories()
    result = study.summarize(
        design["confirmation"], HOSTS, rows, synthetic=False, run_id=TOKEN
    )
    require(result["complete"] and result["primary"]["pairs"] == 128, "coverage")
    compare({"main": result}, summary["results"])
    if raw or receipts:
        check_private(summary, rows, raw)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--receipts", action="store_true", help="also verify private metrics and QA"
    )
    parser.add_argument(
        "--raw", action="store_true", help="also require every retained PNG and sidecar"
    )
    args = parser.parse_args()
    main = load(raw=args.raw, receipts=args.receipts)["results"]["main"]
    print(
        json.dumps(
            dict(
                raw=args.raw,
                private_receipts=args.raw or args.receipts,
                primary=main["primary"],
                bootstrap=main["bootstrap"],
                records=10240,
                lock=TOKEN,
            ),
            indent=2,
        )
    )
