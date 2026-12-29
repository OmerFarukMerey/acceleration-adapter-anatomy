"""S68 isolated checkpoints. Never treat an unreceipted or mismatched record as a hit."""

from __future__ import annotations

from contextlib import contextmanager
import gc
import io
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

import numpy as np

from s63_plan import canon, digest, publish, read, sha
from s63_run import timer, sync
from s64_metrics import (
    PINS,
    LABELS,
    Scorer,
    decode_embedding,
    export_detector,
    import_detector,
    run_detector,
    query_count,
)
from s67_engine import Native, Synthetic
from s68_engine import Engine, audit_stepx, COMPACT
import s68_parity
from s68_plan import BATCH, QUERIES, COMPONENT, HERE, arms, settings, positive


class LocalScorer(Scorer):
    """Use S64 preprocessing and logits, opening only the exact resolved directories."""

    def __init__(self, paths, toy):
        super().__init__("cpu" if toy else "cuda", toy=toy, batch_size=BATCH)
        self.paths = paths

    def _load(self):
        if self.models is None:
            from transformers import AutoModel, AutoProcessor, AutoImageProcessor

            pick, proc, dino = (self.paths[k] for k in PINS)
            self.models = (
                AutoModel.from_pretrained(pick, local_files_only=True).to(self.device).eval(),
                AutoProcessor.from_pretrained(proc, local_files_only=True),
                AutoModel.from_pretrained(dino, local_files_only=True).to(self.device).eval(),
                AutoImageProcessor.from_pretrained(dino, local_files_only=True),
            )
        return self.models


def seal(path, binding, body):
    publish(path, dict(binding=binding, body=body, digest=digest([binding, body])))


def unseal(path, binding):
    item = read(path)
    if item["binding"] != binding or item["digest"] != digest([binding, item["body"]]):
        raise ValueError(f"stale or corrupt receipt {path}")
    return item["body"]


def compact_digest(tensors):
    """Safetensors header key ordering can vary. Compare exact logical tensor bytes."""
    import hashlib

    return digest(
        {
            k: [str(x.dtype), list(x.shape), hashlib.sha256(x.numpy().tobytes()).hexdigest()]
            for k, x in tensors.items()
        }
    )


def _reset_peak(toy):
    if not toy:
        import torch

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _peak(toy):
    if toy:
        return None
    import torch

    return torch.cuda.max_memory_allocated()


def _rate(samples):
    return positive(float(np.quantile(samples, 0.90)))


def dataset_digest(records):
    return digest(
        [
            (r["id"], r["arm"], r["record"], r["score_key"], r.get("semantic"), r.get("foil_hit"))
            for r in records
        ]
    )


class Panel:
    def __init__(
        self,
        root,
        design,
        assets,
        host,
        binding,
        meter,
        rates,
        *,
        qa=False,
        toy=False,
        qa_proof=None,
    ):
        self.host, self.assets, self.toy, self.qa = host, assets, toy, qa
        self.design = design
        self.qadir = root / "qa" / host
        self.stage = "qa" if qa else ("synthetic" if toy else "confirmation")
        self.path = root / self.stage / host
        self.binding = digest([binding, self.stage, host, toy])
        self.qa_binding = digest([binding, "qa", host, toy]) if qa or toy else None
        self.qa_proof = qa_proof
        self.cases = [r for r in design[self.stage]["cases"] if r["host"] == host]
        self.checks = [r for r in design["qa"]["cases"] if r["host"] == host]
        self.grid = [(case, a) for case in self.cases for a in arms(host)]
        self.grid_hash = digest([(c["id"], a) for c, a in self.grid])
        if len(self.cases) != (16 if qa or toy else 512):
            raise ValueError("unexpected panel size")
        self.rates, self.meter = rates, meter

    def _image(self, case, arm):
        return self.path / "images" / case["id"] / (arm + ".png")

    def _key(self, case, arm):
        return digest([self.binding, case, arm])

    def _save(self, case, arm, image, seconds, generation):
        f = self._image(case, arm)
        if image.mode != "RGB" or image.size != ((5, 5) if self.toy else (512, 512)):
            raise ValueError("incompatible image")
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        if f.with_suffix(".json").exists():
            raise ValueError("attempt to replace an existing image")
        # An interruption before publishing the sidecar leaves only unbound bytes.
        publish(f, buf.getvalue(), replace=True)
        seal(
            f.with_suffix(".json"),
            self._key(case, arm),
            dict(
                sha256=sha(f),
                size=f.stat().st_size,
                synthetic=self.toy,
                seconds=positive(seconds),
                generation=generation,
            ),
        )

    def _check(self, c, a):
        path = self._image(c, a)
        r = path.with_suffix(".json")
        if not r.exists():
            return None
        data = unseal(r, self._key(c, a))
        if data["synthetic"] is not self.toy or not path.is_file() or data["sha256"] != sha(path):
            raise ValueError("image mismatch")
        return data

    def _parity_cases(self):
        return [self.checks[0], self.checks[-1]] if self.qa else self.checks[:1]

    def _reference(self):
        path = self.qadir / "parity.json"
        if self.qa or self.toy:
            reference = unseal(path, self.qa_binding)
        else:
            if not self.qa_proof or sha(path) != self.qa_proof["parity_file_sha256"]:
                raise ValueError("generation parity requires the locked QA receipt")
            reference = read(path)["body"]
            if digest(reference) != self.qa_proof["parity"]:
                raise ValueError("generation parity QA mismatch")
        return reference

    def _context(self, number, start, previous, reference):
        return dict(
            schema="s68-generation-v1",
            invocation=number,
            host=self.host,
            stage=self.stage,
            synthetic=self.toy,
            start=start,
            batch_size=BATCH,
            grid=self.grid_hash,
            previous_sha256=previous,
            qa_parity=digest(reference),
        )

    def _validate_parity(self, receipt, reference):
        s68_parity.validate(
            receipt,
            reference,
            host=self.host,
            toy=self.toy,
            qa_cases=self._parity_cases(),
            calibration=self.design["calibration"],
        )

    def _record_invocation(self, receipt, trail):
        """Seal one verification before any image from this engine can be published."""
        reference = self._reference()
        self._validate_parity(receipt, reference)
        history = trail["invocations"]
        number = len(history)
        previous = history[-1]["sha256"] if history else None
        context = self._context(number, trail["generated"], previous, reference)
        path = self.path / "checks" / f"{number:06}.json"
        seal(path, self.binding, dict(context=context, receipt=receipt))
        return dict(invocation=number, parity_sha256=sha(path))

    def _inventory(self, *, partial):
        """Replay the serial writer's contiguous prefix, including interrupted batches.

        A restart begins a new invocation at the first uncommitted image. A crash
        just after parity may leave a valid invocation with no committed images.
        """
        expected = {self._image(c, a).with_suffix(".json") for c, a in self.grid}
        files = set((self.path / "images").glob("*/*.json"))
        if set((self.path / "images").glob("*/*.png")) - {p.with_suffix(".png") for p in expected}:
            raise ValueError("unexpected image outside the locked design")
        if files - expected or (not partial and files != expected):
            raise ValueError("unexpected or incomplete image grid")
        receipts = [self._check(c, a) for c, a in self.grid]
        n = len(files)
        if any(r is None for r in receipts[:n]):
            raise ValueError("missing image inside committed generation prefix")
        paths = sorted((self.path / "checks").glob("*.json"))
        if n and not paths:
            raise ValueError("missing generation parity receipt")
        trail = dict(generated=n, grid=self.grid_hash, batch_size=BATCH, invocations=[])
        if paths:
            reference = self._reference()
            start, previous = 0, None
            for number, path in enumerate(paths):
                if path.name != f"{number:06}.json":
                    raise ValueError("missing or unexpected generation parity receipt")
                body = unseal(path, self.binding)
                expected = self._context(number, start, previous, reference)
                if canon(body["context"]) != canon(expected):
                    raise ValueError("incompatible generation parity context")
                self._validate_parity(body["receipt"], reference)
                previous = sha(path)
                end = start
                while end < n:
                    link = receipts[end].get("generation")
                    if not isinstance(link, dict):
                        raise ValueError("missing image parity link")
                    if link.get("invocation") != number:
                        break
                    batch = (end - start) // BATCH
                    if canon(link) != canon(
                        dict(invocation=number, batch=batch, parity_sha256=previous)
                    ):
                        raise ValueError("image batch or parity digest mismatch")
                    end += 1
                trail["invocations"].append(
                    dict(
                        invocation=number,
                        path=str(path.relative_to(self.path.parent.parent)),
                        sha256=previous,
                        first_index=start,
                        images=end - start,
                        batches=(end - start + BATCH - 1) // BATCH,
                    )
                )
                start = end
            if start != n:
                raise ValueError("image without matching generation parity receipt")
        return receipts, trail

    def rows(self, *, partial=False, audit=None):
        data, trail = self._inventory(partial=partial)
        if audit is not None:
            audit.update(trail)
        receipts = {(c["id"], a): r for (c, a), r in zip(self.grid, data, strict=True)}
        rows = []
        for c, a in self.grid:
            r, f = receipts[c["id"], a], receipts[c["id"], "F"]
            if r is None or f is None:
                continue
            record = digest(
                [
                    self._key(c, a),
                    r["sha256"],
                    r["generation"],
                    self._key(c, "F"),
                    f["sha256"],
                    f["generation"],
                ]
            )
            rows.append(
                dict(
                    **c,
                    case_id=c["id"],
                    arm=a,
                    synthetic=self.toy,
                    record=record,
                    generation=r["generation"],
                    full_generation=f["generation"],
                    image_hash=r["sha256"],
                    image=str(self._image(c, a)),
                    full_image=str(self._image(c, "F")),
                )
            )
        return rows

    def _engine(self):
        from safetensors.torch import load, save

        key, spec, model = settings(self.host)
        env = self.assets
        extras = {}
        init = {"status": "unavailable", "independent": False, "passed": False}
        if self.toy:
            backend = Synthetic()
        else:
            prompts = sorted(
                {c["target"] for c in self.cases + self.checks + self.design["calibration"]}
            )
            release = Path(env["models"][self.host]["release"])
            backend = Native(spec, key, prompts, model["source"])
            extras["release"] = release
            if self.host in ("stepx4", COMPONENT) and env["initialization"]:
                initial = Path(env["initialization"]["path"])
                if self.host == COMPONENT:
                    learned = Path(env["learned"]["path"])
                    init = audit_stepx(
                        backend, release, initial, learned=learned, example=self.checks[0]
                    )
                    if not init["independent"] or not init["passed"]:
                        raise RuntimeError("no independent component validation")
                    extras.update(component_init=initial, learned=learned)
                elif self.qa:
                    try:
                        init = audit_stepx(backend, release, initial, example=self.checks[0])
                    except (KeyError, ValueError, FileNotFoundError) as exc:
                        init["error"] = str(exc)
        engine = Engine(backend, **extras)
        cal = self.qadir / "means.safetensors"
        if self.qa:
            prior = env.get("archives", {}).get(self.host)
            if prior:
                src = Path(prior["path"])
                if sha(src) != prior["sha256"]:
                    raise ValueError("changed calibration source")
                data = src.read_bytes()
                engine.restore(load(data))
            else:
                engine.calibrate(self.design["calibration"])
                data = save(engine.tensors())
            if not cal.exists():
                publish(cal, data)
            if compact_digest(load(cal.read_bytes())) != compact_digest(load(data)):
                raise ValueError("changed QA means")
        else:
            engine.restore(load(cal.read_bytes()))
        audit = engine.audit()
        if not self.toy and self.host != COMPONENT and audit["sites"] != model["sites"]:
            raise ValueError("site count drift")
        if len(set(audit["compact_fp32_bytes"].values())) != 1:
            raise ValueError("unequal static table storage")
        # Recheck the exact axis and scalar tables on reload, including sign choices.
        tables = {}
        for a in COMPACT:
            dest = self.qadir / (a + ".safetensors")
            current = engine.compact(a)
            if self.qa and not dest.exists():
                publish(dest, save(current))
            packed = load(dest.read_bytes())
            if compact_digest(current) != compact_digest(packed):
                raise ValueError(f"stale compact table {a}")
            tables[a] = dict(sha256=sha(dest), bytes=dest.stat().st_size)
        parity = [engine.parity(x) for x in self._parity_cases()]
        if not all(x["passed"] for x in parity) or (
            not self.toy and list(backend.times) != model["times"]
        ):
            raise ValueError("parity or timestep gate")
        receipt = dict(
            qa_cases=[digest(x) for x in self._parity_cases()],
            times=backend.times,
            source=None if self.toy else model["source"],
            means=sha(cal),
            table_files=tables,
            parity=parity,
            component_audit=init,
            dtype=str(next(engine.net.parameters()).dtype),
            calibration=digest(self.design["calibration"]),
        )
        if self.qa:
            seal(self.qadir / "geometry.json", self.binding, audit)
            seal(self.qadir / "parity.json", self.binding, receipt)
        return engine, receipt

    def generate(self):
        import torch

        _, trail = self._inventory(partial=True)
        remaining = self.grid[trail["generated"] :]
        if not remaining:
            return {}
        r = self.rates
        load_sec = (
            r["setup"] * 0.65 + (38 if self.qa else 2 + int(self.host == COMPONENT)) * r["generate"]
        )
        _reset_peak(self.toy)
        with torch.no_grad():
            with self.meter.block(
                "load+parity/" + self.host, load_sec, load_sec + len(remaining) * r["generate"]
            ):
                (engine, receipt), load_time = timer(self.toy, self._engine)
                invocation = self._record_invocation(receipt, trail)
                if self.qa:
                    engine.generate(self.checks[0], "F")
                    sync(self.toy)
                    self._profile("generation", load_time)
            try:
                for i in range(0, len(remaining), BATCH):
                    batch = remaining[i : i + BATCH]
                    generation = dict(**invocation, batch=i // BATCH)
                    with self.meter.block(
                        "generate/" + self.host,
                        len(batch) * r["generate"],
                        (len(remaining) - i) * r["generate"],
                    ):
                        for c, a in batch:
                            start = time.monotonic()
                            image = engine.generate(c, a)
                            sync(self.toy)
                            self._save(c, a, image, time.monotonic() - start, generation)
            finally:
                engine.close()
                del engine
                gc.collect()
        return self._profile("generation", load_time)

    def _profile(self, name, elapsed):
        data = dict(load=elapsed, peak_bytes=_peak(self.toy))
        if self.qa:
            path = self.path / (name + "-profile.json")
            if path.is_file():
                prior = unseal(path, self.binding)
                data = {k: max(v, prior[k]) if v is not None else None for k, v in data.items()}
            publish(
                path,
                dict(binding=self.binding, body=data, digest=digest([self.binding, data])),
                replace=True,
            )
        return data

    def _score_groups(self, rows):
        # Batch composition is fixed even on resume. Each group commits atomically.
        for j in range(0, len(rows), BATCH):
            batch = rows[j : j + BATCH]
            key = digest([self.binding, j, [r["record"] for r in batch]])
            yield self.path / "metrics" / f"{j:06}.json", key, batch

    def score(self):
        rows = self.rows()
        groups = [g for g in self._score_groups(rows) if not g[0].exists()]
        if not groups:
            return {}
        r = self.rates
        scorer = LocalScorer(self.assets.get("scorers"), self.toy)
        _reset_peak(self.toy)
        with self.meter.block("scorer-load/" + self.host, r["setup"] * 0.35):
            started = time.monotonic()
            if not self.toy:
                scorer._load()
            if self.qa:
                scorer.score(groups[0][2])
            sync(self.toy)
            load = time.monotonic() - started
            self._profile("scoring", load)
        for i, (path, key, batch) in enumerate(groups):
            with self.meter.block(
                "metrics/" + self.host,
                len(batch) * r["score"],
                (len(groups) - i) * BATCH * r["score"],
            ):
                try:
                    scored, elapsed = timer(self.toy, lambda scorer=scorer: scorer.score(batch))
                    if len(scored) != len(batch) or any(row["score_error"] for row in scored):
                        raise ValueError("scoring failure in " + str(path))
                except Exception as exc:
                    seal(
                        self.path / "failures" / f"{time.time_ns()}.json",
                        key,
                        dict(
                            batch=path.name,
                            records=[r["record"] for r in batch],
                            error=str(exc),
                            type=type(exc).__name__,
                        ),
                    )
                    raise
                metrics = [
                    {
                        k: row[k]
                        for k in (
                            "pick",
                            "dino",
                            "dino_embedding",
                            "semantic",
                            "foil_hit",
                            "score_error",
                            "detector_error",
                            "synthetic",
                            "record",
                        )
                    }
                    for row in scored
                ]
                seal(path, key, dict(seconds=elapsed, metrics=metrics))
        del scorer
        gc.collect()
        return self._profile("scoring", load)

    def scored(self, partial=False, *, audit=None):
        rows = self.rows(partial=partial, audit=audit)
        if partial and len(rows) != len(self.grid):
            if list((self.path / "metrics").glob("*.json")):
                raise ValueError("metric files exist without complete images")
            return [], []
        expected = set()
        out, times = [], []
        for path, key, batch in self._score_groups(rows):
            expected.add(path)
            if partial and not path.exists():
                continue
            record = unseal(path, key)
            values = record["metrics"]
            times.append(positive(record["seconds"]) / len(batch))
            for c, m in zip(batch, values, strict=True):
                if (
                    m["record"] != c["record"]
                    or m["synthetic"] is not self.toy
                    or m["score_error"]
                    or not np.isfinite([m["pick"], m["dino"]]).all()
                    or (not self.toy and m["semantic"] is not None)
                ):
                    raise ValueError("invalid score receipt")
                decode_embedding(m["dino_embedding"])
                out.append({**c, **m, "score_key": digest([key, m])})
        if set((self.path / "metrics").glob("*.json")) - expected:
            raise ValueError("unexpected score batch")
        return out, times

    def detect(self, paths):
        if self.toy:
            return
        from s68_detector import detector_rows

        rows, _ = self.scored()
        directory = self.path / "detector"
        if (self.path / "labels.json").exists():
            self._labels(rows)
            return
        import torch

        torch.cuda.empty_cache()
        options = {k: paths[k] for k in ("evaluator", "weights")}
        requests = detector_rows(rows)
        export_detector(requests, directory, **options)

        def charge(j, n, remaining):
            return self.meter.block(
                f"GenEval/{self.host}/{j}", n * self.rates["query"], remaining * self.rates["query"]
            )

        with offline_detector(paths["color_cache"]), detector_memory(self.qa) as memory:
            receipt = run_detector(
                directory,
                **options,
                python=paths["detector_python"],
                block_size=QUERIES,
                callback=charge,
            )
        enriched = import_detector(requests, directory, **options)
        if query_count(requests) != receipt["queries"] or any(
            r["detector_error"] for r in enriched
        ):
            raise ValueError("incomplete GenEval")
        seal(
            self.path / "labels.json",
            self.binding,
            dict(
                memory=memory,
                files=self._detector_hashes(),
                rows=dataset_digest(rows),
                labels=[[r["semantic"], r["foil_hit"]] for r in enriched],
            ),
        )

    def _detector_hashes(self):
        return {
            k: sha(self.path / "detector" / k)
            for k in ("manifest.json", "run.json", "complete.json", "results.jsonl")
        }

    def _labels(self, rows):
        receipt = unseal(self.path / "labels.json", self.binding)
        if receipt["rows"] != dataset_digest(rows) or receipt["files"] != self._detector_hashes():
            raise ValueError("changed GenEval inputs or output")
        for row, (label, foil) in zip(rows, receipt["labels"], strict=True):
            if (row["task"] == "unrelated" and (label, foil) != (None, None)) or (
                row["task"] != "unrelated" and (label not in LABELS or type(foil) is not bool)
            ):
                raise ValueError("GenEval coverage mismatch")
            row.update(semantic=label, foil_hit=foil)

    def joined(self, *, partial=False, audit=None):
        rows, times = self.scored(partial=partial, audit=audit)
        if not self.toy and (not partial or (self.path / "labels.json").exists()):
            self._labels(rows)
        features = {
            (r["pair"], r["direction"], r["arm"], r["seed"]): decode_embedding(r["dino_embedding"])
            for r in rows
        }
        if len(features) != len(rows):
            raise ValueError("duplicate observation")
        for row in rows:
            key = row["pair"], row["direction"], row["arm"]
            v = features[(*key, row["seed"])]
            w = features.get((*key, 1 - row["seed"]))
            row.update(
                label=row["semantic"],
                diversity=None if w is None else float(1 - np.clip(v @ w, -1, 1)),
            )
        return rows, times

    def proof(self):
        """Recompute on CPU for review and every resume, including the QA image checksums."""
        if not self.qa:
            raise ValueError("expected QA namespace")
        trail = {}
        rows, times = self.joined(audit=trail)
        geo = unseal(self.path / "geometry.json", self.binding)
        parity = unseal(self.path / "parity.json", self.binding)
        if (
            len(parity["parity"]) != 2
            or not all(p["passed"] for p in parity["parity"])
            or parity["means"] != sha(self.path / "means.safetensors")
            or any(
                parity["table_files"][a]["sha256"] != sha(self.path / (a + ".safetensors"))
                for a in COMPACT
            )
            or (self.host == COMPONENT and not parity["component_audit"]["passed"])
        ):
            raise ValueError("QA artifacts changed")
        return dict(
            geometry=digest(geo),
            parity=digest(parity),
            parity_file_sha256=sha(self.path / "parity.json"),
            generation_parity=trail,
            means=parity["means"],
            equal_norm_all=geo["equal_norm_all"],
            axes=geo["axes"],
            tables=parity["table_files"],
            component_status=parity["component_audit"]["status"],
            dataset=dataset_digest(rows),
            images=len(rows),
            metric_times=digest(times),
            labels=None if self.toy else sha(self.path / "labels.json"),
            images_receipts=digest([self._check(c, a) for c, a in self.grid]),
        )

    def benchmark(self, paths, *, verify=False):
        """Use disjoint QA only. Never feed synthetic rates into a GPU plan."""
        if not self.qa:
            raise ValueError("benchmark requires QA")
        complete = self.path / "complete.json"
        if complete.exists() or verify:
            data = unseal(complete, self.binding)
            if data["proof"] != self.proof() or data["synthetic"] is not self.toy:
                raise ValueError("QA changed")
            return data
        metrics = {}
        for name, fn in (("generation", self.generate), ("scoring", self.score)):
            f = self.path / (name + "-profile.json")
            profile = fn()
            if profile:
                seal(f, self.binding, profile)
            if not f.exists():
                raise ValueError("missing warmup/load profile; repeat QA under fresh root")
            metrics[name] = unseal(f, self.binding)
        self.detect(paths)
        proof = self.proof()
        raw = [self._check(c, a) for c, a in self.grid]
        rates = None
        if not self.toy:
            detector = read(self.path / "detector/complete.json")
            metrics["detector"] = detector
            metrics["detector_memory"] = unseal(self.path / "labels.json", self.binding)["memory"]
            rates = dict(
                generate=_rate([r["seconds"] for r in raw]),
                score=_rate(self.scored()[1]),
                query=_rate([b["seconds"] / b["queries"] for b in detector["timings"]]),
                png=max(r["size"] for r in raw),
                setup=max(
                    600.0, 1.5 * (metrics["generation"]["load"] + metrics["scoring"]["load"])
                ),
            )
        data = dict(proof=proof, synthetic=self.toy, rates=rates, profiles=metrics)
        seal(complete, self.binding, data)
        return data


@contextmanager
def detector_memory(enabled):
    """The detector runs in a different process. Sample total device use where supported."""
    profile = dict(sampled_device_peak_mib=None, interval_ms=500)
    exe = shutil.which("nvidia-smi")
    if not enabled or not exe:
        yield profile
        return
    import torch

    uuid = str(torch.cuda.get_device_properties(0).uuid)
    with tempfile.TemporaryFile(mode="w+t") as f:
        proc = subprocess.Popen(
            [
                exe,
                "-i",
                uuid,
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
                "-lms",
                "500",
            ],
            stdout=f,
            stderr=subprocess.DEVNULL,
        )
        try:
            yield profile
        finally:
            proc.terminate()
            proc.wait()
            f.seek(0)
            profile["sampled_device_peak_mib"] = max(
                (int(x) for x in f if x.strip().isdigit()), default=None
            )


@contextmanager
def offline_detector(cache):
    """Run S64's exact subprocess with offline HF settings and no Python socket downloads."""
    options = dict(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        PYTHONPATH=os.pathsep.join(filter(None, [str(HERE / "offline"), os.getenv("PYTHONPATH")])),
        OPEN_CLIP_CACHE_DIR=str(cache),
        HF_HUB_CACHE=str(cache),
        HUGGINGFACE_HUB_CACHE=str(cache),
    )
    before = {k: os.getenv(k) for k in options}
    try:
        os.environ.update(options)
        yield
    finally:
        for key, val in before.items():
            if val is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = val
