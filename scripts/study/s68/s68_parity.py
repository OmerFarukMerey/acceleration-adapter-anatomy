"""Replay the S68 numerical gates on CPU and check against the reviewed QA configuration."""

from __future__ import annotations

import math

from s63_plan import canon, digest
from s68_engine import TOL
from s68_plan import COMPONENT, settings


def _require(condition):
    if not condition:
        raise ValueError("incompatible generation parity receipt")


def _number(x):
    _require(type(x) in (int, float) and math.isfinite(x) and x >= 0)
    return x


def _error(pair, full=0.0):
    error, scale = pair
    _require(
        _number(error)
        <= TOL["layer_absolute_l2"]
        + TOL["layer_relative_l2"] * _number(scale)
        + TOL["projection_roundoff_relative_full"] * full
    )


def _layers(actual, expected, toy):
    _require(actual.keys() == expected.keys())
    for site, layer in actual.items():
        # Shapes, orientation, alpha/r and effective PEFT scale must be unchanged.
        numeric = {"checks", "operator_l2_and_reference"}
        _require(
            {k: v for k, v in layer.items() if k not in numeric}
            == {k: v for k, v in expected[site].items() if k not in numeric}
        )
        if not toy:
            _error(layer["operator_l2_and_reference"])
        checks = layer["checks"]
        _require([r["step"] for r in checks] == [0, 1, 2, 3])
        for r in checks:
            _error(r["branch_l2_and_reference"])
            _error(r["output_l2_and_reference"])
            live = r["live_l2_and_reference"]
            for axis in ("W", "A"):
                _error(live[axis], _number(live["unprojected_l2"]))


def validate(receipt, reference, *, host, toy, qa_cases, calibration):
    """Reference is the sealed QA receipt, itself checked against the lock by the caller.

    The maximum token lengths can change with a different inventory of encoded prompts.
    The optional decomposition diagnostic only runs in QA for the combined release.
    """
    model = settings(host)[2]
    _require(receipt["calibration"] == digest(calibration))
    _require(receipt["qa_cases"] == [digest(c) for c in qa_cases])
    _require(receipt["dtype"] == "torch.float32")
    _require(receipt["source"] == (None if toy else model["source"]))
    _require(receipt["times"] == ([4.0, 3.0, 2.0, 1.0] if toy else model["times"]))
    for key in ("means", "table_files", "calibration", "source", "dtype", "times"):
        _require(canon(receipt[key]) == canon(reference[key]))
    if host == COMPONENT:
        _require(receipt["component_audit"]["passed"] is True)
        _require(receipt["component_audit"]["independent"] is True)
    _require(len(receipt["parity"]) == len(qa_cases))
    for i, p in enumerate(receipt["parity"]):
        trusted = reference["parity"][i]
        _require(p["passed"] is True and p["synthetic"] is toy)
        _require(p["times"] == receipt["times"] and p["tolerances"] == TOL)
        _require(p["sites"] == len(p["layers"]) == (2 if toy else model["sites"]))
        _require(p["reference"] == trusted["reference"])
        if not toy:
            _require(p["reference"]["sha256"] == model["source"]["adapter_sha256"])
            _require(p["reference"]["adapter_revision"] == model["source"]["adapter_revision"])
            _require(p["reference"]["external_scale"] == model["source"]["scale"])
            _require(
                all(
                    0 < n <= limit
                    for n, limit in zip(p["token_lengths"], (77, 77, 256), strict=True)
                )
            )
        for k in ("prediction_relative_l2", "latent_relative_l2"):
            _require(len(p[k]) == 4 and all(_number(x) <= TOL["path_relative_l2"] for x in p[k]))
        _require(_number(p["image_mae_255"]) <= TOL["rgb_mae_255"])
        _layers(p["layers"], trusted["layers"], toy)
