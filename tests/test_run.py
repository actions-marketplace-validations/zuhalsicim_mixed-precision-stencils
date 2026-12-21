# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Unit tests mirroring mpstencils/run.py chunk merging and summary aggregation."""

from __future__ import annotations

import pytest

from mpstencils import run


def test_merge_combines_chunks_and_summarise_computes_restore_verdict() -> None:
    part_a = {
        "variant": "f32",
        "seconds": 0.4,
        "lost": 30,
        "nonzero": 40,
        "lost_share": 0.75,
        "cases": 2,
        "steps": {"10": {"rounding": [0.5, 0.6], "discretisation": [0.1, 0.1], "mass_drift": [-0.02, 0.03]}},
    }
    part_b = {
        "variant": "f32",
        "seconds": 0.6,
        "lost": 10,
        "nonzero": 40,
        "lost_share": 0.25,
        "cases": 2,
        "steps": {"10": {"rounding": [0.4, 0.7], "discretisation": [0.1, 0.1], "mass_drift": [0.01, -0.04]}},
    }
    merged_f32 = run.merge([part_a, part_b])
    assert merged_f32["cases"] == 4
    assert merged_f32["lost"] == 40
    assert merged_f32["nonzero"] == 80
    assert merged_f32["lost_share"] == pytest.approx(0.5)
    assert len(merged_f32["steps"]["10"]["rounding"]) == 4

    merged_pert = {
        "variant": "f32-perturbation",
        "seconds": 0.8,
        "lost": 0,
        "nonzero": 80,
        "lost_share": 0.0,
        "cases": 4,
        "steps": {
            "10": {
                "rounding": [1e-5, 2e-5, 1.5e-5, 1.2e-5],
                "discretisation": [0.1, 0.1, 0.1, 0.1],
                "mass_drift": [1e-7, -1e-7, 2e-7, -2e-7],
            }
        },
    }
    summary = run.summarise(
        {"f32": merged_f32, "f32-perturbation": merged_pert},
        main="rounding",
        yardstick="discretisation",
        baseline="f32",
        threshold=0.01,
    )
    assert summary["final_step"] == "10"
    assert summary["rounding_vs_discretisation"]["f32"]["restores_float64"] is False
    assert summary["rounding_vs_discretisation"]["f32-perturbation"]["restores_float64"] is True
    assert "signed_median" in summary["variants"]["f32"]["steps"]["10"]["mass_drift"]
