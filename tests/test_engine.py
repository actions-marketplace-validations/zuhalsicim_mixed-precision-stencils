# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Unit tests mirroring mpstencils/engine.py variants, save steps, and Kahan compensation."""

from __future__ import annotations

from typing import Any

import numpy as np

from mpstencils import diffusion
from mpstencils.engine import F32, F64, VARIANTS, integrate


def _diff_factory(dtype: np.dtype[Any]) -> Any:
    return diffusion.operator(dtype, 1.0, 1.0)


def test_integrate_saves_initial_state_and_tracks_lost_share() -> None:
    bg = np.array([[[[288.0]]]], dtype=F64)
    pert = np.array([[[[2.0e-5, -2.0e-5], [-2.0e-5, 2.0e-5]]]], dtype=F64)

    run_f32 = integrate(_diff_factory, "euler", bg, pert, 0.05, 10, VARIANTS["f32"], [0, 5, 10])
    assert set(run_f32.states) == {0, 5, 10}
    assert run_f32.lost_share == 1.0
    assert run_f32.lost == run_f32.nonzero > 0

    run_pert = integrate(_diff_factory, "euler", bg, pert, 0.05, 10, VARIANTS["f32-perturbation"], [0, 10])
    assert run_pert.lost_share == 0.0
    assert run_pert.lost == 0
    assert np.array_equal(run_f32.states[10], run_f32.states[0])
    assert float(np.abs(run_pert.states[10] - bg).max()) < 0.1 * float(np.abs(pert).max())


def test_kahan_variant_reports_none_lost_share_and_preserves_storage_dtype() -> None:
    assert VARIANTS["f32-kahan"].storage == F32
    bg = np.array([[[[288.0]]]], dtype=F64)
    pert = np.array([[[[1.0e-3, -1.0e-3], [-1.0e-3, 1.0e-3]]]], dtype=F64)

    run_kahan = integrate(_diff_factory, "rk4", bg, pert, 0.02, 12, VARIANTS["f32-kahan"], [12])
    run_f64 = integrate(_diff_factory, "rk4", bg, pert, 0.02, 12, VARIANTS["f64"], [12])
    assert run_kahan.lost_share is None
    np.testing.assert_allclose(run_kahan.states[12], run_f64.states[12], rtol=0, atol=5e-5)
