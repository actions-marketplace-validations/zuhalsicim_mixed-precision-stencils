# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Unit tests mirroring mpstencils/reference.py and mpstencils/modes.py."""

from __future__ import annotations

import numpy as np

from mpstencils import diffusion, modes
from mpstencils.engine import F64
from mpstencils.reference import amplification, discrete_exact, symbol


def test_redraw_zero_wavenumbers_eliminates_all_zero_modes() -> None:
    rng = np.random.default_rng(19)
    wavenumbers = np.array([[[0, 0], [1, -2], [0, 0], [3, 0]]], dtype=np.int64)
    cleaned = modes.redraw_zero_wavenumbers(rng, wavenumbers, kmax=3)
    assert cleaned is wavenumbers
    assert not bool((cleaned == 0).all(axis=-1).any())
    assert int(np.abs(cleaned).max()) <= 3


def test_discrete_exact_semigroup_composition_across_multiple_steps() -> None:
    rng = np.random.default_rng(3)
    q0 = rng.normal(size=(1, 2, 8, 8)) * 0.01
    op = diffusion.operator(F64, 1.0, 2.0 * np.pi / 8.0)
    dt = 0.02

    sym = symbol(op, q0.shape)
    amp = amplification(op, "euler", dt, q0.shape)
    assert sym.shape == (2, 8, 8, 1, 1)
    assert amp.shape == (2, 8, 8, 1, 1)

    multi = discrete_exact(op, "euler", dt, q0, [0, 5, 12])
    np.testing.assert_allclose(multi[0], q0, rtol=0, atol=1e-15)
    step7_from_5 = discrete_exact(op, "euler", dt, multi[5], [7])[7]
    np.testing.assert_allclose(multi[12], step7_from_5, rtol=1e-13, atol=1e-15)
