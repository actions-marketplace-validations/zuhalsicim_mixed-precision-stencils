# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Unit tests mirroring mpstencils/verify.py convergence order helpers."""

from __future__ import annotations

import pytest

from mpstencils import verify


def test_orders_computes_exact_dyadic_ratios() -> None:
    observed = verify.orders([0.4, 0.1, 0.025, 0.00625])
    assert observed[0] is None
    for order in observed[1:]:
        assert order == pytest.approx(2.0, rel=1e-12)
