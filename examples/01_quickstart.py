# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Quickstart example: compare all-float32 diffusion on 288 K against perturbation storage."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mpstencils import diffusion  # noqa: E402
from mpstencils.engine import F64, VARIANTS, Operator, integrate  # noqa: E402
from mpstencils.reference import discrete_exact  # noqa: E402


def main() -> None:
    cfg = {
        "n": 32,
        "r": 0.1,
        "cases": 4,
        "modes": 6,
        "kmax": 3,
        "amplitude_k": 0.01,
        "background_k": 288.0,
        "seed": 7,
    }
    setup = diffusion.setup(cfg)
    steps = 250
    nu = float(setup["nu"])
    dx = float(setup["dx"])
    dt = float(setup["dt"])

    def op_factory(dtype: np.dtype[np.floating]) -> Operator:
        return diffusion.operator(dtype, nu, dx)

    exact = discrete_exact(op_factory(F64), "euler", dt, setup["perturbation"], [steps])[steps]
    run_f32 = integrate(
        op_factory,
        "euler",
        setup["background"],
        setup["perturbation"],
        dt,
        steps,
        VARIANTS["f32"],
        [steps],
    )
    run_pert = integrate(
        op_factory,
        "euler",
        setup["background"],
        setup["perturbation"],
        dt,
        steps,
        VARIANTS["f32-perturbation"],
        [steps],
    )

    scale = float(np.sqrt((exact**2).mean()))
    err_f32 = float(np.sqrt(((run_f32.states[steps] - setup["background"] - exact) ** 2).mean())) / scale
    err_pert = float(np.sqrt(((run_pert.states[steps] - setup["background"] - exact) ** 2).mean())) / scale

    assert run_f32.lost_share is not None and run_f32.lost_share > 0.5
    assert run_pert.lost_share is not None and run_pert.lost_share < 1e-4
    assert err_pert < 1e-4 < err_f32

    print(
        f"f32 lost updates: {run_f32.lost_share:.1%}, rel error: {err_f32:.3f} | "
        f"f32-perturbation lost updates: {run_pert.lost_share:.4%}, rel error: {err_pert:.2e}"
    )


if __name__ == "__main__":
    main()
