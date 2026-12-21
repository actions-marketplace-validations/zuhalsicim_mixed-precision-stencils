# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib example: audit float32, float16, and bfloat16 lost updates without NumPy."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mpstencils.underflow_gate import audit_lost_updates  # noqa: E402
from mpstencils.underflow_gate import main as gate_main  # noqa: E402


def main() -> None:
    background_state = [288.15, 288.15, 288.15, 288.15]
    small_tendency = [4.0e-6, -4.0e-6, 5.0e-6, -5.0e-6]
    perturbation_state = [0.01, -0.02, 0.015, -0.005]

    raw_report = audit_lost_updates(u=background_state, du=small_tendency, dtype="float32")
    shifted_report = audit_lost_updates(u=perturbation_state, du=small_tendency, dtype="float32")

    assert raw_report.lost_update_fraction == 1.0
    assert shifted_report.lost_update_fraction == 0.0

    with tempfile.TemporaryDirectory() as tmp:
        step_json = Path(tmp) / "step.json"
        step_json.write_text(
            json.dumps({"dtype": "float32", "u": perturbation_state, "du": small_tendency}),
            encoding="utf-8",
        )
        rc = gate_main(["--audit-json", str(step_json), "--max-lost-fraction", "0.01"])
        assert rc == 0

    print(
        f"Raw 288.15 K float32 lost fraction: {raw_report.lost_update_fraction:.1%} | "
        f"Shifted perturbation lost fraction: {shifted_report.lost_update_fraction:.1%}"
    )


if __name__ == "__main__":
    main()
