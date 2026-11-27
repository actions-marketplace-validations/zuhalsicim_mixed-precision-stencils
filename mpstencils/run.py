"""Run every case and variant from one config and write the results files.

    python -m mpstencils.run --config configs/full.json            # results/ and the README tables
    python -m mpstencils.run --config configs/smoke.json --results smoke-results --no-readme

Each (case, variant) is one job in a process pool. Every job rebuilds its initial conditions from the
case's seed, so all variants of a case see exactly the same cases.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import scipy

from . import advection, diffusion, shallow_water
from .engine import VARIANTS
from .stats import median_ci, paired

ROOT = Path(__file__).resolve().parents[1]
MODULES = {"diffusion": diffusion, "advection": advection, "shallow_water": shallow_water}


def job(case: str, cfg: dict, variant: str) -> dict:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    return MODULES[case].evaluate(cfg, variant)


def describe(key: str, vals):
    """Median and interval over the cases; drifts by their size, with the signed median beside it."""
    if not isinstance(vals, list):
        return vals
    if "drift" in key:
        x = np.asarray(vals)
        return median_ci(np.abs(x)) | {"signed_median": float(np.median(x)), "positive": int((x > 0).sum())}
    return median_ci(vals)


def summarise(raw: dict[str, dict], main: str, yardstick: str, baseline: str, threshold: float) -> dict:
    """Medians with intervals for every metric and step, and paired tests on the main metric."""
    out: dict = {"variants": {}, "paired_vs_" + baseline: {}, "rounding_vs_discretisation": {}}
    for name, r in raw.items():
        out["variants"][name] = {
            "description": VARIANTS[name].description,
            "seconds": r["seconds"],
            "lost_share": r["lost_share"],
            "steps": {
                step: {key: describe(key, vals) for key, vals in metrics.items()}
                for step, metrics in r["steps"].items()
            },
        }
    final = max(next(iter(raw.values()))["steps"], key=int)
    base = raw.get(baseline)
    for name, r in raw.items():
        m = r["steps"][final]
        ratio = np.asarray(m[main]) / np.asarray(m[yardstick])
        ci = median_ci(ratio)
        out["rounding_vs_discretisation"][name] = ci | {
            "rounding_below_discretisation": int((ratio < 1).sum()),
            "restores_float64": bool(ci["high"] < threshold),
        }
        if base is not None and name != baseline:
            out["paired_vs_" + baseline][name] = paired(m[main], base["steps"][final][main])
    out["final_step"] = final
    out["main_metric"], out["yardstick"], out["restore_threshold"] = main, yardstick, threshold
    return out


def environment() -> dict:
    try:
        cpu = subprocess.run(
            ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
            capture_output=True,
            text=True,
            timeout=30,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        cpu = ""
    return {
        "cpu": cpu or platform.processor(),
        "logical_cores": os.cpu_count(),
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": scipy.__version__,
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/full.json")
    ap.add_argument("--results", default="results")
    ap.add_argument("--no-readme", action="store_true", help="do not rewrite the README tables")
    args = ap.parse_args(argv)
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    out_dir = Path(args.results)
    (out_dir / "cases").mkdir(parents=True, exist_ok=True)
    threshold = config["restore_threshold"]
    start = time.perf_counter()

    jobs: list[tuple[str, str, dict, str]] = []  # (result key, module, cfg, variant)
    d = config["diffusion"]
    for v in d["variants"]:
        jobs.append(("diffusion", "diffusion", d, v))
    for amp in d["sweep"]["amplitudes_k"]:
        cfg = d | {"amplitude_k": amp, "cases": d["sweep"]["cases"]}
        for v in d["sweep"]["variants"]:
            jobs.append((f"diffusion-sweep:{amp}", "diffusion", cfg, v))
    a = config["advection"]
    for label, bg in a["backgrounds"].items():
        cfg = a | {"background": bg}
        for v in a["variants"][label]:
            jobs.append((f"advection:{label}", "advection", cfg, v))
    w = config["shallow_water"]
    for v in w["variants"]:
        jobs.append(("shallow_water", "shallow_water", w, v))

    raw: dict[str, dict[str, dict]] = {}
    with ProcessPoolExecutor(max_workers=config["workers"]) as pool:
        futures = {(key, v): pool.submit(job, mod, cfg, v) for key, mod, cfg, v in jobs}
        for (key, v), fut in futures.items():
            raw.setdefault(key, {})[v] = fut.result()
            print(f"{key:28s} {v:20s} {raw[key][v]['seconds']:7.1f} s", flush=True)

    def write(name: str, obj: dict) -> None:
        (out_dir / name).write_text(json.dumps(obj, indent=1) + "\n", encoding="utf-8")

    # Case 2: diffusion, and the amplitude sweep.
    diff = summarise(raw["diffusion"], "relative_error", "discretisation_relative", "f32", threshold)
    diff["config"] = {k: v for k, v in d.items() if k != "sweep"}
    diff["first_step"] = diffusion.first_step_increments(d)
    diff["sweep"] = {
        str(amp): {
            v: median_ci(raw[f"diffusion-sweep:{amp}"][v]["steps"][str(d["steps"])]["relative_error"])
            | {"lost_share": raw[f"diffusion-sweep:{amp}"][v]["lost_share"]}
            for v in d["sweep"]["variants"]
        }
        | {
            "discretisation_relative": median_ci(
                next(iter(raw[f"diffusion-sweep:{amp}"].values()))["steps"][str(d["steps"])]["discretisation_relative"]
            )
        }
        for amp in d["sweep"]["amplitudes_k"]
    }
    diff["sweep_config"] = d["sweep"]
    write("diffusion.json", diff)
    write("cases/diffusion.json", raw["diffusion"])

    # Case 1: advection, a pure tracer and the same bump on a 288 K background.
    adv = {"config": a, "runs": {}}
    for label in a["backgrounds"]:
        adv["runs"][label] = summarise(
            raw[f"advection:{label}"], "error_vs_exact_scheme", "discretisation_error", "f32", threshold
        )
        write(f"cases/advection-{label}.json", raw[f"advection:{label}"])
    write("advection.json", adv)

    # Case 3: shallow water.
    sw = summarise(raw["shallow_water"], "error_energy_norm", "discretisation_error_energy_norm", "f32", threshold)
    final = sw["final_step"]
    base = raw["shallow_water"]["f32"]["steps"][final]
    sw["paired_energy_drift_vs_f32"] = {
        name: paired(
            np.abs(r["steps"][final]["energy_drift_beyond_scheme"]), np.abs(base["energy_drift_beyond_scheme"])
        )
        for name, r in raw["shallow_water"].items()
        if name != "f32"
    }
    sw["config"] = w
    sw["float32_spacing_at_depth_m"] = float(np.spacing(np.float32(w["depth_m"])))
    write("shallow_water.json", sw)
    write("cases/shallow_water.json", raw["shallow_water"])

    env = environment() | {"workers": config["workers"], "config": args.config}
    env["wall_seconds"] = round(time.perf_counter() - start, 1)
    write("environment.json", env)
    print(f"done in {env['wall_seconds']} s")
    if not args.no_readme:
        subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "make_tables.py"), "--results", str(out_dir)], check=True
        )


if __name__ == "__main__":
    main()
