# Architecture

`mixed-precision-stencils` enforces a five-layer numerical kernel hierarchy via `import-linter` so PDE test cases stay mutually independent, every precision variant shares a single increment-addition time loop, and rounding error is measured against the exact discrete Fourier symbol `P(dt L(k))^n` rather than against another time-stepped run.

## Dataflow and Module Layers

```mermaid
flowchart TD
  Run["mpstencils/run.py (CLI & Multi-Process Runner)"] --> Verify["mpstencils/verify.py (Float64 Convergence & Conservation)"]
  Run --> Port["mpstencils/portability.py (gt4py Diffusion Kernel)"]
  Run --> Cases["advection.py | diffusion.py | shallow_water.py | nonlinear.py | stats.py"]
  Verify --> Cases
  Port --> Cases
  Cases --> Ref["mpstencils/reference.py (Exact Fourier Symbol P(dt L(k))^n) | mpstencils/modes.py"]
  Ref --> Engine["mpstencils/engine.py (Increment-Form RK Loop & Precision Variants)"]
  JSON["State u + Tendency du Arrays / JSON"] --> Gate["mpstencils/underflow_gate.py (Pure-Stdlib IEEE-754 Lost-Update Gate)"]
```

## Module Responsibilities

| Module | Layer | Responsibility |
| :--- | :--- | :--- |
| `mpstencils/engine.py` | 1 (Core) | Defines `Variant` (`f64`, `f32`, `f32-state-f64-step`, `f64-state-f32-tend`, `f32-kahan`, `f32-perturbation`), increment-form `euler`, `ssp_rk3`, and `rk4`, and `integrate` tracking `lost_share`. |
| `mpstencils/reference.py` & `modes.py` | 2 (Exact Reference) | Impulse-response Fourier symbol `symbol`, single-step amplification polynomial `amplification`, `discrete_exact`, and random periodic mode synthesis. |
| `mpstencils/advection.py`, `diffusion.py`, `shallow_water.py`, `nonlinear.py`, `stats.py` | 3 (Independent Cases) | Doubly periodic stencils, continuous PDE solutions, manufactured discrete nonlinear product-flux check, percentile bootstrap intervals, and exact sign / Wilcoxon tests. |
| `mpstencils/verify.py` & `portability.py` | 4 (Verification) | Grid-refinement order checks, `float64` invariant conservation checks, and `gt4py` field-operator parity against NumPy. |
| `mpstencils/run.py` | 5 (Orchestration) | Chunked `ProcessPoolExecutor` benchmark runner producing `results/*.json`. |
| `mpstencils/underflow_gate.py` | Standalone | Zero-dependency IEEE-754 ties-to-even rounding simulator (`float32`, `float16`, `bfloat16`), CLI (`stencil-underflow-audit`), and GitHub Action entrypoint. |

## Extension Guide

1. **Adding a New Linear PDE Stencil:** Create `mpstencils/<case>.py` implementing `setup(cfg)`, `operator(dtype, ...)`, and `evaluate(cfg, variant_name)`, add the module to the middle independence contract in `pyproject.toml` (`[tool.importlinter]`), and verify its convergence order in `mpstencils/verify.py`.
2. **Adding a New Mixed-Precision Storage Variant:** Add a `Variant` entry to `VARIANTS` in `mpstencils/engine.py` so every linear case automatically evaluates it against `discrete_exact` under identical seeded initial conditions.
3. **Auditing External Solver Arrays:** Pass any Python list or NumPy array pair `(u, du)` to `mpstencils.underflow_gate.audit_lost_updates` or serialize `{ "dtype": "float32", "u": [...], "du": [...] }` to `stencil-underflow-audit --audit-json`.
