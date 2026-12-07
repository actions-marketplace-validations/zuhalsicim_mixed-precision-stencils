---
title: 'mixed-precision-stencils: Measuring Where Single Precision Breaks in Geophysical Stencils Against Exact Discrete Solutions'
tags:
  - Python
  - numerical methods
  - floating-point arithmetic
  - mixed precision
  - climate modeling
  - gt4py
authors:
  - name: Zuhal Karadavut
    orcid: 0009-0008-0228-3282
    affiliation: 1
affiliations:
  - name: Independent Researcher, Germany
    index: 1
date: 07 December 2026
bibliography: paper.bib
---

# Summary

`mixed-precision-stencils` is a reproducible Python benchmark suite that quantifies where IEEE-754 single precision (`float32`) is safe in geophysical finite-difference and finite-volume stencils, where it fails due to catastrophic rounding of small state increments, and which mixed-precision formulations restore double-precision (`float64`) accuracy. Rather than comparing `float32` runs against `float64` approximations, the package evaluates every precision variant against the exact discrete solution of each linear constant-coefficient scheme computed per Fourier mode, paired with bootstrap confidence intervals and exact two-sided paired sign tests across 100 to 200 random initial conditions.

# Statement of need

Atmospheric, oceanic, and weather models increasingly adopt reduced-precision arithmetic (`float32` or mixed `float32`/`float64`) to alleviate memory-bandwidth bottlenecks on modern accelerators [@duben2014; @paxton2022]. Practitioners often assume that computing tendencies and time-step stages in `float64` while storing the prognostic state in `float32` eliminates rounding failure. Measuring whether a given mixed-precision scheme actually preserves physical accuracy requires isolating floating-point rounding error from spatial and temporal discretisation error.

`mixed-precision-stencils` provides a lightweight, CPU-reproducible testbed designed for scientific software engineers, climate model developers, and numerical analysts. It exposes a concrete failure mode common to atmospheric dynamical cores: adding small perturbations (such as a `0.01 K` temperature increment) to a large constant background (`288 K`) in `float32` causes increments below half a unit in the last place (`1.53e-05 K`) to round away to zero. In our diffusion benchmark over 1,000 steps, `84.5%` of all `float32` updates were lost entirely, yielding a rounding error of `386%` of the remaining perturbation. Computing the step in `float64` and storing back to `float32` still lost `84.7%` of updates in diffusion, and produced `3.06x` larger rounding error than all-`float32` on tracer advection over a `288 K` background across `100` of `100` random initial conditions (`p < 0.001`). Storing the perturbation (`T - 288 K`) in `float32` reduced the diffusion rounding error to `0.325%` of the scheme's own discretisation error.

# Software design and verification

The package implements three canonical geophysical stencil cases on doubly periodic grids (`mpstencils/advection.py`, `diffusion.py`, `shallow_water.py`):

1. **Tracer advection:** Third-order upwind-biased flux form with three-stage strong-stability-preserving Runge-Kutta (SSP-RK3), tested both with zero background and on a `288 K` background.
2. **Horizontal diffusion:** Second-order conservative flux form with forward Euler stepping (`0.01 K` perturbation on `288 K`).
3. **Linear shallow-water gravity waves:** Arakawa C-grid with energy-neutral Coriolis averaging and classical RK4 (`1,000 m` mean depth).

Six precision strategies are evaluated under a unified increment interface `q(n+1) = q(n) + dq` (`mpstencils/engine.py`): `f64`, `f32`, `f32-state-f64-step`, `f64-state-f32-tend`, `f32-kahan`, and `f32-perturbation`. For each case, `mpstencils/reference.py` constructs the exact discrete evolution operator per wavenumber from the spatial stencil's unit-impulse symbol and the integrator's stability polynomial, as well as the continuous analytical solution to quantify discretisation error.

A portability module (`mpstencils/portability.py`) implements the diffusion kernel as a `gt4py` field operator [@ben-nun2022] and verifies agreement against NumPy at every step. Continuous integration checks all scheme convergence orders, conservation invariants, and regenerates every result table from raw JSON outputs (`scripts/make_tables.py`) to guarantee zero drift between code and documentation.

# References
