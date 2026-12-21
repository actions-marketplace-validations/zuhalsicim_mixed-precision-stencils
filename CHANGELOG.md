# Changelog

All notable changes to `mixed-precision-stencils` are documented in this file.

## [Unreleased]

### Added
- Added 1:1 unit tests mirroring `mpstencils/` (`test_engine.py`, `test_reference.py`, `test_verify.py`, `test_run.py`) alongside existing scheme, precision, nonlinear, portability, stats, and underflow-gate tests.
- Added runnable `examples/01_quickstart.py` and `examples/02_custom_array_audit.py` executed in CI.
- Added `NOTICE`, `scripts/check_spdx.py`, `ARCHITECTURE.md`, `SECURITY.md`, `.typos.toml`, `.github/pull_request_template.md`, and Zenodo DOI metadata in `CITATION.cff`.

## [1.1.0] - 2026-12-08

### Added
- Pure-stdlib IEEE-754 lost-update audit gate (`mpstencils/underflow_gate.py`), CLI (`stencil-underflow-audit`), and composite GitHub Action (`action.yml`).
- Manufactured discrete trajectory benchmark for nonlinear product flux (`mpstencils/nonlinear.py`).
- Full mixed-precision benchmark across advection, diffusion on `288 K`, and shallow-water gravity waves on `1000 m` depth with exact Fourier discrete references and `gt4py` verification.
