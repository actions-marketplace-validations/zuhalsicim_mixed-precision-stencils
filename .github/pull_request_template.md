## Summary

- What numerical mechanism, check, or stencil behavior does this change address?
- Which modules, tests, or decision records (`DECISIONS.md`) were updated?

## Verification

- [ ] `python scripts/check_spdx.py` passes
- [ ] `mypy`, `vulture`, and `lint-imports` pass
- [ ] `coverage run -m pytest -q` passes
- [ ] `python scripts/make_tables.py --check` and `python scripts/recount.py` pass
- [ ] `pre-commit run --all-files` passes
