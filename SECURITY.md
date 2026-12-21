# Security Policy

## Supported Versions

Security fixes are applied to the latest release on the `main` branch (`1.1.x`).

| Version | Supported |
| :--- | :--- |
| `1.1.x` | Yes |
| `< 1.1.0` | No |

## Reporting a Vulnerability

Please report security vulnerabilities privately rather than opening a public issue:

- Use GitHub Private Vulnerability Reporting at `https://github.com/zuhalsicim/mixed-precision-stencils/security/advisories/new`, or
- Email `sicimzuhal@gmail.com` with reproduction steps, affected files, and impact details.

You can expect an acknowledgment within 72 hours and a coordinated fix once verified.

## Automated Security Controls

- `mpstencils/underflow_gate.py` parses untrusted JSON payloads with `parse_constant` disabled for non-finite literals and uses only the Python standard library.
- Every push and pull request runs `zizmor`, `actionlint`, `gitleaks` across commit history, `CodeQL`, and weekly `pip-audit` advisory checks.
