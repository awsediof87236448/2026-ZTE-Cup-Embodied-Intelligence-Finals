# Security Policy

## Reporting

Please report security issues privately to the repository maintainer before public disclosure.

## Sensitive Files

Do not commit:

- API keys, tokens, passwords, cookies, private keys, or `.env` files.
- Official competition raw data under `release/`.
- Model checkpoints under `checkpoints/`.
- Local generated outputs under `code/outputs/` or top-level `outputs/`.

Before publishing a new archive, run a text scan for common secret patterns and check that only intended files are included.
