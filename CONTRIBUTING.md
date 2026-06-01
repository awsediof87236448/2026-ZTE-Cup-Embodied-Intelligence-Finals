# Contributing

## Development Setup

```powershell
cd JSZN-F\code
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Place official competition data under:

```text
JSZN-F/release/train
JSZN-F/release/test
JSZN-F/release/sample_result
```

Do not commit the official `release/` dataset, local outputs, checkpoints, virtual environments, or cache files.

## Validation Before Submitting Changes

Run the smoke test when dependencies and data are available:

```powershell
cd JSZN-F\code
$env:PYTHONUTF8='1'
.\.venv\Scripts\python.exe verify.py
```

Validate a generated submission:

```powershell
.\.venv\Scripts\python.exe validate_submission.py --submission ..\generated_samples
```

## Code Style

- Keep scripts runnable on Windows PowerShell.
- Prefer relative paths based on `code/config.py`.
- Keep generated artifacts out of source changes unless they are official release samples.
- Document any new dependency in `code/requirements.txt`.
