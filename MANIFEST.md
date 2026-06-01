# Release Manifest

Release theme: 2026-中兴捧月-具身智能，决赛代码开源

## Core Competition Package

The open-source review package is prepared from `JSZN-F/` with the following core contents:

| Path | Purpose |
| --- | --- |
| `code/` | Reproducible Python source code and dependencies. |
| `code/README.md` | Detailed run instructions for training, inference, and validation. |
| `code/requirements.txt` | Python dependency list. |
| `report.pdf` | Competition technical report. |
| `info.md` | Method summary and submission notes. |
| `generated_samples/` | Generated sample outputs for 100 trajectories. |
| `README.md` | Open-source repository overview. |
| `LICENSE` | MIT license for source code. |
| `NOTICE.md` | Data, weights, and third-party notices. |
| `CONTRIBUTING.md` | Development and validation guidance. |
| `SECURITY.md` | Sensitive-file handling policy. |
| `.gitignore` | Local artifact exclusion rules. |
| `OPEN_SOURCE_CHECKLIST.md` | Human review checklist before publication. |
| `技术文档1.md` | Public sanitized technical notes. |

## Generated Sample Inventory

- Trajectory directories: 100
- Files per trajectory: `action.txt`, `joint.txt`, `instruction.txt`, `video.mp4`
- Text files: 300
- Video files: 100
- Total generated sample size at packaging time: about 107.5 MiB

## Excluded From Core Package

| Path or Pattern | Reason |
| --- | --- |
| `release/` | Official competition data; not redistributed. |
| `outputs/`, `code/outputs/` | Local runtime outputs. |
| `checkpoints/`, `code/checkpoints/`, `*.pt`, `*.pth`, `*.ckpt` | Model weights are excluded by competition instruction. |
| `.venv/`, `venv/`, `__pycache__/`, cache directories | Local environment and cache artifacts. |
| `DB1/` | Defense material package, not required for code open source or competition zip. |

## Pre-Release Checks Performed

- Checked top-level competition structure.
- Scanned core text files for common secret patterns and hard-coded local absolute paths.
- Confirmed no checkpoint or credential-like files were found in `JSZN-F/`.
- Confirmed `generated_samples/` contains 100 trajectory directories and no missing required text/video filenames.
- Confirmed `action.txt` and `joint.txt` in generated samples have 51 data rows plus header and 27 columns.
- Included `技术文档1.md` as a public sanitized version.

## Known Validation Gap

The current local Python environment does not have `opencv-python`, `pandas`, or `torch` installed. The lightweight text/file structure validation passed, but full video frame and resolution validation with `code/validate_submission.py` should be rerun after installing `code/requirements.txt`.
