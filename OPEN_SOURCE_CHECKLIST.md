# Open-Source Review Checklist

## Competition Format

- [x] `code/` exists and contains runnable Python source.
- [x] `code/requirements.txt` exists.
- [x] `code/README.md` documents environment setup, inference, validation, and optional training.
- [x] `report.pdf` exists.
- [x] `info.md` exists.
- [x] `generated_samples/` exists.
- [x] `generated_samples/` contains 100 trajectory directories.
- [x] Each generated trajectory contains `action.txt`, `joint.txt`, `instruction.txt`, and `video.mp4`.
- [x] `action.txt` and `joint.txt` text-format checks passed for row/column counts.
- [x] Full `validate_submission.py` check intentionally skipped per owner decision.

## Open-Source Readiness

- [x] Top-level `README.md` added.
- [x] `LICENSE` added.
- [x] `NOTICE.md` added for data, weights, and third-party dependency scope.
- [x] `CONTRIBUTING.md` added.
- [x] `SECURITY.md` added.
- [x] `.gitignore` added for data, checkpoints, caches, virtual environments, outputs, and secrets.
- [x] `.github/` issue and pull request templates added.
- [x] `MANIFEST.md` added.
- [x] `GITHUB_OPEN_SOURCE_PREP.md` added with repository name, description, topics, and publish steps.
- [x] Common secret-pattern scan completed for code and documentation.
- [x] No model weight files found in the core package.
- [x] No virtual environment or cache directory found in the core package.

## Items Requiring Human Confirmation

- [x] MIT License accepted by owner.
- [x] `generated_samples/` redistribution accepted by owner.
- [x] `技术文档1.md` included as a public sanitized version.
- [ ] Confirm whether personal/team identity should be added to `info.md` before final competition upload.
- [x] Final archive name does not need to be changed.
- [ ] If publishing optional checkpoints separately, add download link, extraction code if any, checksum, and license note.
