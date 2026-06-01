# GitHub Open-Source Preparation

## Repository Theme

2026-中兴捧月-具身智能，决赛代码开源

## Recommended Repository Settings

- Repository name: `2026-zte-cup-embodied-intelligence-finals`
- Description: `2026-中兴捧月-具身智能，决赛代码开源：RAG-World 检索增强式具身轨迹生成世界模型`
- Visibility: Public
- README: Use existing `README.md`
- License: MIT
- Default branch: `main`
- Suggested topics:
  - `embodied-ai`
  - `world-model`
  - `robotics`
  - `trajectory-generation`
  - `retrieval-augmented-generation`
  - `zte-cup`
  - `python`

## Files Prepared for Publication

- `README.md`
- `LICENSE`
- `NOTICE.md`
- `CONTRIBUTING.md`
- `SECURITY.md`
- `MANIFEST.md`
- `OPEN_SOURCE_CHECKLIST.md`
- `GITHUB_OPEN_SOURCE_PREP.md`
- `.gitignore`
- `.github/`
- `code/`
- `generated_samples/`
- `report.pdf`
- `info.md`
- `技术文档1.md`
- `赛题.md`

## Files Excluded From Publication

- `DB1/`
- `outputs/`
- `release/`
- `checkpoints/`
- `code/outputs/`
- `code/checkpoints/`
- virtual environments and cache folders
- model weight files such as `*.pt`, `*.pth`, `*.ckpt`, `*.safetensors`

## Local Archive

The prepared review archive is:

```text
JSZN-F_open_source_review.zip
```

The archive keeps the source tree and generated samples, but excludes local runtime artifacts and defense-only materials.

## Manual Publish Steps If Git Is Unavailable

1. Create a public GitHub repository with the recommended name and description above.
2. Upload the repository contents from `open_source_release/JSZN-F/`.
3. If GitHub Web upload cannot preserve directories, install Git or GitHub Desktop and push the folder as a normal repository.
4. Add repository topics from the suggested topic list.
5. Confirm the rendered README, license detection, and file tree.

## Git Publish Steps If Git Is Installed Later

```powershell
cd C:\Download\具身智能-复赛\open_source_release\JSZN-F
git init
git branch -M main
git add .
git commit -m "Open source 2026 ZTE Cup embodied intelligence finals code"
git remote add origin https://github.com/<owner>/2026-zte-cup-embodied-intelligence-finals.git
git push -u origin main
```

Replace `<owner>` with the GitHub account or organization name.
