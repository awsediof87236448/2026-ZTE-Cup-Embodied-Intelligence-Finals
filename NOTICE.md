# Notice

## Project Scope

This repository contains code and generated samples for the JSZN-F embodied trajectory generation submission.

## Competition Data

The original `release/` dataset is not included in the open-source package. Users must obtain the official training and test data from the competition organizer and place it under `JSZN-F/release/`.

Generated samples under `generated_samples/` are produced for the competition task and should be used only in accordance with the competition rules and any applicable data terms.

## Model Weights

Checkpoint files are intentionally excluded from the package. The default retrieval-based method does not require a checkpoint. If optional trained weights are published separately, include the download link, checksum, training data source, license, and intended usage scope.

## Third-Party Dependencies

Runtime dependencies are listed in `code/requirements.txt`. Their licenses are controlled by the respective upstream projects.

Optional model references in the code include CLIP and CogVideoX-related configuration. The default reproducible path does not call remote APIs or external inference services.

## Personal or Secret Information

A pre-release text scan was performed for common secret patterns such as API keys, tokens, passwords, private keys, and hard-coded local absolute paths. No credential-like files or model weight files were found in the core package at the time of packaging.
