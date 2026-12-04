# Validation

## Initial extraction — 4 December 2026

- Seven CPU tests passed: image serialization, metric-depth preservation, video sampling, empty-input handling, invalid-depth rejection, vendored-source identity, RGB preprocessing/output resizing, and network import (some are combined assertions).
- Wheel and source distribution built successfully; wheel includes notices and license text.
- Installed wheel exposes `indus-label --help`.
- Both immutable Hugging Face model revisions and their LFS checkpoint SHA-256 values were verified against upstream metadata.
- At this initial stage, no pretrained checkpoint was downloaded and no full pretrained or CUDA inference run was performed. These tests used synthetic predictions and real preprocessing libraries.

## Earlier preset validation

- CLI tests exercise both presets with synthetic predictions. The depth-only preset omits semantic files and manifest fields, and the research preset preserves them.
- A model-loading test verifies that the depth-only preset requests the pinned depth checkpoint only.

Test environment for the original extraction: Python 3.11, torch 2.15.0, torchvision 0.29.2, transformers 4.57.6, huggingface-hub 0.36.2, NumPy 2.4.6, Pillow 13.0.0; macOS ARM64.

## Standalone workflow verification

- Both preset tests and the infos-pickle preservation test passed.
- The pinned pretrained metric-depth network completed CPU inference on a 48 by 32 synthetic RGB image. Its output was finite, nonnegative, and matched the input dimensions. Provenance recorded the SHA-256 and depth-only preset, and no semantic model or outputs were loaded.
- The infos workflow writes an additional pickle while preserving input tokens, timestamps, camera fields and dataset metadata.

## Harness validation

- The CLI requires an explicit predictor or preset before inference.
- An importable predictor produces semantic-only output with 16-bit class IDs.
- Both optional preset selections are exercised with synthetic predictions.
