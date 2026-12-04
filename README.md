# Dataset Pseudo Labeler

A model-agnostic Python harness for generating semantic segmentation and
monocular metric-depth pseudo-labels. It handles images, sampled video frames,
recursive directories, and trusted nuScenes-style infos pickles. Each run
requires a predictor or an explicitly selected model preset.

## Install

Python 3.11 or newer.

```bash
git clone https://github.com/gagandeepreehal/dataset-pseudo-labeler.git
cd dataset-pseudo-labeler
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

## Use your own predictor

Make your predictor module importable in the same Python environment, then pass
its factory to `--predictor`.

```bash
pseudo-label ./images --output ./labels --predictor my_models:make_predictor
pseudo-label ./drive.mp4 --output ./video-labels --every-n-frames 30 \
  --predictor my_models:make_predictor --device cuda
```

The CLI calls `make_predictor(device=..., cache_dir=...)`. The factory returns an
object with the following interface.

| Member | Contract |
| --- | --- |
| `predict(image)` | Accepts a PIL RGB image and returns `(semantic, depth)`. Each enabled output is a two-dimensional array at the input image resolution. Return `None` for disabled outputs. |
| `labels` | A mapping of semantic class IDs to names, or `None` to skip semantic output. IDs range from 0 to 65535. |
| `depth_enabled` | Set to `False` for semantic-only output. Defaults to `True`. Depth values must be finite, nonnegative, and in meters. |
| `provenance` | A JSON-serializable mapping with predictor metadata such as model identity, checkpoint revision, or configuration. |

The Python API also accepts a predictor instance directly through
`indus_pseudo_labeler.pipeline.run(source, output, predictor)`. The existing
`indus-label` command and `python pseudo_label.py` script accept the same
options as `pseudo-label`.

## Optional model presets

Install the extra for the preset you want to use. Checkpoint downloads are
pinned to immutable revisions, SHA-256 checked, and cached.

| Preset | Install extra | Models |
| --- | --- | --- |
| `depth-only` | `.[depth]` | Depth Anything V2 Metric VKITTI Large, an outdoor depth model with an 80 m maximum. The selected weights are Apache 2.0. |
| `research` | `.[research]` | The same depth model plus Mask2Former Swin-Large for Mapillary Vistas segmentation. The semantic weights are CC BY-NC 4.0. |

```bash
pip install -e '.[depth]'
pseudo-label ./frame.jpg --output ./depth-labels --preset depth-only --device cpu

pip install -e '.[research]'
pseudo-label ./frame.jpg --output ./research-labels --preset research --device cuda
```

See the [third-party notices](THIRD_PARTY_NOTICES.md) for checkpoint revisions,
license terms, and upstream attribution.

## Outputs

Choose a new output directory outside the input directory. Directory inputs
are processed in sorted order. Video sampling starts at frame 0. A stride of 30
selects frames 0, 30, 60, and so on. The tool estimates `video_time_s` from frame
index and reported FPS.

Each run writes `provenance.json` and a `manifest.jsonl` with source paths and
SHA-256 hashes, dimensions, and video frame indices where applicable.

- Depth outputs are float32 `.npy` arrays in meters with per-frame depth
  percentiles in the manifest.
- Semantic outputs are 8- or 16-bit PNGs storing class IDs, with per-frame class
  fractions in the manifest and the label mapping in provenance.

If a run fails during prediction, completed outputs and
`manifest.partial.jsonl` remain available. A rerun requires a new output directory.

## Infos pickle workflow

For a nuScenes-style pickle containing `infos[*].cams[CAMERA].data_path`, pass
the image data root as the input. Use pickle files from trusted sources because
loading them executes Python.

```bash
pseudo-label ./data --info-pickle ./infos.pkl --camera CAM_FRONT \
  --output ./labels --predictor my_models:make_predictor
```

The harness predicts each unique camera image once and writes a new `infos.pkl`
in the output directory. It preserves existing metadata and adds the available
`depth_path` and `semantic_path` fields relative to the output directory. Input
image paths remain relative to the original data root.

## Development

```bash
pip install -e '.[test,depth]'
pytest -q
python -m build
```

Project-owned code is under the [MIT License](LICENSE). Vendored code and
downloaded model weights retain their [third-party terms](THIRD_PARTY_NOTICES.md).
