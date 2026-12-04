"""Image/video sampling and lossless output serialization."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

IMAGES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
VIDEOS = {".mp4", ".avi", ".mov", ".mkv", ".m4v"}


def discover(source: Path) -> list[Path]:
    source = Path(source)
    if not source.exists():
        raise FileNotFoundError(source)
    paths = [source] if source.is_file() else sorted(source.rglob("*"))
    result = [p for p in paths if p.is_file() and p.suffix.lower() in IMAGES | VIDEOS]
    if not result:
        raise ValueError(f"No supported images or videos in {source}")
    return result


def frames(path: Path, every_n_frames: int):
    if path.suffix.lower() in IMAGES:
        with Image.open(path) as image:
            yield image.convert("RGB"), None, None
        return
    import cv2
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {path}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        index = 0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if index % every_n_frames == 0:
                yield Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)), index, index / fps if fps > 0 else None
            index += 1
        if index == 0:
            raise ValueError(f"Video contains no decodable frames: {path}")
    finally:
        cap.release()


def run(source: Path, output: Path, predictor, *, every_n_frames: int = 30, input_paths=None) -> int:
    if every_n_frames < 1:
        raise ValueError("every_n_frames must be positive")
    paths = discover(source) if input_paths is None else list(input_paths)
    output = Path(output)
    source = Path(source).resolve()
    if source.is_dir() and output.resolve().is_relative_to(source):
        raise ValueError("Output directory must be outside the input directory")
    semantic_enabled = predictor.labels is not None
    depth_enabled = getattr(predictor, "depth_enabled", True)
    if not (semantic_enabled or depth_enabled):
        raise ValueError("Predictor must produce semantic labels or metric depth")
    output.mkdir(parents=True, exist_ok=False)
    if semantic_enabled:
        (output / "semantic").mkdir()
    provenance = {**predictor.provenance, "every_n_frames": every_n_frames,
                  "label_type": "model_generated_pseudo_label"}
    if depth_enabled:
        (output / "depth").mkdir()
        provenance.update(depth_units="meters", depth_encoding="float32_npy")
    if semantic_enabled:
        provenance["semantic_labels"] = predictor.labels
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    count = 0
    # Only a successful run gets a completed manifest. Partial outputs remain inspectable.
    with (output / "manifest.partial.jsonl").open("x") as manifest:
        for path in paths:
            with path.open("rb") as stream:
                source_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
            for image, frame_index, video_time_s in frames(path, every_n_frames):
                semantic, depth = predictor.predict(image)
                shape = (image.height, image.width)
                key = f"{count:08d}"
                depth_fields = {}
                if depth_enabled:
                    depth = np.asarray(depth, dtype=np.float32)
                    if depth.shape != shape:
                        raise ValueError("Prediction dimensions differ from input frame")
                    if not np.isfinite(depth).all() or (depth < 0).any():
                        raise ValueError("Depth prediction must be finite and nonnegative")
                    depth_path = f"depth/{key}.npy"
                    p10, p50, p90 = np.quantile(depth, [0.1, 0.5, 0.9])
                    depth_fields = {
                        "depth_path": depth_path,
                        "depth_p10_m": float(p10), "depth_p50_m": float(p50), "depth_p90_m": float(p90),
                    }
                semantic_fields = {}
                if semantic_enabled:
                    semantic = np.asarray(semantic)
                    if semantic.shape != shape:
                        raise ValueError("Prediction dimensions differ from input frame")
                    max_id = semantic.max()
                    if not np.issubdtype(semantic.dtype, np.integer) or semantic.min() < 0 or max_id > 65535:
                        raise ValueError("Semantic prediction must contain integer class IDs 0..65535")
                    sem_path = f"semantic/{key}.png"
                    mask_dtype = np.uint8 if max_id <= 255 else np.uint16
                    Image.fromarray(semantic.astype(mask_dtype)).save(output / sem_path)
                    classes, counts = np.unique(semantic, return_counts=True)
                    semantic_fields = {
                        "semantic_path": sem_path,
                        "semantic_fractions": {str(int(c)): float(n / semantic.size) for c, n in zip(classes, counts)},
                    }
                if depth_enabled:
                    np.save(output / depth_path, depth, allow_pickle=False)
                row = {"id": key, "source": str(path.resolve()), "source_sha256": source_sha256,
                       "frame_index": frame_index, "video_time_s": video_time_s,
                       "width": image.width, "height": image.height,
                       **depth_fields, **semantic_fields}
                manifest.write(json.dumps(row) + "\n")
                manifest.flush()
                count += 1
    (output / "manifest.partial.jsonl").rename(output / "manifest.jsonl")
    return count
