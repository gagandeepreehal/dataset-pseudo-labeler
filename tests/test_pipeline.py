import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from indus_pseudo_labeler.pipeline import run


class Predictor:
    provenance = {"test_backend": True}
    labels = {0: "sky", 1: "road"}

    def predict(self, image):
        w, h = image.size
        semantic = np.ones((h, w), dtype=np.uint8)
        semantic[0] = 0
        return semantic, np.full((h, w), 12.5, dtype=np.float32)


def test_image_outputs_preserve_metric_depth_and_record_provenance(tmp_path):
    source = tmp_path / "images"
    source.mkdir()
    Image.new("RGB", (6, 4)).save(source / "frame.png")
    out = tmp_path / "labels"
    assert run(source, out, Predictor()) == 1
    row = json.loads((out / "manifest.jsonl").read_text())
    depth = np.load(out / row["depth_path"], allow_pickle=False)
    np.testing.assert_array_equal(depth, np.full((4, 6), 12.5, dtype=np.float32))
    mask = np.array(Image.open(out / row["semantic_path"]))
    assert mask.shape == depth.shape
    assert row["semantic_fractions"]["1"] == 0.75
    assert row["depth_p50_m"] == 12.5
    assert json.loads((out / "provenance.json").read_text())["test_backend"]
    with pytest.raises(FileExistsError):
        run(source, out, Predictor())


def test_video_sampling_uses_frame_indices(tmp_path):
    import cv2
    path = tmp_path / "video.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 4, (16, 16))
    assert writer.isOpened()
    for i in range(8):
        writer.write(np.full((16, 16, 3), i * 20, dtype=np.uint8))
    writer.release()
    out = tmp_path / "out"
    assert run(path, out, Predictor(), every_n_frames=3) == 3
    rows = [json.loads(line) for line in (out / "manifest.jsonl").read_text().splitlines()]
    assert [row["frame_index"] for row in rows] == [0, 3, 6]
    assert [row["video_time_s"] for row in rows] == [0, 0.75, 1.5]


def test_empty_input_creates_no_output(tmp_path):
    source = tmp_path / "empty"
    source.mkdir()
    with pytest.raises(ValueError, match="No supported"):
        run(source, tmp_path / "out", Predictor())
    assert not (tmp_path / "out").exists()


def test_invalid_predictions_are_rejected(tmp_path):
    source = tmp_path / "frame.png"
    Image.new("RGB", (6, 4)).save(source)
    class Bad(Predictor):
        def predict(self, image):
            return np.zeros((4, 6), dtype=np.uint8), np.full((4, 6), np.nan)
    with pytest.raises(ValueError, match="finite"):
        run(source, tmp_path / "out", Bad())
    assert not (tmp_path / "out/manifest.jsonl").exists()
