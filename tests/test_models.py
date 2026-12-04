import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image


def test_vendored_sources_match_pinned_snapshot():
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / "vendor-manifest.json").read_text())
    for row in manifest["files"]:
        assert hashlib.sha256((root / row["destination"]).read_bytes()).hexdigest() == row["sha256"]


def test_adapter_preserves_rgb_and_resizes_to_original_frame():
    torch = pytest.importorskip("torch")
    from indus_pseudo_labeler.models import Predictor
    from indus_pseudo_labeler.vendor.dataset.transform import Resize, NormalizeImage, PrepareForNet
    from torchvision.transforms import Compose
    seen = []
    class Processor:
        def __call__(self, images, return_tensors):
            assert images.getpixel((0, 0)) == (255, 0, 0)
            class Inputs(dict):
                def to(self, device):
                    return self
            return Inputs()
        def post_process_semantic_segmentation(self, result, target_sizes):
            return [torch.ones(target_sizes[0], dtype=torch.int64)]
    predictor = Predictor.__new__(Predictor)
    predictor.device = "cpu"
    predictor.processor = Processor()
    predictor.semantic = lambda **kwargs: None
    predictor.transform = Compose([
        Resize(width=518, height=518, resize_target=False, keep_aspect_ratio=True,
               ensure_multiple_of=14, resize_method="lower_bound", image_interpolation_method=3),
        NormalizeImage(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        PrepareForNet(),
    ])
    def depth(tensor):
        seen.append(tensor)
        return torch.full((1, 3, 5), 12.5)
    predictor.depth = depth
    semantic, metric_depth = predictor.predict(Image.new("RGB", (31, 17), (255, 0, 0)))
    assert semantic.shape == metric_depth.shape == (17, 31)
    np.testing.assert_allclose(metric_depth, 12.5)
    tensor = seen[0]
    assert tensor.shape[-1] % 14 == tensor.shape[-2] % 14 == 0
    assert float(tensor[0, 0, 0, 0]) == pytest.approx((1 - 0.485) / 0.229)
    assert float(tensor[0, 2, 0, 0]) == pytest.approx((0 - 0.406) / 0.225)


def test_depth_network_can_import():
    pytest.importorskip("torch")
    from indus_pseudo_labeler.vendor.depth_anything_v2.dpt import DepthAnythingV2
    assert DepthAnythingV2.__name__ == "DepthAnythingV2"
