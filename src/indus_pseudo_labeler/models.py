"""Optional pretrained predictors for metric depth and semantic segmentation."""
from __future__ import annotations

import hashlib
import importlib.metadata
from pathlib import Path

from . import __version__

import numpy as np

SEMANTIC_MODEL = "facebook/mask2former-swin-large-mapillary-vistas-semantic"
SEMANTIC_REVISION = "4772b6bf101d91f2534c106dc524d906aeb3c68a"
DEPTH_MODEL = "depth-anything/Depth-Anything-V2-Metric-VKITTI-Large"
DEPTH_REVISION = "070e97e4b80e317ec1d03c19927304f4091a180b"


def verified_checkpoint(repo: str, filename: str, revision: str, cache_dir=None):
    from huggingface_hub import HfApi, hf_hub_download
    info = HfApi().model_info(repo, revision=revision, files_metadata=True)
    if info.sha != revision:
        raise ValueError("Checkpoint revision did not resolve to the pinned commit")
    sibling = next(s for s in info.siblings if s.rfilename == filename)
    expected = getattr(sibling.lfs, "sha256", None)
    if not expected:
        raise ValueError(f"Missing checkpoint SHA-256 for {repo}/{filename}")
    path = Path(hf_hub_download(repo, filename, revision=revision, cache_dir=cache_dir))
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise IOError(f"Checkpoint SHA-256 mismatch: {repo}/{filename}")
    return path, actual


class Predictor:
    def __init__(self, device="auto", cache_dir=None, *, preset):
        if preset not in ("depth-only", "research"):
            raise ValueError(f"Unknown preset: {preset}")

        try:
            import huggingface_hub  # Required by verified_checkpoint.
            import torch
            from torchvision.transforms import Compose
        except ImportError as exc:
            extra = "research" if preset == "research" else "depth"
            raise RuntimeError(f"Install dataset-pseudo-labeler[{extra}] to use this preset") from exc
        from .vendor.depth_anything_v2.dpt import DepthAnythingV2
        from .vendor.dataset.transform import Resize, NormalizeImage, PrepareForNet

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        self.device = device
        self.semantic = None
        self.labels = None
        semantic_provenance = {}
        version_packages = ["torch", "torchvision", "numpy", "Pillow"]
        if preset == "research":
            try:
                from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation
            except ImportError as exc:
                raise RuntimeError("Install dataset-pseudo-labeler[research] to use the research preset") from exc
            _, semantic_sha = verified_checkpoint(
                SEMANTIC_MODEL, "model.safetensors", SEMANTIC_REVISION, cache_dir
            )
            self.processor = AutoImageProcessor.from_pretrained(
                SEMANTIC_MODEL, revision=SEMANTIC_REVISION, cache_dir=cache_dir
            )
            self.semantic = Mask2FormerForUniversalSegmentation.from_pretrained(
                SEMANTIC_MODEL, revision=SEMANTIC_REVISION, cache_dir=cache_dir, use_safetensors=True
            ).eval().to(device)
            self.labels = self.semantic.config.id2label
            semantic_provenance = {
                "semantic_model_id": SEMANTIC_MODEL,
                "semantic_model_revision": SEMANTIC_REVISION,
                "semantic_checkpoint_sha256": semantic_sha,
                "semantic_weights_license": "CC-BY-NC-4.0",
            }
            version_packages.append("transformers")

        depth_path, depth_sha = verified_checkpoint(
            DEPTH_MODEL, "depth_anything_v2_metric_vkitti_vitl.pth", DEPTH_REVISION, cache_dir
        )
        self.depth = DepthAnythingV2(encoder="vitl", features=256, out_channels=[256, 512, 1024, 1024], max_depth=80)
        self.depth.load_state_dict(torch.load(depth_path, map_location="cpu", weights_only=True))
        self.depth = self.depth.eval().to(device)
        self.transform = Compose([
            Resize(width=518, height=518, resize_target=False, keep_aspect_ratio=True,
                   ensure_multiple_of=14, resize_method="lower_bound", image_interpolation_method=3),
            NormalizeImage(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            PrepareForNet(),
        ])
        self.provenance = {
            "package_version": __version__, "preset": preset,
            **semantic_provenance,
            "depth_model_id": DEPTH_MODEL, "depth_model_revision": DEPTH_REVISION,
            "depth_checkpoint_sha256": depth_sha, "depth_weights_license": "Apache-2.0",
            "depth_encoder": "vitl", "depth_max_depth": 80,
            "device": device,
            "versions": {p: importlib.metadata.version(p) for p in version_packages},
        }

    def predict(self, image):
        import torch
        import torch.nn.functional as F
        image = image.convert("RGB")
        with torch.inference_mode():
            semantic = None
            if self.semantic is not None:
                inputs = self.processor(images=image, return_tensors="pt").to(self.device)
                result = self.semantic(**inputs)
                semantic = self.processor.post_process_semantic_segmentation(
                    result, target_sizes=[(image.height, image.width)]
                )[0].cpu().numpy().astype(np.uint8)
            array = np.asarray(image, dtype=np.float32) / 255.0
            tensor = torch.from_numpy(self.transform({"image": array})["image"]).unsqueeze(0).to(self.device)
            depth = self.depth(tensor)
            depth = F.interpolate(depth[:, None], (image.height, image.width), mode="bilinear", align_corners=True)
        return semantic, depth[0, 0].cpu().numpy().astype(np.float32)
