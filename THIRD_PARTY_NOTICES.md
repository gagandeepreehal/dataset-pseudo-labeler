# Third-party source and model attribution

## Vendored source snapshot

The optional depth preset includes metric-depth code from the original
pseudo-labeler at commit `60e0834ad679663f0da23a69878a0be41c45ba50`. The
standalone wrapper is available under the [MIT License](LICENSE). Original
source headers are retained.
`vendor-manifest.json` identifies the exact unmodified vendored files; empty
`__init__.py` files were added only to package namespace directories.

## Depth Anything V2 and DINOv2

Vendored metric-depth code under `src/indus_pseudo_labeler/vendor/` derives from
Depth Anything V2 by Lihe Yang, Bingyi Kang, Zilong Huang, Zhen Zhao, Xiaogang Xu,
Jiashi Feng, and Hengshuang Zhao (NeurIPS 2024), with DINOv2 components copyright
Meta Platforms, Inc. and affiliates. Source files retain their original copyright
and reference headers. Apache 2.0 text from the official Depth Anything V2
repository is retained at `licenses/Apache-2.0.txt`.

- Source: https://github.com/DepthAnything/Depth-Anything-V2
- DINOv2: https://github.com/facebookresearch/dinov2
- Exact outdoor metric weights: https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-VKITTI-Large/tree/070e97e4b80e317ec1d03c19927304f4091a180b

The named metric checkpoint's model card lists Apache 2.0. This statement is
specific to that checkpoint and does not relicense other Depth Anything weights.
Weights are downloaded separately and are not included in this repository.

## Mask2Former

Mask2Former by Bowen Cheng, Ishan Misra, Alexander G. Schwing, Alexander Kirillov,
and Rohit Girdhar, “Masked-attention Mask Transformer for Universal Image
Segmentation” (CVPR 2022). The semantic checkpoint uses a Swin-Large backbone and
was trained on Mapillary Vistas. Inference is through Hugging Face Transformers;
no Mask2Former repository source or weights are vendored here.

- Original project: https://github.com/facebookresearch/Mask2Former
- Exact weights: https://huggingface.co/facebook/mask2former-swin-large-mapillary-vistas-semantic/tree/4772b6bf101d91f2534c106dc524d906aeb3c68a
- Model-weight terms: https://github.com/facebookresearch/Mask2Former/blob/main/MODEL_ZOO.md#license

The original model zoo identifies downloadable model weights as CC BY-NC 4.0;
the project's code license and checkpoint terms are distinct. These weights are available only through the opt-in `--preset research` mode. The `--preset depth-only` option selects the separately licensed Apache-2.0 metric-depth checkpoint.
