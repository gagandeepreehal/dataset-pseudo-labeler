# Standalone implementation

The harness reads images, samples video frames, and resolves camera paths in
trusted nuScenes-style infos pickles. It passes RGB frames to the selected
predictor, validates semantic and metric-depth outputs at the original frame
resolution, and writes predictions with per-frame metadata and run provenance.

The CLI accepts an importable predictor factory or an optional pretrained
preset. The base installation contains the input and output dependencies.
Install a model extra to use a preset, or install the requirements of your own
predictor in the same Python environment.

The optional metric-depth adapter uses the vendored architecture and transforms
recorded in `vendor-manifest.json`. The optional semantic adapter uses
Hugging Face Transformers. Checkpoint revisions and terms are listed in
`THIRD_PARTY_NOTICES.md`.
