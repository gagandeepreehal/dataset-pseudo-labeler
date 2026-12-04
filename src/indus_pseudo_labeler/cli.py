"""Command line entry point; --help does not load models."""
import argparse
from importlib import import_module
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Run a pseudo-labeling predictor on images, video frames, or dataset metadata.")
    parser.add_argument("input", type=Path, help="Image, video, or directory (recursive)")
    parser.add_argument("--output", required=True, type=Path, help="New output directory outside input directory")
    parser.add_argument("--every-n-frames", default=30, type=int, help="Video sampling stride (default: 30)")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0, or mps")
    parser.add_argument("--cache-dir", type=str)
    backend = parser.add_mutually_exclusive_group(required=True)
    backend.add_argument(
        "--predictor", metavar="MODULE:FACTORY",
        help="Import a predictor factory that accepts device and cache_dir",
    )
    backend.add_argument(
        "--preset", choices=("depth-only", "research"),
        help="Use an optional pretrained model preset",
    )
    parser.add_argument("--info-pickle", type=Path, help="Trusted local infos pickle; input is its image data root")
    parser.add_argument("--camera", default="CAM_FRONT", help="Camera key for the infos workflow")
    args = parser.parse_args()
    from .pipeline import discover, run
    if args.every_n_frames < 1:
        parser.error("--every-n-frames must be positive")
    if args.output.exists():
        parser.error("--output must be a new directory")
    if args.input.is_dir() and args.output.resolve().is_relative_to(args.input.resolve()):
        parser.error("--output must be outside the input directory")
    if args.info_pickle is None:
        discover(args.input)
    if args.predictor is not None:
        module, _, name = args.predictor.partition(":")
        if not module or not name:
            parser.error("--predictor must be MODULE:FACTORY")
        try:
            factory = getattr(import_module(module), name)
        except (ImportError, AttributeError) as exc:
            parser.error(f"Cannot import predictor {args.predictor}: {exc}")
        if not callable(factory):
            parser.error("--predictor must refer to a callable factory")
        predictor = factory(device=args.device, cache_dir=args.cache_dir)
    else:
        from .models import Predictor
        predictor = Predictor(args.device, args.cache_dir, preset=args.preset)
    if args.info_pickle is not None:
        from .info_pickle import label_infos
        count = label_infos(args.info_pickle, args.input, args.output, predictor, camera=args.camera)
    else:
        count = run(args.input, args.output, predictor, every_n_frames=args.every_n_frames)
    print(f"Labeled {count} frames in {args.output}")


if __name__ == "__main__":
    main()
