"""Label a trusted nuScenes-style infos pickle and preserve its other fields."""
import json
import pickle
from pathlib import Path

from .pipeline import IMAGES, run


def label_infos(info_file, data_root, output, predictor, *, camera="CAM_FRONT"):
    # Pickle executes Python during loading. The CLI documents trusted local input.
    with Path(info_file).open("rb") as stream:
        data = pickle.load(stream)
    root = Path(data_root).resolve()
    paths = []
    for info in data["infos"]:
        item = info["cams"][camera]
        path = (root / item["data_path"]).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Camera input must be inside the data root")
        if not path.is_file() or path.suffix.lower() not in IMAGES:
            raise ValueError(f"Unsupported camera image: {path}")
        paths.append(path)
    if not paths:
        raise ValueError("The infos pickle contains no camera images")
    # Repeated images get one prediction, and every infos row receives that result.
    count = run(root, Path(output), predictor, input_paths=list(dict.fromkeys(paths)))
    rows = {
        row["source"]: row
        for line in (Path(output) / "manifest.jsonl").read_text().splitlines()
        if (row := json.loads(line))
    }
    for info, path in zip(data["infos"], paths):
        item = info["cams"][camera]
        row = rows[str(path)]
        for key in ("depth_path", "semantic_path"):
            if key in row:
                item[key] = row[key]
    target = Path(output) / "infos.pkl"
    with target.open("xb") as stream:
        pickle.dump(data, stream, protocol=pickle.HIGHEST_PROTOCOL)
    return count
