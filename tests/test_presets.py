import json
import sys

import numpy as np
import pytest
from PIL import Image

from indus_pseudo_labeler import cli, models


@pytest.mark.parametrize("research", [False, True])
def test_cli_preset_controls_semantic_output(monkeypatch, tmp_path, research):
    source = tmp_path / "frame.png"
    output = tmp_path / "output"
    Image.new("RGB", (3, 2)).save(source)
    expected_preset = "research" if research else "depth-only"

    class FakePredictor:
        def __init__(self, device, cache_dir, *, preset):
            assert preset == expected_preset
            self.labels = {0: "road"} if research else None
            self.provenance = {"preset": preset}

        def predict(self, image):
            shape = (image.height, image.width)
            semantic = np.zeros(shape, dtype=np.uint8) if research else None
            return semantic, np.full(shape, 5.5, dtype=np.float32)

    monkeypatch.setattr(models, "Predictor", FakePredictor)
    extra = ["--preset", expected_preset]
    monkeypatch.setattr(sys, "argv", ["indus-label", str(source), "--output", str(output), *extra])
    cli.main()

    row = json.loads((output / "manifest.jsonl").read_text())
    assert ("semantic_path" in row) is research
    assert ("semantic_fractions" in row) is research
    assert (output / "semantic").is_dir() is research
    assert row["depth_p50_m"] == 5.5
    provenance = json.loads((output / "provenance.json").read_text())
    assert provenance["preset"] == expected_preset
    assert ("semantic_labels" in provenance) is research


def test_depth_only_only_resolves_the_depth_checkpoint(monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")

    class StopBeforeLoadingWeights(Exception):
        pass

    def check_checkpoint(repo, filename, revision, cache_dir):
        assert (repo, revision) == (models.DEPTH_MODEL, models.DEPTH_REVISION)
        raise StopBeforeLoadingWeights

    monkeypatch.setattr(models, "verified_checkpoint", check_checkpoint)
    with pytest.raises(StopBeforeLoadingWeights):
        models.Predictor("cpu", preset="depth-only")


def test_cli_requires_an_explicit_predictor(monkeypatch, tmp_path, capsys):
    source = tmp_path / "frame.png"
    output = tmp_path / "output"
    Image.new("RGB", (3, 2)).save(source)
    monkeypatch.setattr(sys, "argv", ["indus-label", str(source), "--output", str(output)])

    def unexpected_model_load(*args, **kwargs):
        pytest.fail("CLI tried to initialize a model without explicit selection")

    monkeypatch.setattr(models, "Predictor", unexpected_model_load)
    with pytest.raises(SystemExit) as exc:
        cli.main()

    assert exc.value.code == 2
    assert "--predictor" in capsys.readouterr().err
    assert not output.exists()


def test_custom_semantic_predictor_runs_without_depth(monkeypatch, tmp_path):
    source = tmp_path / "frame.png"
    output = tmp_path / "output"
    Image.new("RGB", (3, 2)).save(source)
    (tmp_path / "my_predictor.py").write_text("""
import numpy as np

class Predictor:
    labels = {300: "road"}
    depth_enabled = False

    def __init__(self, device, cache_dir):
        self.provenance = {"device": device}

    def predict(self, image):
        return np.full((image.height, image.width), 300, dtype=np.uint16), None
""")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(sys, "argv", [
        "indus-label", str(source), "--output", str(output),
        "--predictor", "my_predictor:Predictor", "--device", "cpu",
    ])
    cli.main()

    row = json.loads((output / "manifest.jsonl").read_text())
    assert "depth_path" not in row
    assert not (output / "depth").exists()
    with Image.open(output / row["semantic_path"]) as mask:
        np.testing.assert_array_equal(np.asarray(mask), np.full((2, 3), 300))
    provenance = json.loads((output / "provenance.json").read_text())
    assert "depth_units" not in provenance
    assert provenance["device"] == "cpu"
