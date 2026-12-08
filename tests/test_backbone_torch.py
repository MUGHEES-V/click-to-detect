"""The one test that runs a real network. It skips when torch or the downloaded weights are missing."""
import os
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from clickdetect.features import extract

from synthetic import field


def weights_present() -> bool:
    home = Path(os.environ.get("TORCH_HOME", Path.home() / ".cache" / "torch"))
    return (home / "hub" / "checkpoints" / "shufflenetv2_x0.5-f707e7126e.pth").exists()


@pytest.mark.skipif(not weights_present(), reason="the ShuffleNetV2 weights have not been downloaded")
def test_shufflenet_features_have_the_expected_shape():
    from clickdetect.backbones import build
    b = build("shuffle-s2", threads=2)
    img, _, _ = field(width=320, height=160)
    fm = extract(b, img, 0)
    assert fm.feats.shape == (20, 40, 48)
    assert np.isfinite(fm.feats.astype(np.float32)).all()
