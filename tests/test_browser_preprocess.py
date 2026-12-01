"""The browser preprocess must match src.preprocess on the same grayscale bytes."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.preprocess import preprocess

ROOT = Path(__file__).resolve().parent.parent
JS = ROOT / "web" / "preprocess.js"


def _stroke(size, box, ink, background):
    img = np.full((size, size), background, np.uint8)
    r0, c0, r1, c1 = box
    img[r0:r1, c0:c1] = ink
    return img


def js_preprocess(image: np.ndarray) -> np.ndarray:
    raw = Path("/tmp") / "digit-preprocess-input.raw"
    raw.write_bytes(np.ascontiguousarray(image, dtype=np.uint8).tobytes())
    height, width = image.shape
    result = subprocess.run(
        ["node", str(JS), str(raw), str(width), str(height)],
        check=False,
        capture_output=True,
    )
    if result.returncode != 0:
        raise ValueError(result.stderr.decode() or "JavaScript preprocess failed")
    out = np.frombuffer(result.stdout, dtype="<f4")
    if out.size != 28 * 28:
        raise AssertionError(f"expected 784 outputs, got {out.size}")
    return out.reshape(1, 28, 28, 1)


def assert_matches(image: np.ndarray) -> None:
    expected = preprocess(image)
    actual = js_preprocess(image)
    np.testing.assert_array_equal(actual, expected)


def test_strokes_match_python():
    for background, ink in ((255, 0), (0, 255)):
        assert_matches(_stroke(40, (10, 16, 30, 24), ink, background))
    for box in ((2, 2, 10, 5), (1, 30, 99, 40)):
        assert_matches(_stroke(100, box, 0, 255))


@pytest.mark.parametrize("value", [0, 255])
def test_blank_image_raises(value):
    with pytest.raises(ValueError, match="No digit"):
        js_preprocess(np.full((28, 28), value, np.uint8))


def test_sample_images_match_python():
    samples = ROOT / "samples"
    paths = sorted(p for p in samples.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
    assert paths
    for path in paths:
        assert_matches(np.asarray(Image.open(path).convert("L")))
