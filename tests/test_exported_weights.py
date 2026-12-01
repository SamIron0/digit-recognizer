"""web/model/weights.bin must be the saved Keras CNN, in layer order."""

from pathlib import Path

import numpy as np
from tensorflow import keras

ROOT = Path(__file__).resolve().parent.parent


def test_exported_weights_match_keras_file():
    model = keras.models.load_model(ROOT / "models" / "digit_cnn.keras")
    expected = b"".join(
        np.asarray(weights, dtype="<f4").tobytes()
        for layer in model.layers
        for weights in layer.get_weights()
    )
    actual = (ROOT / "web" / "model" / "weights.bin").read_bytes()
    assert actual == expected
