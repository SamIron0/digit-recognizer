"""Write the saved Keras CNN as TensorFlow.js weights under web/model/.

Run from the repository root after retraining:

    python scripts/export_tfjs.py
"""

import json
from pathlib import Path

import numpy as np
from tensorflow import keras

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "digit_cnn.keras"
OUT_DIR = ROOT / "web" / "model"


def main() -> None:
    model = keras.models.load_model(MODEL_PATH)
    weighted = []
    for layer in model.layers:
        for weights in layer.get_weights():
            weighted.append(np.asarray(weights, dtype="<f4"))

    expected = [
        ("conv2d/kernel", (3, 3, 1, 32)),
        ("conv2d/bias", (32,)),
        ("conv2d_1/kernel", (3, 3, 32, 64)),
        ("conv2d_1/bias", (64,)),
        ("dense/kernel", (1600, 10)),
        ("dense/bias", (10,)),
    ]
    if [tuple(w.shape) for w in weighted] != [shape for _, shape in expected]:
        raise SystemExit(f"Unexpected weight shapes: {[w.shape for w in weighted]}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    blob = b"".join(weights.tobytes() for weights in weighted)
    (OUT_DIR / "weights.bin").write_bytes(blob)
    manifest = {
        "format": "digit-cnn-tfjs-weights",
        "source": "models/digit_cnn.keras",
        "architecture": {
            "input": [28, 28, 1],
            "conv": [
                {"filters": 32, "kernelSize": 3},
                {"filters": 64, "kernelSize": 3},
            ],
            "dense": 10,
            "dropout": 0.5,
        },
        "tensors": [
            {"name": name, "shape": list(shape), "dtype": "float32"}
            for name, shape in expected
        ],
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {len(blob)} bytes to {OUT_DIR}")


if __name__ == "__main__":
    main()
