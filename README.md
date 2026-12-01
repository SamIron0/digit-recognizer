# Handwritten Digit Recognizer

A web app that recognizes handwritten digits from 0 to 9. Draw a digit on the canvas, click **Predict**, and read the predicted digit with a confidence score. On this branch the page runs the CNN in the browser with TensorFlow.js, so GitHub Pages can host it without a server.

The project follows the MVP design in [PRD Handwritten Digit Recognizer (MVP).md](PRD%20Handwritten%20Digit%20Recognizer%20%28MVP%29.md).

## Features

1. **MNIST data pipeline** — Loads MNIST, scales pixels to float32 values in 0–1, reshapes images to `(28, 28, 1)`, and returns 54,000 training, 6,000 validation, and 10,000 test images. The validation split is the last 6,000 rows of the MNIST training set.
2. **Baseline model** — `src/baseline.py` fits logistic regression on random placeholder images from `fake_data()`. It is a separate script and is not used by the API or the web page.
3. **CNN model** — Two convolution layers, two max-pooling layers, dropout, and a 10-class softmax output. Input shape is `(28, 28, 1)`.
4. **Training** — Trains the CNN on MNIST for up to 15 epochs, stops early when validation loss stops improving (patience 3, best weights restored), and saves `models/digit_cnn.keras`, `models/metrics.json`, and `docs/training_curves.png`. Target test accuracy is at least 98%. The model saved in this repository has a recorded test accuracy of 99.20%.
5. **Evaluation** — Writes test accuracy and a short error analysis to `docs/evaluation.md`, plus `docs/confusion_matrix.png` and `docs/misclassified.png`.
6. **Preprocessing** — Turns a grayscale drawing into MNIST format: invert light backgrounds to white-on-black, drop pixels at or below 127, crop to the ink, scale the long side to 20 pixels, center the center of mass in a 28×28 canvas, and return `(1, 28, 28, 1)` float32 in 0–1. A blank image raises `ValueError`.
7. **Prediction API** — FastAPI `GET /health` and `POST /predict`. The model loads once at startup. A prediction returns the digit, confidence, and 10 class probabilities, each rounded to 4 decimal places. If `models/digit_cnn.keras` is missing or cannot be loaded, the API still starts and a stand-in model always predicts 7. `/health` then reports `"model_loaded": false`.
8. **Drawing canvas** — 280×280 canvas, black ink on white, pointer drawing, and a Clear button. `web/canvas.js` listens for pointer events.
9. **Browser prediction** — `web/app.js` reads the canvas, preprocesses it with `web/preprocess.js` (the same steps as `src/preprocess.py`, including Pillow's Lanczos resize), and runs `web/model/weights.bin` in TensorFlow.js. The page shows the digit, the confidence as a percentage, a loading state, an unsure message when confidence is below 0.5, and a readable error for a blank canvas. The FastAPI service in `api/main.py` is still available for local checks; the hosted page does not call it.
10. **Team handwriting QA** — 66 labeled photos in `samples/`, plus `tests/real_samples_eval.py`. The release target is at least 80% accuracy on these photos.

## Project structure

```text
handwritten-digit-recognizer/
├── api/main.py                 # FastAPI /health and /predict
├── docs/
│   ├── test_plan.md            # QA checklist
│   ├── team-playbook.md        # Work-package notes
│   ├── evaluation.md           # MNIST evaluation write-up
│   ├── training_curves.png     # Accuracy and loss curves from training
│   ├── confusion_matrix.png    # Confusion matrix
│   └── misclassified.png       # Grid of misclassified digits
├── models/
│   ├── digit_cnn.keras         # Trained CNN, tracked in git
│   └── metrics.json            # Validation and test accuracy from training
├── requirements.txt
├── samples/                    # 66 team handwriting images
├── src/
│   ├── data.py                 # MNIST load, normalize, reshape, split
│   ├── baseline.py             # Logistic regression on placeholder data
│   ├── model.py                # CNN architecture
│   ├── train.py                # Training script
│   ├── evaluate.py             # Accuracy and error analysis
│   └── preprocess.py           # Canvas image to MNIST tensor
├── tests/
│   ├── real_samples_eval.py    # Accuracy on samples/
│   ├── test_api.py             # API tests
│   └── test_preprocess.py      # Preprocessing tests
├── scripts/
│   └── export_tfjs.py          # Keras weights -> web/model/weights.bin
└── web/
    ├── index.html              # Page (canvas is 280×280)
    ├── style.css
    ├── canvas.js               # Pointer drawing and Clear
    ├── preprocess.js           # Browser port of src/preprocess.py
    ├── model.js                # TensorFlow.js CNN
    ├── app.js                  # Predict flow
    └── model/
        ├── manifest.json       # Layer shapes for the exported weights
        └── weights.bin         # float32 kernels and biases
```

## Requirements

- Python 3.10, 3.11, or 3.12. `tensorflow==2.16.2` does not install on Python 3.13 or 3.14.
- Git
- A terminal
- A modern browser
- Internet access for the clone, `pip install`, and the first MNIST download

On macOS, `python3 --version` may print 3.14. That interpreter can serve the static page, and it cannot create the project environment. Use a 3.10–3.12 binary for the virtual environment. Homebrew’s Python 3.12 is often not on `PATH`; the Intel Homebrew binary is `/usr/local/opt/python@3.12/bin/python3.12`, and the Apple Silicon binary is `/opt/homebrew/opt/python@3.12/bin/python3.12`.

The first `pip install` is the slow step. Training is optional because `models/digit_cnn.keras` is already in the repository.

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/SamIron0/digit-recognizer.git
cd digit-recognizer
```

### 2. Create a virtual environment and install dependencies

Activate this environment in every terminal that runs `python`, `uvicorn`, `pytest`, training, or evaluation. The static page server does not need it.

#### Windows PowerShell

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks script activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
```

#### macOS or Linux

`python3.12` must be Python 3.10, 3.11, or 3.12. If `python3.12` is not found, call the Homebrew binary shown above.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

After activation, `python` is the virtual environment interpreter. `python --version` should print 3.10, 3.11, or 3.12.

## Run the page

Prediction runs in the browser. The virtual environment is not required for this path. TensorFlow.js is loaded from a CDN, so the first open needs a network connection. Serve the folder over HTTP; opening `index.html` as a file blocks the weight fetch.

From the repository root:

```bash
python3 -m http.server 5500
```

Open `http://localhost:5500`. The root page sends you to `web/`.

1. Draw one digit. Ink is black. The canvas is 280×280.
2. Click **Predict**. The first click waits for the model weights to load.
3. Read the digit and the confidence percentage.
4. Click **Clear** and try another digit.

A blank canvas shows `No digit found in image`.

## Published page

The page that stays reachable when GitHub Pages is blocked is:

`https://digit-recognizer-rho.vercel.app`

It is the `web/` folder, deployed to Vercel. Draw a digit and click **Predict** there. The first prediction downloads TensorFlow.js, so that visit needs a network connection.

GitHub Pages also publishes this branch at `https://samiron0.github.io/digit-recognizer/`. Some networks time out connecting to those servers. Use the Vercel link when that happens. The root `index.html` on GitHub Pages redirects to `web/`, and `.nojekyll` is present so Pages serves `weights.bin` as a plain file.

After a retrain, export the new weights and commit them on this branch:

```bash
python scripts/export_tfjs.py
```

## Run the API

The saved model is enough to serve real predictions. Keep the virtual environment activated in the API terminal. The hosted page does not use this server.

### 1. Start the API

From the repository root:

```bash
uvicorn api.main:app --reload
```

The API listens at `http://127.0.0.1:8000`.

- Swagger UI: `http://localhost:8000/docs`
- Health check: `http://localhost:8000/health`

```bash
curl http://localhost:8000/health
```

```json
{
  "status": "ok",
  "model_loaded": true,
  "preprocess": "real"
}
```

`"model_loaded": true` means the Keras file loaded. `"preprocess": "real"` means `src.preprocess.preprocess` imported. Both should be true before you trust an API prediction.

### Prediction request

The `image` field accepts raw base64 or a canvas data URL (`data:image/png;base64,...`).

From Windows PowerShell, with a PNG named `image.png` in the current directory:

```powershell
$base64 = [Convert]::ToBase64String([IO.File]::ReadAllBytes(".\image.png"))
$body = @{ image = $base64 } | ConvertTo-Json
Invoke-RestMethod -Uri "http://localhost:8000/predict" -Method Post -ContentType "application/json" -Body $body
```

A successful response has this shape. The digit and the probabilities come from the model, and each number is rounded to 4 decimal places:

```json
{
  "digit": 7,
  "confidence": 0.9912,
  "probabilities": [0.0001, 0.0002, 0.0004, 0.0011, 0.0003, 0.0021, 0.0008, 0.9912, 0.0024, 0.0014]
}
```

An empty `image` string, invalid base64, non-image bytes, and a blank canvas return `{"error": "message"}` with status 400. A missing body, a missing `image` field, or a mistyped `image` field returns 422 with the same error shape.

## Check the data

From the repository root, with the virtual environment activated:

```bash
python -c "from src.data import load_data; (xt,_),(xv,_),(xs,_)=load_data(); print(xt.shape, xv.shape, xs.shape)"
```

Expected shapes:

- Training images: `(54000, 28, 28, 1)`
- Validation images: `(6000, 28, 28, 1)`
- Test images: `(10000, 28, 28, 1)`

The first run downloads MNIST.

## Train the model

Training replaces the saved model. Skip this step when you only want to run the app.

From the repository root, with the virtual environment activated:

```bash
python -m src.train
```

This fits the CNN, uses early stopping, and writes:

- `models/digit_cnn.keras`
- `models/metrics.json`
- `docs/training_curves.png`

Stop `uvicorn` and start it again after training. `--reload` restarts the process when Python files change. Saving `models/digit_cnn.keras` leaves the already loaded model in memory.

## Evaluate the model

From the repository root, with the virtual environment activated:

```bash
python -m src.evaluate
```

This regenerates:

- `docs/confusion_matrix.png`
- `docs/misclassified.png`
- `docs/evaluation.md`

The evaluation report already in the repository records **99.20%** test accuracy (80 of 10,000 MNIST test images misclassified).

## Tests and handwriting accuracy

From the repository root, with the virtual environment activated:

```bash
python -m pytest tests/test_api.py tests/test_preprocess.py -v
```

```bash
python -m tests.real_samples_eval
```

The sample script reads every image directly under `samples/`, takes the label from the first character of the filename, and runs the same decode, preprocess, and predict path as the API. It prints per-digit accuracy and overall accuracy. The release bar is at least 80%.

The API tests cover `/health`, valid PNGs, canvas data URLs, transparent PNGs, CORS, malformed input, and a blank canvas.

## Handwriting samples

Team photos live in `samples/`, one digit per file:

```text
samples/<digit>_<person>_1.jpeg
```

Example: `samples/7_king_1.jpeg` is a photo of the digit 7. There are 66 images, covering digits 0 through 9.

The manual checklist for drawing, prediction, edge cases, and a fresh clone is [docs/test_plan.md](docs/test_plan.md).

Release targets:

- at least 98% accuracy on the MNIST test set (the saved model is at 99.20%)
- at least 80% accuracy on these 66 photos
- a fresh clone runs from this README in under 10 minutes when it uses the saved model

Installing TensorFlow and retraining from scratch both take longer than that run path.

## Troubleshooting

- **`python` is not recognized:** On Windows, create the environment with `py -3.12`. On macOS and Linux, `python` exists after `source .venv/bin/activate`. The page server can use `python3 -m http.server 5500` without the virtual environment.
- **`python3.12` is not found:** Call the Homebrew 3.12 binary, then activate `.venv`. Do not create the environment with Python 3.13 or 3.14.
- **TensorFlow fails to install:** Use Python 3.10, 3.11, or 3.12, and activate the virtual environment before `pip install`. `tensorflow==2.16.2` does not install on Python 3.13 or 3.14.
- **`/health` reports `"model_loaded": false`:** `models/digit_cnn.keras` is missing or failed to load, and every prediction is the stand-in digit 7. Run `python -m src.train` from the repository root, then start `uvicorn` again.
- **MNIST download fails:** Retry with internet access. Later runs reuse the Keras cache.
- **The page says TensorFlow.js did not load:** The CDN script did not arrive. Reload with a network connection.
- **The page says the model files could not be loaded:** Serve the repository with `python3 -m http.server 5500` and open `http://localhost:5500`. A `file://` URL cannot fetch `weights.bin`.
- **`Address already in use` on port 5500:** The page server is already running. Open `http://localhost:5500`, or stop the old process and start it again.
- **A blank canvas returns an error:** Draw a digit in dark ink, then predict again. The message is `No digit found in image`.

## API contract

| Item | Contract |
| --- | --- |
| Health endpoint | `GET /health` |
| Health body | `{"status": "ok", "model_loaded": true, "preprocess": "real"}` |
| Prediction endpoint | `POST /predict` |
| Request body | `{"image": "<base64 PNG or canvas data URL>"}` |
| Success response | `{"digit": 0-9, "confidence": float, "probabilities": [10 floats]}`, values rounded to 4 decimal places |
| Error response | `{"error": "message"}` with status 400 or 422 |
| Model input | `(1, 28, 28, 1)`, float32, values from 0 to 1, white digit on black |
