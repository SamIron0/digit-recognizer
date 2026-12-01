const predictBtn = document.getElementById("predict");
const loadingMessage = document.getElementById("loadingMessage");
const resultMessage = document.getElementById("resultMessage");
const errorMessage = document.getElementById("errorMessage");

function round4(value) {
    return Math.round(value * 10000) / 10000;
}

function showResult(data) {
    const confidence = Number(data.confidence);
    if (!Number.isFinite(confidence)) {
        throw new Error("The model did not return a confidence score.");
    }
    if (confidence < 0.5) {
        resultMessage.textContent = "I'm not sure — try redrawing?";
        return;
    }
    const percent = Math.round(confidence * 100);
    resultMessage.textContent = "Prediction: " + data.digit + " (confidence " + percent + "%)";
}

async function loadModel() {
    if (typeof tf === "undefined") {
        throw new Error("TensorFlow.js did not load. Check the network connection and reload the page.");
    }
    await tf.setBackend("cpu");
    await tf.ready();
    const manifestResponse = await fetch("model/manifest.json");
    const weightResponse = await fetch("model/weights.bin");
    if (!manifestResponse.ok || !weightResponse.ok) {
        throw new Error("The model files could not be loaded. Serve this folder over http, not as a local file.");
    }
    const manifest = await manifestResponse.json();
    const weights = await weightResponse.arrayBuffer();
    return DigitModel.createDigitModel(manifest, weights);
}

const modelPromise = loadModel();

async function requestPrediction() {
    const gray = getCanvasGray();
    const pixels = DigitPreprocess.preprocess(gray.data, gray.width, gray.height);
    const model = await modelPromise;
    const probs = tf.tidy(function () {
        const input = tf.tensor(pixels, [1, 28, 28, 1]);
        return model.predict(input);
    });
    const values = await probs.data();
    probs.dispose();

    let digit = 0;
    for (let i = 1; i < values.length; i++) {
        if (values[i] > values[digit]) digit = i;
    }
    const probabilities = Array.from(values, round4);
    return {
        digit: digit,
        confidence: round4(values[digit]),
        probabilities: probabilities
    };
}

predictBtn.addEventListener("click", async function () {
    loadingMessage.hidden = false;
    predictBtn.disabled = true;
    resultMessage.textContent = "";
    errorMessage.textContent = "";

    try {
        const data = await requestPrediction();
        showResult(data);
    } catch (error) {
        errorMessage.textContent = error.message || "Something went wrong. Please try again.";
    } finally {
        loadingMessage.hidden = true;
        predictBtn.disabled = false;
    }
});
