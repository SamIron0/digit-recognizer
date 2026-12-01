/*
 * Rebuild the saved CNN in TensorFlow.js and load the exported weights.
 * Dropout is present so the layer list matches training; predict() turns it off.
 */
(function (root, factory) {
    const api = factory();
    if (typeof module === "object" && module.exports) {
        module.exports = api;
    }
    root.DigitModel = api;
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
    function createDigitModel(manifest, weightBuffer) {
        if (typeof tf === "undefined") {
            throw new Error("TensorFlow.js did not load. Check the network connection and reload the page.");
        }
        const architecture = manifest.architecture;
        const model = tf.sequential();
        architecture.conv.forEach(function (conv, index) {
            const config = {
                filters: conv.filters,
                kernelSize: conv.kernelSize,
                activation: "relu"
            };
            if (index === 0) config.inputShape = architecture.input;
            model.add(tf.layers.conv2d(config));
            model.add(tf.layers.maxPooling2d({ poolSize: 2 }));
        });
        model.add(tf.layers.flatten());
        model.add(tf.layers.dropout({ rate: architecture.dropout }));
        model.add(tf.layers.dense({ units: architecture.dense, activation: "softmax" }));

        const floats = new Float32Array(weightBuffer);
        let offset = 0;
        const tensors = manifest.tensors.map(function (spec) {
            const size = spec.shape.reduce(function (a, b) { return a * b; }, 1);
            const values = floats.slice(offset, offset + size);
            if (values.length !== size) {
                throw new Error("Weight file does not match the manifest");
            }
            offset += size;
            return tf.tensor(values, spec.shape);
        });
        if (offset !== floats.length) {
            throw new Error("Weight file does not match the manifest");
        }
        model.setWeights(tensors);
        tensors.forEach(function (tensor) { tensor.dispose(); });
        return model;
    }

    return { createDigitModel: createDigitModel };
});
