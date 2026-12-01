/*
 * Browser port of src/preprocess.py.
 *
 * The resize step follows Pillow 11's 8-bit Lanczos path (support 3,
 * fixed-point coefficients with 22 fraction bits, horizontal pass then
 * vertical pass). Python's round() is half-to-even.
 */
(function (root, factory) {
    const api = factory();
    if (typeof module === "object" && module.exports) {
        module.exports = api;
    }
    root.DigitPreprocess = api;
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
    const PRECISION = 4194304; // 1 << 22
    const ROUND_BIAS = 2097152; // 1 << 21

    function pyRound(value) {
        const sign = value < 0 ? -1 : 1;
        const abs = Math.abs(value);
        const floor = Math.floor(abs);
        const fraction = abs - floor;
        let rounded;
        if (fraction > 0.5) {
            rounded = floor + 1;
        } else if (fraction < 0.5) {
            rounded = floor;
        } else {
            rounded = floor % 2 === 0 ? floor : floor + 1;
        }
        return sign * rounded;
    }

    function sinc(x) {
        if (x === 0) return 1;
        const pix = x * Math.PI;
        return Math.sin(pix) / pix;
    }

    function lanczos(x) {
        if (x >= -3 && x < 3) return sinc(x) * sinc(x / 3);
        return 0;
    }

    function precomputeCoeffs(inSize, in0, in1, outSize) {
        let scale = (in1 - in0) / outSize;
        let filterScale = scale;
        if (filterScale < 1) filterScale = 1;
        const support = 3 * filterScale;
        const ksize = Math.ceil(support) * 2 + 1;
        const bounds = new Int32Array(outSize * 2);
        const kk = new Float64Array(outSize * ksize);
        const inv = 1 / filterScale;

        for (let xx = 0; xx < outSize; xx++) {
            const center = in0 + (xx + 0.5) * scale;
            let xmin = Math.trunc(center - support + 0.5);
            if (xmin < 0) xmin = 0;
            let xmax = Math.trunc(center + support + 0.5);
            if (xmax > inSize) xmax = inSize;
            xmax -= xmin;
            const base = xx * ksize;
            let weight = 0;
            for (let x = 0; x < xmax; x++) {
                const w = lanczos((x + xmin - center + 0.5) * inv);
                kk[base + x] = w;
                weight += w;
            }
            if (weight !== 0) {
                for (let x = 0; x < xmax; x++) kk[base + x] /= weight;
            }
            bounds[xx * 2] = xmin;
            bounds[xx * 2 + 1] = xmax;
        }
        return { ksize: ksize, bounds: bounds, kk: kk };
    }

    function normalizeCoeffs(outSize, ksize, coeffs) {
        const fixed = new Int32Array(outSize * ksize);
        for (let i = 0; i < fixed.length; i++) {
            const scaled = coeffs[i] * PRECISION;
            fixed[i] = scaled < 0 ? Math.trunc(-0.5 + scaled) : Math.trunc(0.5 + scaled);
        }
        return fixed;
    }

    function clip8(sum) {
        const shifted = Math.floor(sum / PRECISION);
        if (shifted < 0) return 0;
        if (shifted > 255) return 255;
        return shifted;
    }

    function resampleHorizontal(src, srcWidth, rowOffset, outHeight, outWidth, spec) {
        const kk = normalizeCoeffs(outWidth, spec.ksize, spec.kk);
        const out = new Uint8Array(outWidth * outHeight);
        for (let yy = 0; yy < outHeight; yy++) {
            const srcRow = (yy + rowOffset) * srcWidth;
            for (let xx = 0; xx < outWidth; xx++) {
                const xmin = spec.bounds[xx * 2];
                const count = spec.bounds[xx * 2 + 1];
                const base = xx * spec.ksize;
                let sum = ROUND_BIAS;
                for (let x = 0; x < count; x++) {
                    sum += src[srcRow + xmin + x] * kk[base + x];
                }
                out[yy * outWidth + xx] = clip8(sum);
            }
        }
        return out;
    }

    function resampleVertical(src, srcWidth, outHeight, spec) {
        const kk = normalizeCoeffs(outHeight, spec.ksize, spec.kk);
        const out = new Uint8Array(srcWidth * outHeight);
        for (let yy = 0; yy < outHeight; yy++) {
            const ymin = spec.bounds[yy * 2];
            const count = spec.bounds[yy * 2 + 1];
            const base = yy * spec.ksize;
            for (let xx = 0; xx < srcWidth; xx++) {
                let sum = ROUND_BIAS;
                for (let y = 0; y < count; y++) {
                    sum += src[(y + ymin) * srcWidth + xx] * kk[base + y];
                }
                out[yy * srcWidth + xx] = clip8(sum);
            }
        }
        return out;
    }

    function resizeLanczos(src, inWidth, inHeight, outWidth, outHeight) {
        if (outWidth === inWidth && outHeight === inHeight) return src.slice();

        const horizontal = precomputeCoeffs(inWidth, 0, inWidth, outWidth);
        const vertical = precomputeCoeffs(inHeight, 0, inHeight, outHeight);
        let image = src;
        let width = inWidth;

        if (outWidth !== inWidth) {
            const first = vertical.bounds[0];
            const last = (outHeight - 1) * 2;
            const end = vertical.bounds[last] + vertical.bounds[last + 1];
            for (let i = 0; i < outHeight; i++) vertical.bounds[i * 2] -= first;
            image = resampleHorizontal(src, inWidth, first, end - first, outWidth, horizontal);
            width = outWidth;
        }

        if (outHeight !== inHeight) {
            image = resampleVertical(image, width, outHeight, vertical);
        }
        return image;
    }

    function preprocess(image, width, height) {
        const count = width * height;
        if (!width || !height || image.length < count) {
            throw new Error("Image dimensions do not match the pixel buffer");
        }

        const floatInput = image instanceof Float32Array || image instanceof Float64Array;
        let max = 0;
        for (let i = 0; i < count; i++) {
            if (image[i] > max) max = image[i];
        }

        const pixels = new Float32Array(count);
        let total = 0;
        const scale = floatInput && max <= 1 ? 255 : 1;
        for (let i = 0; i < count; i++) {
            const value = image[i] * scale;
            pixels[i] = value;
            total += value;
        }
        if (total / count > 127) {
            for (let i = 0; i < count; i++) pixels[i] = 255 - pixels[i];
        }

        const masked = new Uint8Array(count);
        let top = -1;
        let bottom = -1;
        let left = width;
        let right = -1;
        for (let y = 0; y < height; y++) {
            const row = y * width;
            for (let x = 0; x < width; x++) {
                const value = pixels[row + x];
                if (value > 127) {
                    masked[row + x] = value > 255 ? 255 : value | 0;
                    if (top < 0) top = y;
                    bottom = y;
                    if (x < left) left = x;
                    if (x > right) right = x;
                }
            }
        }
        if (top < 0) throw new Error("No digit found in image");

        const cropWidth = right - left + 1;
        const cropHeight = bottom - top + 1;
        const cropped = new Uint8Array(cropWidth * cropHeight);
        for (let y = 0; y < cropHeight; y++) {
            cropped.set(
                masked.subarray((y + top) * width + left, (y + top) * width + left + cropWidth),
                y * cropWidth
            );
        }

        let outHeight;
        let outWidth;
        if (cropHeight >= cropWidth) {
            outHeight = 20;
            outWidth = Math.max(1, pyRound((cropWidth * 20) / cropHeight));
        } else {
            outWidth = 20;
            outHeight = Math.max(1, pyRound((cropHeight * 20) / cropWidth));
        }
        const resized = resizeLanczos(cropped, cropWidth, cropHeight, outWidth, outHeight);

        let mass = 0;
        let sumY = 0;
        let sumX = 0;
        for (let y = 0; y < outHeight; y++) {
            const row = y * outWidth;
            for (let x = 0; x < outWidth; x++) {
                const value = resized[row + x];
                mass += value;
                sumY += y * value;
                sumX += x * value;
            }
        }
        if (mass === 0) throw new Error("No digit found in image");

        const offsetY = pyRound(14 - sumY / mass);
        const offsetX = pyRound(14 - sumX / mass);
        const canvas = new Float32Array(28 * 28);
        const y0 = Math.max(offsetY, 0);
        const x0 = Math.max(offsetX, 0);
        const y1 = Math.min(offsetY + outHeight, 28);
        const x1 = Math.min(offsetX + outWidth, 28);
        for (let y = y0; y < y1; y++) {
            for (let x = x0; x < x1; x++) {
                canvas[y * 28 + x] = resized[(y - offsetY) * outWidth + (x - offsetX)] / 255;
            }
        }
        return canvas;
    }

    return { preprocess: preprocess, resizeLanczos: resizeLanczos, pyRound: pyRound };
});

if (typeof require !== "undefined" && require.main === module) {
    const fs = require("fs");
    const raw = fs.readFileSync(process.argv[2]);
    const width = Number(process.argv[3]);
    const height = Number(process.argv[4]);
    try {
        const result = module.exports.preprocess(new Uint8Array(raw), width, height);
        process.stdout.write(Buffer.from(result.buffer, result.byteOffset, result.byteLength));
    } catch (error) {
        process.stderr.write(String(error.message || error));
        process.exit(1);
    }
}
