/*
 * Drawing surface for one digit.
 * getCanvasGray() returns the 280×280 bitmap as grayscale bytes, black ink on white.
 * getCanvasPNG() returns that same bitmap as a PNG data URL.
 */

const SIZE = 280;
const INK = 18;

const canvas = document.getElementById("drawingCanvas");
const ctx = canvas.getContext("2d", { alpha: false });
const scale = Math.max(1, Math.min(3, Math.round(window.devicePixelRatio || 1)));

let drawing = false;
let last = null;

function prepare() {
    canvas.width = SIZE * scale;
    canvas.height = SIZE * scale;
    ctx.setTransform(scale, 0, 0, scale, 0, 0);
    ctx.lineWidth = INK;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.strokeStyle = "#000000";
    fillWhite();
}

function fillWhite() {
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, SIZE, SIZE);
}

function point(event) {
    const rect = canvas.getBoundingClientRect();
    const width = canvas.clientWidth || rect.width;
    const height = canvas.clientHeight || rect.height;
    return {
        x: ((event.clientX - rect.left - canvas.clientLeft) / width) * SIZE,
        y: ((event.clientY - rect.top - canvas.clientTop) / height) * SIZE
    };
}

function samples(event) {
    const coalesced = event.getCoalescedEvents ? event.getCoalescedEvents() : null;
    return coalesced && coalesced.length ? coalesced : [event];
}

function stamp(at) {
    ctx.beginPath();
    ctx.fillStyle = "#000000";
    ctx.arc(at.x, at.y, INK / 2, 0, Math.PI * 2);
    ctx.fill();
}

function strokeTo(at) {
    ctx.beginPath();
    ctx.moveTo(last.x, last.y);
    ctx.lineTo(at.x, at.y);
    ctx.stroke();
    last = at;
}

function extend(event) {
    if (!last) return;
    for (const sample of samples(event)) strokeTo(point(sample));
}

function start(event) {
    if (!event.isPrimary || event.button !== 0) return;
    event.preventDefault();
    try {
        canvas.setPointerCapture(event.pointerId);
    } catch (error) {
        // Drawing still starts if this pointer id cannot be captured.
    }
    drawing = true;
    last = point(event);
    stamp(last);
}

function finish(event) {
    if (!drawing) return;
    if (event.type === "pointerup") extend(event);
    drawing = false;
    last = null;
    if (canvas.hasPointerCapture(event.pointerId)) {
        canvas.releasePointerCapture(event.pointerId);
    }
}

function resetReadout() {
    const loading = document.getElementById("loadingMessage");
    const result = document.getElementById("resultMessage");
    const error = document.getElementById("errorMessage");
    const predict = document.getElementById("predict");
    if (loading) loading.hidden = true;
    if (result) result.textContent = "";
    if (error) error.textContent = "";
    if (predict) predict.disabled = false;
}

function clearCanvas() {
    drawing = false;
    last = null;
    fillWhite();
    resetReadout();
}

function exportCanvas() {
    const out = document.createElement("canvas");
    out.width = SIZE;
    out.height = SIZE;
    const outCtx = out.getContext("2d", { alpha: false });
    outCtx.fillStyle = "#ffffff";
    outCtx.fillRect(0, 0, SIZE, SIZE);
    outCtx.drawImage(canvas, 0, 0, SIZE, SIZE);
    return out;
}

function getCanvasGray() {
    const pixels = exportCanvas().getContext("2d", { alpha: false }).getImageData(0, 0, SIZE, SIZE).data;
    const gray = new Uint8Array(SIZE * SIZE);
    for (let i = 0, p = 0; i < gray.length; i++, p += 4) {
        gray[i] = pixels[p];
    }
    return { data: gray, width: SIZE, height: SIZE };
}

function getCanvasPNG() {
    return exportCanvas().toDataURL("image/png");
}

prepare();

canvas.addEventListener("pointerdown", start, { passive: false });
canvas.addEventListener("pointermove", function (event) {
    if (!drawing) return;
    extend(event);
});
canvas.addEventListener("pointerup", finish);
canvas.addEventListener("pointercancel", finish);
canvas.addEventListener("lostpointercapture", function () {
    drawing = false;
    last = null;
});
canvas.addEventListener("contextmenu", function (event) {
    event.preventDefault();
});

document.getElementById("clear").addEventListener("click", clearCanvas);
