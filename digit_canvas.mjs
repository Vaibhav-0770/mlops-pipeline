function modelPixels(canvas, context) {
    const size = canvas.width;
    const pixels = context.getImageData(0, 0, size, size).data;
    let left = size;
    let top = size;
    let right = -1;
    let bottom = -1;
    for (let y = 0; y < size; y++) {
        for (let x = 0; x < size; x++) {
            if (pixels[(y * size + x) * 4 + 3] < 32) continue;
            left = Math.min(left, x);
            top = Math.min(top, y);
            right = Math.max(right, x);
            bottom = Math.max(bottom, y);
        }
    }
    if (right < left) return null;

    const width = right - left + 1;
    const height = bottom - top + 1;
    const scale = 180 / Math.max(width, height);
    // The training digits are centered and rarely touch the side columns.
    const normalizedWidth = Math.min(width * scale, size * 6 / 8);
    const normalizedHeight = height * scale;
    const normalized = document.createElement("canvas");
    normalized.width = normalized.height = size;
    const normalizedContext = normalized.getContext("2d");
    normalizedContext.drawImage(
        canvas, left, top, width, height,
        (size - normalizedWidth) / 2, (size - normalizedHeight) / 2,
        normalizedWidth, normalizedHeight,
    );

    const centered = normalizedContext.getImageData(0, 0, size, size).data;
    const cellSize = size / 8;
    const cells = Array(64).fill(0);
    for (let y = 0; y < size; y++) {
        for (let x = 0; x < size; x++) {
            const cell = Math.floor(y / cellSize) * 8 + Math.floor(x / cellSize);
            cells[cell] += centered[(y * size + x) * 4 + 3];
        }
    }
    return cells.map((sum) => Math.round(sum * 16 / (255 * cellSize * cellSize)));
}

export default function ({ parentElement, setStateValue }) {
    const canvas = parentElement.querySelector("canvas");
    const predict = parentElement.querySelector("[data-predict]");
    const clear = parentElement.querySelector("[data-clear]");
    const context = canvas.getContext("2d", { willReadFrequently: true });
    context.strokeStyle = context.fillStyle = "white";
    context.lineWidth = 27;
    context.lineCap = "round";
    let stroke = null;

    function point(event) {
        const bounds = canvas.getBoundingClientRect();
        return {
            x: (event.clientX - bounds.left) * canvas.width / bounds.width,
            y: (event.clientY - bounds.top) * canvas.height / bounds.height,
        };
    }

    canvas.onpointerdown = (event) => {
        if (event.button !== 0 || stroke) return;
        const { x, y } = point(event);
        stroke = { id: event.pointerId, x, y };
        canvas.setPointerCapture(event.pointerId);
        context.beginPath();
        context.arc(x, y, context.lineWidth / 2, 0, 2 * Math.PI);
        context.fill();
        predict.disabled = false;
    };
    canvas.onpointermove = (event) => {
        if (stroke?.id !== event.pointerId) return;
        const { x, y } = point(event);
        context.beginPath();
        context.moveTo(stroke.x, stroke.y);
        context.lineTo(x, y);
        context.stroke();
        stroke = { id: event.pointerId, x, y };
    };
    canvas.onlostpointercapture = () => { stroke = null; };
    predict.onclick = () => setStateValue("pixels", modelPixels(canvas, context));
    clear.onclick = () => {
        context.clearRect(0, 0, canvas.width, canvas.height);
        predict.disabled = true;
        setStateValue("pixels", null);
    };
}
