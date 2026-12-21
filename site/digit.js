/** Runs the trained network in the browser: 784 inputs, 256 ReLU units, 10 scores. */
const $ = (id) => document.getElementById(id);
const pad = $("pad");
const ink = pad.getContext("2d", { willReadFrequently: true });
const [SIZE, SIDE] = [280, 28];

const info = await (await fetch("data/mnist_weights.json")).json();
const raw = new Int8Array(await (await fetch("data/mnist_weights.bin")).arrayBuffer());
let offset = 0;
const [W1, B1, W2, B2] = info.shapes.map((shape, i) => {
  const size = shape.reduce((a, b) => a * b);
  const part = Float32Array.from(raw.subarray(offset, offset + size), (v) => v * info.scales[i]);
  offset += size;
  return part;
});
const layer = (x, w, b) => Float32Array.from(b, (bias, row) => x.reduce((sum, v, col) => sum + v * w[row * x.length + col], bias));

export function predict(x) {
  const hidden = layer(x, W1, B1).map((v) => Math.max(0, v));
  const scores = [...layer(hidden, W2, B2)];
  const top = Math.max(...scores);
  const e = scores.map((s) => Math.exp(s - top));
  const sum = e.reduce((a, b) => a + b);
  return { chances: e.map((v) => v / sum), active: hidden.filter((v) => v > 0).length };
}

function show(x) {
  const seen = $("seen").getContext("2d");
  const image = seen.createImageData(SIDE, SIDE);
  if (x) x.forEach((v, i) => image.data.set([v * 255, v * 255, v * 255, 255], i * 4));
  seen.putImageData(image, 0, 0);
  const { chances, active } = x ? predict(x) : { chances: Array(10).fill(0) };
  $("bars").innerHTML = chances.map((c, d) => `<span>${d}</span><i style="width:${c * 100}%"></i><span class="num">${(c * 100).toFixed(1)}%</span>`).join("");
  $("verdict").textContent = x ? `The network says ${chances.indexOf(Math.max(...chances))}. ${active} of its 256 hidden units are active.` : "Draw a digit in the black square, or pick a test image.";
}

/** MNIST digits fit in 20 × 20 pixels and sit in the middle by weight. A drawing needs the same. */
function prepare() {
  const { data } = ink.getImageData(0, 0, SIZE, SIZE);
  let [left, right, top, bottom] = [SIZE, -1, SIZE, -1];
  for (let y = 0; y < SIZE; y++) for (let x = 0; x < SIZE; x++) if (data[(y * SIZE + x) * 4] > 20) [left, right, top, bottom] = [Math.min(left, x), Math.max(right, x), Math.min(top, y), Math.max(bottom, y)];
  if (right < 0) return null;
  const [w, h] = [right - left + 1, bottom - top + 1];
  const scale = 20 / Math.max(w, h);
  const small = Object.assign(document.createElement("canvas"), { width: SIDE, height: SIDE }).getContext("2d", { willReadFrequently: true });
  small.imageSmoothingQuality = "high";
  const place = (dx, dy) => {
    small.clearRect(0, 0, SIDE, SIDE);
    small.fillRect(0, 0, SIDE, SIDE);
    small.drawImage(pad, left, top, w, h, 14 - (w * scale) / 2 + dx, 14 - (h * scale) / 2 + dy, w * scale, h * scale);
    return Array.from({ length: SIDE * SIDE }, (_, i) => small.getImageData(0, 0, SIDE, SIDE).data[i * 4] / 255);
  };
  const first = place(0, 0);
  const total = first.reduce((a, b) => a + b);
  const middle = (at) => first.reduce((a, v, i) => a + v * at(i), 0) / total;
  return place(Math.round(13.5 - middle((i) => i % SIDE)), Math.round(13.5 - middle((i) => Math.floor(i / SIDE))));
}

function clear() {
  ink.fillStyle = "#000";
  ink.fillRect(0, 0, SIZE, SIZE);
  show(null);
}
let last = null;
const spot = (e) => {
  const b = pad.getBoundingClientRect();
  return [((e.clientX - b.left) / b.width) * SIZE, ((e.clientY - b.top) / b.height) * SIZE];
};
Object.assign(ink, { strokeStyle: "#fff", lineWidth: 20, lineCap: "round", lineJoin: "round" });
pad.addEventListener("pointerdown", (e) => {
  pad.setPointerCapture(e.pointerId);
  last = spot(e);
});
pad.addEventListener("pointermove", (e) => {
  if (!last) return;
  const now = spot(e);
  ink.beginPath();
  ink.moveTo(...last);
  ink.lineTo(...now);
  ink.stroke();
  last = now;
});
for (const end of ["pointerup", "pointercancel"]) pad.addEventListener(end, () => (last = null, show(prepare())));
$("clear").addEventListener("click", clear);

const sheet = new Image();
sheet.src = "images/digits.png";
await sheet.decode();
for (let i = 0; i < 10; i++) {
  const b = Object.assign(document.createElement("button"), { type: "button", ariaLabel: `Test image ${i + 1}` });
  b.style.backgroundPosition = `${(i / 9) * 100}% 0`;
  b.addEventListener("click", () => {
    ink.imageSmoothingEnabled = false;
    ink.drawImage(sheet, i * SIDE, 0, SIDE, SIDE, 0, 0, SIZE, SIZE);
    const c = Object.assign(document.createElement("canvas"), { width: SIDE, height: SIDE }).getContext("2d");
    c.drawImage(sheet, -i * SIDE, 0);
    const { data } = c.getImageData(0, 0, SIDE, SIDE);
    show(Array.from({ length: SIDE * SIDE }, (_, p) => data[p * 4] / 255)); // already 28 × 28, so no preparing
  });
  $("digits").append(b);
}
clear();
