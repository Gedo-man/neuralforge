/** Two demonstrations: checking a gradient by nudging, and convolution as a list of patches. */
import { lineChart, minus } from "./charts.js";
const $ = (id) => document.getElementById(id);

/* ---------- the nudge test ---------- */
const FUNCTIONS = {
  exp: { name: "exp(x) at x = 1", f: Math.exp, d: Math.exp, x: 1 },
  tanh: { name: "tanh(x) at x = 0.5", f: Math.tanh, d: (x) => 1 - Math.tanh(x) ** 2, x: 0.5 },
  log: { name: "log(x) at x = 2", f: Math.log, d: (x) => 1 / x, x: 2 },
  sigmoid: { name: "sigmoid(x) at x = 1", f: (x) => 1 / (1 + Math.exp(-x)), d: (x) => { const s = 1 / (1 + Math.exp(-x)); return s * (1 - s); }, x: 1 },
};
const estimate = ({ f, x }, h) => (f(x + h) - f(x - h)) / (2 * h);
$("fn").innerHTML = Object.entries(FUNCTIONS).map(([k, o]) => `<option value="${k}">${o.name}</option>`).join("");
function check() {
  const o = FUNCTIONS[$("fn").value];
  const e = Number($("h").value);
  const h = 10 ** e;
  const real = o.d(o.x);
  const guess = estimate(o, h);
  $("h-out").textContent = minus(`1e${e}`);
  $("check").innerHTML = `<tr><td>Gradient from the formula</td><td class="num">${real.toFixed(12)}</td></tr><tr><td>Estimate from nudging</td><td class="num">${guess.toFixed(12)}</td></tr><tr><td>Relative error</td><td class="num">${minus((Math.abs(guess - real) / Math.abs(real)).toExponential(1))}</td></tr>`;
}
function curve() {
  const o = FUNCTIONS[$("fn").value];
  const points = [];
  for (let e = -12; e <= -1; e += 0.5) points.push({ x: e, y: Math.max(1e-16, Math.abs(estimate(o, 10 ** e) / o.d(o.x) - 1)) });
  lineChart($("error"), { log: true, y: [1e-13, 1e-1], xLabel: "Size of the nudge h, as a power of ten", yLabel: "Relative error of the estimate", format: (v) => minus(v.toExponential(1)), xFormat: (v) => minus(v), height: 300, dots: true, series: [{ name: "error", color: "var(--s1)", points }] });
}
$("fn").addEventListener("change", () => (check(), curve()));
$("h").addEventListener("input", check);
check();
curve();

/* ---------- convolution ---------- */
const INPUT = [[0, 0, 1, 1, 0], [0, 0, 1, 1, 0], [0, 0, 1, 1, 0], [0, 0, 1, 1, 0], [0, 0, 1, 1, 0]];
const KERNEL = [[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]];
const spots = [0, 1, 2].flatMap((r) => [0, 1, 2].map((c) => [r, c]));
const patch = ([r, c]) => KERNEL.flatMap((row, i) => row.map((_, j) => INPUT[r + i][c + j]));
const answer = (s) => patch(s).reduce((a, v, i) => a + v * KERNEL.flat()[i], 0);
const cells = (rows, hot = () => false) => `<div class="cells" style="grid-template-columns:repeat(${rows[0].length},auto)">${rows.map((row, r) => row.map((v, c) => `<div${hot(r, c) ? ' class="hot"' : ""}>${minus(v)}</div>`).join("")).join("")}</div>`;
function conv() {
  const n = Number($("spot").value);
  const [r0, c0] = spots[n];
  $("spot-out").textContent = `${n + 1} of 9`;
  $("conv-in").innerHTML = cells(INPUT, (r, c) => r >= r0 && r < r0 + 3 && c >= c0 && c < c0 + 3);
  $("conv-list").innerHTML = cells(spots.map(patch), (r) => r === n);
  $("conv-kernel").innerHTML = cells(KERNEL.flat().map((v) => [v]));
  $("conv-out").innerHTML = cells([0, 1, 2].map((r) => [0, 1, 2].map((c) => answer([r, c]))), (r, c) => r === r0 && c === c0);
}
$("spot").addEventListener("input", conv);
conv();
