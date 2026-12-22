/** One weight: the error curve, the slope at the current weight, and the steps taken. */
import { format } from "./engine.js";

const $ = (id) => document.getElementById(id);
const [INPUT, ANSWER, START, MAX, NUDGE] = [2, 6, 0.6, 6, 0.01];
const guess = (w) => w * INPUT;
const loss = (w) => (guess(w) - ANSWER) ** 2;
const slope = (w) => 2 * (guess(w) - ANSWER) * INPUT;
const rate = () => Number($("lr").value);
const clamp = (v) => Math.max(0, Math.min(MAX, v));

let w = START;
let trail = [];
let timer = null;
let nudged = false;

function draw() {
  const host = $("curve");
  const [W, H, left, right, top, bottom] = [host.clientWidth, 320, 44, 16, 32, 44];
  if (!W) return;
  const px = (v) => left + (v / MAX) * (W - left - right);
  const py = (e) => H - bottom - (e / 40) * (H - top - bottom);
  const line = (x1, y1, x2, y2, style) => `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" style="${style}"/>`;
  const text = (x, y, s, anchor = "middle") => `<text x="${x}" y="${y}" text-anchor="${anchor}" style="fill:var(--soft)">${s}</text>`;
  let out = text(left, 18, "Error", "start") + text((left + W - right) / 2, H - 6, "Weight w");
  for (const e of [0, 10, 20, 30, 40]) out += line(left, py(e), W - right, py(e), "stroke:var(--line)") + text(left - 8, py(e) + 4, e, "end");
  for (let v = 0; v <= MAX; v++) out += text(px(v), H - bottom + 18, v);
  const points = Array.from({ length: 121 }, (_, i) => (i / 120) * MAX);
  out += `<polyline points="${points.map((v) => `${px(v)},${py(loss(v))}`).join(" ")}" style="fill:none;stroke:var(--ink);stroke-width:2"/>`;
  // the tangent, kept inside the plot
  const inside = points.filter((v) => Math.abs(v - w) < 0.9 && loss(w) + slope(w) * (v - w) >= 0 && loss(w) + slope(w) * (v - w) <= 40);
  if (inside.length > 1) {
    const [a, b] = [inside[0], inside.at(-1)];
    out += line(px(a), py(loss(w) + slope(w) * (a - w)), px(b), py(loss(w) + slope(w) * (b - w)), "stroke:var(--bwd);stroke-width:2.5");
  }
  const path = [...trail, w];
  if (trail.length) out += `<polyline points="${path.map((v) => `${px(v)},${py(loss(v))}`).join(" ")}" style="fill:none;stroke:var(--soft);stroke-dasharray:4 4"/>`;
  for (const v of trail) out += `<circle cx="${px(v)}" cy="${py(loss(v))}" r="4" style="fill:var(--bg);stroke:var(--ink)"/>`;
  out += `<circle cx="${px(w)}" cy="${py(loss(w))}" r="7" style="fill:var(--ink);stroke:var(--bg);stroke-width:2"/>`;
  host.innerHTML = `<svg viewBox="0 0 ${W} ${H}" height="${H}" role="img" aria-label="Error against weight w, a curve with its lowest point at w = 3">${out}</svg>`;
}

function show(note) {
  const g = slope(w);
  $("w").value = w;
  $("w-out").textContent = format(w);
  $("lr-out").textContent = format(rate());
  $("guess").textContent = format(guess(w));
  $("loss").textContent = format(loss(w));
  $("slope").textContent = format(g);
  $("advice").textContent =
    note ??
    (Math.abs(g) < 0.05
      ? "The slope is about zero. This is the lowest error."
      : `The slope is ${g < 0 ? "negative, so w goes up" : "positive, so w goes down"}. Next step: ${format(w)} − ${format(rate())} × ${g < 0 ? `(${format(g)})` : format(g)} = ${format(w - rate() * g)}`);
  draw();
  chain();
}

function step() {
  if (Math.abs(slope(w)) < 0.05) return false;
  const next = w - rate() * slope(w);
  trail.push(w);
  w = clamp(next);
  const off = next !== w;
  show(off ? `That step lands at w = ${format(next)}, outside the chart. The learning rate is too high. Lower it and start over.` : undefined);
  return !off;
}
function stop() {
  clearTimeout(timer);
  timer = null;
  $("run").textContent = "Run";
}
function run() {
  $("run").textContent = "Stop";
  timer = setTimeout(() => (step() ? run() : stop()), 500);
}
function reset() {
  stop();
  w = START;
  trail = [];
  show();
}

$("w").addEventListener("input", (e) => {
  stop();
  w = Number(e.target.value);
  trail = [];
  show();
});
$("lr").addEventListener("input", () => show());
$("step").addEventListener("click", () => (stop(), step()));
$("run").addEventListener("click", () => (timer ? stop() : run()));
$("reset").addEventListener("click", reset);
for (const button of document.querySelectorAll("[data-rate]"))
  button.addEventListener("click", () => {
    reset();
    $("lr").value = button.dataset.rate;
    show();
    $("curve").scrollIntoView({ block: "center" });
    run();
  });

/* the chain rule */
function chain() {
  const v = w + (nudged ? NUDGE : 0);
  const outer = 2 * (guess(w) - ANSWER);
  const fine = (n) => n.toFixed(4).replace("-", "−");
  const plus = (n, f) => (nudged ? `${n > 0 ? "+" : ""}${f(n)}` : "");
  $("c-w").textContent = format(v);
  $("c-p").textContent = format(guess(v));
  $("c-l").textContent = format(loss(v));
  $("c-dw").textContent = plus(v - w, format);
  $("c-dp").textContent = plus(guess(v) - guess(w), format);
  $("c-dl").textContent = plus(loss(v) - loss(w), fine);
  $("c-rate").textContent = `× ${format(outer)}`;
  $("nudge").textContent = nudged ? "Undo" : "Raise w by 0.01";
  $("chain").textContent = `Slope: 2 × ${outer < 0 ? `(${format(outer)})` : format(outer)} = ${format(slope(w))}.${nudged ? ` Predicted change: ${fine(slope(w) * NUDGE)}. Real change: ${fine(loss(v) - loss(w))}.` : ""}`;
}
$("nudge").addEventListener("click", () => {
  nudged = !nudged;
  chain();
});

show();
new ResizeObserver(draw).observe($("curve").parentElement);
