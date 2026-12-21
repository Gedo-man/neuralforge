/** Four update rules walking down the same long, narrow valley. */
const $ = (id) => document.getElementById(id);
const STEEP = 12;
const loss = ([x, y]) => (x * x + STEEP * y * y) / 2;
const grad = ([x, y]) => [x, STEEP * y];
const START = [-4.2, 1.5];
const STEPS = 60;

const RULES = {
  sgd: { name: "SGD", color: "--s1", rate: 0.05, max: 0.18, make: () => (w, lr) => w.map((v, i) => v - lr * grad(w)[i]) },
  momentum: {
    name: "Momentum", color: "--s2", rate: 0.02, max: 0.18,
    make: () => { let v = [0, 0]; return (w, lr) => { v = v.map((a, i) => 0.9 * a + grad(w)[i]); return w.map((a, i) => a - lr * v[i]); }; },
  },
  adam: {
    name: "Adam", color: "--s3", rate: 0.3, max: 1,
    make: () => {
      let [m, s, t] = [[0, 0], [0, 0], 0];
      return (w, lr) => {
        const g = grad(w);
        t += 1;
        m = m.map((a, i) => 0.9 * a + 0.1 * g[i]);
        s = s.map((a, i) => 0.999 * a + 0.001 * g[i] ** 2);
        return w.map((a, i) => a - (lr * (m[i] / (1 - 0.9 ** t))) / (Math.sqrt(s[i] / (1 - 0.999 ** t)) + 1e-8));
      };
    },
  },
  sam: {
    name: "SAM, without momentum", color: "--s5", rate: 0.05, max: 0.18,
    make: () => (w, lr) => {
      const g = grad(w);
      const size = Math.hypot(...g) + 1e-12;
      const up = w.map((a, i) => a + (0.3 * g[i]) / size);
      return w.map((a, i) => a - lr * grad(up)[i]);
    },
  },
};
const path = (id, lr) => {
  const step = RULES[id].make();
  const points = [START];
  while (points.length <= STEPS) points.push(step(points.at(-1), lr));
  return points;
};

const canvas = $("valley");
let shown = STEPS;
let timer;
function draw() {
  const id = $("rule").value;
  const rule = RULES[id];
  const lr = Number($("rate").value);
  const points = path(id, lr);
  const ratio = Math.min(devicePixelRatio, 2);
  const [w, h] = [canvas.clientWidth, Math.max(220, canvas.clientWidth * 0.42)];
  canvas.style.height = `${h}px`;
  canvas.width = w * ratio;
  canvas.height = h * ratio;
  const ctx = canvas.getContext("2d");
  ctx.scale(ratio, ratio);
  const css = getComputedStyle(document.documentElement);
  const k = w / 11;
  const at = ([x, y]) => [w / 2 + x * k, h / 2 - y * k];
  ctx.strokeStyle = css.getPropertyValue("--strong-line");
  for (const level of [0.15, 0.7, 2, 4, 7, 11, 16, 22]) {
    ctx.beginPath();
    ctx.ellipse(w / 2, h / 2, Math.sqrt(2 * level) * k, Math.sqrt((2 * level) / STEEP) * k, 0, 0, 7);
    ctx.stroke();
  }
  ctx.strokeStyle = ctx.fillStyle = css.getPropertyValue(rule.color);
  ctx.lineWidth = 2;
  ctx.beginPath();
  points.slice(0, shown + 1).forEach((p, i) => ctx[i ? "lineTo" : "moveTo"](...at(p)));
  ctx.stroke();
  for (const p of points.slice(0, shown + 1)) {
    ctx.beginPath();
    ctx.arc(...at(p), 3, 0, 7);
    ctx.fill();
  }
  const now = loss(points[shown]);
  $("rate-out").textContent = lr.toFixed(2);
  $("valley-say").textContent = now > 1e6 ? `After ${shown} steps the loss has exploded. This learning rate is too high for the steep direction.` : `Loss after ${shown} steps: ${now < 0.001 ? "below 0.001" : now.toFixed(3)}. It started at ${loss(START).toFixed(2)}.`;
}
function pick() {
  const rule = RULES[$("rule").value];
  Object.assign($("rate"), { max: rule.max, value: rule.rate });
  shown = STEPS;
  draw();
}
$("rule").innerHTML = Object.entries(RULES).map(([id, r]) => `<option value="${id}">${r.name}</option>`).join("");
$("rule").addEventListener("change", pick);
$("rate").addEventListener("input", draw);
$("replay").addEventListener("click", () => {
  clearInterval(timer);
  shown = 0;
  timer = setInterval(() => {
    draw();
    if (shown++ >= STEPS) (clearInterval(timer), (shown = STEPS));
  }, 60);
});
new ResizeObserver(draw).observe(canvas.parentElement);
addEventListener("themechange", draw);
pick();
