/** Gradient size by layer, and one attention head worked out by hand. */
import { csv, figure, lineChart, minus } from "./charts.js";
const $ = (id) => document.getElementById(id);

const NORMS = [["no_norm", "No normalization", "var(--s1)"], ["batchnorm", "BatchNorm", "var(--s2)"], ["layernorm", "LayerNorm", "var(--s3)"]];
figure("depth", async (el) => {
  const rows = await csv("data/depth_gradients.csv");
  const draw = () => {
    const depth = Number($("depth-pick").value);
    lineChart(el, {
      log: true,
      xLabel: "Layer (1 is closest to the input)",
      yLabel: "Gradient norm of the layer's weights",
      format: (v) => minus(v >= 0.01 && v < 1000 ? v.toPrecision(3) : v.toExponential(1)),
      series: NORMS.map(([id, name, color]) => {
        const layers = new Map();
        for (const r of rows) if (r.normalization === id && r.depth === depth) layers.set(r.layer, [...(layers.get(r.layer) ?? []), r.gradient_norm]);
        // the geometric mean is the average on a log scale
        return { name, color, points: [...layers].sort((a, b) => a[0] - b[0]).map(([x, v]) => ({ x, y: Math.exp(v.reduce((a, g) => a + Math.log(g), 0) / v.length), lo: Math.min(...v), hi: Math.max(...v) })) };
      }),
    });
  };
  $("depth-pick").addEventListener("change", draw);
  draw();
});

/* Four tokens with two-number queries and keys, chosen by hand to keep the sums small. */
const TOKENS = ["the", "cat", "sat", "down"];
const Q = [[1, 0], [1, 2], [0, 2], [2, 1]];
const KEYS = [[1, 0], [0, 2], [1, 1], [2, 0]];
function attend() {
  const mask = $("mask").checked;
  const scale = $("scale").checked ? Math.sqrt(2) : 1;
  const body = Q.map((q, i) => {
    const scores = KEYS.map((k, j) => (mask && j > i ? -Infinity : (q[0] * k[0] + q[1] * k[1]) / scale));
    const e = scores.map(Math.exp);
    const sum = e.reduce((a, b) => a + b);
    return `<tr><th scope="row">${TOKENS[i]}</th>${e.map((v) => `<td class="num" style="background:color-mix(in srgb, var(--s1) ${Math.round((v / sum) * 60)}%, transparent)">${(v / sum).toFixed(2)}</td>`).join("")}</tr>`;
  });
  $("attention").innerHTML = `<table><thead><tr><th>reads from</th>${TOKENS.map((t) => `<th class="num">${t}</th>`).join("")}</tr></thead><tbody>${body.join("")}</tbody></table>`;
}
$("mask").addEventListener("change", attend);
$("scale").addEventListener("change", attend);
attend();
