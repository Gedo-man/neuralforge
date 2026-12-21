/** Power iteration on a 2 × 2 matrix, one multiplication at a time. */
import { fixed, minus } from "./charts.js";
const $ = (id) => document.getElementById(id);
const H = [[3, 1], [1, 2]];
const TOP = (5 + Math.sqrt(5)) / 2;
const START = [-0.45, 0.893];
const times = ([a, b]) => [H[0][0] * a + H[0][1] * b, H[1][0] * a + H[1][1] * b];
const unit = (v) => v.map((a) => a / Math.hypot(...v));
let rows;
const read = (v) => v[0] * times(v)[0] + v[1] * times(v)[1];
function show() {
  $("power").innerHTML = rows.map((v, i) => `<tr><td>${i}</td><td class="num">(${v.map(fixed(3)).join(", ")})</td><td class="num">${read(v).toFixed(4)}</td><td class="num">${minus((read(v) - TOP).toFixed(4))}</td></tr>`).join("");
  $("again").disabled = rows.length > 9;
}
const reset = () => ((rows = [unit(START)]), show());
$("again").addEventListener("click", () => (rows.push(unit(times(rows.at(-1)))), show()));
$("restart").addEventListener("click", reset);
reset();
