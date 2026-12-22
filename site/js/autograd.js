/** The worked example as a graph, and the sorting loop as two lists. */
import { exampleGraph, format, runBackward, sortGraph } from "./engine.js";

const $ = (id) => document.getElementById(id);
const NAMES = ["x", "a", "b", "y"];
const FORMULA = { a: "x * x", b: "a + x", y: "a * b" };
const par = (n) => (n < 0 ? `(${format(n)})` : format(n));

/* ---------- the story: one entry per click ---------- */
function story(xValue, wrong) {
  const g = exampleGraph(xValue);
  const value = Object.fromEntries(NAMES.map((n) => [n, g[n].value]));
  const right = sortGraph(g.y).list.slice().reverse();
  const order = wrong ? [g.y, g.a, g.b, g.x] : right;
  const zero = { x: null, a: null, b: null, y: null };
  const truth = runBackward(right, g.y).at(-1).grads.x;

  const steps = [{ title: "Start with x", text: `We put in x = ${format(value.x)}. Nothing else is known yet.`, on: ["x"], known: ["x"], grads: zero, parcels: [] }];
  const forward = [
    ["a", `a = x × x = ${par(value.x)} × ${par(value.x)} = ${format(value.a)}. Node a records that both of its inputs were x.`],
    ["b", `b = a + x = ${par(value.a)} + ${par(value.x)} = ${format(value.b)}. Now x is used in two places.`],
    ["y", `y = a × b = ${par(value.a)} × ${par(value.b)} = ${format(value.y)}. That is the result. Next: how does y change when x changes?`],
  ];
  forward.forEach(([name, text], i) =>
    steps.push({ title: `Forward: make ${name}`, text, on: [name], known: NAMES.slice(0, i + 2), grads: zero, parcels: g[name].parents.map((p) => ({ from: p.name, to: name, kind: "blue", amount: p.value })) })
  );

  const records = runBackward(order, g.y);
  const got = { ...zero, y: 1 };
  steps.push({ title: "Backward: start at the end", text: "If y goes up by 1, then y goes up by 1. So the gradient of y is 1. Everything else starts empty.", on: ["y"], known: NAMES, grads: { ...got }, parcels: [] });
  for (const r of records) {
    if (!r.sent.length) continue;
    const early = wrong && r.node === "a";
    for (const s of r.sent) got[s.to] = (got[s.to] ?? 0) + s.amount;
    const to = r.sent.map((s) => `${format(s.amount)} to ${s.to}`).join(" and ");
    const why = r.rule === "add" ? `A sum passes its gradient on unchanged: ${to}.` : `A product passes on its gradient times the other input: ${to}.`;
    steps.push({
      title: early ? "Node a runs too early" : `Backward: ${r.node} passes it on`,
      text: `Node ${r.node} holds ${format(r.grad)}. ${why}${early ? " But b has not sent its part to a yet, so the gradient of a is incomplete." : ""}`,
      on: [r.node, ...new Set(r.sent.map((s) => s.to))],
      known: NAMES,
      grads: { ...got },
      parcels: r.sent.map((s) => ({ from: r.node, to: s.to, kind: "gold", amount: s.amount })),
    });
  }
  const end = got.x;
  steps.push(
    wrong
      ? { title: end === truth ? "Right only for this x" : `Wrong answer: ${format(end)}`, text: end === truth ? `For this x the early run made no difference. Try x = 3.` : `The true gradient is ${format(truth)}. Node a got more gradient from b after it had already run, and that part never reached x.`, on: ["x"], known: NAMES, grads: { ...got }, parcels: [], bad: end !== truth }
      : { title: `Done: the gradient of x is ${format(end)}`, text: `Check it with calculus: y = x⁴ + x³, so the slope is 4x³ + 3x² = ${format(4 * value.x ** 3)} + ${format(3 * value.x ** 2)} = ${format(truth)}.`, on: ["x"], known: NAMES, grads: { ...got }, parcels: [] }
  );
  return { value, steps };
}

/* ---------- the graph ---------- */
const PLACE = { x: [0.13, 0.5], a: [0.4, 0.2], b: [0.62, 0.8], y: [0.87, 0.4] };
const EDGES = [["x", "a", 9], ["x", "a", -9], ["x", "b", 0], ["a", "b", 0], ["a", "y", 0], ["b", "y", 0]];
const [HIGH, BOX_W, BOX_H] = [300, 84, 46];

function draw(step, value) {
  const host = $("graph");
  const wide = host.clientWidth;
  if (!wide) return;
  const at = (n) => [PLACE[n][0] * wide, PLACE[n][1] * HIGH];
  const waiting = step.parcels.slice();
  let lines = "";
  let labels = "";
  for (const [from, to, side] of EDGES) {
    const i = waiting.findIndex((p) => (p.from === from && p.to === to) || (p.from === to && p.to === from));
    const [parcel] = i < 0 ? [] : waiting.splice(i, 1);
    const back = parcel?.kind === "gold";
    const color = parcel ? (back ? "var(--bwd)" : "var(--fwd)") : "var(--strong-line)";
    const [[ax, ay], [bx, by]] = [at(from), at(to)];
    const long = Math.hypot(bx - ax, by - ay);
    const [nx, ny] = [(-(by - ay) / long) * side, ((bx - ax) / long) * side];
    lines += `<line x1="${ax + nx}" y1="${ay + ny}" x2="${bx + nx}" y2="${by + ny}" style="stroke:${color};stroke-width:${parcel ? 3 : 1.5}"/>`;
    // an arrow in the middle shows which way the number goes
    const turn = (Math.atan2(by - ay, bx - ax) * 180) / Math.PI + (back ? 180 : 0);
    const [mx, my] = [(ax + bx) / 2, (ay + by) / 2];
    lines += `<path d="M-5,-5L5,0L-5,5Z" transform="translate(${mx + nx},${my + ny}) rotate(${turn})" style="fill:${color}"/>`;
    if (parcel) labels += `<text x="${mx + nx * 2.4}" y="${my + ny * 2.4 + (side > 0 ? 14 : -10)}" text-anchor="middle" style="fill:${color};font-weight:600;paint-order:stroke;stroke:var(--bg);stroke-width:5px">${format(parcel.amount)}</text>`;
  }
  const boxes = NAMES.map((n) => {
    const [x, y] = at(n);
    const known = step.known.includes(n);
    const on = step.on.includes(n);
    const grad = step.grads[n];
    return `<g><rect x="${x - BOX_W / 2}" y="${y - BOX_H / 2}" width="${BOX_W}" height="${BOX_H}" rx="4" style="fill:var(--bg);stroke:${step.bad && n === "x" ? "var(--bad)" : on ? "var(--ink)" : "var(--strong-line)"};stroke-width:${on ? 2.5 : 1.5}"/>
      <text x="${x}" y="${y + (grad === null ? 5 : -4)}" text-anchor="middle" style="fill:var(--ink);font-weight:600">${n}${known ? ` = ${format(value[n])}` : ""}</text>
      ${grad === null ? "" : `<text x="${x}" y="${y + 14}" text-anchor="middle" style="fill:var(--bwd)">grad ${format(grad)}</text>`}</g>`;
  }).join("");
  host.innerHTML = `<svg viewBox="0 0 ${wide} ${HIGH}" height="${HIGH}" role="img" aria-label="Graph: x feeds a twice and b once, a feeds b and y, b feeds y">${lines}${boxes}${labels}</svg>`;
}

/* ---------- the panel ---------- */
let at = 0;
let current = null;
let playing = null;

function show() {
  const step = current.steps[at];
  $("count").textContent = `Step ${at + 1} of ${current.steps.length}`;
  $("title").textContent = step.title;
  $("text").textContent = step.text;
  $("table").innerHTML = NAMES.map((n) => {
    const known = step.known.includes(n);
    return `<tr class="${step.on.includes(n) ? "on" : ""}"><td><b>${n}</b>${FORMULA[n] ? ` = ${FORMULA[n]}` : ""}</td><td class="num">${known ? format(current.value[n]) : "?"}</td><td class="num">${step.grads[n] === null ? "–" : format(step.grads[n])}</td></tr>`;
  }).join("");
  $("back").disabled = at === 0;
  $("forward").disabled = at === current.steps.length - 1;
  draw(step, current.value);
}
function stop() {
  clearInterval(playing);
  playing = null;
  $("play").textContent = "Play";
}
function move(by) {
  at = Math.max(0, Math.min(current.steps.length - 1, at + by));
  show();
}
function rebuild() {
  stop();
  current = story(Number($("x").value), $("wrong").checked);
  at = Math.min(at, current.steps.length - 1);
  $("x-out").textContent = format(Number($("x").value));
  show();
}
$("forward").addEventListener("click", () => (stop(), move(1)));
$("back").addEventListener("click", () => (stop(), move(-1)));
$("play").addEventListener("click", () => {
  if (playing) return stop();
  if (at === current.steps.length - 1) at = -1;
  move(1);
  $("play").textContent = "Pause";
  playing = setInterval(() => {
    move(1);
    if (at === current.steps.length - 1) stop();
  }, 2600);
});
$("x").addEventListener("input", rebuild);
$("wrong").addEventListener("change", () => {
  // jump to just before the backward pass, where the difference begins
  if ($("wrong").checked) at = 4;
  rebuild();
});
rebuild();
new ResizeObserver(() => draw(current.steps[at], current.value)).observe($("graph").parentElement);

/* ---------- finding the order ---------- */
const { moves } = sortGraph(exampleGraph(3).y);
const SAY = {
  start: () => "Begin at the result, y. It goes on the stack first.",
  open: (m) => `The top node, ${m.stack.at(-2)}, has an input we have not seen: ${m.node}. Put it on top and deal with it first.`,
  list: (m) => (m.stack.length ? `${m.node} has no unseen inputs left. Move it to the finished list and go back to ${m.stack.at(-1)}.` : `y is finished too, so the list is ${m.list.join(", ")}. Read it backwards, ${m.list.slice().reverse().join(", ")}, and you have the order for the gradients.`),
};
let turn = 0;
function showSort() {
  const m = moves[turn];
  const bricks = (names) => names.map((n) => `<div class="brick">${n}</div>`).join("");
  $("stack").innerHTML = bricks(m.stack);
  $("list").innerHTML = bricks(m.list);
  $("sort-text").textContent = SAY[m.kind](m);
  for (const line of document.querySelectorAll("#sort-code [data-line]")) line.classList.toggle("on", line.dataset.line === m.kind);
  $("sort-next").disabled = turn === moves.length - 1;
}
$("sort-next").addEventListener("click", () => {
  turn += 1;
  showSort();
});
$("sort-reset").addEventListener("click", () => {
  turn = 0;
  showSort();
});
showSort();
