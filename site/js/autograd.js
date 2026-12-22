/** The worked example as an island of blocks, and the sorting loop as two piles of bricks. */
import { exampleGraph, format, runBackward, sortGraph } from "./engine.js";
import { INK, Stage, ease, reducedMotion, stageOrNothing } from "./voxel.js";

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
    ["a", `a = x × x = ${par(value.x)} × ${par(value.x)} = ${format(value.a)}. Block a remembers that both of its inputs were x.`],
    ["b", `b = a + x = ${par(value.a)} + ${par(value.x)} = ${format(value.b)}. Now x is used in two places.`],
    ["y", `y = a × b = ${par(value.a)} × ${par(value.b)} = ${format(value.y)}. That is the result. Now we ask: how much did x matter?`],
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
      title: early ? "Block a runs too early" : `Backward: ${r.node} passes it on`,
      text: `Block ${r.node} holds ${format(r.grad)}. ${why}${early ? " But b has not reported yet, so a is working with half the story." : ""}`,
      on: [r.node, ...new Set(r.sent.map((s) => s.to))],
      known: NAMES,
      grads: { ...got },
      parcels: r.sent.map((s) => ({ from: r.node, to: s.to, kind: "gold", amount: s.amount })),
    });
  }
  const end = got.x;
  steps.push(
    wrong
      ? { title: end === truth ? "Right, but only by luck" : `Wrong answer: ${format(end)}`, text: end === truth ? `For this x the early run made no difference. Try x = 3.` : `The true gradient is ${format(truth)}. Block a got more gradient from b after it had already run, and that part never reached x. Order matters.`, on: ["x"], known: NAMES, grads: { ...got }, parcels: [], bad: end !== truth }
      : { title: `Done: the gradient of x is ${format(end)}`, text: `Check it with calculus: y = x⁴ + x³, so the slope is 4x³ + 3x² = ${format(4 * value.x ** 3)} + ${format(3 * value.x ** 2)} = ${format(truth)}.`, on: ["x"], known: NAMES, grads: { ...got }, parcels: [] }
  );
  return { value, steps };
}

/* ---------- the island ---------- */
const PLACE = { x: [-7.4, 1.8], a: [-2.3, -3], b: [2.1, 2.6], y: [7.2, -1.6] };
const ROADS = [["x", "a"], ["x", "b"], ["a", "b"], ["a", "y"], ["b", "y"]];
const TOP = 1.75;
const host = $("stage");
let scene = null;

stageOrNothing(host, () => {
  const stage = new Stage(host, { target: [0, 0.9, 0], distance: 34, yaw: 0.3, pitch: 0.62, width: 1.25 });
  const near = (px, pz, [ax, az], [bx, bz]) => {
    const u = Math.max(0, Math.min(1, ((px - ax) * (bx - ax) + (pz - az) * (bz - az)) / ((bx - ax) ** 2 + (bz - az) ** 2)));
    return Math.hypot(px - ax - (bx - ax) * u, pz - az - (bz - az) * u);
  };
  stage.island(11, 7);
  // roads run where one block was made from another
  for (let x = -10; x <= 10; x += 0.5) for (let z = -6; z <= 6; z += 0.5) if (ROADS.some(([p, q]) => near(x, z, PLACE[p], PLACE[q]) < 0.42)) stage.box(x, 0, z, 0.5, 0.08, 0.5, (x * 2 + z * 2) % 2 ? INK.sand : 0xd9c48a);
  for (const n of NAMES) {
    const [x, z] = PLACE[n];
    stage.box(x, 0, z, 2.4, 0.3, 2.4, INK.stoneLight);
    stage.box(x, 0.3, z, 1.8, 0.75, 1.8, INK.night);
  }
  for (const [x, z, c, s] of [[-7, -3.6, INK.leaf, 1.1], [-5, -5, INK.pink, 0.9], [3.2, -5, INK.leaf, 1.1], [7.4, 3.4, INK.pink, 1], [-3.2, 5, INK.leaf, 1], [-9.2, -0.8, INK.pink, 0.8]]) stage.tree(x, z, c, s);
  stage.build();

  const cubes = {};
  const tags = {};
  for (const n of NAMES) {
    const [x, z] = PLACE[n];
    cubes[n] = stage.mover(1.35, 1.35, 1.35, INK.white);
    cubes[n].position.set(x, TOP, z);
    tags[n] = stage.label("", [x, 3.35, z]);
  }
  const parcels = [0, 1].map(() => ({ mesh: stage.mover(0.55, 0.55, 0.55, INK.gold, { glow: true }), tag: stage.label("", [0, 0, 0]) }));
  let now = null;
  let started = 0;
  let arrive = null;

  const draw = (time) => {
    if (!now) return;
    const u = reducedMotion() ? 1 : Math.min(1, (performance.now() - started) / 1300);
    if (u === 1) land();
    parcels.forEach(({ mesh, tag }, i) => {
      const p = now.parcels[i];
      const flying = p && u < 1;
      mesh.visible = Boolean(flying);
      tag.el.classList.toggle("off", !flying);
      if (!flying) return;
      const [ax, az] = PLACE[p.from];
      const [bx, bz] = PLACE[p.to];
      const twin = now.parcels.length === 2 && now.parcels[0].to === now.parcels[1].to && now.parcels[0].from === now.parcels[1].from;
      const side = twin ? (i ? 0.55 : -0.55) : 0;
      const e = ease(u);
      mesh.position.set(ax + (bx - ax) * e, TOP + 0.5 + Math.sin(u * Math.PI) * 1.5, az + (bz - az) * e + side);
      mesh.rotation.y = u * 4;
      tag.at.copy(mesh.position).setY(mesh.position.y + 0.85);
    });
    for (const n of NAMES) {
      const on = now.on.includes(n);
      cubes[n].scale.setScalar(1.35 + (on && !reducedMotion() ? Math.sin(time * 5) * 0.06 : 0));
    }
  };
  stage.onFrame(draw);
  scene = {
    show(step, value, before) {
      now = step;
      started = performance.now();
      step.parcels.slice(0, 2).forEach((p, i) => {
        const color = p.kind === "gold" ? INK.gold : INK.blue;
        parcels[i].mesh.material.color.set(color);
        parcels[i].mesh.material.emissive.set(color).multiplyScalar(0.45);
        parcels[i].tag.el.className = `tag ${p.kind}`;
        parcels[i].tag.el.textContent = `${p.kind === "gold" ? "+" : ""}${format(p.amount)}`.replace("+−", "−");
      });
      // the labels change when the parcels arrive, not when they leave
      arrive = () => write(step, value);
      if (before && step.parcels.length && !reducedMotion()) write(before, value);
      else land();
      stage.wake();
    },
  };
  const land = () => {
    arrive?.();
    arrive = null;
  };
  const write = (step, value) => {
    for (const n of NAMES) {
      const known = step.known.includes(n);
      const grad = step.grads[n];
      const color = !known ? 0x8d93a1 : step.bad && n === "x" ? INK.coral : grad !== null ? INK.gold : INK.blue;
      cubes[n].material.color.set(color);
      tags[n].el.innerHTML = `${n}${known ? ` = ${format(value[n])}` : ""}${grad !== null ? `<b>gradient ${format(grad)}</b>` : ""}`;
    }
  };
  return stage;
});

/* ---------- the panel ---------- */
let at = 0;
let current = null;
let playing = null;
let forwards = false; // only a step forward plays its parcels from the state before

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
  scene?.show(step, current.value, forwards ? current.steps[at - 1] : null);
  forwards = false;
}
function stop() {
  clearInterval(playing);
  playing = null;
  $("play").textContent = "Play";
}
function move(by) {
  forwards = by > 0;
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
  }, 3600);
});
$("x").addEventListener("input", rebuild);
$("wrong").addEventListener("change", () => {
  // jump to just before the backward pass, where the difference begins
  if ($("wrong").checked) at = 4;
  rebuild();
});
rebuild();

/* ---------- finding the order ---------- */
const { moves } = sortGraph(exampleGraph(3).y);
const SAY = {
  start: () => "Begin at the result, y. It goes on the stack first.",
  open: (m) => `The top block, ${m.stack.at(-2)}, has an input we have not seen: ${m.node}. Put it on top and deal with it first.`,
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
