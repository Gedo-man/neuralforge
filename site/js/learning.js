/** One weight, one valley. The height of the land is the error (2w - 6)^2. */
import { format } from "./engine.js";
import { INK, Stage, chance, ease, reducedMotion, stageOrNothing } from "./voxel.js";

const INPUT = 2;
const ANSWER = 6;
const guess = (w) => w * INPUT;
const loss = (w) => (guess(w) - ANSWER) ** 2;
const slope = (w) => 2 * (guess(w) - ANSWER) * INPUT;

const $ = (id) => document.getElementById(id);
const START = 0.6;
const LAND = 6; // the land covers w from 0 to 6
let w = START;
let trail = [];
let walking = null;

/* ---------- the valley ---------- */
const CELL = 0.4;
const WIDE = 24;
const groundX = (v) => (v / LAND - 0.5) * WIDE;
const groundY = (v) => (loss(v) / loss(0)) * 7.5;
const host = $("stage");
let view = null;

stageOrNothing(host, () => {
  const stage = new Stage(host, { target: [0, 2.6, 0], distance: 40, yaw: 0.22, pitch: 0.32, width: 1.3 });
  for (let i = 0; i < WIDE / CELL; i++) {
    const x = -WIDE / 2 + (i + 0.5) * CELL;
    const v = (x / WIDE + 0.5) * LAND;
    for (let k = -8; k <= 8; k++) {
      const z = k * CELL;
      const path = Math.abs(k) <= 1;
      const h = Math.max(0.05, groundY(v) + (path ? 0 : (chance(i, k) - 0.35) * 0.35));
      const high = h / 7.5;
      const color = path ? (i % 2 ? INK.sand : 0xdcc78d) : high > 0.72 ? INK.snow : high > 0.42 ? (chance(i, k, 2) > 0.5 ? INK.stone : INK.stoneDark) : chance(i, k) > 0.5 ? INK.grass : INK.grassDark;
      stage.box(x, h - 0.4, z, CELL, 0.4, CELL, color);
      stage.box(x, -1.4, z, CELL, h + 1, CELL, high > 0.42 ? INK.stoneDark : chance(i, k, 7) > 0.5 ? INK.dirt : INK.dirtDark);
    }
  }
  for (const [v, z, c] of [[1.75, -2.4, INK.leaf], [2.35, 2.5, INK.pink], [3.7, -2.6, INK.pink], [4.15, 2.4, INK.leaf], [2.75, -2.7, INK.leaf]]) {
    const x = groundX(v);
    const y = groundY(v);
    stage.box(x, y, z, 0.25, 0.8, 0.25, INK.oak);
    stage.box(x, y + 0.7, z, 1, 0.7, 1, c);
    stage.box(x, y + 1.4, z, 0.6, 0.4, 0.6, c);
  }
  // a flag at the lowest point
  stage.box(groundX(3), 0, -0.9, 0.12, 2, 0.12, INK.oak);
  stage.box(groundX(3) + 0.42, 1.4, -0.9, 0.75, 0.5, 0.08, INK.coral);
  stage.build();

  const walker = stage.person(INK.blue);
  const arrow = [0, 1, 2, 3, 4].map(() => stage.mover(0.3, 0.16, 0.3, INK.gold, { glow: true }));
  const marks = Array.from({ length: 24 }, () => stage.mover(0.22, 0.22, 0.22, INK.coral, { glow: true }));
  const here = stage.label("", [0, 0, 0]);
  view = { at: w, from: w, to: w, start: 0, busy: false, flying: false };

  const place = (time) => {
    const v = view.at;
    const x = groundX(v);
    const y = groundY(v);
    const hop = view.flying ? Math.sin(view.u * Math.PI) * Math.min(3, 0.3 + Math.abs(view.to - view.from) * 0.7) : 0;
    walker.position.set(x, y + hop, 0);
    const stride = view.busy ? Math.sin(time * 14) * 0.13 : 0;
    walker.legs[0].position.z = stride;
    walker.legs[1].position.z = -stride;
    const down = -Math.sign(slope(v));
    walker.rotation.y = Math.abs(slope(v)) < 0.05 ? 0 : down * 1.2;
    // gold blocks point downhill, more of them where it is steep
    const many = Math.min(5, Math.ceil(Math.abs(slope(v)) / 4.5));
    arrow.forEach((a, i) => {
      a.visible = !view.busy && i < many && Math.abs(slope(v)) > 0.05;
      const q = Math.max(0, Math.min(LAND, v + down * (0.24 + i * 0.13)));
      a.position.set(groundX(q), groundY(q) + 0.2, 0.75);
    });
    marks.forEach((m, i) => {
      const past = trail[trail.length - 1 - i];
      m.visible = past !== undefined && past >= 0 && past <= LAND;
      if (m.visible) m.position.set(groundX(past), groundY(past) + 0.12, 1.15);
    });
    here.at.set(x, y + hop + 2.35, 0);
  };
  stage.onFrame((time) => {
    if (view.busy) {
      view.u = Math.min(1, (performance.now() - view.start) / view.long);
      view.at = view.from + (view.to - view.from) * ease(view.u);
      if (view.u === 1) view.busy = view.flying = false;
    }
    place(time);
  });
  view.go = (to, animate) => {
    const jump = Math.abs(to - view.at);
    const still = !animate || reducedMotion();
    Object.assign(view, { from: view.at, to, start: performance.now(), busy: !still, u: 0, flying: jump > 0.9, long: 350 + Math.min(500, jump * 220) });
    if (still) view.at = to;
    here.el.innerHTML = `error <b>${format(loss(to))}</b>`;
  };
  return stage;
});

/* ---------- the panel ---------- */
const rate = () => Number($("lr").value);
const clampToLand = (v) => Math.max(0, Math.min(LAND, v));

function show({ animate = false, note } = {}) {
  $("w").value = w;
  $("w-out").textContent = format(w);
  $("lr-out").textContent = format(rate());
  $("guess").textContent = format(guess(w));
  $("loss").textContent = format(loss(w));
  $("slope").textContent = format(slope(w));
  const g = slope(w);
  $("advice").textContent =
    note ??
    (Math.abs(g) < 0.05
      ? "The ground is flat. This is the bottom, and the guess is right."
      : `The slope is ${g < 0 ? "negative, so go right" : "positive, so go left"}. Next step: ${format(w)} − ${format(rate())} × ${g < 0 ? `(${format(g)})` : format(g)} = ${format(w - rate() * g)}`);
  view?.go?.(clampToLand(w), animate);
  chain();
}

function takeStep() {
  if (Math.abs(slope(w)) < 0.05) return false;
  trail.push(w);
  const next = w - rate() * slope(w);
  if (next < 0 || next > LAND) {
    w = clampToLand(next);
    show({ animate: true, note: `That step would land at w = ${format(next)}, off the map. The learning rate is too high, so each jump overshoots more. Lower it and start over.` });
    return false;
  }
  w = next;
  show({ animate: true });
  return true;
}

function stopWalking() {
  clearTimeout(walking);
  walking = null;
  $("walk").textContent = "Walk";
}
function walk() {
  stopWalking();
  $("walk").textContent = "Stop";
  const next = () => {
    if (!takeStep()) return stopWalking();
    walking = setTimeout(next, reducedMotion() ? 300 : 800);
  };
  walking = setTimeout(next, 0);
}
function reset() {
  stopWalking();
  w = START;
  trail = [];
  show();
}

$("w").addEventListener("input", (e) => {
  stopWalking();
  w = Number(e.target.value);
  trail = [];
  show();
});
$("lr").addEventListener("input", () => show());
$("step").addEventListener("click", () => {
  stopWalking();
  takeStep();
});
$("walk").addEventListener("click", () => (walking ? stopWalking() : walk()));
$("reset").addEventListener("click", reset);
for (const button of document.querySelectorAll("[data-rate]")) {
  button.addEventListener("click", () => {
    reset();
    $("lr").value = button.dataset.rate;
    show();
    host.scrollIntoView({ behavior: reducedMotion() ? "auto" : "smooth", block: "center" });
    walk();
  });
}

/* ---------- the chain rule ---------- */
const NUDGE = 0.01;
let nudged = false;
const signed = (n) => `${n > 0 ? "+" : ""}${format(n)}`;

function chain() {
  const v = w + (nudged ? NUDGE : 0);
  const outer = 2 * (guess(w) - ANSWER);
  const fine = (n) => n.toFixed(4).replace("-", "−");
  $("c-w").textContent = format(v);
  $("c-p").textContent = format(guess(v));
  $("c-l").textContent = format(loss(v));
  $("c-dw").textContent = nudged ? signed(NUDGE) : "";
  $("c-dp").textContent = nudged ? signed(guess(v) - guess(w)) : "";
  $("c-dl").textContent = nudged ? `${loss(v) > loss(w) ? "+" : ""}${fine(loss(v) - loss(w))}` : "";
  $("c-rate").textContent = `passes on 2 × (guess − 6) = ×${format(outer)}`;
  $("nudge").textContent = nudged ? "Undo the nudge" : "Nudge w by 0.01";
  $("nudge").setAttribute("aria-pressed", nudged);
  const product = `Slope: 2 × ${outer < 0 ? `(${format(outer)})` : format(outer)} = ${format(slope(w))}.`;
  $("chain").textContent = nudged ? `${product} Predicted change: ${fine(slope(w) * NUDGE)}. Real change: ${fine(loss(v) - loss(w))}.` : product;
}
$("nudge").addEventListener("click", () => {
  nudged = !nudged;
  chain();
});

show();
