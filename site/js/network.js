/** The network in 3D. Each cube is one neuron and each line is one weight. */
import { SIZES, TARGET, backward, create, forward, loss, update } from "./net.js";
import { format } from "./engine.js";

const $ = (id) => document.getElementById(id);
const PHASES = [
  ["Forward", "Each neuron adds up its inputs times their weights and passes the result on."],
  ["Compare", "The output is compared with the target. The squared difference is the loss."],
  ["Backward", "The gradient of the loss travels back through the same connections."],
  ["Update", "Every weight moves a small step against its gradient."],
];
const STARTS = [0, 3.6, 5.2, 8.8, 10.2]; // seconds; the last one is the length of one round
const HOP = 1.1;
const still = matchMedia("(prefers-reduced-motion: reduce)").matches;

let net = create();
let values = forward(net);
let grads = backward(net, values);
let round = 1;
let time = 0;
let paused = still;
let phase = -1;
let chosen = null;
let scene = null;

function report() {
  $("round").textContent = round;
  $("guess").textContent = format(values.at(-1)[0]);
  $("target").textContent = format(TARGET);
  $("loss").textContent = loss(values).toFixed(4);
}
function describe() {
  if (!chosen) return ($("neuron").textContent = "Select a neuron to see its connections.");
  const [l, k] = chosen;
  const into = l ? SIZES[l - 1] : 0;
  const out = SIZES[l + 1] ?? 0;
  const kind = l === 0 ? "Input" : l === SIZES.length - 1 ? "Output neuron" : `Hidden layer ${l}, neuron`;
  $("neuron").textContent = `${kind} ${k + 1}: value ${format(values[l][k])}, ${into} connections in, ${out} out.`;
}
function enter(next) {
  phase = next;
  [$("phase").textContent, $("phase-text").textContent] = PHASES[phase];
  if (phase === 3) net = update(net, grads);
  scene?.paint();
}
function newRound() {
  round += 1;
  values = forward(net);
  grads = backward(net, values);
  report();
  describe();
}
function restart() {
  net = create();
  round = 0;
  time = 0;
  newRound();
  enter(0);
}
function advance(dt) {
  time += dt;
  if (time >= STARTS[4]) {
    time -= STARTS[4];
    newRound();
  }
  const now = STARTS.findIndex((s, i) => time < STARTS[i + 1]);
  if (now !== phase) enter(now);
}

async function build(host) {
  const THREE = await import("three");
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  const world = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(30, 1, 1, 200);
  world.add(new THREE.HemisphereLight(0xffffff, 0xb0b0b0, 2.4));
  const sun = new THREE.DirectionalLight(0xffffff, 1.4);
  sun.position.set(-4, 10, 8);
  world.add(sun);
  const canvas = renderer.domElement;
  canvas.setAttribute("role", "img");
  canvas.setAttribute("aria-label", "A network of 12 neurons in four layers, 3, 4, 4 and 1, joined by 32 connections");
  host.append(canvas);

  const cube = new THREE.BoxGeometry(1, 1, 1);
  const outline = new THREE.EdgesGeometry(cube);
  const at = (l, k) => new THREE.Vector3((l - 1.5) * 4.2, 0, (k - (SIZES[l] - 1) / 2) * 2);
  const neurons = SIZES.flatMap((n, l) =>
    Array.from({ length: n }, (_, k) => {
      const mesh = new THREE.Mesh(cube, new THREE.MeshLambertMaterial());
      mesh.position.copy(at(l, k));
      mesh.add(new THREE.LineSegments(outline, new THREE.LineBasicMaterial()));
      mesh.userData = { l, k };
      world.add(mesh);
      return mesh;
    })
  );
  const links = [];
  for (let l = 0; l < SIZES.length - 1; l++)
    for (let i = 0; i < SIZES[l]; i++)
      for (let j = 0; j < SIZES[l + 1]; j++) {
        const [from, to] = [at(l, i), at(l + 1, j)];
        const line = new THREE.Mesh(cube, new THREE.MeshBasicMaterial({ transparent: true }));
        line.position.lerpVectors(from, to, 0.5);
        line.lookAt(to);
        const signal = new THREE.Mesh(cube, new THREE.MeshBasicMaterial());
        signal.scale.setScalar(0.2);
        world.add(line, signal);
        links.push({ l, i, j, from, to, line, signal });
      }
  const tag = document.createElement("div");
  tag.className = "tag";
  host.append(tag);

  let color;
  const readColors = () => {
    const css = getComputedStyle(document.documentElement);
    color = Object.fromEntries(["bg", "ink", "fwd", "bwd"].map((n) => [n, new THREE.Color(css.getPropertyValue(`--${n}`).trim())]));
  };
  /** Colours and line widths. They change only between phases, on a click and with the theme. */
  const paint = () => {
    for (const { material, children, userData: { l, k } } of neurons) {
      material.color.copy(color.bg).lerp(color.ink, Math.min(1, Math.abs(values[l][k])) * 0.75);
      children[0].material.color.copy(color.ink);
    }
    for (const { l, i, j, from, to, line, signal } of links) {
      const mine = !chosen || (chosen[0] === l && chosen[1] === i) || (chosen[0] === l + 1 && chosen[1] === j);
      const width = 0.015 + Math.abs(net[l].w[j][i]) * 0.08;
      line.scale.set(width, width, from.distanceTo(to));
      line.material.color.copy(color.ink);
      line.material.opacity = mine ? (chosen ? 0.9 : 0.45) : 0.07;
      signal.material.color.copy(phase === 0 ? color.fwd : color.bwd);
    }
    draw();
  };
  const draw = () => {
    const { clientWidth: w, clientHeight: h } = host;
    if (!w || !color) return;
    const since = time - STARTS[phase];
    for (const { l, from, to, signal } of links) {
      const u = (since - (phase === 0 ? l : 2 - l) * HOP) / HOP;
      signal.visible = (phase === 0 || phase === 2) && u > 0 && u < 1;
      if (signal.visible) signal.position.lerpVectors(from, to, phase === 0 ? u : 1 - u);
    }
    const far = 21 * Math.max(1, 1.55 / (w / h));
    camera.position.set(Math.sin(yaw) * Math.cos(pitch) * far, Math.sin(pitch) * far, Math.cos(yaw) * Math.cos(pitch) * far);
    camera.lookAt(0, 0, 0);
    camera.updateMatrixWorld();
    renderer.render(world, camera);
    const p = at(3, 0).setY(1.15).project(camera);
    tag.hidden = phase === 0 && since < 3 * HOP;
    tag.textContent = phase === 0 ? `output ${format(values.at(-1)[0])}` : `loss ${loss(values).toFixed(4)}`;
    tag.style.transform = `translate(${Math.min(w - tag.offsetWidth / 2 - 6, ((p.x + 1) / 2) * w)}px, ${((1 - p.y) / 2) * h}px) translate(-50%, -50%)`;
  };

  let [yaw, pitch] = [0.35, 0.6];
  let press = null;
  canvas.addEventListener("pointerdown", (e) => {
    press = { x: e.clientX, y: e.clientY, moved: false };
    canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener("pointermove", (e) => {
    if (!press) return;
    const [dx, dy] = [e.clientX - press.x, e.clientY - press.y];
    if (!press.moved && Math.hypot(dx, dy) < 5) return;
    yaw -= dx * 0.006;
    pitch = Math.max(0.1, Math.min(1.4, pitch + dy * 0.005));
    press = { x: e.clientX, y: e.clientY, moved: true };
    draw();
  });
  canvas.addEventListener("pointerup", (e) => {
    if (press && !press.moved) {
      const box = canvas.getBoundingClientRect();
      const ray = new THREE.Raycaster();
      ray.setFromCamera(new THREE.Vector2(((e.clientX - box.left) / box.width) * 2 - 1, 1 - ((e.clientY - box.top) / box.height) * 2), camera);
      const hit = ray.intersectObjects(neurons, false)[0]?.object.userData;
      chosen = hit ? [hit.l, hit.k] : null;
      describe();
      paint();
    }
    press = null;
  });
  canvas.addEventListener("pointercancel", () => (press = null));

  new ResizeObserver(() => {
    renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    renderer.setSize(host.clientWidth, host.clientHeight);
    camera.aspect = host.clientWidth / host.clientHeight;
    camera.updateProjectionMatrix();
    draw();
  }).observe(host);
  addEventListener("themechange", () => {
    readColors();
    paint();
  });
  readColors();

  // the loop runs only while the figure is on screen
  let visible = false;
  let before = 0;
  const loop = (now) => {
    if (!visible) return;
    if (!paused) {
      advance(Math.min(0.05, (now - before) / 1000));
      draw();
    }
    before = now;
    requestAnimationFrame(loop);
  };
  new IntersectionObserver(([e]) => {
    if (e.isIntersecting && !visible) requestAnimationFrame((now) => ((before = now), loop(now)));
    visible = e.isIntersecting;
  }).observe(host);
  return { paint };
}

const label = () => ($("pause").textContent = paused ? "Play" : "Pause");
$("pause").addEventListener("click", () => {
  paused = !paused;
  label();
});
$("next").addEventListener("click", () => {
  paused = true;
  label();
  // stop half way through a phase, where there is something to see
  const goal = (phase + 1) % 4;
  time = (STARTS[goal] + STARTS[goal + 1]) / 2;
  if (goal === 0) newRound();
  enter(goal);
});
$("restart").addEventListener("click", restart);
label();
report();
describe();
enter(0);
try {
  scene = await build($("stage"));
  scene.paint();
} catch (error) {
  console.warn("3D is not available:", error);
  $("stage").classList.add("no-3d");
  $("stage").textContent = "The 3D view needs WebGL and a network connection. The steps and numbers below work without it.";
}
