/** The forge island: one training step, played in a loop. */
import { INK, Stage, chance, ease, reducedMotion, stageOrNothing } from "./voxel.js";

const PHASES = [
  ["Forward: make a guess", "Numbers flow through the network, layer by layer, and come out as a prediction."],
  ["Compare: how wrong was it?", "The guess is checked against the right answer. The size of the miss is the loss."],
  ["Backward: who is to blame?", "Gold blocks carry the loss back. Every connection learns how much it contributed."],
  ["Update: nudge every weight", "Each weight moves a little, so the next guess is slightly better. Then it all repeats."],
];
const STARTS = [0, 3.6, 5.2, 8.8, 10.8]; // seconds; the last one is the length of the loop
const LAYERS = [3, 4, 4, 1];
const title = document.getElementById("phase-title");
const text = document.getElementById("phase-text");

const host = document.getElementById("stage");
stageOrNothing(host, () => {
  const stage = new Stage(host, { target: [0.4, 0.6, 0], distance: 41, yaw: 0.42, pitch: 0.46, width: 1.4, shift: (w) => (w > 1200 ? 0.2 : 0) });
  stage.island(13, 9);
  for (let x = -8; x <= 6; x++) for (let z = -4; z <= 4; z++) stage.box(x, 0, z, 1, 0.12, 1, (x + z) % 2 ? INK.stone : INK.stoneLight);

  // the network: layers run left to right
  const spot = (l, k) => [-7 + l * 3.9, 1.3, (k - (LAYERS[l] - 1) / 2) * 2.1];
  const nodes = LAYERS.map((n, l) =>
    Array.from({ length: n }, (_, k) => {
      const [x, y, z] = spot(l, k);
      stage.box(x, 0.12, z, 1.1, 0.75, 1.1, INK.night);
      const cube = stage.mover(0.95, 0.95, 0.95, l === 0 ? 0x9ccfee : l === 3 ? INK.coral : INK.white);
      cube.position.set(x, y, z);
      return cube;
    })
  );
  const links = [];
  for (let l = 0; l < 3; l++) for (let i = 0; i < LAYERS[l]; i++) for (let j = 0; j < LAYERS[l + 1]; j++) links.push({ l, from: spot(l, i), to: spot(l + 1, j) });
  stage.wires(links.map((k) => [k.from, k.to]), 0x4a4132, 0.55);

  // the forge, where the weights are reshaped
  stage.box(9.4, 0, -2.6, 2.6, 2, 2.2, INK.stoneDark);
  stage.box(9.4, 2, -2.9, 1.3, 2.4, 1.3, INK.stone);
  stage.box(9.4, 4.4, -2.9, 1.6, 0.3, 1.6, INK.stoneDark);
  const fire = stage.mover(1.3, 0.95, 0.2, INK.coral, { glow: true });
  fire.position.set(9.4, 0.75, -1.45);
  stage.box(8.7, 0, 1.5, 0.6, 0.6, 0.6, INK.oak);
  stage.box(8.7, 0.6, 1.5, 1.4, 0.35, 0.6, INK.steel);
  const ingot = stage.mover(0.5, 0.2, 0.35, INK.gold, { glow: true });
  ingot.position.set(8.7, 1.05, 1.5);
  const smith = stage.person(INK.blue);
  smith.position.set(9.9, 0, 1.6);
  smith.rotation.y = -Math.PI / 2;
  const hammer = stage.mover(0.5, 0.26, 0.26, INK.steel);
  const smoke = [0, 1, 2].map(() => stage.mover(0.5, 0.5, 0.5, INK.snow));

  for (const [x, z, c, s] of [[-10.5, -3, INK.leaf, 1.2], [-9.2, -6, INK.pink, 1.1], [-5, -7, INK.leaf, 1.3], [0, -7.4, INK.pink, 1.2], [4.8, -6.6, INK.leaf, 1.2], [-10.6, 3.2, INK.leaf, 1], [-6.6, 6.4, INK.pink, 0.9], [3.6, 6.8, INK.leaf, 0.9]]) stage.tree(x, z, c, s);
  for (let i = 0; i < 26; i++) {
    const x = Math.round(chance(i, 1) * 20 - 10);
    const z = (chance(i, 4) > 0.5 ? 1 : -1) * (5.2 + chance(i, 2) * 1.6);
    if (Math.hypot(x / 13, z / 9) < 0.8) stage.box(x + 0.3, 0, z, 0.16, 0.3, 0.16, [INK.gold, INK.pink, INK.white][i % 3]);
  }
  stage.build();

  const parcels = links.map(() => stage.mover(0.24, 0.24, 0.24, INK.blue, { glow: true }));
  const paint = (mesh, color) => {
    mesh.material.color.set(color);
    mesh.material.emissive.set(color).multiplyScalar(0.45);
  };
  const guess = stage.label("guess", [4.7, 3, 0], "blue");
  const loss = stage.label("loss", [4.7, 3, 0], "gold");

  let shown = -1;
  const play = (t) => {
    const at = t % STARTS[4];
    const phase = STARTS.findIndex((s, i) => at < STARTS[i + 1]);
    const since = at - STARTS[phase];
    if (phase !== shown) {
      shown = phase;
      [title.textContent, text.textContent] = PHASES[phase];
      parcels.forEach((p) => paint(p, phase === 0 ? INK.blue : INK.gold));
    }
    guess.el.classList.toggle("off", !(phase === 0 && since > 3.1));
    loss.el.classList.toggle("off", !(phase === 1 || (phase === 2 && since < 0.5)));

    links.forEach(({ l, from, to }, i) => {
      const turn = phase === 0 ? l : 2 - l;
      const u = (since - turn * 1.1) / 1;
      const moving = (phase === 0 || phase === 2) && u > 0 && u < 1;
      parcels[i].visible = moving;
      if (!moving) return;
      const e = ease(phase === 0 ? u : 1 - u);
      parcels[i].position.set(from[0] + (to[0] - from[0]) * e, from[1] + Math.sin(u * Math.PI) * 0.5, from[2] + (to[2] - from[2]) * e);
      parcels[i].rotation.y = u * 3;
    });
    nodes.forEach((layer, l) =>
      layer.forEach((cube, k) => {
        const reach = phase === 0 ? l * 1.1 : phase === 2 ? (3 - l) * 1.1 : 99;
        let pop = Math.max(0, 1 - Math.abs(since - reach - 0.05) * 4) * 0.28;
        if (phase === 1 && l === 3) pop = Math.abs(Math.sin(since * 6)) * 0.3;
        if (phase === 3 && l > 0) pop = Math.sin(since * 7 + k * 1.4 + l) * 0.14 * (1 - since / 2);
        cube.scale.setScalar(0.95 + pop);
      })
    );

    // the smith works hardest while the weights change
    const swing = Math.abs(Math.sin(t * (phase === 3 ? 7 : 2.6)));
    smith.arms[1].position.y = 0.8 + swing * 0.35;
    hammer.position.set(9.0, 1.25 + swing * 0.75, 1.5);
    ingot.scale.y = 0.14 + swing * 0.08;
    fire.material.emissiveIntensity = 1 + Math.sin(t * 9) * 0.25 + Math.sin(t * 5.3) * 0.2;
    smoke.forEach((s, i) => {
      const u = (t * 0.22 + i / 3) % 1;
      s.position.set(9.4 + Math.sin(u * 5 + i) * 0.3, 4.8 + u * 3.4, -2.9);
      s.scale.setScalar(0.25 + Math.sin(u * Math.PI) * 0.5);
    });
  };
  // with reduced motion the picture holds still, halfway through the forward pass
  if (reducedMotion()) play(1.6);
  else stage.onFrame((t) => play(t + 0.4));
  return stage;
});
