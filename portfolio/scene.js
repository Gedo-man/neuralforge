// © 2026 Akhil Mavallapalli. AGPL-3.0-only with attribution terms, see the portfolio site's NOTICE.md.
import { INK } from "../../js/kit/index.js";

/** The worked example from the project page: x = 3, a = x * x, b = a + x, y = a * b. */
const NODES = [
  { name: "X", x: -7, z: -3, grad: 135 },
  { name: "A", x: -2.4, z: -5, grad: 21 },
  { name: "B", x: 2.2, z: -1.6, grad: 9 },
  { name: "Y", x: 7, z: -3.6, grad: 1 },
];
const EDGES = [[0, 1], [0, 2], [1, 2], [1, 3], [2, 3]];

/** The computation graph on plinths. Gold cubes travel from Y back to X, the way gradients do. */
export function build(s) {
  s.floor(20, 14, INK.stoneLight, INK.stone);
  for (const n of NODES) {
    s.box(n.x, 0.14, n.z, 2.2, 1, 2.2, INK.night);
    s.box(n.x, 1.14, n.z, 1.3, 1.3, 1.3, n.name === "Y" ? INK.coral : INK.blue);
    s.sign(`${n.name} ${n.grad}`, n.x, 0.2, n.z + 1.5, { cell: 0.08, frame: INK.night });
  }
  s.sign("GRADIENTS FLOW BACK", 0, 0.14, 4, { cell: 0.09, frame: INK.night });
  s.person(-4.5, 2.4, INK.sky);

  EDGES.forEach(([from, to], i) => {
    const a = NODES[from];
    const b = NODES[to];
    const cube = s.prop(b.x, 2.9, b.z, (box) => box(0, 0, 0, 0.35, 0.35, 0.35, INK.gold));
    s.animate((t) => {
      const u = (t * 0.35 + i * 0.17) % 1;
      cube.position.x = s.x + b.x + (a.x - b.x) * u;
      cube.position.z = s.z + b.z + (a.z - b.z) * u;
    });
  });
}
