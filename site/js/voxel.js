/** A small voxel stage on three.js: blocks, moving cubes, crisp HTML labels and drag to look around. */

// three.js comes from the network. Without it the page still works, just without the scenes.
const THREE = await import("three").catch(() => null);

export const INK = {
  grass: 0x6fbf4b, grassDark: 0x57a33c, dirt: 0x9a6d3f, dirtDark: 0x7a5230, sand: 0xe9d6a0, stone: 0xb3ab9b, stoneLight: 0xd0c9b8, stoneDark: 0x857d6f,
  night: 0x2a3140, steel: 0x7d8894, white: 0xf6f4ec, snow: 0xf3f7fa, leaf: 0x3f9142, pink: 0xeaa5c8, oak: 0x8a5f38,
  blue: 0x3f9fe0, gold: 0xf5c13d, coral: 0xff7048, skin: 0xe8c4a8, hair: 0x3b2a1a,
};

/** The same value for the same place every time, from 0 to 1. */
export const chance = (x, z, seed = 0) => {
  const s = Math.sin(x * 127.1 + z * 311.7 + seed * 74.7) * 43758.5453;
  return s - Math.floor(s);
};
export const ease = (u) => (u <= 0 ? 0 : u >= 1 ? 1 : u * u * (3 - 2 * u));
export const reducedMotion = () => matchMedia("(prefers-reduced-motion: reduce)").matches;

const CUBE = THREE && new THREE.BoxGeometry(1, 1, 1);

export class Stage {
  /**
   * `target` is the point the camera looks at, `distance` how far away it is on a wide screen.
   * `shift` moves the scene right by that share of the width, to leave room for text.
   */
  constructor(host, { target = [0, 0, 0], distance = 26, yaw = 0.5, pitch = 0.5, width = 1.7, shift = () => 0 } = {}) {
    if (!THREE) throw new Error("three.js did not load");
    Object.assign(this, { host, distance, yaw, pitch, width, shift, blocks: [], ticks: [], labels: [], time: 0 });
    this.target = new THREE.Vector3(...target);
    this.home = { yaw, pitch };
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(32, 1, 1, 300);
    this.hemi = new THREE.HemisphereLight(0xffffff, 0x8a7a5a, 2);
    this.sun = new THREE.DirectionalLight(0xfff1d6, 2.4);
    this.sun.position.set(-14, 26, 16);
    this.sun.castShadow = true;
    this.sun.shadow.mapSize.set(1024, 1024);
    Object.assign(this.sun.shadow.camera, { left: -20, right: 20, top: 20, bottom: -20, far: 80 });
    this.sun.shadow.normalBias = 0.05;
    this.scene.add(this.hemi, this.sun);

    this.canvas = this.renderer.domElement;
    this.canvas.setAttribute("aria-hidden", "true");
    this.tags = document.createElement("div");
    this.tags.className = "tags";
    host.append(this.canvas, this.tags);
    this.dragToLook();
    this.applyTheme();
    addEventListener("themechange", () => this.applyTheme());
    new ResizeObserver(() => this.resize()).observe(host);
    new IntersectionObserver(([e]) => this.setVisible(e.isIntersecting)).observe(host);
    document.addEventListener("visibilitychange", () => this.wake());
  }

  /** A still block. y is its underside. */
  box(x, y, z, w, h, d, color) {
    this.blocks.push([x, y + h / 2, z, w, h, d, color]);
  }

  /** Turns the still blocks into one mesh, so the whole scene is a handful of draw calls. */
  build() {
    const mesh = new THREE.InstancedMesh(CUBE, new THREE.MeshLambertMaterial(), this.blocks.length);
    const place = new THREE.Matrix4();
    const tint = new THREE.Color();
    this.blocks.forEach(([x, y, z, w, h, d, color], i) => {
      mesh.setMatrixAt(i, place.makeScale(w, h, d).setPosition(x, y, z));
      mesh.setColorAt(i, tint.set(color).multiplyScalar(0.94 + chance(x, z, y) * 0.12));
    });
    mesh.castShadow = mesh.receiveShadow = true;
    this.scene.add(mesh);
    this.blocks = [];
    this.wake();
  }

  /** A cube that can move. */
  mover(w, h, d, color, { glow = false } = {}) {
    const material = new THREE.MeshLambertMaterial({ color });
    if (glow) material.emissive.set(color).multiplyScalar(0.45);
    const mesh = new THREE.Mesh(CUBE, material);
    mesh.scale.set(w, h, d);
    mesh.castShadow = true;
    this.scene.add(mesh);
    return mesh;
  }

  /** A little person, about 1.7 high, facing the camera side. */
  person(shirt) {
    const g = new THREE.Group();
    const add = (x, y, z, w, h, d, color) => {
      const m = new THREE.Mesh(CUBE, new THREE.MeshLambertMaterial({ color }));
      m.position.set(x, y, z);
      m.scale.set(w, h, d);
      m.castShadow = true;
      g.add(m);
      return m;
    };
    g.legs = [add(-0.14, 0.25, 0, 0.22, 0.5, 0.24, INK.night), add(0.14, 0.25, 0, 0.22, 0.5, 0.24, INK.night)];
    add(0, 0.78, 0, 0.56, 0.6, 0.32, shirt);
    g.arms = [add(-0.37, 0.8, 0, 0.17, 0.52, 0.22, shirt), add(0.37, 0.8, 0, 0.17, 0.52, 0.22, shirt)];
    add(0, 1.32, 0, 0.46, 0.46, 0.44, INK.skin);
    add(0, 1.56, -0.02, 0.5, 0.14, 0.48, INK.hair);
    add(-0.1, 1.33, 0.23, 0.07, 0.09, 0.02, INK.night);
    add(0.1, 1.33, 0.23, 0.07, 0.09, 0.02, INK.night);
    this.scene.add(g);
    return g;
  }

  /** Thin wires between pairs of points. */
  wires(pairs, color, opacity = 0.6) {
    const points = pairs.flat().map((p) => new THREE.Vector3(...p));
    const lines = new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(points), new THREE.LineBasicMaterial({ color, transparent: true, opacity }));
    this.scene.add(lines);
    return lines;
  }

  /** HTML text that follows a point in the scene, so it stays sharp. */
  label(html, at, className = "") {
    const el = document.createElement("div");
    el.className = `tag ${className}`;
    el.innerHTML = html;
    this.tags.append(el);
    const label = { el, at: new THREE.Vector3(...at) };
    this.labels.push(label);
    return label;
  }

  /** A floating island: grass on top, earth tapering underneath. */
  island(rx, rz, { depth = 4, keep = () => true } = {}) {
    for (let x = -rx; x <= rx; x++) {
      for (let z = -rz; z <= rz; z++) {
        const edge = Math.hypot(x / rx, z / rz) + (chance(x, z, 3) - 0.5) * 0.14;
        if (edge > 1 || !keep(x, z)) continue;
        this.box(x, -0.5, z, 1, 0.5, 1, edge > 0.88 ? INK.sand : chance(x, z) > 0.5 ? INK.grass : INK.grassDark);
        const deep = Math.max(1, Math.round((1 - edge) * depth + chance(x, z, 9) * 1.2));
        this.box(x, -0.5 - deep, z, 1, deep, 1, chance(x, z, 5) > 0.5 ? INK.dirt : INK.dirtDark);
      }
    }
  }

  tree(x, z, color = INK.leaf, s = 1) {
    this.box(x, 0, z, 0.35 * s, 1.1 * s, 0.35 * s, INK.oak);
    this.box(x, 0.9 * s, z, 1.5 * s, 0.9 * s, 1.5 * s, color);
    this.box(x, 1.8 * s, z, 0.9 * s, 0.5 * s, 0.9 * s, color);
  }

  onFrame(fn) {
    this.ticks.push(fn);
  }

  applyTheme() {
    const dark = document.documentElement.dataset.theme === "dark";
    this.hemi.intensity = dark ? 1.15 : 2;
    this.hemi.color.set(dark ? 0xa9b8ff : 0xffffff);
    this.sun.intensity = dark ? 1.3 : 2.4;
    this.sun.color.set(dark ? 0xbfd0ff : 0xfff1d6);
    this.wake();
  }

  dragToLook() {
    let last = null;
    const { canvas } = this;
    canvas.addEventListener("pointerdown", (e) => {
      last = [e.clientX, e.clientY];
      canvas.setPointerCapture(e.pointerId);
    });
    canvas.addEventListener("pointermove", (e) => {
      if (!last) return;
      this.yaw = Math.max(this.home.yaw - 1.2, Math.min(this.home.yaw + 1.2, this.yaw - (e.clientX - last[0]) * 0.006));
      this.pitch = Math.max(0.12, Math.min(1.2, this.pitch + (e.clientY - last[1]) * 0.005));
      last = [e.clientX, e.clientY];
      this.wake();
    });
    for (const end of ["pointerup", "pointercancel"]) canvas.addEventListener(end, () => (last = null));
  }

  resize() {
    const { clientWidth: w, clientHeight: h } = this.host;
    if (!w || !h) return;
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    this.renderer.setSize(w, h);
    this.camera.aspect = w / h;
    const shift = this.shift(w);
    if (shift) this.camera.setViewOffset(w, h, -w * shift, 0, w, h);
    else this.camera.clearViewOffset();
    this.camera.updateProjectionMatrix();
    this.reach = this.distance * Math.max(1, (this.width * (1 + shift)) / (w / h));
    this.draw();
  }

  setVisible(on) {
    this.visible = on;
    this.wake();
  }

  /** Starts the loop. It stops by itself when the scene is off screen. */
  wake() {
    if (this.running || !this.visible || document.hidden) return;
    this.running = true;
    let before = performance.now();
    const loop = (now) => {
      if (!this.visible || document.hidden) return (this.running = false);
      const dt = Math.min(0.05, Math.max(0, (now - before) / 1000));
      before = now;
      this.time += dt;
      for (const fn of this.ticks) fn(this.time, dt);
      this.draw();
      requestAnimationFrame(loop);
    };
    requestAnimationFrame(loop);
  }

  draw() {
    if (!this.reach) return;
    const { camera, target, yaw, pitch, reach } = this;
    camera.position.set(target.x + Math.sin(yaw) * Math.cos(pitch) * reach, target.y + Math.sin(pitch) * reach, target.z + Math.cos(yaw) * Math.cos(pitch) * reach);
    camera.lookAt(target);
    camera.updateMatrixWorld();
    this.renderer.render(this.scene, camera);
    const { clientWidth: w, clientHeight: h } = this.host;
    const p = new THREE.Vector3();
    for (const { el, at } of this.labels) {
      p.copy(at).project(camera);
      el.style.transform = `translate(-50%, -50%) translate(${(((p.x + 1) / 2) * w).toFixed(1)}px, ${(((1 - p.y) / 2) * h).toFixed(1)}px)`;
    }
  }
}

/** Runs `make` when 3D works here. Otherwise the page keeps its text, tables and controls. */
export function stageOrNothing(host, make) {
  try {
    return make();
  } catch (error) {
    console.warn("3D is not available here:", error);
    host.classList.add("no-3d");
    return null;
  }
}
