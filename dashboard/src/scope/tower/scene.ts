import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { palette, type Palette } from "@/lib/theme";
import type { ModelDescription } from "../types";

/**
 * The model drawn as a row of sheets. Depth through the network runs along x.
 * Each block has a small attention card and a larger MLP card. Every MLP
 * neuron is one point on its card; a point becomes visible when the neuron is
 * active. A new token's activations sweep through the layers in order.
 */

export interface TowerLayout {
  layers: number;
  dMlp: number;
  gridW: number;
  gridH: number;
  heads: number;
  headCols: number;
  headRows: number;
  experts: number;
  spacing: number;
  cardW: number;
  cardH: number;
  attnW: number;
  attnH: number;
  layerKinds: number[];
  hasNeurons: boolean;
}

function divisorNear(n: number, target: number, low: number, high: number): number {
  let best = 0;
  for (let w = Math.ceil(low); w <= Math.floor(high); w++) {
    if (n % w === 0 && (best === 0 || Math.abs(w - target) < Math.abs(best - target))) best = w;
  }
  return best || Math.ceil(target);
}

export function layoutFor(description: ModelDescription): TowerLayout {
  const dims = description.dims;
  const experts = dims.experts ?? 0;
  const dMlp = experts ? 0 : dims.d_mlp ?? 0;
  const target = Math.sqrt((dMlp || 1) * (4 / 3));
  const gridW = dMlp ? divisorNear(dMlp, target, target * 0.86, target * 1.3) : 4;
  const gridH = dMlp ? Math.ceil(dMlp / gridW) : 3;
  const heads = dims.n_heads ?? 0;
  const headCols = heads ? divisorNear(heads, Math.sqrt(heads * 2), 2, heads) : 1;
  const headRows = heads ? Math.ceil(heads / headCols) : 1;
  const cardW = 2.0;
  const cardH = Math.min(2.0, (cardW * gridH) / gridW);
  const attnW = 1.05;
  const attnH = Math.min(1.05, (attnW * headRows) / headCols);
  const layers = description.stack?.count ?? dims.n_layers ?? 0;
  return {
    layers, dMlp, gridW, gridH, heads, headCols, headRows, experts,
    spacing: layers > 40 ? 0.4 : layers > 20 ? 0.48 : 0.62, cardW, cardH, attnW, attnH,
    layerKinds: description.stack?.layers ?? new Array(layers).fill(0),
    hasNeurons: dMlp > 0,
  };
}

export interface Hover {
  layer: number;
  unit: number | null;
  value: number | null;
  x: number;
  y: number;
}

export interface TowerCallbacks {
  onHover(hover: Hover | null): void;
  onPickLayer(layer: number): void;
  onPickNeuron(layer: number, unit: number): void;
}

export interface LayerLabel {
  top: string | null;
  strength: number;
}

const POINT_VERTEX = /* glsl */ `
  attribute float aValue;
  attribute float aLayer;
  uniform vec3 uPos;
  uniform vec3 uPosHot;
  uniform vec3 uNeg;
  uniform vec3 uNegHot;
  uniform float uCell;
  uniform float uViewport;
  uniform float uMinPx;
  uniform float uFocus;
  uniform float uDim;
  varying vec3 vColor;
  varying float vAlpha;
  void main() {
    float m = clamp(abs(aValue), 0.0, 1.0);
    float shaped = sqrt(m);
    vec3 base = aValue >= 0.0 ? uPos : uNeg;
    vec3 hot = aValue >= 0.0 ? uPosHot : uNegHot;
    vColor = mix(base, hot, smoothstep(0.6, 1.0, m));
    // With a sheet open, sheets in front of it are hidden and sheets behind it recede.
    float dim = uFocus < 0.0 ? 1.0 : (aLayer < uFocus - 0.5 ? 0.0 : (aLayer > uFocus + 0.5 ? uDim : 1.0));
    vAlpha = smoothstep(0.27, 0.9, shaped) * dim;
    vec4 mv = modelViewMatrix * vec4(position, 1.0);
    float cellPx = uCell * uViewport / -mv.z;
    gl_PointSize = max(uMinPx * (0.55 + 1.1 * shaped), cellPx * 0.92);
    gl_Position = vAlpha < 0.015 ? vec4(2.0, 2.0, 2.0, 1.0) : projectionMatrix * mv;
  }
`;

const POINT_FRAGMENT = /* glsl */ `
  varying vec3 vColor;
  varying float vAlpha;
  void main() {
    gl_FragColor = vec4(vColor, vAlpha);
  }
`;

const RING_VERTEX = /* glsl */ `
  uniform float uSize;
  void main() {
    vec4 mv = modelViewMatrix * vec4(position, 1.0);
    gl_PointSize = uSize;
    gl_Position = projectionMatrix * mv;
  }
`;

const RING_FRAGMENT = /* glsl */ `
  uniform vec3 uColor;
  void main() {
    float d = length(gl_PointCoord - 0.5) * 2.0;
    float ring = smoothstep(0.62, 0.72, d) * (1.0 - smoothstep(0.9, 1.0, d));
    if (ring < 0.02) discard;
    gl_FragColor = vec4(uColor, ring);
  }
`;

const ease = (t: number) => 1 - Math.pow(1 - Math.min(1, Math.max(0, t)), 4);

export class TowerScene {
  readonly layout: TowerLayout;
  private readonly container: HTMLElement;
  private readonly callbacks: TowerCallbacks;
  private readonly renderer: THREE.WebGLRenderer;
  private readonly scene = new THREE.Scene();
  private readonly camera: THREE.PerspectiveCamera;
  private readonly controls: OrbitControls;
  private readonly overlay: HTMLDivElement;
  private readonly resizeObserver: ResizeObserver;
  private readonly raycaster = new THREE.Raycaster();

  private points: THREE.Points | null = null;
  private pointMaterial: THREE.ShaderMaterial | null = null;
  private shown: Float32Array | null = null;       // normalized values on screen
  private target: Float32Array | null = null;      // normalized values after the sweep
  private raw: Float32Array | null = null;         // activations of the target frame
  private sweepStart = 0;
  private sweepDuration = 0;
  private sweepFront = Infinity;

  private outlines!: THREE.LineSegments;
  private focusOutline!: THREE.LineSegments;
  private rail!: THREE.LineSegments;
  private attnWash: THREE.InstancedMesh | null = null;
  private bead!: THREE.Mesh;
  private rings: THREE.Points | null = null;
  private ringMaterial: THREE.ShaderMaterial | null = null;

  private labels: HTMLDivElement[] = [];
  private lensLabels: HTMLDivElement[] = [];
  private endLabels: HTMLDivElement[] = [];
  private layerLabelData: LayerLabel[] = [];

  private focus: number | null = null;
  private flight: { from: THREE.Vector3; to: THREE.Vector3; targetFrom: THREE.Vector3; targetTo: THREE.Vector3; start: number; duration: number } | null = null;
  private frameHandle = 0;
  private dirty = true;
  private disposed = false;
  private pointerDown: { x: number; y: number } | null = null;
  private userMoved = false;
  private hasAttnStrength = false;
  private p: Palette;

  constructor(container: HTMLElement, description: ModelDescription, callbacks: TowerCallbacks) {
    this.container = container;
    this.callbacks = callbacks;
    this.layout = layoutFor(description);
    this.p = palette("ink-950");

    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: "high-performance" });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.setClearColor(0x000000, 0);
    this.renderer.domElement.style.display = "block";
    this.renderer.domElement.style.touchAction = "none";
    container.appendChild(this.renderer.domElement);

    this.overlay = document.createElement("div");
    Object.assign(this.overlay.style, { position: "absolute", inset: "0", pointerEvents: "none", overflow: "hidden" });
    container.appendChild(this.overlay);

    this.camera = new THREE.PerspectiveCamera(30, 1, 0.05, 400);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.09;
    this.controls.rotateSpeed = 0.55;
    this.controls.zoomSpeed = 0.7;
    this.controls.panSpeed = 0.7;
    this.controls.minDistance = 1.2;
    this.controls.maxDistance = 160;
    this.controls.addEventListener("change", () => (this.dirty = true));
    this.controls.addEventListener("start", () => {
      this.flight = null;
      this.userMoved = true;
    });

    this.build();
    this.applyTheme();
    this.resize();
    this.resetView(false);

    this.resizeObserver = new ResizeObserver(() => {
      this.resize();
      // Keep the model framed until the user takes the camera.
      if (!this.userMoved) this.fly(this.focus === null ? this.overviewPose() : this.focusPose(this.focus), false);
    });
    this.resizeObserver.observe(container);

    const dom = this.renderer.domElement;
    dom.addEventListener("pointermove", this.onPointerMove);
    dom.addEventListener("pointerleave", this.onPointerLeave);
    dom.addEventListener("pointerdown", this.onPointerDown);
    dom.addEventListener("pointerup", this.onPointerUp);
    this.tick();
  }

  // ----- geometry -------------------------------------------------------------

  private get zRail(): number {
    return -(this.layout.cardW / 2 + 0.22);
  }
  private get zAttn(): number {
    return this.zRail - 0.22 - this.layout.attnW / 2;
  }
  private get yFloor(): number {
    return -this.layout.cardH / 2;
  }
  private get yRail(): number {
    return this.yFloor - 0.28;
  }
  private xLayer(layer: number): number {
    return layer * this.layout.spacing;
  }
  private xMlp(layer: number): number {
    return this.xLayer(layer) + this.layout.spacing * 0.2;
  }
  private xAttn(layer: number): number {
    return this.xLayer(layer) - this.layout.spacing * 0.2;
  }
  private get xEmbed(): number {
    return -this.layout.spacing * 1.6;
  }
  private get xUnembed(): number {
    return this.xLayer(this.layout.layers - 1) + this.layout.spacing * 1.6;
  }

  private build(): void {
    const L = this.layout;
    const lines: number[] = [];
    const rect = (x: number, y0: number, y1: number, z0: number, z1: number, into = lines) => {
      into.push(x, y0, z0, x, y0, z1, x, y0, z1, x, y1, z1, x, y1, z1, x, y1, z0, x, y1, z0, x, y0, z0);
    };
    for (let i = 0; i < L.layers; i++) {
      rect(this.xMlp(i), this.yFloor, this.yFloor + L.cardH, -L.cardW / 2, L.cardW / 2);
      const a0 = this.zAttn - L.attnW / 2;
      rect(this.xAttn(i), this.yFloor, this.yFloor + L.attnH, a0, a0 + L.attnW);
    }
    const zOuter = this.zAttn - L.attnW / 2;
    rect(this.xEmbed, this.yFloor, this.yFloor + L.cardH, zOuter, L.cardW / 2);
    rect(this.xUnembed, this.yFloor, this.yFloor + L.cardH, zOuter, L.cardW / 2);
    // Vocabulary slabs read as ruled sheets.
    for (const x of [this.xEmbed, this.xUnembed]) {
      for (let k = 1; k < 12; k++) {
        const y = this.yFloor + (L.cardH * k) / 12;
        lines.push(x, y, zOuter, x, y, L.cardW / 2);
      }
    }
    this.outlines = new THREE.LineSegments(
      new THREE.BufferGeometry().setAttribute("position", new THREE.Float32BufferAttribute(lines, 3)),
      new THREE.LineBasicMaterial({ transparent: true, opacity: 0.5, depthWrite: false }),
    );
    this.scene.add(this.outlines);

    // Residual stream: one rail with a stem to each card.
    const rail: number[] = [this.xEmbed, this.yRail, this.zRail, this.xUnembed, this.yRail, this.zRail];
    for (let i = 0; i < L.layers; i++) {
      rail.push(this.xAttn(i), this.yRail, this.zRail, this.xAttn(i), this.yFloor, this.zAttn + L.attnW / 2);
      rail.push(this.xMlp(i), this.yRail, this.zRail, this.xMlp(i), this.yFloor, -L.cardW / 2);
    }
    rail.push(this.xEmbed, this.yRail, this.zRail, this.xEmbed, this.yFloor, this.zRail);
    rail.push(this.xUnembed, this.yRail, this.zRail, this.xUnembed, this.yFloor, this.zRail);
    this.rail = new THREE.LineSegments(
      new THREE.BufferGeometry().setAttribute("position", new THREE.Float32BufferAttribute(rail, 3)),
      new THREE.LineBasicMaterial({ transparent: true, opacity: 0.6, depthWrite: false }),
    );
    this.scene.add(this.rail);

    this.focusOutline = new THREE.LineSegments(
      new THREE.BufferGeometry().setAttribute("position", new THREE.Float32BufferAttribute(new Array(48).fill(0), 3)),
      new THREE.LineBasicMaterial({ transparent: true, opacity: 0.95, depthTest: false }),
    );
    this.focusOutline.visible = false;
    this.focusOutline.renderOrder = 5;
    this.scene.add(this.focusOutline);

    // Attention write strength: an ink wash on each attention card.
    const wash = new THREE.PlaneGeometry(L.attnW, L.attnH);
    wash.rotateY(Math.PI / 2);
    this.attnWash = new THREE.InstancedMesh(
      wash,
      new THREE.MeshBasicMaterial({ transparent: true, opacity: 1, depthWrite: false, side: THREE.DoubleSide }),
      L.layers,
    );
    const m = new THREE.Matrix4();
    for (let i = 0; i < L.layers; i++) {
      m.makeTranslation(this.xAttn(i), this.yFloor + L.attnH / 2, this.zAttn);
      this.attnWash.setMatrixAt(i, m);
      this.attnWash.setColorAt(i, new THREE.Color(0, 0, 0));
    }
    this.attnWash.visible = false;
    this.scene.add(this.attnWash);

    this.bead = new THREE.Mesh(new THREE.SphereGeometry(0.045, 16, 12), new THREE.MeshBasicMaterial({ transparent: true }));
    this.bead.visible = false;
    this.scene.add(this.bead);

    if (L.hasNeurons) this.buildPoints();
    this.buildLabels();
  }

  private neuronPosition(layer: number, unit: number, out: THREE.Vector3): THREE.Vector3 {
    const L = this.layout;
    const col = unit % L.gridW;
    const row = Math.floor(unit / L.gridW);
    return out.set(
      this.xMlp(layer),
      this.yFloor + L.cardH - ((row + 0.5) / L.gridH) * L.cardH,
      -L.cardW / 2 + ((col + 0.5) / L.gridW) * L.cardW,
    );
  }

  private buildPoints(): void {
    const L = this.layout;
    const count = L.layers * L.dMlp;
    const positions = new Float32Array(count * 3);
    const layerIndex = new Float32Array(count);
    const v = new THREE.Vector3();
    for (let layer = 0, k = 0; layer < L.layers; layer++) {
      for (let unit = 0; unit < L.dMlp; unit++, k++) {
        this.neuronPosition(layer, unit, v);
        positions[k * 3] = v.x;
        positions[k * 3 + 1] = v.y;
        positions[k * 3 + 2] = v.z;
        layerIndex[k] = layer;
      }
    }
    this.shown = new Float32Array(count);
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    geometry.setAttribute("aLayer", new THREE.BufferAttribute(layerIndex, 1));
    const value = new THREE.BufferAttribute(this.shown, 1);
    value.setUsage(THREE.DynamicDrawUsage);
    geometry.setAttribute("aValue", value);
    this.pointMaterial = new THREE.ShaderMaterial({
      vertexShader: POINT_VERTEX,
      fragmentShader: POINT_FRAGMENT,
      transparent: true,
      depthWrite: false,
      depthTest: false,
      uniforms: {
        uPos: { value: new THREE.Color() }, uPosHot: { value: new THREE.Color() },
        uNeg: { value: new THREE.Color() }, uNegHot: { value: new THREE.Color() },
        uCell: { value: L.cardW / L.gridW }, uViewport: { value: 1 }, uMinPx: { value: 2.2 },
        uFocus: { value: -1 }, uDim: { value: 0.1 },
      },
    });
    this.points = new THREE.Points(geometry, this.pointMaterial);
    this.points.frustumCulled = false;
    this.points.renderOrder = 2;
    this.scene.add(this.points);

    this.ringMaterial = new THREE.ShaderMaterial({
      vertexShader: RING_VERTEX, fragmentShader: RING_FRAGMENT, transparent: true, depthTest: false, depthWrite: false,
      uniforms: { uSize: { value: 17 * Math.min(window.devicePixelRatio, 2) }, uColor: { value: new THREE.Color() } },
    });
    this.rings = new THREE.Points(new THREE.BufferGeometry(), this.ringMaterial);
    this.rings.frustumCulled = false;
    this.rings.renderOrder = 6;
    this.scene.add(this.rings);
  }

  private makeLabel(className: string): HTMLDivElement {
    const el = document.createElement("div");
    el.className = className;
    Object.assign(el.style, { position: "absolute", left: "0", top: "0", whiteSpace: "nowrap", willChange: "transform" });
    this.overlay.appendChild(el);
    return el;
  }

  private buildLabels(): void {
    const L = this.layout;
    for (let i = 0; i < L.layers; i++) {
      const index = this.makeLabel("num text-[10px] text-ink-500");
      index.textContent = String(i);
      this.labels.push(index);
      this.lensLabels.push(this.makeLabel("font-serif text-[13px] text-ink-50"));
    }
    this.endLabels = [this.makeLabel("label"), this.makeLabel("label")];
    this.endLabels[0].textContent = "embed";
    this.endLabels[1].textContent = "unembed";
  }

  // ----- data -----------------------------------------------------------------

  /** Show one token's activations. `raw` is [layers * d_mlp]; `scales` is per layer. */
  setFrame(raw: Float32Array | null, scales: number[] | null, sweepMs: number): void {
    if (!this.points || !this.shown) return;
    const L = this.layout;
    if (!raw) {
      this.raw = this.target = null;
      this.shown.fill(0);
      (this.points.geometry.getAttribute("aValue") as THREE.BufferAttribute).needsUpdate = true;
      this.sweepFront = Infinity;
      this.bead.visible = false;
      this.dirty = true;
      return;
    }
    if (raw.length !== this.shown.length) return;
    const target = new Float32Array(raw.length);
    for (let layer = 0; layer < L.layers; layer++) {
      const start = layer * L.dMlp;
      const scale = scales?.[layer] ?? robustScale(raw, start, L.dMlp);
      const inverse = 1 / Math.max(scale, 1e-9);
      for (let k = start; k < start + L.dMlp; k++) target[k] = raw[k] * inverse;
    }
    this.raw = raw;
    this.target = target;
    if (sweepMs <= 0) {
      this.shown.set(target);
      (this.points.geometry.getAttribute("aValue") as THREE.BufferAttribute).needsUpdate = true;
      this.sweepFront = Infinity;
      this.bead.visible = false;
    } else {
      this.sweepStart = performance.now();
      this.sweepDuration = sweepMs;
      this.sweepFront = -1;
    }
    this.dirty = true;
  }

  /** Per-layer attention write strength in 0..1, or null to hide the wash. */
  setAttentionStrength(strength: number[] | null): void {
    if (!this.attnWash) return;
    this.hasAttnStrength = !!strength;
    this.attnWash.visible = this.hasAttnStrength && this.focus === null;
    if (strength) {
      const ink = new THREE.Color().setRGB(...this.p.strong, THREE.SRGBColorSpace);
      const paper = new THREE.Color().setRGB(...this.p.surface, THREE.SRGBColorSpace);
      const c = new THREE.Color();
      for (let i = 0; i < this.layout.layers; i++) {
        c.copy(paper).lerp(ink, 0.02 + (this.p.theme === "sumi" ? 0.13 : 0.22) * Math.min(1, Math.max(0, strength[i] ?? 0)));
        this.attnWash.setColorAt(i, c);
      }
      if (this.attnWash.instanceColor) this.attnWash.instanceColor.needsUpdate = true;
    }
    this.dirty = true;
  }

  setLayerLabels(labels: LayerLabel[] | null): void {
    this.layerLabelData = labels ?? [];
    this.lensLabels.forEach((el, i) => {
      const data = this.layerLabelData[i];
      el.textContent = data?.top ? visible(data.top) : "";
      el.dataset.strength = String(data?.strength ?? 0);
    });
    this.dirty = true;
  }

  setPinned(neurons: Array<{ layer: number; unit: number }>): void {
    if (!this.rings) return;
    const positions = new Float32Array(neurons.length * 3);
    const v = new THREE.Vector3();
    neurons.forEach((n, i) => {
      if (n.layer >= this.layout.layers || n.unit >= this.layout.dMlp) return;
      this.neuronPosition(n.layer, n.unit, v).toArray(positions, i * 3);
    });
    this.rings.geometry.dispose();
    this.rings.geometry = new THREE.BufferGeometry().setAttribute("position", new THREE.BufferAttribute(positions, 3));
    this.dirty = true;
  }

  applyTheme(): void {
    this.p = palette("ink-950");
    const color = (rgb: [number, number, number]) => new THREE.Color().setRGB(rgb[0], rgb[1], rgb[2], THREE.SRGBColorSpace);
    (this.outlines.material as THREE.LineBasicMaterial).color = color(this.p.muted);
    (this.rail.material as THREE.LineBasicMaterial).color = color(this.p.muted);
    (this.focusOutline.material as THREE.LineBasicMaterial).color = color(this.p.strong);
    (this.bead.material as THREE.MeshBasicMaterial).color = color(this.p.live);
    if (this.pointMaterial) {
      const d = this.p.diverging;
      const at = (i: number) => new THREE.Color().setRGB(d[i * 4] / 255, d[i * 4 + 1] / 255, d[i * 4 + 2] / 255, THREE.SRGBColorSpace);
      this.pointMaterial.uniforms.uPos.value = at(255 + 184);
      this.pointMaterial.uniforms.uPosHot.value = at(510);
      this.pointMaterial.uniforms.uNeg.value = at(255 - 184);
      this.pointMaterial.uniforms.uNegHot.value = at(0);
    }
    if (this.ringMaterial) this.ringMaterial.uniforms.uColor.value = color(this.p.strong);
    this.dirty = true;
  }

  // ----- camera ---------------------------------------------------------------

  private overviewPose(): { position: THREE.Vector3; target: THREE.Vector3 } {
    const L = this.layout;
    const zOuter = this.zAttn - L.attnW / 2;
    const low = new THREE.Vector3(this.xEmbed, this.yRail - 0.2, zOuter);
    const high = new THREE.Vector3(this.xUnembed, this.yFloor + L.cardH + 0.25, L.cardW / 2);
    const center = low.clone().add(high).multiplyScalar(0.5);
    const direction = new THREE.Vector3(-1, 0.42, 0.9).normalize();
    // Fit the bounding box: place the camera, measure the projected extent, and correct the distance.
    const probe = this.camera.clone();
    let distance = low.distanceTo(high);
    const corner = new THREE.Vector3();
    for (let pass = 0; pass < 4; pass++) {
      probe.position.copy(center).addScaledVector(direction, distance);
      probe.lookAt(center);
      probe.updateMatrixWorld();
      probe.updateProjectionMatrix();
      let extent = 0;
      for (let i = 0; i < 8; i++) {
        corner.set(i & 1 ? high.x : low.x, i & 2 ? high.y : low.y, i & 4 ? high.z : low.z).project(probe);
        extent = Math.max(extent, Math.abs(corner.x), Math.abs(corner.y) * 1.08);
      }
      distance *= extent / 0.95;
    }
    return { position: center.clone().addScaledVector(direction, distance), target: center };
  }

  private focusPose(layer: number): { position: THREE.Vector3; target: THREE.Vector3 } {
    const L = this.layout;
    const target = new THREE.Vector3(this.xMlp(layer), this.yFloor + L.cardH / 2, 0);
    const aspect = this.camera.aspect || 1.6;
    const half = Math.tan((this.camera.fov * Math.PI) / 360);
    const distance = Math.max(L.cardH / 2 / half, L.cardW / 2 / (half * aspect)) * 1.5;
    const direction = new THREE.Vector3(-1, 0.1, 0.22).normalize();
    return { position: target.clone().addScaledVector(direction, distance), target };
  }

  private fly(pose: { position: THREE.Vector3; target: THREE.Vector3 }, animate: boolean): void {
    if (!animate) {
      this.camera.position.copy(pose.position);
      this.controls.target.copy(pose.target);
      this.controls.update();
      this.flight = null;
    } else {
      this.flight = {
        from: this.camera.position.clone(), to: pose.position, targetFrom: this.controls.target.clone(),
        targetTo: pose.target, start: performance.now(), duration: 900,
      };
    }
    this.dirty = true;
  }

  resetView(animate = true): void {
    this.userMoved = false;
    this.fly(this.overviewPose(), animate);
  }

  setFocus(layer: number | null, animate = true): void {
    if (layer === this.focus) return;
    this.focus = layer;
    const L = this.layout;
    if (this.pointMaterial) this.pointMaterial.uniforms.uFocus.value = layer ?? -1;
    this.userMoved = false;
    if (this.attnWash) this.attnWash.visible = this.hasAttnStrength && layer === null;
    (this.outlines.material as THREE.LineBasicMaterial).opacity = layer === null ? 0.5 : 0.14;
    (this.rail.material as THREE.LineBasicMaterial).opacity = layer === null ? 0.6 : 0.2;
    if (layer === null || layer >= L.layers) {
      this.focusOutline.visible = false;
      this.fly(this.overviewPose(), animate);
      return;
    }
    const x = this.xMlp(layer);
    const y0 = this.yFloor, y1 = this.yFloor + L.cardH, z0 = -L.cardW / 2, z1 = L.cardW / 2;
    const a0 = this.zAttn - L.attnW / 2, a1 = a0 + L.attnW, xa = this.xAttn(layer), ya = this.yFloor + L.attnH;
    const position = this.focusOutline.geometry.getAttribute("position") as THREE.BufferAttribute;
    position.set([
      x, y0, z0, x, y0, z1, x, y0, z1, x, y1, z1, x, y1, z1, x, y1, z0, x, y1, z0, x, y0, z0,
      xa, y0, a0, xa, y0, a1, xa, y0, a1, xa, ya, a1, xa, ya, a1, xa, ya, a0, xa, ya, a0, xa, y0, a0,
    ]);
    position.needsUpdate = true;
    this.focusOutline.visible = true;
    this.fly(this.focusPose(layer), animate);
  }

  // ----- picking --------------------------------------------------------------

  private pick(clientX: number, clientY: number): Hover | null {
    const L = this.layout;
    const bounds = this.renderer.domElement.getBoundingClientRect();
    const ndc = new THREE.Vector2(((clientX - bounds.left) / bounds.width) * 2 - 1, -((clientY - bounds.top) / bounds.height) * 2 + 1);
    this.raycaster.setFromCamera(ndc, this.camera);
    const { origin, direction } = this.raycaster.ray;
    if (Math.abs(direction.x) < 1e-6) return null;
    const hitAt = (layer: number) => {
      const t = (this.xMlp(layer) - origin.x) / direction.x;
      if (t <= 0) return null;
      const y = origin.y + direction.y * t;
      const z = origin.z + direction.z * t;
      if (y < this.yFloor || y > this.yFloor + L.cardH || z < -L.cardW / 2 || z > L.cardW / 2) return null;
      return { t, y, z };
    };
    let layer = -1;
    let hit: { t: number; y: number; z: number } | null = null;
    if (this.focus !== null) {
      hit = hitAt(this.focus);
      layer = this.focus;
    }
    if (!hit) {
      for (let i = 0; i < L.layers; i++) {
        const candidate = hitAt(i);
        if (candidate && (!hit || candidate.t < hit.t)) {
          hit = candidate;
          layer = i;
        }
      }
    }
    if (!hit) return null;
    let unit: number | null = null;
    let value: number | null = null;
    if (L.hasNeurons) {
      const col = Math.min(L.gridW - 1, Math.floor(((hit.z + L.cardW / 2) / L.cardW) * L.gridW));
      const row = Math.min(L.gridH - 1, Math.floor(((this.yFloor + L.cardH - hit.y) / L.cardH) * L.gridH));
      const candidate = row * L.gridW + col;
      if (candidate < L.dMlp) {
        unit = candidate;
        value = this.raw ? this.raw[layer * L.dMlp + candidate] : null;
      }
    }
    return { layer, unit, value, x: clientX - bounds.left, y: clientY - bounds.top };
  }

  private onPointerMove = (event: PointerEvent) => {
    if (this.pointerDown) return;
    this.callbacks.onHover(this.pick(event.clientX, event.clientY));
  };
  private onPointerLeave = () => this.callbacks.onHover(null);
  private onPointerDown = (event: PointerEvent) => {
    this.pointerDown = { x: event.clientX, y: event.clientY };
    this.callbacks.onHover(null);
  };
  private onPointerUp = (event: PointerEvent) => {
    const down = this.pointerDown;
    this.pointerDown = null;
    if (!down || Math.hypot(event.clientX - down.x, event.clientY - down.y) > 4) return;
    const hit = this.pick(event.clientX, event.clientY);
    if (!hit) return;
    if (this.focus === hit.layer && hit.unit !== null) this.callbacks.onPickNeuron(hit.layer, hit.unit);
    else this.callbacks.onPickLayer(hit.layer);
  };

  // ----- frame loop -----------------------------------------------------------

  private resize(): void {
    const width = this.container.clientWidth;
    const height = this.container.clientHeight;
    if (!width || !height) return;
    this.renderer.setSize(width, height, false);
    this.renderer.domElement.style.width = `${width}px`;
    this.renderer.domElement.style.height = `${height}px`;
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    if (this.pointMaterial) {
      // Pixels per world unit at distance 1, in drawing-buffer pixels.
      this.pointMaterial.uniforms.uViewport.value = (height * this.renderer.getPixelRatio()) / (2 * Math.tan((this.camera.fov * Math.PI) / 360));
      this.pointMaterial.uniforms.uMinPx.value = 1.9 * this.renderer.getPixelRatio();
    }
    this.dirty = true;
  }

  private advanceSweep(now: number): void {
    if (!this.target || !this.shown || !this.points || this.sweepFront === Infinity) return;
    const L = this.layout;
    const progress = (now - this.sweepStart) / this.sweepDuration;
    const front = Math.min(L.layers - 1, Math.floor(progress * L.layers));
    if (front > this.sweepFront) {
      const from = (this.sweepFront + 1) * L.dMlp;
      const to = (front + 1) * L.dMlp;
      this.shown.set(this.target.subarray(from, to), from);
      (this.points.geometry.getAttribute("aValue") as THREE.BufferAttribute).needsUpdate = true;
      this.sweepFront = front;
    }
    this.bead.visible = progress < 1;
    this.bead.position.set(this.xEmbed + (this.xUnembed - this.xEmbed) * Math.min(1, progress), this.yRail, this.zRail);
    if (progress >= 1) this.sweepFront = Infinity;
    this.dirty = true;
  }

  private placeLabels(): void {
    const L = this.layout;
    const width = this.container.clientWidth;
    const height = this.container.clientHeight;
    const v = new THREE.Vector3();
    const project = (x: number, y: number, z: number) => {
      v.set(x, y, z).project(this.camera);
      return { x: (v.x * 0.5 + 0.5) * width, y: (-v.y * 0.5 + 0.5) * height, visible: v.z > -1 && v.z < 1 };
    };
    const a = project(this.xLayer(0), this.yRail, this.zRail);
    const b = project(this.xLayer(Math.min(1, L.layers - 1)), this.yRail, this.zRail);
    const gap = Math.hypot(a.x - b.x, a.y - b.y) || 1;
    const every = Math.max(1, Math.ceil(26 / gap));
    const lensEvery = Math.max(1, Math.ceil(96 / gap));
    for (let i = 0; i < L.layers; i++) {
      const under = project(this.xLayer(i), this.yRail - 0.16, this.zRail);
      const index = this.labels[i];
      const showIndex = under.visible && (i % every === 0 || i === this.focus);
      index.style.opacity = showIndex ? (i === this.focus ? "1" : "0.75") : "0";
      if (showIndex) index.style.transform = `translate(${under.x.toFixed(1)}px, ${under.y.toFixed(1)}px) translate(-50%, 0)`;

      const lens = this.lensLabels[i];
      const above = project(this.xMlp(i), this.yFloor + L.cardH + 0.12, 0);
      const data = this.layerLabelData[i];
      const showLens = !!data?.top && above.visible && (this.focus === null ? i % lensEvery === lensEvery - 1 || i === L.layers - 1 : i === this.focus);
      lens.style.opacity = showLens ? String(0.28 + 0.72 * Math.min(1, data!.strength)) : "0";
      if (showLens) lens.style.transform = `translate(${above.x.toFixed(1)}px, ${above.y.toFixed(1)}px) translate(-50%, -100%)`;
    }
    const ends = [project(this.xEmbed, this.yFloor + L.cardH + 0.12, this.zRail), project(this.xUnembed, this.yFloor + L.cardH + 0.12, this.zRail)];
    this.endLabels.forEach((el, i) => {
      el.style.opacity = ends[i].visible && this.focus === null ? "1" : "0";
      el.style.transform = `translate(${ends[i].x.toFixed(1)}px, ${ends[i].y.toFixed(1)}px) translate(-50%, -100%)`;
    });
  }

  private tick = () => {
    if (this.disposed) return;
    this.frameHandle = requestAnimationFrame(this.tick);
    const now = performance.now();
    if (this.flight) {
      const t = ease((now - this.flight.start) / this.flight.duration);
      this.camera.position.lerpVectors(this.flight.from, this.flight.to, t);
      this.controls.target.lerpVectors(this.flight.targetFrom, this.flight.targetTo, t);
      if (t >= 1) this.flight = null;
      this.dirty = true;
    }
    this.advanceSweep(now);
    this.controls.update();
    if (!this.dirty) return;
    this.dirty = false;
    this.renderer.render(this.scene, this.camera);
    this.placeLabels();
  };

  dispose(): void {
    this.disposed = true;
    cancelAnimationFrame(this.frameHandle);
    this.resizeObserver.disconnect();
    const dom = this.renderer.domElement;
    dom.removeEventListener("pointermove", this.onPointerMove);
    dom.removeEventListener("pointerleave", this.onPointerLeave);
    dom.removeEventListener("pointerdown", this.onPointerDown);
    dom.removeEventListener("pointerup", this.onPointerUp);
    this.controls.dispose();
    this.scene.traverse((object) => {
      const mesh = object as THREE.Mesh;
      mesh.geometry?.dispose?.();
      const material = mesh.material as THREE.Material | THREE.Material[] | undefined;
      if (Array.isArray(material)) material.forEach((mat) => mat.dispose());
      else material?.dispose?.();
    });
    this.renderer.dispose();
    this.renderer.forceContextLoss();
    dom.remove();
    this.overlay.remove();
  }
}

/** Approximate 99.5th percentile of |x| over a slice, from a strided sample. */
export function robustScale(values: Float32Array, start: number, count: number): number {
  const stride = Math.max(1, Math.floor(count / 2048));
  const sample: number[] = [];
  for (let k = start; k < start + count; k += stride) sample.push(Math.abs(values[k]));
  sample.sort((x, y) => x - y);
  return Math.max(sample[Math.floor(sample.length * 0.995)] ?? 0, 1e-6);
}

/** Make whitespace in a token visible. */
export function visible(text: string): string {
  return text.replace(/\n/g, "↵").replace(/\t/g, "→").replace(/^ /, "·").replace(/ $/, "·");
}
