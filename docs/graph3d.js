// The live object: six brain networks as a spring-coupled constellation, built from group-mean connectivity.
// Distance between two networks = S / z (z: group-mean Fisher-z connectivity of the network pair), so stronger
// coupling pulls networks closer. Every parcel dot belongs to one cluster. Nothing here is random.
import * as THREE from 'three';
import { OrbitControls } from './vendor/OrbitControls.js';

export const NET_IDS = ['FPN', 'DMN', 'SAL', 'DAN', 'Motor', 'Visual'];
const S = 1.0;          // distance = S / z
const CLOUD = 0.25;     // cluster radius = CLOUD * S / z_within
const W0 = 0.2;         // ambient angular speed in rad/s (one turntable revolution in about 31 s)
const SPIN = [2, -1, 1, -2, 1, -1];      // parcel-cloud spin, integer multiples of W
const DT = 0.02, SUB = 3, K = 8, REP = 0.5, GRAV = 0.02, DAMP = 5;
const ZMIN = 0.15;

// ---------------------------------------------------------------- colour helpers
function cssRGB(name, fallback = '#ffffff') {
  const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim() || fallback;
  const o = { r: 1, g: 1, b: 1 };
  new THREE.Color(v).getRGB(o, THREE.SRGBColorSpace);
  return [o.r, o.g, o.b];
}
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const mix3 = (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];

// diverging ramp with a dark midpoint, for signed effect sizes on a dark slide (negative blue, positive red)
export function divRamp() {
  const neg = cssRGB('--neg', '#4C8DFF'), pos = cssRGB('--pos', '#FF6477');
  const base = [0.2, 0.24, 0.34];
  return (d, dmax = 0.35) => { const t = clamp(d / dmax, -1, 1); return mix3(base, t < 0 ? neg : pos, Math.pow(Math.abs(t), 0.8)); };
}

// ---------------------------------------------------------------- connectivity state -> numbers used by the picture
// group: 'high' | 'low'; load in [0,1] (0 = 0-back, 1 = 2-back); amp >= 1 scales deviations from the mean of the four cells
export function zState(data, group, load, amp) {
  const pk = data.pairs.map(([a, b]) => a + '_' + b);
  const val = (g, c, kind, key) => data.z[g][c][kind][key].m;
  const one = (kind, key) => {
    const bar = (val('high', '0bk', kind, key) + val('high', '2bk', kind, key) + val('low', '0bk', kind, key) + val('low', '2bk', kind, key)) / 4;
    const cell = (1 - load) * val(group, '0bk', kind, key) + load * val(group, '2bk', kind, key);
    return Math.max(ZMIN, bar + amp * (cell - bar));
  };
  return { zw: NET_IDS.map((n) => one('within', n)), zb: pk.map((k) => one('between', k)) };
}

function fib(n) {
  if (n === 2) return [[1, 0, 0], [-1, 0, 0]];
  const out = [], ga = Math.PI * (3 - Math.sqrt(5));
  for (let i = 0; i < n; i++) {
    const y = 1 - (2 * i + 1) / n, r = Math.sqrt(1 - y * y), th = ga * i + 0.6;
    out.push([Math.cos(th) * r, y, Math.sin(th) * r]);
  }
  return out;
}
function rot(v, a, th) {            // Rodrigues rotation of v about unit axis a
  const c = Math.cos(th), s = Math.sin(th), d = a[0] * v[0] + a[1] * v[1] + a[2] * v[2];
  const cx = [a[1] * v[2] - a[2] * v[1], a[2] * v[0] - a[0] * v[2], a[0] * v[1] - a[1] * v[0]];
  return [v[0] * c + cx[0] * s + a[0] * d * (1 - c), v[1] * c + cx[1] * s + a[1] * d * (1 - c), v[2] * c + cx[2] * s + a[2] * d * (1 - c)];
}

// ---------------------------------------------------------------- shaders
const PARCEL_VS = `
attribute vec3 aColor; attribute float aSize; attribute float aAlpha; attribute float aRing;
uniform float uPR; uniform float uD0;
varying vec3 vC; varying float vA; varying float vRing;
void main(){
  vec4 mv = modelViewMatrix * vec4(position,1.0);
  gl_Position = projectionMatrix * mv;
  gl_PointSize = aSize * uPR * uD0 / max(0.5, -mv.z);
  vC = aColor; vA = aAlpha; vRing = aRing;
}`;
const PARCEL_FS = `
uniform float uHollow; uniform float uAlpha; uniform vec3 uRingCol;
varying vec3 vC; varying float vA; varying float vRing;
void main(){
  vec2 p = gl_PointCoord*2.0-1.0; float r = length(p);
  if(r>1.0) discard;
  float R = 0.5 + 0.16*vRing;
  float disc = smoothstep(R,R-0.08,r);
  float band = smoothstep(0.50,0.45,r)*smoothstep(0.30,0.36,r);
  float body = mix(disc, band, uHollow);
  float glow = pow(max(0.0,1.0-r),2.5)*0.55*(1.0-0.55*uHollow);
  float outer = vRing*smoothstep(1.0,0.93,r)*smoothstep(0.74,0.82,r);
  vec3 rgb = vC*(body+glow)*vA*uAlpha + uRingCol*outer*0.55*uAlpha;
  gl_FragColor = vec4(rgb,1.0);
}`;
const HUB_FS = `
uniform float uHollow; uniform float uAlpha;
varying vec3 vC; varying float vA; varying float vRing;
void main(){
  vec2 p = gl_PointCoord*2.0-1.0; float r = length(p);
  if(r>1.0) discard;
  float g = pow(max(0.0,1.0-r),2.2);
  float core = smoothstep(0.26,0.12,r);
  float ring = smoothstep(0.60,0.54,r)*smoothstep(0.36,0.42,r);
  float v = mix(g*0.75+core, ring*0.9+g*0.22, uHollow);
  gl_FragColor = vec4(vC*v*vA*uAlpha,1.0);
}`;
const EDGE_VS = `
varying float vT; varying vec3 vN;
void main(){ vT = uv.y; vN = normalize(normalMatrix*normal); gl_Position = projectionMatrix*modelViewMatrix*vec4(position,1.0); }`;
const EDGE_FS = `
uniform vec3 uA; uniform vec3 uB; uniform float uI; uniform float uPow; uniform float uAlpha;
varying float vT; varying vec3 vN;
void main(){ float rim = pow(abs(vN.z), uPow); gl_FragColor = vec4(mix(uA,uB,vT)*rim*uI*uAlpha, 1.0); }`;

const SHELL_FS = `
uniform vec3 uC; uniform float uI; uniform float uAlpha;
varying float vT; varying vec3 vN;
void main(){ float rim = pow(1.0-abs(vN.z), 2.2); gl_FragColor = vec4(uC*rim*uI*uAlpha, 1.0); }`;

const addMat = (extra) => new THREE.ShaderMaterial(Object.assign({
  transparent: true, depthTest: false, depthWrite: false, blending: THREE.AdditiveBlending,
}, extra));

// ---------------------------------------------------------------- one constellation (one group)
class Constellation {
  constructor(data, netCol, prefs) {
    this.data = data; this.col = netCol; this.pr = prefs;
    this.nets = data.networks;
    this.pairIdx = data.pairs.map(([a, b]) => [NET_IDS.indexOf(a), NET_IDS.indexOf(b)]);
    this.P = new Float32Array(18); this.V = new Float32Array(18); this.F = new Float32Array(18);
    this.rest = new Float32Array(this.pairIdx.length).fill(2);
    this.zw = new Float32Array(6).fill(0.5); this.zb = new Float32Array(this.pairIdx.length).fill(0.5);
    this.cloudR = new Float32Array(6).fill(0.5);
    this.pin = null;
    this.alpha = 1; this.hollow = 0; this.visible = true;
    this.hover = null;
    // initial layout: FPN and DMN at the two ends of the x axis, the others on a ring around it (display only)
    const init = [[-1.17, 0, 0], [1.17, 0, 0], [0.1, 1.25, 1.25], [-0.15, -1.25, 1.25], [0.1, -1.25, -1.25], [-0.1, 1.25, -1.25]];
    init.forEach((p, i) => this.P.set(p, i * 3));
    this.T = Float32Array.from(this.P);          // template orientation: used only to turn the whole layout back rigidly after a drag

    this.group = new THREE.Group();
    // parcels
    this.parcels = [];
    this.nets.forEach((net, ni) => {
      const units = fib(net.parcels.length);
      net.parcels.forEach((p, k) => this.parcels.push({ net: ni, unit: units[k], id: p.id, label: p.label, roi: p.roi }));
    });
    const np = this.parcels.length;
    this.parcelPos = new Float32Array(np * 3);
    const pg = new THREE.BufferGeometry();
    pg.setAttribute('position', new THREE.BufferAttribute(this.parcelPos, 3));
    this.aColor = new Float32Array(np * 3); this.aSize = new Float32Array(np); this.aAlpha = new Float32Array(np); this.aRing = new Float32Array(np);
    pg.setAttribute('aColor', new THREE.BufferAttribute(this.aColor, 3));
    pg.setAttribute('aSize', new THREE.BufferAttribute(this.aSize, 1));
    pg.setAttribute('aAlpha', new THREE.BufferAttribute(this.aAlpha, 1));
    pg.setAttribute('aRing', new THREE.BufferAttribute(this.aRing, 1));
    this.parcelMat = addMat({
      uniforms: { uPR: prefs.pr, uD0: { value: 7.4 }, uHollow: { value: 0 }, uAlpha: { value: 1 }, uRingCol: { value: new THREE.Vector3(...prefs.ringCol) } },
      vertexShader: PARCEL_VS, fragmentShader: PARCEL_FS,
    });
    this.parcelPts = new THREE.Points(pg, this.parcelMat); this.parcelPts.frustumCulled = false; this.parcelPts.renderOrder = 3;
    this.group.add(this.parcelPts);
    // hubs
    this.hubPos = new Float32Array(18);
    const hg = new THREE.BufferGeometry();
    hg.setAttribute('position', new THREE.BufferAttribute(this.hubPos, 3));
    this.hColor = new Float32Array(18); this.hSize = new Float32Array(6).fill(34); this.hAlpha = new Float32Array(6).fill(1); this.hRing = new Float32Array(6);
    NET_IDS.forEach((id, i) => this.hColor.set(netCol[id], i * 3));
    hg.setAttribute('aColor', new THREE.BufferAttribute(this.hColor, 3));
    hg.setAttribute('aSize', new THREE.BufferAttribute(this.hSize, 1));
    hg.setAttribute('aAlpha', new THREE.BufferAttribute(this.hAlpha, 1));
    hg.setAttribute('aRing', new THREE.BufferAttribute(this.hRing, 1));
    this.hubMat = addMat({ uniforms: { uPR: prefs.pr, uD0: { value: 7.4 }, uHollow: { value: 0 }, uAlpha: { value: 1 } }, vertexShader: PARCEL_VS, fragmentShader: HUB_FS });
    this.hubPts = new THREE.Points(hg, this.hubMat); this.hubPts.frustumCulled = false; this.hubPts.renderOrder = 2;
    this.group.add(this.hubPts);
    // intra-network meshes: every parcel pair inside one network, brightness follows the network's within-connectivity
    this.inPairs = [];
    this.nets.forEach((net, ni) => { const idx = this.parcels.map((p, i) => (p.net === ni ? i : -1)).filter((i) => i >= 0);
      for (let a = 0; a < idx.length; a++) for (let b = a + 1; b < idx.length; b++) this.inPairs.push([idx[a], idx[b], ni]); });
    this.linePos = new Float32Array(this.inPairs.length * 6); this.lineCol = new Float32Array(this.inPairs.length * 6);
    const lg = new THREE.BufferGeometry();
    lg.setAttribute('position', new THREE.BufferAttribute(this.linePos, 3));
    lg.setAttribute('color', new THREE.BufferAttribute(this.lineCol, 3));
    this.lineMat = new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, depthTest: false, depthWrite: false, blending: THREE.AdditiveBlending });
    this.lines = new THREE.LineSegments(lg, this.lineMat); this.lines.frustumCulled = false; this.lines.renderOrder = 1;
    this.group.add(this.lines);
    // between-network ribbons
    const cyl = new THREE.CylinderGeometry(1, 1, 1, 12, 1, true);
    this.ribbons = this.pairIdx.map(([a, b]) => {
      const mk = (pow, inten) => addMat({ uniforms: { uA: { value: new THREE.Vector3(...netCol[NET_IDS[a]]) }, uB: { value: new THREE.Vector3(...netCol[NET_IDS[b]]) }, uI: { value: inten }, uPow: { value: pow }, uAlpha: { value: 1 } }, vertexShader: EDGE_VS, fragmentShader: EDGE_FS, side: THREE.DoubleSide });
      const core = new THREE.Mesh(cyl, mk(1.6, 0.8)), glow = new THREE.Mesh(cyl, mk(2.6, 0.13));
      core.renderOrder = glow.renderOrder = 1; core.frustumCulled = glow.frustumCulled = false;
      this.group.add(glow); this.group.add(core);
      return { core, glow, a, b, w: 0.03 };
    });
    // a faint glass shell round each cluster, sized by the cluster radius, to give the networks volume
    const sph = new THREE.SphereGeometry(1, 36, 22);
    this.shells = NET_IDS.map((id) => {
      const m = new THREE.Mesh(sph, addMat({ uniforms: { uC: { value: new THREE.Vector3(...netCol[id]) }, uI: { value: 0.55 }, uAlpha: { value: 1 } }, vertexShader: EDGE_VS, fragmentShader: SHELL_FS }));
      m.renderOrder = 0; m.frustumCulled = false; this.group.add(m); return m;
    });
    this.spinAxes = NET_IDS.map((_, i) => { const a = [Math.sin(1 + i * 1.7), Math.cos(2 + i * 0.9), Math.sin(3 + i * 2.3)]; const l = Math.hypot(...a); return a.map((x) => x / l); });
    this.setLens('net', 0, null);
    this.updateGeometry(0);
  }

  setZ(zw, zb) {
    for (let i = 0; i < 6; i++) { this.zw[i] = zw[i]; this.cloudR[i] = CLOUD * S / zw[i]; }
    for (let k = 0; k < this.zb.length; k++) { this.zb[k] = zb[k]; this.rest[k] = S / zb[k]; }
  }

  step(n = SUB) {
    const P = this.P, V = this.V, F = this.F, pairs = this.pairIdx;
    for (let s = 0; s < n; s++) {
      F.fill(0);
      for (let k = 0; k < pairs.length; k++) {
        const [i, j] = pairs[k];
        const dx = P[j * 3] - P[i * 3], dy = P[j * 3 + 1] - P[i * 3 + 1], dz = P[j * 3 + 2] - P[i * 3 + 2];
        const d = Math.hypot(dx, dy, dz) || 1e-4, f = K * (d - this.rest[k]) / d;
        F[i * 3] += f * dx; F[i * 3 + 1] += f * dy; F[i * 3 + 2] += f * dz;
        F[j * 3] -= f * dx; F[j * 3 + 1] -= f * dy; F[j * 3 + 2] -= f * dz;
      }
      for (let i = 0; i < 6; i++) for (let j = i + 1; j < 6; j++) {
        const dx = P[j * 3] - P[i * 3], dy = P[j * 3 + 1] - P[i * 3 + 1], dz = P[j * 3 + 2] - P[i * 3 + 2];
        const d2 = dx * dx + dy * dy + dz * dz + 0.04, f = REP / (d2 * Math.sqrt(d2));
        F[i * 3] -= f * dx; F[i * 3 + 1] -= f * dy; F[i * 3 + 2] -= f * dz;
        F[j * 3] += f * dx; F[j * 3 + 1] += f * dy; F[j * 3 + 2] += f * dz;
      }
      const damp = Math.exp(-DAMP * DT);
      for (let i = 0; i < 6; i++) {
        if (this.pin && this.pin.i === i) { P[i * 3] = this.pin.p[0]; P[i * 3 + 1] = this.pin.p[1]; P[i * 3 + 2] = this.pin.p[2]; V[i * 3] = V[i * 3 + 1] = V[i * 3 + 2] = 0; continue; }
        for (let c = 0; c < 3; c++) {
          const o = i * 3 + c;
          V[o] = (V[o] + (F[o] - GRAV * P[o]) * DT) * damp; P[o] += V[o] * DT;
        }
      }
      if (!this.pin) this.rigid();
    }
  }
  // Rigid corrections only (they never change a distance): recentre, and turn the whole layout back towards its template orientation.
  rigid() {
    const P = this.P, V = this.V, T = this.T;
    let cx = 0, cy = 0, cz = 0; for (let i = 0; i < 6; i++) { cx += P[i * 3]; cy += P[i * 3 + 1]; cz += P[i * 3 + 2]; }
    cx /= 6; cy /= 6; cz /= 6;
    for (let i = 0; i < 6; i++) { P[i * 3] -= 0.12 * cx; P[i * 3 + 1] -= 0.12 * cy; P[i * 3 + 2] -= 0.12 * cz; }
    let tx = 0, ty = 0, tz = 0, nrm = 0;
    for (let i = 0; i < 6; i++) {
      const px = P[i * 3], py = P[i * 3 + 1], pz = P[i * 3 + 2], qx = T[i * 3], qy = T[i * 3 + 1], qz = T[i * 3 + 2];
      tx += py * qz - pz * qy; ty += pz * qx - px * qz; tz += px * qy - py * qx; nrm += Math.hypot(px, py, pz) * Math.hypot(qx, qy, qz);
    }
    const tn = Math.hypot(tx, ty, tz); if (tn < 1e-6) return;
    const ang = 0.1 * tn / (nrm || 1), ax = [tx / tn, ty / tn, tz / tn];
    for (let i = 0; i < 6; i++) { const a = rot([P[i * 3], P[i * 3 + 1], P[i * 3 + 2]], ax, ang), b = rot([V[i * 3], V[i * 3 + 1], V[i * 3 + 2]], ax, ang); P.set(a, i * 3); V.set(b, i * 3); }
  }
  settle(maxIter = 6000) {
    for (let it = 0; it < maxIter; it++) {
      this.step(1);
      if (it > 60 && it % 20 === 0) { let m = 0; for (let i = 0; i < 18; i++) m = Math.max(m, Math.abs(this.V[i])); if (m < 2e-6) break; }
    }
  }

  // lens: 'net' colours by network; 'act' colours working-memory parcels by the paper's group effect size at this load
  setLens(lens, load, ramp) {
    this.lens = lens; this.load = load; this.ramp = ramp;
    const rois = this.data.rois ? Object.fromEntries(this.data.rois.map((r) => [r.id, r])) : {};
    const mute = this.pr.muteCol;
    this.parcels.forEach((p, i) => {
      const netc = this.col[NET_IDS[p.net]];
      let c = netc, a = 1, size = p.roi ? 11 : 8.5;
      if (lens === 'act') {
        if (p.roi) { const r = rois[p.roi], d = r.d0 * (1 - load) + r.d2 * load; c = ramp(d); a = 1; size = 25; p.d = d; }
        else { c = mute; a = 0.3; size = 6; p.d = null; }
      }
      this.aColor.set(c, i * 3); this.aAlpha[i] = a; this.aSize[i] = size; this.aRing[i] = p.roi ? 1 : 0; p.size0 = size;
    });
    const g = this.parcelPts.geometry;
    g.attributes.aColor.needsUpdate = g.attributes.aAlpha.needsUpdate = g.attributes.aSize.needsUpdate = g.attributes.aRing.needsUpdate = true;
  }

  // positions from the layout, the cloud sizes and the ambient spin at time t (a pure function of t)
  updateGeometry(t) {
    const P = this.P, W = this.pr.W;
    for (let i = 0; i < 6; i++) this.hubPos.set([P[i * 3], P[i * 3 + 1], P[i * 3 + 2]], i * 3);
    this.parcels.forEach((p, i) => {
      const th = W * SPIN[p.net] * t, v = rot(p.unit, this.spinAxes[p.net], th), r = this.cloudR[p.net];
      this.parcelPos[i * 3] = P[p.net * 3] + v[0] * r; this.parcelPos[i * 3 + 1] = P[p.net * 3 + 1] + v[1] * r; this.parcelPos[i * 3 + 2] = P[p.net * 3 + 2] + v[2] * r;
    });
    // intra-network lines
    const hov = this.hover;
    this.inPairs.forEach(([a, b, ni], k) => {
      this.linePos.set(this.parcelPos.subarray(a * 3, a * 3 + 3), k * 6); this.linePos.set(this.parcelPos.subarray(b * 3, b * 3 + 3), k * 6 + 3);
      const c = this.col[NET_IDS[ni]], br = (0.07 + 0.2 * clamp((this.zw[ni] - 0.4) / 0.6, 0, 1)) * (hov && hov.kind === 'hub' && hov.i === ni ? 2.2 : 1);
      for (let h = 0; h < 2; h++) { this.lineCol[k * 6 + h * 3] = c[0] * br; this.lineCol[k * 6 + h * 3 + 1] = c[1] * br; this.lineCol[k * 6 + h * 3 + 2] = c[2] * br; }
    });
    this.lines.geometry.attributes.position.needsUpdate = this.lines.geometry.attributes.color.needsUpdate = true;
    // ribbons
    const up = new THREE.Vector3(0, 1, 0), A = new THREE.Vector3(), B = new THREE.Vector3(), dir = new THREE.Vector3();
    this.ribbons.forEach((r, k) => {
      A.set(P[r.a * 3], P[r.a * 3 + 1], P[r.a * 3 + 2]); B.set(P[r.b * 3], P[r.b * 3 + 1], P[r.b * 3 + 2]);
      dir.subVectors(B, A); const len = dir.length() || 1e-3; dir.multiplyScalar(1 / len);
      const w = 0.034 * this.zb[k] * (this.ghostThin ? 0.6 : 1);       // ribbon radius is proportional to connectivity
      const q = new THREE.Quaternion().setFromUnitVectors(up, dir), mid = A.clone().add(B).multiplyScalar(0.5);
      let f = 1; if (hov) f = (hov.kind === 'edge' && hov.k === k) || (hov.kind === 'hub' && (r.a === hov.i || r.b === hov.i)) ? 1.8 : 0.55;
      for (const [m, s, base] of [[r.core, 1, 1], [r.glow, 3.2, 1]]) {
        m.position.copy(mid); m.quaternion.copy(q); m.scale.set(w * s, len, w * s);
        m.material.uniforms.uAlpha.value = this.alpha * f * base * (this.lens === 'act' ? 0.6 : 1);
      }
      r.w = w;
    });
    this.shells.forEach((m, i) => {
      m.position.set(P[i * 3], P[i * 3 + 1], P[i * 3 + 2]); const r = Math.max(0.28, this.cloudR[i] * 1.2); m.scale.set(r, r, r);
      m.material.uniforms.uAlpha.value = this.alpha * (this.hollow ? 0.5 : 1) * (this.lens === 'act' ? 0.6 : 1); m.material.uniforms.uI.value = hov && hov.kind === 'hub' && hov.i === i ? 1.2 : 0.42;
    });
    for (let i = 0; i < 6; i++) { this.hSize[i] = 30 + 2.6 * this.nets[i].parcels.length; this.hAlpha[i] = (hov && hov.kind === 'hub' && hov.i === i) ? 1.5 : 1; }
    const hg = this.hubPts.geometry; hg.attributes.position.needsUpdate = hg.attributes.aSize.needsUpdate = hg.attributes.aAlpha.needsUpdate = true;
    const pg = this.parcelPts.geometry; pg.attributes.position.needsUpdate = true;
    if (this._hp !== this.hover) {
      this._hp = this.hover;
      this.parcels.forEach((p, i) => { this.aSize[i] = p.size0 * (hov && hov.kind === 'parcel' && hov.i === i ? 1.6 : 1); });
      pg.attributes.aSize.needsUpdate = true;
    }
  }

  style({ visible, alpha, hollow }) {
    this.visible = visible; this.alpha = alpha; this.hollow = hollow; this.ghostThin = hollow > 0;
    this.group.visible = visible;
    this.parcelMat.uniforms.uHollow.value = hollow; this.hubMat.uniforms.uHollow.value = hollow;
    this.parcelMat.uniforms.uAlpha.value = alpha; this.hubMat.uniforms.uAlpha.value = alpha;
    this.lineMat.opacity = alpha;
  }
}

// ---------------------------------------------------------------- the stage: renderer, camera, interaction
export class Stage3D {
  constructor(viewer, canvas, data, { onHover = () => {}, reduced = false } = {}) {
    this.viewer = viewer; this.canvas = canvas; this.data = data; this.onHover = onHover; this.reduced = reduced;
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: false, powerPreference: 'high-performance' });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.pr = { value: this.renderer.getPixelRatio() };
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(36, 1, 0.1, 100);
    this.home = new THREE.Vector3(1.4, 1.3, 7.4);
    this.camera.position.copy(this.home);
    this.W = W0;
    // Our own pointer handlers go first so that dragging a cluster does not also orbit the camera.
    canvas.addEventListener('pointerdown', (e) => this.down(e), true);
    canvas.addEventListener('pointermove', (e) => this.move(e));
    canvas.addEventListener('pointerup', (e) => this.up(e));
    canvas.addEventListener('pointercancel', (e) => this.up(e));
    canvas.addEventListener('pointerleave', () => { if (!this.drag) this.setHover(null); });
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true; this.controls.dampingFactor = 0.1; this.controls.enablePan = false;
    this.controls.minDistance = 4.5; this.controls.maxDistance = 16; this.controls.rotateSpeed = 0.8;

    this.netCol = Object.fromEntries(NET_IDS.map((id) => [id, cssRGB('--n-' + id)]));
    this.ramp = divRamp();
    const prefs = { pr: this.pr, ringCol: cssRGB('--slide-ink', '#E9EEF8'), muteCol: cssRGB('--slide-mute', '#93A1BD'), W: this.W };
    this.prefs = prefs;
    this.content = new THREE.Group(); this.scene.add(this.content);
    this.high = new Constellation(data, this.netCol, prefs);
    this.low = new Constellation(data, this.netCol, prefs);
    this.content.add(this.high.group); this.content.add(this.low.group);

    this.state = { load: 0, group: 'high', amp: 1, lens: 'net' };
    this.t = 0; this.tFixed = null; this.paused = reduced; this.hover = null; this.drag = null;
    this.size = { w: 1, h: 1 };
    this.ro = new ResizeObserver(() => this.resize()); this.ro.observe(viewer);
    this.resize();
    this.labels = NET_IDS.map((id, i) => {
      const el = document.createElement('div'); el.className = 'hl'; el.style.setProperty('--c', `var(--n-${id})`);
      el.innerHTML = `${id}<small>${data.networks[i].parcels.length}</small>`; document.getElementById('labels').appendChild(el); return el;
    });
    this.setState({}, true);
    this.high.settle(); this.low.settle();
    this.clock = performance.now();
    this.raf = requestAnimationFrame((ts) => this.frame(ts));
    document.addEventListener('visibilitychange', () => { this.clock = performance.now(); });
  }

  get primary() { return this.state.group === 'low' ? this.low : this.high; }

  setState(patch, instant = false) {
    Object.assign(this.state, patch);
    const { load, group, amp, lens } = this.state;
    for (const [g, c] of [['high', this.high], ['low', this.low]]) { const z = zState(this.data, g, load, amp); c.setZ(z.zw, z.zb); c.setLens(lens, load, this.ramp); }
    this.high.style({ visible: group !== 'low', alpha: 1, hollow: 0 });
    const ghost = group === 'both' && lens !== 'act';   // activation effects are a contrast between groups, so one picture is enough
    this.low.style({ visible: group === 'low' || ghost, alpha: ghost ? 0.6 : 1, hollow: ghost ? 1 : 0 });
    if (instant || this.reduced) { this.high.settle(); this.low.settle(); }
    this.high.hover = this.low.hover = null; this.hover = null;
  }
  settleNow() { this.high.settle(); this.low.settle(); }
  shake() {
    for (const c of [this.high, this.low]) { for (let i = 0; i < 6; i++) { const a = i * 2.399; c.P[i * 3] += 1.4 * Math.cos(a); c.P[i * 3 + 1] += 1.4 * Math.sin(a * 1.3); c.P[i * 3 + 2] += 1.4 * Math.cos(a * 0.7 + 1); } }
    if (this.reduced) this.settleNow();
  }
  setPaused(p) { this.paused = p; }
  resetView() { this.camera.position.copy(this.home); this.controls.target.set(0, 0, 0); this.controls.update(); }

  resize() {
    const r = this.viewer.getBoundingClientRect(), w = Math.max(2, Math.round(r.width)), h = Math.max(2, Math.round(r.height));
    this.size = { w, h };
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h; this.camera.zoom = Math.min(1, (w / h) / 1.05); this.camera.updateProjectionMatrix();
    const bg = getComputedStyle(this.viewer).backgroundColor; this.renderer.setClearColor(new THREE.Color(bg), 1);
  }

  now() { return this.tFixed !== null ? this.tFixed : this.t; }

  frame(ts) {
    this.raf = requestAnimationFrame((t2) => this.frame(t2));
    const dt = Math.min(0.05, (ts - this.clock) / 1000); this.clock = ts;
    if (this.tFixed === null && !this.paused && !this.drag) this.t += dt;
    this.acc = (this.acc || 0) + dt * 2;                         // the springs run at twice real time, whatever the frame rate
    const n = Math.min(8, Math.floor(this.acc / DT)); this.acc -= n * DT;
    this.draw(n);
  }
  draw(steps = 0) {
    const t = this.now();
    if (steps) { this.high.step(steps); this.low.step(steps); }
    if (!(this.paused && this.tFixed === null)) this.content.rotation.y = this.W * t;
    this.high.updateGeometry(t); this.low.updateGeometry(t);
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
    this.placeLabels();
  }

  // ---- screen-space helpers
  project(local) {
    const v = new THREE.Vector3(local[0], local[1], local[2]); this.content.updateMatrixWorld(); v.applyMatrix4(this.content.matrixWorld);
    const dist = v.distanceTo(this.camera.position); v.project(this.camera);
    return { x: (v.x * 0.5 + 0.5) * this.size.w, y: (-v.y * 0.5 + 0.5) * this.size.h, dist, vis: v.z < 1 };
  }
  pxPerUnit(dist) { return (this.size.h / 2) / (Math.tan(THREE.MathUtils.degToRad(this.camera.fov / 2)) * dist) * this.camera.zoom; }
  placeLabels() {
    const c = this.primary;
    this.labels.forEach((el, i) => {
      const s = this.project([c.P[i * 3], c.P[i * 3 + 1], c.P[i * 3 + 2]]);
      const rpx = c.cloudR[i] * this.pxPerUnit(s.dist);
      el.style.transform = `translate(${s.x.toFixed(1)}px,${(s.y - rpx - 14).toFixed(1)}px) translate(-50%,-100%)`;
      el.style.visibility = s.vis ? 'visible' : 'hidden';
    });
  }
  pointer(e) { const r = this.canvas.getBoundingClientRect(); return { x: e.clientX - r.left, y: e.clientY - r.top }; }

  pick(pt) {
    const c = this.primary;
    let best = null;
    // parcels first
    c.parcels.forEach((p, i) => {
      const s = this.project([c.parcelPos[i * 3], c.parcelPos[i * 3 + 1], c.parcelPos[i * 3 + 2]]); const d = Math.hypot(s.x - pt.x, s.y - pt.y);
      if (d < 10 && (!best || d < best.d)) best = { kind: 'parcel', i, d };
    });
    if (best) return best;
    for (let i = 0; i < 6; i++) {
      const s = this.project([c.P[i * 3], c.P[i * 3 + 1], c.P[i * 3 + 2]]); const d = Math.hypot(s.x - pt.x, s.y - pt.y), rr = Math.max(20, c.cloudR[i] * this.pxPerUnit(s.dist) * 1.05);
      if (d < rr && (!best || d < best.d)) best = { kind: 'hub', i, d };
    }
    if (best) return best;
    c.pairIdx.forEach(([a, b], k) => {
      const A = this.project([c.P[a * 3], c.P[a * 3 + 1], c.P[a * 3 + 2]]), B = this.project([c.P[b * 3], c.P[b * 3 + 1], c.P[b * 3 + 2]]);
      const vx = B.x - A.x, vy = B.y - A.y, l2 = vx * vx + vy * vy || 1, t = clamp(((pt.x - A.x) * vx + (pt.y - A.y) * vy) / l2, 0, 1);
      const d = Math.hypot(A.x + t * vx - pt.x, A.y + t * vy - pt.y);
      if (d < 10 && (!best || d < best.d)) best = { kind: 'edge', k, d };
    });
    return best;
  }
  setHover(h, pt) {
    const key = h ? h.kind + (h.i ?? h.k) : '';
    if (key === this.hoverKey && !h) return;
    this.hoverKey = key; this.hover = h;
    this.high.hover = this.low.hover = h;
    this.canvas.style.cursor = this.drag ? 'grabbing' : h && h.kind === 'hub' ? 'grab' : 'grab';
    this.onHover(h, pt);
  }
  move(e) {
    const pt = this.pointer(e);
    if (this.drag) {
      const c = this.drag.c, ray = new THREE.Raycaster(); const ndc = new THREE.Vector2((pt.x / this.size.w) * 2 - 1, -(pt.y / this.size.h) * 2 + 1);
      ray.setFromCamera(ndc, this.camera);
      const hit = new THREE.Vector3(); if (ray.ray.intersectPlane(this.drag.plane, hit)) { this.content.worldToLocal(hit); c.pin = { i: this.drag.i, p: [hit.x, hit.y, hit.z] }; }
      this.onHover({ kind: 'hub', i: this.drag.i, dragging: true }, pt);
      return;
    }
    this.setHover(this.pick(pt), pt);
  }
  down(e) {
    if (e.button !== 0 && e.pointerType === 'mouse') return;
    const pt = this.pointer(e), h = this.pick(pt);
    if (e.pointerType !== 'mouse') this.setHover(h, pt);          // touch has no hover: a tap reads the numbers
    if (h && (h.kind === 'hub' || h.kind === 'parcel')) {          // grabbing a dot grabs the cluster it belongs to
      const c = this.primary, hi = h.kind === 'hub' ? h.i : c.parcels[h.i].net; this.content.updateMatrixWorld();
      const wp = new THREE.Vector3(c.P[hi * 3], c.P[hi * 3 + 1], c.P[hi * 3 + 2]).applyMatrix4(this.content.matrixWorld);
      const n = new THREE.Vector3(); this.camera.getWorldDirection(n);
      this.drag = { c, i: hi, plane: new THREE.Plane().setFromNormalAndCoplanarPoint(n, wp) };
      this.canvas.setPointerCapture(e.pointerId); this.canvas.style.cursor = 'grabbing';
      e.stopImmediatePropagation(); e.preventDefault();
    }
  }
  up(e) {
    if (this.drag) { this.drag.c.pin = null; this.drag = null; try { this.canvas.releasePointerCapture(e.pointerId); } catch (_) {} this.canvas.style.cursor = 'grab'; this.onHover(null); }
  }

  // deterministic sampling of ambient motion, used for the thumbnail capture
  setTime(t, W) { if (W) { this.W = W; this.prefs.W = W; } this.tFixed = t; this.draw(); }
  dispose() { cancelAnimationFrame(this.raf); this.ro.disconnect(); this.renderer.dispose(); }
}
