import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { PLYLoader } from 'three/addons/loaders/PLYLoader.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { PointerLockControls } from 'three/addons/controls/PointerLockControls.js';

const $ = (s) => document.querySelector(s);
const viewport = $('#viewport');
const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();

// ---------- three.js scene (SLAM frame is Z-up) ----------
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.localClippingEnabled = true;
viewport.appendChild(renderer.domElement);
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(60, 1, 0.05, 800);
camera.up.set(0, 0, 1);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
let splatActive = false;
const world = new THREE.Group();
scene.add(world);
scene.add(new THREE.HemisphereLight(0xffffff, 0x666666, 1.6));
const sun = new THREE.DirectionalLight(0xffffff, 1.2); sun.position.set(10, -6, 20); scene.add(sun);

function setBg() { scene.background = new THREE.Color(css('--viewer-bg') || '#e9e7e1'); if (split?.scene) split.scene.background = scene.background; }
setBg();
matchMedia('(prefers-color-scheme: dark)').addEventListener('change', setBg);

const pointMats = new Set();
function resize() {
  const w = viewport.clientWidth, h = viewport.clientHeight;
  renderer.setSize(w, h); camera.aspect = w / h; camera.updateProjectionMatrix(); placeSplitLabels();
  for (const m of pointMats) m.uniforms.vh.value = h * renderer.getPixelRatio();
}
addEventListener('resize', resize); resize();
const clock = new THREE.Clock();
let walkRef = null;   // set once the walk module section has run (avoids a temporal-dead-zone error in the first frames)
// split view (LiDAR vs video): two scenes, one camera; side by side, or stacked on a tall screen
var split = { on: false, scene: null };   // var: setBg / resize run before this line
const splitCells = () => { const W = viewport.clientWidth, h = viewport.clientHeight;
  // on a wide screen keep both halves clear of the side panel
  const pr = document.getElementById('panel')?.getBoundingClientRect(), vr = viewport.getBoundingClientRect();
  const w = W >= h && pr && pr.width && pr.left - vr.left > W / 2 ? pr.left - vr.left - 12 : W;
  // on a tall screen the panel sits along the bottom: stack both halves above it
  const H2 = W < h && pr && pr.width > W * 0.8 && pr.top - vr.top > h * 0.4 ? pr.top - vr.top - 8 : h;
  return W >= h ? [[0, 0, w / 2, h], [w / 2, 0, w / 2, h]] : [[0, 0, W, H2 / 2], [0, H2 / 2, W, H2 / 2]]; };
function renderFrame() {
  if (!split.on) { renderer.setScissorTest(false); renderer.setViewport(0, 0, viewport.clientWidth, viewport.clientHeight); renderer.render(scene, camera); return; }
  const H = viewport.clientHeight, cs = splitCells(); camera.aspect = cs[0][2] / cs[0][3]; camera.updateProjectionMatrix();
  renderer.setScissorTest(false); renderer.setViewport(0, 0, viewport.clientWidth, H); renderer.setClearColor(scene.background); renderer.clear(); renderer.setScissorTest(true);
  [scene, split.scene].forEach((sc, i) => { const [x, y, w, h] = cs[i]; renderer.setViewport(x, H - y - h, w, h); renderer.setScissor(x, H - y - h, w, h); renderer.render(sc, camera); });
  renderer.setScissorTest(false);
}
renderer.setAnimationLoop(() => { const dt = Math.min(clock.getDelta(), 0.1); if (walkRef?.active) walkRef.step(dt); else controls.update(); if (!splatActive) renderFrame(); });

// ---------- loading helpers ----------
const box = $('#loading');
function busy(label, frac) { box.hidden = false; box.querySelector('.msg').textContent = label; box.querySelector('.fill').style.width = `${(100 * (frac || 0)).toFixed(0)}%`; }
function idle() { box.hidden = true; }
async function fetchBuf(url, label) {
  busy(label, 0);
  const res = await fetch(url);
  if (!res.ok) { idle(); throw new Error(`${url}: ${res.status}`); }
  const total = +res.headers.get('content-length') || 0;
  const reader = res.body.getReader(); const chunks = []; let got = 0;
  for (;;) { const { done, value } = await reader.read(); if (done) break;
    chunks.push(value); got += value.length; if (total) busy(label, got / total); }
  idle();
  const out = new Uint8Array(got); let o = 0; for (const c of chunks) { out.set(c, o); o += c.length; }
  return out.buffer;
}

// ---------- datasets & floors ----------
const datasets = (await (await fetch('data/datasets.json')).json()).datasets;
const params = new URLSearchParams(location.hash.slice(1));
let ds = datasets.find(d => d.id === params.get('scan')) || datasets.find(d => d.default) || datasets.at(-1);
let meta, base, floorIx;
const cache = new Map();                       // url -> parsed object (per dataset files are distinct urls)
async function loadDataset(d) {
  ds = d; base = `data/${d.id}/`;
  meta = await (await fetch(base + 'meta.json')).json();
  const f = params.get('floor'); floorIx = f === 'all' ? -1 : (f !== null && meta.floors[+f] ? +f : meta.main_floor);
  framed = false;
}
const levels = () => meta.floors.map((f, j) => [f, j]).filter(([f]) => f.kind !== 'area');
const FL = () => floorIx < 0 ? { name: 'All floors', zmin: Math.min(...levels().map(([f]) => f.zmin)), zmax: Math.max(...levels().map(([f]) => f.zmax)),
  z: levels()[0][0].z, ceiling: Math.max(...levels().map(([f]) => f.ceiling)) } : meta.floors[floorIx];
const floorsShown = () => floorIx < 0 ? levels().map(([, j]) => j) : [floorIx];

// ---------- point clouds ----------
// points_*.bin: 'BHPC' | u32 N | u32 flags(1=rgb) | f32 origin[3] | f32 scale | u16 xyz[N*3] | u8 intensity[N] | u8 rgb[N*3]
const cloudMat = new THREE.ShaderMaterial({
  uniforms: { mode: { value: 0 }, size: { value: 1.6 }, vh: { value: 800 }, spacing: { value: 0.02 }, zmin: { value: 0 }, zmax: { value: 3 },
              clipTop: { value: 99 }, clipBot: { value: -99 }, gain: { value: 1.5 }, boost: { value: 1.3 } },
  vertexShader: `
    attribute float intensity; attribute vec3 rgb;
    uniform int mode; uniform float size, zmin, zmax, gain, clipTop, clipBot, boost, vh, spacing;
    varying vec3 vCol; varying float vClip;
    vec3 turbo(float x){ x=clamp(x,0.,1.);
      vec4 kr=vec4(.13572138,4.61539260,-42.66032258,132.13108234), kg=vec4(.09140261,2.19418839,4.84296658,-14.18503333), kb=vec4(.10667330,12.64194608,-60.58204836,110.36276771);
      vec2 kr2=vec2(-152.94239396,59.28637943), kg2=vec2(4.27729857,2.82956604), kb2=vec2(-89.90310912,27.34824973);
      vec4 v4=vec4(1.,x,x*x,x*x*x); vec2 v2=v4.zw*v4.z;
      return vec3(dot(v4,kr)+dot(v2,kr2), dot(v4,kg)+dot(v2,kg2), dot(v4,kb)+dot(v2,kb2)); }
    void main(){
      vClip = (position.z > clipTop || position.z < clipBot) ? 1. : 0.;
      if (mode==0) { float v=clamp(intensity*gain,0.,1.); vCol=vec3(v); }
      else if (mode==1) { vec3 c=(rgb-0.5)*(1.0+0.6*(boost-1.0))+0.5; float l=dot(c,vec3(.299,.587,.114)); vCol=clamp(mix(vec3(l),c,boost*boost),0.,1.); }
      else vCol=turbo((position.z-zmin)/(zmax-zmin));
      vec4 mv=modelViewMatrix*vec4(position,1.);
      gl_PointSize = clamp(size * spacing * projectionMatrix[1][1] * vh * 0.5 / max(-mv.z, 0.05), 1.0, 14.0);
      gl_Position = projectionMatrix*mv; }`,
  fragmentShader: `varying vec3 vCol; varying float vClip;
    void main(){ if (vClip>0.5) discard; vec2 c=gl_PointCoord-.5; if(dot(c,c)>.25) discard; gl_FragColor=vec4(vCol,1.); }`,
});
pointMats.add(cloudMat); resize();

function parsePoints(buf) {
  const dv = new DataView(buf);
  const N = dv.getUint32(4, true), flags = dv.getUint32(8, true);
  const ox = dv.getFloat32(12, true), oy = dv.getFloat32(16, true), oz = dv.getFloat32(20, true), sc = dv.getFloat32(24, true);
  let off = 28;
  const q = new Uint16Array(buf, off, N * 3); off += N * 6;
  const inten = new Uint8Array(buf, off, N); off += N;
  const rgb = flags & 1 ? new Uint8Array(buf, off, N * 3) : null;
  const pos = new Float32Array(N * 3);
  for (let i = 0; i < N; i++) { pos[3*i] = ox + q[3*i]*sc; pos[3*i+1] = oy + q[3*i+1]*sc; pos[3*i+2] = oz + q[3*i+2]*sc; }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  g.setAttribute('intensity', new THREE.BufferAttribute(inten, 1, true));
  if (rgb) g.setAttribute('rgb', new THREE.BufferAttribute(rgb, 3, true));
  g.computeBoundingSphere();
  return { points: new THREE.Points(g, cloudMat), N, hasRGB: !!rgb };
}
async function loadCloud() {
  const files = floorsShown().flatMap(j => meta.floors[j].points);
  const parts = [];
  for (const [i, f] of files.entries()) {
    const url = base + f;
    if (!cache.has(url)) cache.set(url, parsePoints(await fetchBuf(url, `Loading points ${i + 1} / ${files.length}…`)));
    parts.push(cache.get(url));
  }
  cloudMat.uniforms.spacing.value = (meta.voxel_cm || 2) / 100;
  return { parts, N: parts.reduce((a, p) => a + p.N, 0), hasRGB: parts.every(p => p.hasRGB) };
}

// ---------- trajectory & camera stations ----------
async function loadTraj() {
  const url = base + 'trajectory.json';
  if (!cache.has(url)) {
    const tj = await (await fetch(url)).json();
    const grp = new THREE.Group();
    const lg = new THREE.BufferGeometry().setFromPoints(tj.p.map(p => new THREE.Vector3(...p)));
    const lineMat = new THREE.LineBasicMaterial({ color: 0xd62728 });
    grp.add(new THREE.Line(lg, lineMat));
    const sg = new THREE.SphereGeometry(0.08, 12, 8);
    const s0 = new THREE.Mesh(sg, new THREE.MeshBasicMaterial({ color: 0x2ca02c })); s0.position.set(...tj.p[0]); grp.add(s0);
    const s1 = new THREE.Mesh(sg, new THREE.MeshBasicMaterial({ color: 0x1f77b4 })); s1.position.set(...tj.p.at(-1)); grp.add(s1);
    let camMat = null;
    if (tj.cams) {
      const cg = new THREE.BufferGeometry().setFromPoints(tj.cams.map(p => new THREE.Vector3(...p)));
      camMat = new THREE.PointsMaterial({ color: 0xff9f1c, size: 0.06 }); grp.add(new THREE.Points(cg, camMat));
    }
    cache.set(url, { group: grp, data: tj, mats: [lineMat, camMat, s0.material, s1.material].filter(Boolean) });
  }
  return cache.get(url);
}

// ---------- mesh model (one PLY per tile) ----------
const meshUnlit = new THREE.MeshBasicMaterial({ vertexColors: true, side: THREE.DoubleSide });
const meshLit = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.9, metalness: 0, side: THREE.DoubleSide });
const tilesOf = () => meta.model.tiles ? meta.model.tiles.filter(t => !t.floors || t.floors.some(j => floorsShown().includes(j))) : [{ file: meta.model.file }];
async function loadModel() {
  const tiles = tilesOf(); const grp = new THREE.Group(); let tris = 0;
  for (const [i, t] of tiles.entries()) {
    const url = base + t.file;
    if (!cache.has(url)) {
      const geom = new PLYLoader().parse(await fetchBuf(url, `Loading 3D model ${i + 1} / ${tiles.length}…`));
      geom.computeVertexNormals(); cache.set(url, new THREE.Mesh(geom, meshUnlit));
    }
    const m = cache.get(url); grp.add(m); tris += m.geometry.index ? m.geometry.index.count / 3 : m.geometry.attributes.position.count / 3;
  }
  return { group: grp, tris };
}
const setMeshMat = (grp, mat) => grp.traverse(o => { if (o.isMesh) o.material = mat; });


// ---------- structural building model (textured glTF, Y-up -> rotate back to Z-up) ----------
let bvh = null;
async function loadBVH() { if (!bvh) { bvh = await import('three-mesh-bvh'); THREE.Mesh.prototype.raycast = bvh.acceleratedRaycast; } return bvh; }
const buildFloors = () => {
  const s = meta.structure; if (!s) return [];
  const f = FL(); const want = floorIx < 0 ? levels().map(([, j]) => j) : (f.kind === 'area' ? (f.box && f.zmax - f.zmin > 6 ? levels().map(([, j]) => j) : [f.floor]) : [floorIx]);
  return s.files.filter(x => want.includes(x.floor));
};
// Blender scene files live in a GitHub release (too large for the repo); links for the shown floor + the whole building
const blenderLinks = () => {
  const b = meta.blender; if (!b) return '';
  const fl = buildFloors().map(x => x.floor), one = b.files.filter(x => fl.includes(x.floor)), all = b.files.find(x => x.floor === 'all');
  const a = x => `<a href="${b.base}${x.file}">${x.floor === 'all' ? 'whole building' : 'this floor'} (.blend, ${x.mb} MB)</a>`;
  return `<p>Blender: ${[...(one.length === 1 ? one : []), ...(all ? [all] : [])].map(a).join(' · ')}</p>
    <p class="note">${b.note} <a href="${b.release}">Release notes</a></p>`;
};
async function loadBuild() {
  const B = await loadBVH(); const files = buildFloors(); const grp = new THREE.Group(); let tris = 0;
  for (const [i, x] of files.entries()) {
    const url = base + x.file;
    if (!cache.has(url)) {
      const buf = await fetchBuf(url, `Loading building model ${i + 1} / ${files.length}…`);
      const gltf = await new GLTFLoader().parseAsync(buf, base);
      const root = gltf.scene; root.rotation.x = Math.PI / 2; root.updateMatrixWorld(true);
      root.traverse(o => { if (!o.isMesh) return;
        const m = o.material; o.material = new THREE.MeshBasicMaterial({ map: m.map || null, vertexColors: !m.map && !!o.geometry.attributes.color, side: THREE.DoubleSide });
        if (o.material.map) o.material.map.colorSpace = THREE.SRGBColorSpace;
        o.geometry.computeBoundsTree = B.computeBoundsTree; o.geometry.computeBoundsTree(); });
      cache.set(url, root);
    }
    const r = cache.get(url); grp.add(r); r.traverse(o => { if (o.isMesh) tris += o.geometry.index ? o.geometry.index.count / 3 : 0; });
  }
  return { group: grp, tris };
}

// ---------- video model (LingBot-Map, from the comparison page) next to the LiDAR model ----------
// data/compare/video_mesh.bin is in the building frame of the guide (x, y along the walls, z = 0 at the 1st floor);
// building -> scan frame: rotate by the frame angle after adding its origin, lift by z0 (data/<scan>/guide.json frame)
const videoMat = new THREE.MeshBasicMaterial({ vertexColors: true, side: THREE.DoubleSide });
async function loadVideo() {
  const url = 'data/compare/video_mesh.bin';
  if (!cache.has(url)) {
    const [M, V, G, mb] = [await (await fetch('data/compare/compare3d.json')).json(), await (await fetch('data/compare/video.json')).json(),
      await (await fetch(base + 'guide.json')).json(), await fetchBuf(url, 'Loading the video model…')];
    const [nv, nf] = new Uint32Array(mb, 0, 2), q = new Int16Array(mb, 8, nv * 3), o = M.origin;
    const pos = new Float32Array(nv * 3); for (let i = 0; i < nv * 3; i++) pos[i] = q[i] / 100 + o[i % 3];
    const rgb = new Uint8Array(mb, 8 + nv * 6, nv * 3), err = new Uint8Array(mb, 8 + nv * 9, nv);
    const idx = new Uint32Array(mb, 8 + nv * 10 + ((4 - ((nv * 10) % 4)) % 4), nf * 3);
    const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(pos, 3)); g.setIndex(new THREE.BufferAttribute(idx, 1));
    const col = new Float32Array(nv * 3); g.setAttribute('color', new THREE.BufferAttribute(col, 3));
    const inner = new THREE.Group(); inner.position.set(G.frame.origin[0], G.frame.origin[1], 0); inner.add(new THREE.Mesh(g, videoMat));
    const outer = new THREE.Group(); outer.rotation.z = G.frame.angle; outer.position.z = G.frame.z0; outer.add(inner);
    const paint = (mode) => { const a = new THREE.Color(0xf4f2ec), b = new THREE.Color(0xd03b3b), t = new THREE.Color();
      for (let i = 0; i < nv; i++) { if (mode === 'err') { t.copy(a).lerp(b, Math.min(1, err[i] / 50)); col.set([t.r, t.g, t.b], i * 3); }
        else col.set([rgb[3 * i] / 255, rgb[3 * i + 1] / 255, rgb[3 * i + 2] / 255], i * 3); }
      g.attributes.color.needsUpdate = true; };
    paint('rgb'); cache.set(url, { group: outer, tris: nf, paint, info: V });
  }
  return cache.get(url);
}
// ---------- blueprint: the architect's Revit model (data/blueprint), registered to the 4 Nov 2026 scan ----------
// The GLBs are in the guide's building frame (glTF Y-up); same building -> scan transform as the video model.
// dev_f<k>.bin: u32 n | f32 origin[3] | u16 xyz[n*3] (cm from origin, building frame) | u8 dist[n] (cm to the blueprint, 255 = far)
let bpInfo = null;
let bpDetailOk = false;   // *_detail.glb (furniture, casework) are local only
const bpState = { show: 'revit', explode: 2.5, model: 'combined', detail: false, overlay: 'none', opacity: 1, hidden: new Set(['Ceilings', 'Roof', 'Site', 'Foundations']) };
const bpOuter = async (child) => {
  const G = await (await fetch(base + 'guide.json')).json();
  const inner = new THREE.Group(); inner.position.set(G.frame.origin[0], G.frame.origin[1], 0); inner.add(child);
  const outer = new THREE.Group(); outer.rotation.z = G.frame.angle; outer.position.z = G.frame.z0; outer.add(inner); return outer;
};
async function loadBpFile(file, mb, label, groupNames) {
  const url = 'data/blueprint/' + file;
  if (!cache.has(url)) {
    const B = await loadBVH();
    const gltf = await new GLTFLoader().parseAsync(await fetchBuf(url, `Loading ${label} (${mb} MB)…`), 'data/blueprint/');
    const root = gltf.scene; root.rotation.x = Math.PI / 2;
    const groups = []; let tris = 0;
    root.traverse(o => { if (!o.isMesh) return;
      const m = o.material, glass = m.transparent || m.opacity < 1;
      o.material = new THREE.MeshStandardMaterial({ color: m.color, roughness: 0.85, metalness: 0, side: THREE.DoubleSide, transparent: glass, opacity: glass ? 0.35 : 1, depthWrite: !glass,
        polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1 });
      o.geometry.computeVertexNormals(); o.geometry.computeBoundsTree = B.computeBoundsTree; o.geometry.computeBoundsTree();
      tris += o.geometry.index ? o.geometry.index.count / 3 : o.geometry.attributes.position.count / 3; });
    // element groups = the named nodes that hold the meshes (glTF node names = group names)
    root.traverse(o => { if (o.isMesh) { const g = o.name in groupNames ? o : o.parent; if (!groups.includes(g)) groups.push(g); } });
    cache.set(url, { group: await bpOuter(root), groups, tris });
  }
  return cache.get(url);
}
async function bpMeta() {
  if (!bpInfo) { bpInfo = await (await fetch('data/blueprint/blueprint.json')).json();
    const d = bpInfo.models[0].detail; bpDetailOk = !!d && await fetch('data/blueprint/' + d.file, { method: 'HEAD' }).then(r => r.ok).catch(() => false); }
  return bpInfo;
}
async function loadBlueprint(id) {
  await bpMeta(); const M = bpInfo.models.find(m => m.id === id) || bpInfo.models[0];
  return { ...(await loadBpFile(M.file, M.mb, 'the blueprint model', M.groups)), M };
}
// 3D-print pieces (b11, 1:600 STLs in print mm) at true size in the building: x_m = x_mm / mm_per_m + origin_m
let printCache = null;
async function loadPrint() {
  if (printCache) return printCache;
  const P = await (await fetch('data/blueprint/print/print.json')).json(), { STLLoader } = await import('three/addons/loaders/STLLoader.js'), B = await loadBVH();
  const cols = [0xc9b79c, 0xb7c4a5, 0xa5b8c9, 0xc9a5b3, 0x8f8f96], names = ['Floor 1', 'Floor 2', 'Floor 3', 'Floor 4', 'Roof cap'];
  const root = new THREE.Group(), groups = []; let tris = 0;
  for (const [i, p] of P.pieces.entries()) {
    const g = new STLLoader().parse(await fetchBuf('data/blueprint/print/' + p.file, `Loading print piece ${i + 1} / ${P.pieces.length}…`));
    g.computeVertexNormals(); g.computeBoundsTree = B.computeBoundsTree; g.computeBoundsTree();
    const m = new THREE.Mesh(g, new THREE.MeshStandardMaterial({ color: cols[i], roughness: 0.75, metalness: 0, flatShading: true, side: THREE.DoubleSide }));
    m.name = names[i]; m.scale.setScalar(1 / P.mm_per_m); m.userData.i = i; root.add(m); groups.push(m); tris += g.attributes.position.count / 3;
  }
  root.position.set(P.origin_m[0], P.origin_m[1], 0);
  // piece i stands on storey i: plate top at the floor level, pieces lifted by `gap` metres each
  const explode = (gap) => groups.forEach(m => { m.position.z = m.userData.i * (P.storey_mm / P.mm_per_m + gap) - 2.0 / P.mm_per_m; });
  explode(0); printCache = { group: await bpOuter(root), groups, tris, P, explode }; return printCache;
}
const devMat = new THREE.PointsMaterial({ size: 0.05, vertexColors: true });
const DEV_RAMP = [[0, [0.17, 0.42, 0.69]], [10, [0.22, 0.63, 0.41]], [25, [0.93, 0.79, 0.29]], [50, [0.85, 0.2, 0.2]]];
const devColor = (v) => { for (let i = 1; i < DEV_RAMP.length; i++) if (v <= DEV_RAMP[i][0]) { const [a, ca] = DEV_RAMP[i - 1], [b, cb] = DEV_RAMP[i], t = (v - a) / (b - a); return ca.map((x, j) => x + (cb[j] - x) * t); } return DEV_RAMP.at(-1)[1]; };
async function loadDeviation(id, floors) {
  const D = bpInfo.models.find(m => m.id === id).deviation || {}, grp = new THREE.Group(), parts = []; let n = 0;
  for (const j of floors) {
    const x = D[j]; if (!x) continue; const url = 'data/blueprint/' + x.file;
    if (!cache.has(url)) {
      const buf = await fetchBuf(url, 'Loading LiDAR points coloured by distance…'), dv = new DataView(buf), N = dv.getUint32(0, true);
      const o = [4, 8, 12].map(k => dv.getFloat32(k, true)), q = new Uint16Array(buf, 16, N * 3), d = new Uint8Array(buf, 16 + N * 6, N);
      const pos = new Float32Array(N * 3), col = new Float32Array(N * 3), far = [];
      for (let i = 0; i < N; i++) { for (let k = 0; k < 3; k++) pos[3 * i + k] = q[3 * i + k] / 100 + o[k]; col.set(devColor(d[i]), 3 * i); if (d[i] > 10) far.push(i); }
      const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(pos, 3)); g.setAttribute('color', new THREE.BufferAttribute(col, 3));
      const gf = new THREE.BufferGeometry(); gf.setAttribute('position', g.attributes.position); gf.setAttribute('color', g.attributes.color); gf.setIndex(far);
      const all = new THREE.Points(g, devMat), off = new THREE.Points(gf, devMat); off.visible = false;
      const h = new THREE.Group(); h.add(all, off); cache.set(url, { group: await bpOuter(h), all, off, n: N });
    }
    const c = cache.get(url); grp.add(c.group); parts.push(c); n += c.n;
  }
  return { group: grp, n, setOff: (on) => parts.forEach(c => { c.all.visible = !on; c.off.visible = on; }) };
}

var splitLbl = $('#splitlbl');
function placeSplitLabels() {
  if (!splitLbl || !split) return;
  if (!split.on) { splitLbl.hidden = true; return; } splitLbl.hidden = false;
  const cs = splitCells(), names = ['LiDAR · TrueView GO <small>3D model</small>', 'Video · LingBot-Map <small>no LiDAR</small>'];
  splitLbl.innerHTML = cs.map(([x, y], i) => `<div style="left:${x + 10}px;top:${y + 10}px">${names[i]}</div>`).join('')
    + (cs[1][0] > 0 ? `<i style="left:${cs[1][0]}px;top:0;bottom:0;width:1px"></i>` : `<i style="top:${cs[1][1]}px;left:0;right:0;height:1px"></i>`);
}

// ---------- walk mode: first person, collisions with the model, gravity onto floors / stairs ----------
const walk = { active: false, pl: null, keys: {}, vz: 0, eye: 1.6, colliders: [] }; walkRef = walk;
addEventListener('keydown', e => { walk.keys[e.code] = true; });
addEventListener('keyup', e => { walk.keys[e.code] = false; });
const _ray = new THREE.Raycaster(); _ray.firstHitOnly = true;
function hit(origin, dir, far) { _ray.set(origin, dir); _ray.far = far; const h = _ray.intersectObjects(walk.colliders, true); return h.length ? h[0] : null; }
walk.step = function (dt) {
  const k = walk.keys, sp = (k.ShiftLeft || k.ShiftRight ? 3.2 : 1.5) * dt;
  const fwd = new THREE.Vector3(); camera.getWorldDirection(fwd); fwd.z = 0; fwd.normalize();
  const right = new THREE.Vector3().crossVectors(fwd, new THREE.Vector3(0, 0, 1)).normalize();
  const mv = new THREE.Vector3();
  if (k.KeyW || k.ArrowUp) mv.add(fwd); if (k.KeyS || k.ArrowDown) mv.sub(fwd);
  if (k.KeyD || k.ArrowRight) mv.add(right); if (k.KeyA || k.ArrowLeft) mv.sub(right);
  const p = camera.position;
  if (mv.lengthSq() > 0) {
    mv.normalize();
    for (const hgt of [-1.2, -0.6, 0.1]) {                       // knee, waist, head: stop 0.3 m before walls
      const o = p.clone(); o.z += hgt; const h = hit(o, mv, sp + 0.3);
      if (h) { const n = h.face ? h.face.normal.clone().transformDirection(h.object.matrixWorld) : null;
        if (n && Math.abs(n.z) < 0.6 && hgt > -1.3) { n.z = 0; n.normalize(); mv.addScaledVector(n, -mv.dot(n)); } } }
    p.addScaledVector(mv, sp);
  }
  // ground: highest surface below the eye (steps up to 0.45 m)
  const g = hit(new THREE.Vector3(p.x, p.y, p.z - walk.eye + 0.45), new THREE.Vector3(0, 0, -1), 3);
  if (g) { const target = g.point.z + walk.eye; if (p.z <= target + 0.02) { p.z += (target - p.z) * Math.min(1, dt * 12); walk.vz = 0; }
    else { walk.vz -= 9.8 * dt; p.z = Math.max(target, p.z + walk.vz * dt); } }
};
function startWalk(model) {
  if (!walk.pl) {
    walk.pl = new PointerLockControls(camera, renderer.domElement);
    walk.pl.addEventListener('unlock', () => { walk.active = false; $('#walkhud').hidden = true; $('#panel').style.display = ''; $('#crosshair')?.remove(); controls.enabled = true;
      controls.target.copy(camera.position).add(camera.getWorldDirection(new THREE.Vector3()).multiplyScalar(3)); controls.update(); });
  }
  walk.colliders = model.colliders || [model.group];
  const f = FL(); const zf = f.kind === 'area' ? meta.floors[f.floor].z : f.z;
  const tj = cache.get(base + 'trajectory.json').data;
  const on = tj.p.filter(q => q[2] - zf > 0.5 && q[2] - zf < 2.0 && (!f.box || (q[0] > f.box[0] && q[0] < f.box[1] && q[1] > f.box[2] && q[1] < f.box[3])));
  // start at the straightest stretch of the walk on this floor (largest displacement over the next 8 samples ~ 4 s), looking along it
  const stairBoxes = meta.floors.filter(g => g.stairs && g.box).map(g => g.box);
  const notStair = (q) => !stairBoxes.some(b => q[0] > b[0] && q[0] < b[1] && q[1] > b[2] && q[1] < b[3]);
  const on2 = on.filter(notStair); let best = 0, bi = 0; const P = on2.length > 10 ? on2 : (on.length > 10 ? on : tj.p);
  for (let i = 0; i + 8 < P.length; i++) { const d = Math.hypot(P[i + 8][0] - P[i][0], P[i + 8][1] - P[i][1]); if (d > best) { best = d; bi = i; } }
  const q = P[bi], q2 = P[Math.min(bi + 8, P.length - 1)];
  camera.position.set(q[0], q[1], zf + walk.eye); camera.up.set(0, 0, 1); camera.lookAt(q2[0], q2[1], zf + walk.eye);
  controls.enabled = false; walk.active = true; walk.vz = 0; $('#walkhud').hidden = false; $('#panel').style.display = 'none';
  const ch = document.createElement('div'); ch.id = 'crosshair'; viewport.appendChild(ch);
  walk.pl.lock();
}

// ---------- gaussian splat ----------
let splatViewer = null, splatFor = null;
async function showSplat() {
  if (!meta.splat) return false;
  const GS = await import('@mkkellogg/gaussian-splats-3d');
  const key = ds.id + '/' + floorIx;
  if (splatViewer && splatFor !== key) { try { await splatViewer.dispose(); } catch (e) { console.warn(e); } splatViewer = null; }
  if (!splatViewer) {
    const sp = meta.splat; const v = sp.views_by_floor?.[floorIx] || sp;
    splatViewer = new GS.Viewer({ rootElement: viewport, selfDrivenMode: true, useBuiltInControls: true,
      cameraUp: [0, 0, 1], initialCameraPosition: v.cam_pos, initialCameraLookAt: v.cam_look,
      sharedMemoryForWorkers: false, gpuAcceleratedSort: false });
    const files = (sp.files || [{ file: sp.file }]).filter(f => f.floor === undefined || floorIx < 0 || f.floor === floorIx).map(f => f.file);
    busy('Loading Gaussian splat…', 0);
    for (const [i, f] of files.entries())
      await splatViewer.addSplatScene(f.startsWith('data/') ? f : base + f, { showLoadingUI: false, progressiveLoad: files.length === 1,
        onProgress: (p) => busy(`Loading Gaussian splat ${files.length > 1 ? `${i + 1} / ${files.length}` : ''}…`, (i + p / 100) / files.length) });
    idle(); splatFor = key;
  }
  splatViewer.renderer.domElement.style.display = '';
  splatViewer.start?.();
  return true;
}
function hideSplat() { if (splatViewer) { splatViewer.renderer.domElement.style.display = 'none'; splatViewer.stop?.(); } }

// ---------- SLAM 2D map ----------
async function drawSlam() {
  const m = meta.slam_map; const f = floorIx < 0 ? meta.floors[meta.main_floor] : meta.floors[floorIx];
  const img = new Image(); img.src = base + f.slam_map; await img.decode();
  const tj = (await loadTraj()).data;
  const cv = $('#slamcanvas'); const k = Math.min(1, 1800 / Math.max(img.width, img.height));
  cv.width = img.width * k; cv.height = img.height * k;
  const ctx = cv.getContext('2d'); ctx.imageSmoothingEnabled = false; ctx.drawImage(img, 0, 0, cv.width, cv.height);
  const px = (x, y) => [(x - m.xmin) / m.res * k, (m.ymax - y) / m.res * k];
  const onFloor = (p) => floorIx < 0 || (p[2] - f.z > 0.5 && p[2] - f.z < 2.0) || (f.box && p[2] > f.zmin && p[2] < f.zmax && p[0] > f.box[0] && p[0] < f.box[1] && p[1] > f.box[2] && p[1] < f.box[3]);
  ctx.lineWidth = 2; ctx.strokeStyle = '#d62728'; ctx.beginPath(); let pen = false;
  tj.p.forEach((p) => { const [u, v] = px(p[0], p[1]); if (!onFloor(p)) { pen = false; return; } pen ? ctx.lineTo(u, v) : ctx.moveTo(u, v); pen = true; }); ctx.stroke();
  const dot = (p, c) => { const [u, v] = px(p[0], p[1]); ctx.fillStyle = c; ctx.beginPath(); ctx.arc(u, v, 6, 0, 7); ctx.fill(); };
  if (onFloor(tj.p[0])) dot(tj.p[0], '#2ca02c'); if (onFloor(tj.p.at(-1))) dot(tj.p.at(-1), '#1f77b4');
  if (f.box) { const [a, b] = px(f.box[0], f.box[3]), [c2, d] = px(f.box[1], f.box[2]); ctx.strokeStyle = '#ff8c00'; ctx.lineWidth = 3; ctx.setLineDash([8, 6]); ctx.strokeRect(a, b, c2 - a, d - b); ctx.setLineDash([]); }
  const bar = cv.width > 1200 ? 10 : 5; const L = bar / m.res * k; ctx.fillStyle = '#1d1f22'; ctx.fillRect(20, cv.height - 30, L, 6);
  ctx.font = '13px system-ui'; ctx.fillText(`${bar} m`, 20, cv.height - 36);
}

// ---------- UI ----------
const info = $('#info'), ctl = $('#controls'), stats = $('#stats'), pick = $('#pick');
const fmt = (n) => n.toLocaleString();
function statRows(rows) { stats.innerHTML = rows.map(([a, b]) => `<div><span>${a}</span><span>${b}</span></div>`).join(''); }
let framed = false;
async function frame() {
  if (framed) return; framed = true;
  const f = FL(); let c = new THREE.Vector3(...(f.focus || meta.focus));
  if (f.box) c = new THREE.Vector3((f.box[0] + f.box[1]) / 2, (f.box[2] + f.box[3]) / 2, f.zmin + (f.zmax - f.zmin) * 0.35);
  else if (!f.focus && floorIx >= 0) {
    const tj = (await loadTraj()).data; const on = tj.p.filter(p => p[2] - f.z > 0.5 && p[2] - f.z < 2.0);
    if (on.length) { const med = (k) => on.map(p => p[k]).sort((a, b) => a - b)[on.length >> 1]; c = new THREE.Vector3(med(0), med(1), f.z + 0.5); }
  }
  const span = f.box ? Math.max(f.box[1] - f.box[0], f.box[3] - f.box[2], f.zmax - f.zmin) / 9 : (meta.floors.length > 1 || meta.path_m > 200 ? 3 : 1);
  controls.target.copy(c); camera.position.set(c.x - 3.5 * span, c.y - 7 * span, c.z + 6 * span); controls.update();
}
function clearWorld() { world.clear(); }
const CUT = () => FL().ceiling;
const clipRange = () => { const f = FL(); return `min="${(f.z + 0.5).toFixed(2)}" max="${(f.zmax + 3).toFixed(2)}" step="0.05" value="${CUT()}"`; };

function renderPicker() {
  const scanSel = datasets.length > 1 ? `<label>Scan <select id="scanSel">${datasets.map(d => `<option value="${d.id}" ${d.id === ds.id ? 'selected' : ''}>${d.title}</option>`).join('')}</select></label>` : '';
  const opt = ([f, j]) => `<option value="${j}" ${j === floorIx ? 'selected' : ''}>${f.name}</option>`;
  const areas = meta.floors.map((f, j) => [f, j]).filter(([f]) => f.kind === 'area');
  const floorSel = meta.floors.length > 1 ? `<label>View <select id="floorSel"><optgroup label="Floors">${levels().map(opt).join('')}<option value="-1" ${floorIx < 0 ? 'selected' : ''}>All floors</option></optgroup>
      ${areas.length ? `<optgroup label="Areas">${areas.map(opt).join('')}</optgroup>` : ''}</select></label>` : '';
  pick.innerHTML = scanSel + floorSel; pick.hidden = !(scanSel || floorSel);
  typeof scanPicker === 'function' && scanPicker();
  $('#scanSel') && ($('#scanSel').onchange = async (e) => { params.delete('floor'); await loadDataset(datasets.find(d => d.id === e.target.value)); renderPicker(); show(current); });
  $('#floorSel') && ($('#floorSel').onchange = (e) => { floorIx = +e.target.value; framed = false; show(current); });
  $('.brand .sub').textContent = ds.subtitle || '';
}

function cloudPanel(c, t, rgb) {
  const f = FL();
  clearWorld(); c.parts.forEach(p => world.add(p.points)); world.add(t.group); frame();
  const u = cloudMat.uniforms; u.mode.value = rgb ? (c.hasRGB ? 1 : 0) : 0; u.zmin.value = f.z; u.zmax.value = f.ceiling + 0.15; u.clipBot.value = f.zmin;
  ctl.innerHTML = (rgb ? '' : `<label>Color <select id="cmode"><option value="0">Intensity</option><option value="2">Height</option></select></label>`) + `
    <label>Point size <input id="psize" type="range" min="0.6" max="4" step="0.1" value="1.6"></label>
    ${rgb ? '<label>Color boost <input id="boost" type="range" min="1" max="2" step="0.05" value="1.3"></label>' : '<label>Intensity gain <input id="gain" type="range" min="0.5" max="4" step="0.1" value="1.5"></label>'}
    <label>Cut ceiling <input id="clip" type="range" ${clipRange()}></label>
    <label>Trajectory <input id="trj" type="checkbox" ${rgb ? '' : 'checked'}></label>
    <div id="leg"></div>` + (rgb ? `<p class="note">For photo-realistic texture, open the Gaussian splat or Building model tab — points ${meta.voxel_cm} cm apart cannot carry fine photo detail.</p>` : '');
  $('#psize').oninput = (e) => { u.size.value = +e.target.value; };
  $('#clip').oninput = (e) => { u.clipTop.value = +e.target.value; };
  $('#gain') && ($('#gain').oninput = (e) => { u.gain.value = +e.target.value; });
  $('#boost') && ($('#boost').oninput = (e) => { u.boost.value = +e.target.value; });
  u.clipTop.value = +$('#clip').value; u.size.value = +$('#psize').value;
  $('#trj').onchange = (e) => { t.group.visible = e.target.checked; }; t.group.visible = $('#trj').checked;
  const legend = () => { const leg = $('#leg'); if (!leg) return;
    leg.innerHTML = u.mode.value === 2 ? `<div class="legend" style="background:linear-gradient(90deg,#30123b,#4686fb,#1ae4b6,#a2fc3c,#fabb39,#e4460a,#7a0403)"></div>
      <div class="legend-labels"><span>${u.zmin.value.toFixed(1)} m</span><span>height</span><span>${u.zmax.value.toFixed(1)} m</span></div>` : ''; };
  $('#cmode') && ($('#cmode').onchange = (e) => { u.mode.value = +e.target.value; legend(); });
  legend();
}

const views = {
  async lidar() {
    const c = await loadCloud(); const t = await loadTraj();
    info.innerHTML = `<h2>LiDAR points</h2><p>${fmt(meta.n_raw)} raw returns from the Hesai 16-beam scanner, registered with the SLAM trajectory and thinned to a ${meta.voxel_cm} cm voxel grid.</p>`;
    cloudPanel(c, t, false);
    statRows([['Points shown', fmt(c.N)], ['Scan frames', fmt(meta.n_frames)], ['Duration', `${meta.duration_s} s`], ['Path length', `${meta.path_m} m`]]);
  },
  async rgb() {
    const c = await loadCloud(); const t = await loadTraj();
    info.innerHTML = `<h2>Colored points</h2><p>Each point takes its color from the three fisheye cameras (${fmt(meta.n_images)} photos), as a weighted blend of every photo that sees it unoccluded (closer and more central views count more).</p>
      <p class="note">${meta.rgb_note || ''}</p>`;
    cloudPanel(c, t, true);
    statRows([['Points shown', fmt(c.N)], ['Colored', meta.rgb_frac ? `${(100 * meta.rgb_frac).toFixed(1)} %` : '—'], ['Cameras', '3 × 5 MP fisheye']]);
  },
  async model() {
    const m = await loadModel(); const t = await loadTraj(); const f = FL();
    clearWorld(); world.add(m.group); world.add(t.group); t.group.visible = false; frame();
    info.innerHTML = `<h2>3D model</h2><p>${meta.model.method}</p><p class="note">Covers the well-scanned zone only (within ${meta.crop_m || 5} m of the walking path); areas seen just through doorways were left out rather than shown as fragments.</p>`;
    ctl.innerHTML = `
      <label>Shading <select id="shade"><option value="p">Photo color (unlit)</option><option value="c">Photo color + shading</option><option value="g">Gray (shaded)</option><option value="w">Wireframe</option></select></label>
      <label>Cut ceiling <input id="mclip" type="range" ${clipRange()}></label>
      <label>Trajectory <input id="trj" type="checkbox"></label>`;
    const top = new THREE.Plane(new THREE.Vector3(0, 0, -1), CUT()), bot = new THREE.Plane(new THREE.Vector3(0, 0, 1), -f.zmin);
    meshLit.clippingPlanes = [top, bot]; meshUnlit.clippingPlanes = [top, bot];
    $('#mclip').oninput = (e) => { top.constant = +e.target.value; };
    const setShade = (v) => { if (v === 'p') return setMeshMat(m.group, meshUnlit);
      meshLit.wireframe = v === 'w'; meshLit.vertexColors = v === 'c'; meshLit.color.set(v === 'c' ? 0xffffff : 0xcfcac0); meshLit.needsUpdate = true; setMeshMat(m.group, meshLit); };
    $('#shade').onchange = (e) => setShade(e.target.value); setShade('p');
    $('#trj').onchange = (e) => { t.group.visible = e.target.checked; };
    statRows([['Triangles', fmt(m.tris)], ['Method', meta.model.short]]);
  },
  async build() {
    if (!meta.structure) { clearWorld(); info.innerHTML = '<h2>Building model</h2><p class="note">The structural building model for this scan is not built yet.</p>'; ctl.innerHTML = ''; statRows([]); return; }
    const m = await loadBuild(); const t = await loadTraj(); const f = FL();
    clearWorld(); world.add(m.group); world.add(t.group); t.group.visible = false; frame();
    info.innerHTML = `<h2>Building model</h2><p>${meta.structure.note}</p>`;
    ctl.innerHTML = `<button class="btn" id="walkBtn">Walk in the building</button>
      <p class="note">Walk mode: WASD / arrow keys to move, Shift to run, mouse to look, Esc to exit. Desktop browsers only.</p>
      <label>Cut ceiling <input id="bclip" type="range" ${clipRange()}></label>
      <label>Trajectory <input id="trj" type="checkbox"></label>
      <p><a href="${base}${(buildFloors()[0] || {}).file || ''}" download>Download this floor (.glb)</a> · glTF 2.0, Y-up, metres</p>${blenderLinks()}`;
    const top = new THREE.Plane(new THREE.Vector3(0, 0, -1), CUT() + 0.5);
    m.group.traverse(o => { if (o.isMesh) o.material.clippingPlanes = [top]; });
    $('#bclip').value = CUT() + 0.5; $('#bclip').oninput = (e) => { top.constant = +e.target.value; };
    $('#trj').onchange = (e) => { t.group.visible = e.target.checked; };
    $('#walkBtn').onclick = () => { top.constant = 99; startWalk(m); };
    statRows([['Faces', fmt(meta.structure.faces)], ['Texture', `${meta.structure.res_cm} cm / texel`], ['Triangles shown', fmt(Math.round(m.tris))]]);
  },
  async video() {
    if (ds.id !== '2026-11-04') { clearWorld(); info.innerHTML = '<h2>LiDAR vs video</h2><p class="note">The video model covers the 3rd floor of the 4 Nov 2026 scan. Choose that scan above.</p>'; ctl.innerHTML = ''; statRows([]); return; }
    if (floorIx !== meta.main_floor) { floorIx = meta.main_floor; framed = false; renderPicker(); }
    const m = await loadModel(); const v = await loadVideo(); const t = await loadTraj(); const f = FL();
    clearWorld(); world.add(m.group); world.add(t.group); t.group.visible = false; setMeshMat(m.group, meshUnlit);
    if (!split.scene) { split.scene = new THREE.Scene(); setBg(); }
    split.scene.clear(); split.scene.add(v.group); split.on = true; placeSplitLabels();
    // camera on the part of the floor the video covered, from the south-west and above
    v.group.updateMatrixWorld(true); const bx = new THREE.Box3().setFromObject(v.group), c = bx.getCenter(new THREE.Vector3()), sz = bx.getSize(new THREE.Vector3());
    const D = Math.max(sz.x, sz.y) * 0.75; c.z = f.z + 0.5; framed = true;
    controls.target.copy(c); camera.position.set(c.x - 0.35 * D, c.y - 0.7 * D, c.z + 0.75 * D); controls.update();
    const V = v.info, A = V.align;
    info.innerHTML = `<h2>LiDAR vs video</h2><p>Left (top on a phone): the 3D model from the handheld LiDAR scan. Right (bottom): the same 3rd floor rebuilt from a 3½-minute walkthrough video by LingBot-Map, with no LiDAR at all. The video model was then scaled and aligned to the scan. Both views share one camera.</p>
      <p class="note">The video covers the north half of the floor (stairwell, the Room 319 corridor and the loop around the light well). Scores and details: <a href="compare.html#video">model comparison, section 05</a>.</p>`;
    ctl.innerHTML = `
      <label>Layout <select id="vlay"><option value="split">Side by side</option><option value="over">Overlaid (video over LiDAR)</option></select></label>
      <label>Video colour <select id="vcol"><option value="rgb">As filmed</option><option value="err">Error: distance to the LiDAR</option></select></label>
      <div id="vleg" hidden><div class="legend" style="background:linear-gradient(90deg,#f4f2ec,#d03b3b)"></div><div class="legend-labels"><span>0 cm</span><span>error</span><span>≥ 50 cm</span></div></div>
      <label>Cut ceiling <input id="vclip" type="range" ${clipRange()}></label>
      <label>Trajectory (LiDAR) <input id="trj" type="checkbox"></label>`;
    const top = new THREE.Plane(new THREE.Vector3(0, 0, -1), CUT()), bot = new THREE.Plane(new THREE.Vector3(0, 0, 1), -f.zmin);
    meshUnlit.clippingPlanes = [top, bot]; videoMat.clippingPlanes = [top, bot];
    $('#vclip').oninput = (e) => { top.constant = +e.target.value; };
    $('#vcol').onchange = (e) => { v.paint(e.target.value); $('#vleg').hidden = e.target.value !== 'err'; };
    $('#vlay').onchange = (e) => { const over = e.target.value === 'over'; split.on = !over;
      if (over) { split.scene.remove(v.group); world.add(v.group); } else { world.remove(v.group); split.scene.add(v.group); }
      resize(); placeSplitLabels(); };
    $('#trj').onchange = (e) => { t.group.visible = e.target.checked; };
    statRows([['LiDAR model', `${fmt(m.tris)} triangles`], ['Video model', `${fmt(v.tris)} triangles`], ['Video walk', `${Math.round(A.walk_length_m)} m, ${Math.round(V.video.seconds)} s`],
      ['Video vs LiDAR', `median ${Math.round(A.median_error_cm)} cm`]]);
  },
  async blueprint() {
    // the blueprint is registered to the 4 Nov 2026 scan: switch to it (the scan picker is hidden on this tab)
    if (ds.id !== '2026-11-04') { await loadDataset(datasets.find(d => d.id === '2026-11-04')); renderPicker(); scanPicker(); }
    const S = bpState, pr = S.show === 'print', I = await bpMeta(), M = I.models.find(m => m.id === (pr ? 'combined' : S.model)) || I.models[0];
    const b = pr ? await loadPrint() : await loadBlueprint(S.model), t = await loadTraj(), f = FL();
    clearWorld(); world.add(b.group); world.add(t.group); t.group.visible = false; frame();
    const PP = b.P;
    const printNote = pr ? `<p class="note">Printed at ${PP.scale}: ${PP.pieces[0].size_mm[0].toFixed(0)} × ${PP.pieces[0].size_mm[1].toFixed(0)} mm for the ground floor, ${PP.storey_mm} mm per storey; walls are thickened to ${PP.min_wall_mm} mm so they print, so interior walls look thicker than they are.</p>` : '';
    info.innerHTML = pr ? `<h2>Blueprint model · 3D print</h2><div id="bpdl"></div><p>A stackable 3D-print model made from the combined blueprint: one piece per storey and a roof cap, shown here at full size in the building. Each piece is the floor plate with that storey's walls (doorways open), stairs and landings; the perimeter walls end in a tongue that fits a groove under the next piece.</p>`
      : `<h2>Blueprint model</h2><div id="bpdl"></div><p>${I.note}</p><p class="note">${M.note}</p>`;
    if (pr) b.explode(S.explode);
    if (pr && !S.printFramed) {                                                     // whole stack in view, from the south-west and above
      b.group.updateMatrixWorld(true); const bx = new THREE.Box3().setFromObject(b.group), c = bx.getCenter(new THREE.Vector3()), sz = bx.getSize(new THREE.Vector3());
      const D = Math.max(sz.x, sz.y); controls.target.copy(c); camera.position.set(c.x - 0.45 * D, c.y - 0.55 * D, c.z + 0.5 * D); controls.update(); framed = true; }
    S.printFramed = pr;
    let det = null; if (!pr && S.detail && M.detail) { det = await loadBpFile(M.detail.file, M.detail.mb, 'furniture and fittings', M.detail.groups); world.add(det.group); }
    const allGroups = [...b.groups, ...(det ? det.groups : [])];
    const grpBoxes = allGroups.map((g, i) => `<label>${g.name} <input type="checkbox" data-g="${i}" ${S.hidden.has(g.name) ? '' : 'checked'}></label>`).join('');
    ctl.innerHTML = `
      <label>Show <select id="bps"><option value="revit" ${pr ? '' : 'selected'}>Revit model</option><option value="print" ${pr ? 'selected' : ''}>3D-print pieces</option></select></label>
      ${pr ? `<label>Explode floors <input id="bpx" type="range" min="0" max="8" step="0.1" value="${S.explode}"></label>` : ''}
      <label ${pr ? 'style="display:none"' : ''}>Model <select id="bpm">${I.models.map(m => `<option value="${m.id}" ${m.id === M.id ? 'selected' : ''}>${m.title}</option>`).join('')}</select></label>
      <label>Compare with <select id="bpo"><option value="none">Nothing (blueprint only)</option><option value="dev">LiDAR points, coloured by distance</option><option value="far">Only LiDAR points &gt; 10 cm off</option><option value="mesh">LiDAR 3D model (photo colour)</option></select></label>
      <div id="bpleg" hidden><div class="legend" style="background:linear-gradient(90deg,#2b6bb0 0%,#38a169 20%,#edc94a 50%,#d93333 100%)"></div><div class="legend-labels"><span>0</span><span>10 cm</span><span>25 cm</span><span>≥ 50 cm</span></div></div>
      <label>Blueprint opacity <input id="bpa" type="range" min="0" max="1" step="0.05" value="${S.opacity}"></label>
      <label>Cut ceiling <input id="bclip" type="range" ${clipRange()}></label>
      <label>Trajectory <input id="trj" type="checkbox"></label>
      <button class="btn" id="walkBtn">Walk in the ${pr ? 'print model' : 'blueprint'}</button>
      ${!pr && M.detail && bpDetailOk ? `<label>Furniture, casework, fittings (${M.detail.mb} MB) <input id="bpd" type="checkbox" ${S.detail ? 'checked' : ''}></label>` : ''}
      <details ${pr ? 'open' : ''}><summary>${pr ? 'Pieces' : 'Element groups'}</summary>${grpBoxes}</details>
      ${pr ? printNote : `<p class="note">For demonstration only: the architect's drawings are not published; the Revit model is not offered for download (the 3D-print files are, at the top).</p>`}`;
    {                                                                                 // STL downloads for printing, at the top of the panel in both modes
      const DL = await fetch('data/blueprint/print/downloads.json').then(r => r.ok ? r.json() : null).catch(() => null), nm = (f) => f.replace('blunt_hall_', '').replace('.stl', '').replace('floor', 'floor ');
      if (DL) $('#bpdl').innerHTML = `<div class="dlbox"><b>⬇ Download for 3D printing (STL)</b>` + Object.entries(DL).map(([sc, d]) =>
        `<a class="btn dl" href="data/blueprint/print/${d.zip}" download>All pieces at ${sc} · .zip ${d.mb} MB<small>largest piece ${d.bed}</small></a>`).join('')
        + (pr ? `<p>1:600 pieces one by one: ${PP.pieces.map(p => `<a href="data/blueprint/print/${p.file}" download>${nm(p.file)}</a>`).join(' · ')}</p>
        <p class="note">STL, millimetres, already in stacking position. Print flat, plate down, no supports (0.4 mm nozzle, 0.12–0.16 mm layers). The zip includes a printing guide.</p>`
          : `<p style="font-size:12px;color:var(--muted);margin:4px 0 0">Four floors + roof cap that stack. Set “Show” below to “3D-print pieces” to see them.</p>`) + `</div>`;
    }
    const top = new THREE.Plane(new THREE.Vector3(0, 0, -1), CUT()), bot = new THREE.Plane(new THREE.Vector3(0, 0, 1), floorIx < 0 || pr ? 99 : -(f.zmin - 0.05));
    if (pr) top.constant = 99;
    const mats = new Set(); for (const g of [b.group, det?.group]) g?.traverse(o => { if (o.isMesh) mats.add(o.material); });
    const opacity = (a) => { S.opacity = a; b.group.visible = a > 0.01; if (det) det.group.visible = a > 0.01; for (const m of mats) { const glass = m.userData.glass ??= m.transparent;
      m.transparent = glass || a < 0.99; m.opacity = (glass ? 0.35 : 1) * a; m.depthWrite = !m.transparent; m.needsUpdate = true; } };
    for (const m of [...mats, devMat, meshUnlit]) m.clippingPlanes = [top, bot];
    allGroups.forEach((g) => { g.visible = !S.hidden.has(g.name); });
    ctl.querySelectorAll('[data-g]').forEach(el => el.onchange = (e) => { const g = allGroups[+el.dataset.g]; g.visible = e.target.checked; S.hidden[e.target.checked ? 'delete' : 'add'](g.name); });
    let over = null;
    const overlay = async (v) => { S.overlay = v; if (over) world.remove(over.group); over = null; $('#bpleg').hidden = !(v === 'dev' || v === 'far');
      if (v === 'mesh') { const m = await loadModel(); setMeshMat(m.group, meshUnlit); over = m; }
      else if (v === 'dev' || v === 'far') { over = await loadDeviation(M.id, floorIx < 0 || f.kind === 'area' ? levels().map(([, j]) => j) : [floorIx]); over.setOff(v === 'far'); }
      if (over) world.add(over.group); stat(); };
    const stat = () => { const R = M.register || {}, C = M.check3d?.all || {};
      if (pr) return statRows([['Pieces', `${PP.pieces.length} (4 storeys + roof cap)`], ['Print scale', PP.scale], ['Triangles', fmt(Math.round(b.tris))],
        ['Plastic, all pieces', `${PP.pieces.reduce((a, p) => a + p.volume_cm3, 0).toFixed(0)} cm³`], ...(over?.n ? [['LiDAR points shown', fmt(over.n)]] : [])]);
      statRows([['Blueprint triangles', fmt(Math.round(b.tris + (det ? det.tris : 0)))], ['Fit to the scan walls', R.gated_median_cm != null ? `median ${R.gated_median_cm.toFixed(1)} cm` : '—'],
        ['LiDAR in the blueprint', C.in_blueprint_share != null ? `${Math.round(C.in_blueprint_share * 100)} %` : '—'],
        ['… within 10 cm', C.within_10cm != null ? `${Math.round(C.within_10cm * 100)} %` : '—'], ['… median distance', C.median_cm != null ? `${C.median_cm} cm` : '—'],
        ...(over?.n ? [['LiDAR points shown', fmt(over.n)]] : [])]); };
    $('#bpo').value = S.overlay; await overlay(S.overlay); opacity(S.opacity);
    $('#bpo').onchange = (e) => overlay(e.target.value);
    $('#bpm').onchange = (e) => { S.model = e.target.value; show('blueprint'); };
    $('#bps').onchange = (e) => { S.show = e.target.value; show('blueprint'); };
    $('#bpx') && ($('#bpx').oninput = (e) => { S.explode = +e.target.value; b.explode(S.explode); });
    $('#bpd') && ($('#bpd').onchange = (e) => { S.detail = e.target.checked; show('blueprint'); });
    $('#bpa').oninput = (e) => opacity(+e.target.value);
    $('#bclip').oninput = (e) => { top.constant = +e.target.value; };
    $('#trj').onchange = (e) => { t.group.visible = e.target.checked; };
    // walk: collide with the visible building shell, but not with doors (Revit models them closed)
    $('#walkBtn').onclick = () => { top.constant = 99; if (pr) { b.explode(0); if ($('#bpx')) $('#bpx').value = S.explode = 0; }
      startWalk({ ...b, colliders: allGroups.filter(g => g.visible && g.name !== 'Doors') }); };
  },
  async slam() {
    await drawSlam();
    info.innerHTML = `<h2>SLAM map</h2><p>Top-down occupancy map: wall hits in a horizontal slice ${meta.slam_map.slice}, with the SLAM-optimized walking path on this floor (green = start, blue = end).</p>`;
    ctl.innerHTML = `<p>${meta.slam_map.note}</p>`;
    statRows([['Poses', fmt(meta.n_frames)], ['Loop closures', meta.loop_closures ?? '—'], ['Grid', `${meta.slam_map.grid_cm} cm`], ['Path length', `${meta.path_m} m`]]);
  },
  async splat() {
    clearWorld();
    const ok = await showSplat().catch((e) => { console.error(e); return false; });
    info.innerHTML = ok ? `<h2>Gaussian splat</h2><p>${meta.splat.note}</p>` :
      `<h2>Gaussian splat</h2><p class="note">The Gaussian Splatting model for this scan is not built yet.</p>`;
    ctl.innerHTML = ''; statRows(ok ? [['Gaussians', fmt(meta.splat.n)], ['Training views', fmt(meta.splat.views)]] : []);
    splatActive = ok;
  },
};

// double-click to refocus orbit
const ray = new THREE.Raycaster(); ray.params.Points.threshold = 0.05;
renderer.domElement.addEventListener('dblclick', (e) => {
  const r = renderer.domElement.getBoundingClientRect();
  ray.setFromCamera(new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1), camera);
  const hit = ray.intersectObjects(world.children, true)[0]; if (hit) controls.target.copy(hit.point);
});

window.__bh = { camera, world, controls, scene, renderer, get walk() { return walkRef; } };
let current = 'lidar';
async function show(name) {
  current = name;
  document.querySelectorAll('#tabs button').forEach(b => b.classList.toggle('active', b.dataset.view === name));
  const is2d = name === 'slam';
  $('#slam2d').hidden = !is2d; viewport.style.visibility = is2d ? 'hidden' : 'visible';
  $('#help').style.display = is2d ? 'none' : '';
  if (name !== 'video' && split.on) { split.on = false; split.scene?.clear(); resize(); placeSplitLabels(); }
  if (name !== 'splat') { hideSplat(); splatActive = false; renderer.domElement.style.display = ''; }
  else renderer.domElement.style.display = 'none';
  scanPicker();
  try { await views[name](); } catch (e) { console.error(e); idle(); info.innerHTML = `<p class="note">Failed to load: ${e.message}</p>`; }
  const h = new URLSearchParams({ scan: ds.id, view: name }); if (meta.floors.length > 1) h.set('floor', floorIx < 0 ? 'all' : floorIx);
  history.replaceState(null, '', '#' + h.toString());
}
document.querySelectorAll('#tabs button').forEach(b => b.onclick = () => show(b.dataset.view));
// the scan picker belongs to the scan views (LiDAR, video ...), not to the Blueprint model tab
function scanPicker() { const l = $('#scanSel')?.closest('label'); if (l) l.style.display = current === 'blueprint' ? 'none' : ''; }
// the blueprint data (the architect's drawings) is kept out of the public repo: no data -> no tab
const bpOk = await fetch('data/blueprint/blueprint.json', { method: 'HEAD' }).then(r => r.ok && !(r.headers.get('content-type') || '').includes('html')).catch(() => false);
if (!bpOk) { document.querySelector('#tabs [data-view="blueprint"]')?.remove(); delete views.blueprint; }
await loadDataset(ds); renderPicker();
const legacyHash = location.hash.slice(1);
show(params.get('view') in views ? params.get('view') : (legacyHash in views ? legacyHash : 'lidar'));
