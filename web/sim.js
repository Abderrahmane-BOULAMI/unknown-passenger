// The training world, stepped by MuJoCo itself in the browser, with the same networks and the same order of operations as Python.
import loadMujoco from "@mujoco/mujoco";

const bytes = s => Uint8Array.from(atob(s), c => c.charCodeAt(0));
export const f32 = s => new Float32Array(bytes(s).buffer);
export const u16 = s => new Uint16Array(bytes(s).buffer);
const elu = x => (x > 0 ? x : Math.exp(x) - 1);

function linear(L, x) {
  const [r, c] = L.shape, y = new Float32Array(r);
  for (let i = 0; i < r; i++) { let s = L.b[i]; const o = i * c; for (let j = 0; j < c; j++) s += L.w[o + j] * x[j]; y[i] = s; }
  return y;
}
function conv(L, X) {                       // X: [channel][time], stride 2
  const [o, c, k] = L.shape, T = Math.floor((X[0].length - k) / 2) + 1, Y = [];
  for (let i = 0; i < o; i++) { const y = new Float32Array(T);
    for (let t = 0; t < T; t++) { let s = L.b[i]; for (let j = 0; j < c; j++) for (let q = 0; q < k; q++) s += L.w[(i * c + j) * k + q] * X[j][2 * t + q]; y[t] = elu(s); }
    Y.push(y); }
  return Y;
}
const unpack = a => a.map(l => ({ w: f32(l.w), b: f32(l.b), shape: l.shape }));

export class Student {
  constructor(p) { this.past = p.past; this.m = f32(p.m); this.s = f32(p.s); this.embed = unpack(p.embed); this.conv = unpack(p.conv); this.head = unpack(p.head); this.probe = f32(p.probe); this.mem = null; this.k = 0; }
  norm(o) { return o.map((v, i) => Math.max(-8, Math.min(8, (v - this.m[i]) / this.s[i]))); }
  start(o) { const e = linear(this.embed[0], this.norm(o)).map(elu); this.mem = Array.from({ length: this.past }, () => e); this.k = 0; }
  act(o) {
    const n = this.norm(o);
    if (this.k++ % 2 === 0) { this.mem.shift(); this.mem.push(linear(this.embed[0], n).map(elu)); }
    let X = Array.from({ length: this.mem[0].length }, (_, c) => Float32Array.from(this.mem, e => e[c]));
    X = conv(this.conv[1], conv(this.conv[0], X));
    const flat = new Float32Array(X.length * X[0].length); X.forEach((r, i) => flat.set(r, i * r.length));
    const z = linear(this.conv[2], flat).map(Math.tanh);
    let kg = this.probe[z.length]; for (let i = 0; i < z.length; i++) kg += z[i] * this.probe[i];
    this.kg = kg;
    let y = new Float32Array(n.length + z.length); y.set(n); y.set(z, n.length);
    this.head.forEach((L, i) => { y = linear(L, y); if (i < this.head.length - 1) y = y.map(elu); });
    return y;
  }
}

export class Sim {
  static async create(D, wasmBinary) { const M = await loadMujoco({ wasmBinary }); return new Sim(M, D); }
  constructor(M, D) {
    this.M = M; this.D = D; this.model = M.MjModel.from_xml_string(D.xml); this.data = new M.MjData(this.model);
    this.na = D.na; this.nj = D.nj; this.names = {}; for (let i = 0; i < this.model.nbody; i++) this.names[this.model.body(i).name] = i;
    this.torso = this.names.torso_link; this.rider = this.names.passenger;
    this.student = new Student(D.student); const L = D.lqr; this.lqr = { K: f32(L.K), r: L.rows[0], c: L.rows[1], q0: f32(L.q0), u0: f32(L.u0) };
    this.mode = "student"; this.lean = 1; this.setMass(10); this.reset();
  }
  setMass(kg) {
    const m = Math.max(kg, 1e-3), md = this.model, r = this.rider, w = 9;
    this.mass = kg; md.body_mass[r] = m; md.body_inertia.set([m * .02, m * .02, m * .015], 3 * r);
    for (let k = 0; k < 2; k++) { const a = this.nj + k, kp = (m + .05) * w * w, kv = 1.6 * (m + .05) * w, n = md.actuator_gainprm.length / md.nu;
      md.actuator_gainprm[a * n] = kp; md.actuator_biasprm[a * n + 1] = -kp; md.actuator_biasprm[a * n + 2] = -kv; }
    const d = this.data, q = d.qpos.slice(), v = d.qvel.slice(), t = d.time; this.M.mj_setConst(md, d); d.qpos.set(q); d.qvel.set(v); d.time = t; this.M.mj_forward(md, d);
  }
  reset() {
    const d = this.data; this.M.mj_resetData(this.model, d); d.qpos.set(this.D.home); d.ctrl.set(this.D.homectrl); d.qvel.fill(0); this.M.mj_forward(this.model, d);
    if (this.mode === "lqr") { for (let i = 0; i < d.qpos.length; i++) d.qpos[i] = this.lqr.q0[i]; this.M.mj_forward(this.model, d); }
    this.last = new Float32Array(this.na); this.t = 0; this.force = [0, 0]; this.left = 0; this.nextLean = 40; this.leanTo = [0, 0]; this.fell = false; this.student.start(this.observe());
  }
  gravity() { const [w, x, y, z] = this.data.qpos.subarray(3, 7); return [-2 * (x * z - w * y), -2 * (y * z + w * x), -(1 - 2 * (x * x + y * y))]; }
  observe() {
    const { qpos: q, qvel: v } = this.data, na = this.na, o = new Float32Array(6 + 2 * na + this.nj); o.set(this.gravity());
    for (let i = 0; i < 3; i++) o[3 + i] = v[3 + i] * .25;
    for (let i = 0; i < na; i++) { o[6 + i] = q[7 + i] - this.D.home[7 + i]; o[6 + na + this.nj + i] = this.last[i]; }
    for (let i = 0; i < this.nj; i++) o[6 + na + i] = v[6 + i] * .05;
    return o;
  }
  classical() {
    const { K, r, c, q0, u0 } = this.lqr, { qpos: q, qvel: v } = this.data, a = [q0[3], -q0[4], -q0[5], -q0[6]], b = q.subarray(3, 7);
    const e = [a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3], a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2], a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1], a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0]], s = e[0] < 0 ? -2 : 2;
    const x = [q[2] - q0[2], s * e[1], s * e[2], s * e[3]]; for (let i = 7; i < q.length; i++) x.push(q[i] - q0[i]); for (let i = 0; i < v.length; i++) x.push(v[i]);
    return Float32Array.from({ length: r }, (_, i) => { let u = u0[i]; for (let j = 0; j < c; j++) u -= K[i * c + j] * x[j]; return u / this.D.scale[i]; });
  }
  push(fx, fy) { this.force = [fx, fy]; this.left = 10; }
  step() {                                  // 20 ms
    const d = this.data, a = this.mode === "pose" ? new Float32Array(this.na) : this.mode === "lqr" ? this.classical() : this.student.act(this.observe());
    if (this.mode !== "student") this.student.act(this.observe());
    if (this.t >= this.nextLean) { this.leanTo = [0, 1].map(() => (Math.random() * 2 - 1) * .08 * this.lean); this.nextLean = this.t + 20 + Math.floor(Math.random() * 80); }
    d.ctrl.set(this.D.homectrl);
    for (let i = 0; i < this.na; i++) { this.last[i] = Math.max(-1, Math.min(1, a[i])); d.ctrl[i] += this.last[i] * this.D.scale[i]; }
    d.ctrl[this.nj] = this.leanTo[0]; d.ctrl[this.nj + 1] = this.leanTo[1];
    const on = this.left > 0 ? 1 : 0; this.left--; d.xfrc_applied[6 * this.torso] = this.force[0] * on; d.xfrc_applied[6 * this.torso + 1] = this.force[1] * on;
    for (let i = 0; i < 5; i++) this.M.mj_step(this.model, d);
    this.t++; if (d.qpos[2] < .52 || this.gravity()[2] > -.6) this.fell = true;
  }
}
