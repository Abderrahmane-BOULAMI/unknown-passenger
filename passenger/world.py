"""The robot, its passenger, and thousands of copies of both stepped in parallel.

Robot: Unitree G1 (29 joints, 33 kg) from MuJoCo Menagerie, position-controlled joints.
Passenger: a mass strapped to the torso that shifts its own weight, forward and
sideways, whenever it likes. The robot is never told how heavy it is or where it is.

Units are SI: metres, kilograms, seconds, newtons, radians.
"""
from __future__ import annotations

import copy
from pathlib import Path

import mujoco
import numpy as np
from mujoco import rollout

ROBOT = Path(__file__).resolve().parent.parent / "assets" / "unitree_g1" / "scene_mjx.xml"
NJ = 29                       # robot joints and actuators
NA = 15                       # joints the policy moves: 12 in the legs, 3 in the waist
SUBSTEPS = 5                  # physics at 250 Hz, control at 50 Hz
DT = 0.02
SCALE = np.array([.5, .3, .3, .5, .8, .3] * 2 + [.3, .2, .3])   # radians for an action of 1
REACH = np.array([0.08, 0.08])    # how far the passenger can shift, forward and sideways
KP = {"hip": 100., "knee": 150., "ankle": 40., "waist": 150.}      # joint stiffness, N m per rad
KV = {"hip": 2.5, "knee": 4., "ankle": 2., "waist": 4.}
SPEC = int(mujoco.mjtState.mjSTATE_CTRL | mujoco.mjtState.mjSTATE_XFRC_APPLIED)
FULL = mujoco.mjtState.mjSTATE_FULLPHYSICS


def spec_of(mass: float = 0.0, height: float = 0.15, visual: bool = False) -> mujoco.MjSpec:
    """The robot with a passenger of `mass` kg on its torso. A mass of 0 leaves a 1 g ghost."""
    spec = mujoco.MjSpec.from_file(str(ROBOT))
    if not visual:
        for g in list(spec.geoms):
            if g.type == mujoco.mjtGeom.mjGEOM_MESH:
                spec.delete(g)
        for me in list(spec.meshes):
            spec.delete(me)
        for g in spec.geoms:
            g.material = ""
        for x in [*spec.materials, *spec.textures]:             # 5 MB of sky per robot adds up
            spec.delete(x)
    for a in spec.actuators:
        for part, kp in KP.items():
            if part in a.name:
                lo, hi = a.forcerange
                a.set_to_position(kp=kp, kv=KV[part])
                a.forcerange = [lo, hi]
    m = max(mass, 1e-3)
    p = spec.body("torso_link").add_body(name="passenger", pos=[-0.12, 0, height], mass=m, ipos=[0, 0, 0], inertia=[m * .02, m * .02, m * .015], explicitinertial=True)
    p.add_geom(name="passenger", type=mujoco.mjtGeom.mjGEOM_ELLIPSOID, size=[.09, .13, .2], contype=0, conaffinity=0, mass=0, rgba=[.95, .45, .2, 1], group=2)
    for name, axis, reach in (("lean_x", [1, 0, 0], REACH[0]), ("lean_y", [0, 1, 0], REACH[1])):
        p.add_joint(name=name, type=mujoco.mjtJoint.mjJNT_SLIDE, axis=axis, range=[-reach, reach], limited=1, armature=0.05)
        a = spec.add_actuator(name=name, trntype=mujoco.mjtTrn.mjTRN_JOINT, target=name)
        w = 9.0                                    # the passenger moves at about 1.4 Hz, whatever its weight
        a.set_to_position(kp=(m + .05) * w * w, kv=2 * .8 * (m + .05) * w)
    for k in spec.keys:
        k.qpos = np.concatenate([np.asarray(k.qpos), [0, 0]])
        k.ctrl = np.concatenate([np.asarray(k.ctrl), [0, 0]])
    return spec


def build(mass: float = 0.0, height: float = 0.15, visual: bool = False) -> mujoco.MjModel:
    return spec_of(mass, height, visual).compile()


def variants(n: int, rng: np.random.Generator, max_mass: float = 15.0, randomise: bool = True) -> list[mujoco.MjModel]:
    """n copies of the world. Each differs in passenger, friction, motor strength and body mass."""
    out = []
    for _ in range(n):
        if not randomise:
            out.append(build(0.0) if not out else out[0])
            continue
        m = build(float(rng.uniform(0, max_mass)), height=float(rng.uniform(.05, .25)))
        m.pair_friction[:, :2] *= rng.uniform(.5, 1.2)
        gain = rng.uniform(.85, 1.15)
        m.actuator_gainprm[:NJ, 0] *= gain
        m.actuator_biasprm[:NJ, 1] *= gain
        m.actuator_biasprm[:NJ, 2] *= rng.uniform(.8, 1.2)
        torso = m.body("torso_link").id
        m.body_mass[torso] *= rng.uniform(.9, 1.1)
        m.body_ipos[torso, :2] += rng.uniform(-.015, .015, 2)
        out.append(m)
    return out


def gravity_in_body(q: np.ndarray) -> np.ndarray:
    """Direction of gravity seen by the pelvis, from quaternions (n, 4). Upright gives (0, 0, -1)."""
    w, x, y, z = q.T
    return np.stack([-2 * (x * z - w * y), -2 * (y * z + w * x), -(1 - 2 * (x * x + y * y))], 1)


def to_body(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    w, u = q[:, :1], -q[:, 1:]
    t = 2 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


OBS = 3 + 3 + NA + NJ + NA          # gravity, gyro, posture error, joint speeds, last action
PRIV = 3 + 1 + 1 + 2 + 2 + 2        # what only the simulator knows


class World:
    """A batch of independent robots. `step` takes (n, 15) actions and returns what the policy sees."""

    def __init__(self, models: list[mujoco.MjModel], n: int, seed: int = 0, threads: int = 2, noise: float = 1.0,
                 push: tuple[float, float] = (0, 0), every: tuple[float, float] = (2.0, 4.0), lean: float = 1.0,
                 delay: float = 0.5, seconds: float = 10.0, tilt: float = 0.0, forward: float = 0.0):
        self.n, self.rng, self.noise, self.push, self.every, self.lean = n, np.random.default_rng(seed), noise, push, every, lean
        self.forward = forward                       # share of pushes aimed at the front, the hard side
        self.pdelay, self.limit = delay, int(seconds / DT)
        self.models = [models[i % len(models)] for i in range(n)]
        self.model = m = models[0]
        self.nq, self.nv, self.nu, self.nbody = m.nq, m.nv, m.nu, m.nbody
        self.data = [mujoco.MjData(m) for _ in range(threads)]
        self.pool = rollout.Rollout(nthread=threads)
        self.home, self.homectrl = m.key_qpos[1].copy(), m.key_ctrl[1].copy()
        self.mass = np.array([mm.body("passenger").mass[0] for mm in self.models])
        self.seat = np.array([mm.body("passenger").pos[2] for mm in self.models])
        self.torso = m.body("torso_link").id
        if tilt:                                     # an unknown slope is gravity leaning over
            self.models = [copy.copy(mm) for mm in self.models]
            for mm in self.models:
                a, s = self.rng.uniform(0, 2 * np.pi), np.sin(tilt)
                mm.opt.gravity[:] = 9.81 * np.array([s * np.cos(a), s * np.sin(a), -np.cos(tilt)])
        self.state = np.zeros((n, mujoco.mj_stateSize(m, FULL)))
        self.ctrl = np.zeros((n, SUBSTEPS, self.nu + 6 * self.nbody))
        z = lambda *s: np.zeros((n, *s))  # noqa: E731
        self.last, self.held, self.force, self.lean_to = z(NA), z(NA), z(2), z(2)
        self.t, self.next_push, self.push_end, self.next_lean, self.late = z().astype(int), z().astype(int), z().astype(int), z().astype(int), z().astype(bool)
        self.reset(np.arange(n))

    @property
    def qpos(self): return self.state[:, 1:1 + self.nq]

    @property
    def qvel(self): return self.state[:, 1 + self.nq:1 + self.nq + self.nv]

    def _in(self, lo: float, hi: float, k: int) -> np.ndarray:
        return (self.rng.uniform(lo, hi, k) / DT).astype(int)

    def reset(self, i: np.ndarray) -> None:
        k = len(i)
        if not k:
            return
        self.state[i] = 0
        q = np.tile(self.home, (k, 1))
        q[:, 7:7 + NA] += self.rng.normal(0, .03, (k, NA)) * self.noise
        self.state[i, 1:1 + self.nq] = q
        self.state[i, 1 + self.nq:1 + self.nq + 6] = self.rng.normal(0, .08, (k, 6)) * self.noise
        self.last[i] = self.held[i] = 0
        self.force[i] = self.lean_to[i] = 0
        self.t[i], self.push_end[i] = 0, 0
        self.next_push[i] = self._in(1.0, self.every[1], k)
        self.next_lean[i] = self._in(.3, 1.5, k)
        self.late[i] = self.rng.random(k) < self.pdelay

    def step(self, action: np.ndarray):
        """Advance 20 ms. Returns (fell, timed_out, parts) with parts used by the reward."""
        a = np.clip(action, -1, 1)
        hit = np.flatnonzero(self.t >= self.next_push)
        if len(hit) and self.push[1] > 0:
            ang, mag = self.rng.uniform(0, 2 * np.pi, len(hit)), self.rng.uniform(*self.push, len(hit))
            ang = np.where(self.rng.random(len(hit)) < self.forward, self.rng.normal(0, .6, len(hit)), ang)
            self.force[hit] = np.stack([np.cos(ang), np.sin(ang)], 1) * mag[:, None]
            self.push_end[hit] = self.t[hit] + 10                              # 0.2 s
            self.next_push[hit] = self.t[hit] + self._in(*self.every, len(hit))
        self.force[self.t == self.push_end] *= 0
        mv = np.flatnonzero(self.t >= self.next_lean)
        if len(mv) and self.lean > 0:
            self.lean_to[mv] = self.rng.uniform(-1, 1, (len(mv), 2)) * REACH * self.lean
            self.next_lean[mv] = self.t[mv] + self._in(.4, 2.0, len(mv))
        used = np.where(self.late[:, None], self.held, a)                      # one-step delay for some robots
        self.held[:] = a
        self.ctrl[:, :, :self.nu] = self.homectrl
        self.ctrl[:, :, :NA] += (used * SCALE)[:, None]
        self.ctrl[:, :, NJ:NJ + 2] = self.lean_to[:, None]
        f = self.nu + 6 * self.torso
        self.ctrl[:, :, f:f + 2] = self.force[:, None]
        v0 = self.qvel[:, 6:6 + NJ].copy()
        st, _ = self.pool.rollout(self.models, self.data, self.state, self.ctrl, control_spec=SPEC, nstep=SUBSTEPS)
        bad = ~np.isfinite(st[:, -1]).all(1)
        self.state[:] = np.where(bad[:, None], self.state, st[:, -1])
        self.t += 1
        g = gravity_in_body(self.qpos[:, 3:7])
        fell = bad | (self.qpos[:, 2] < .52) | (g[:, 2] > -.6)
        parts = dict(g=g, rate=np.square(a - self.last).sum(1), size=np.square(a).sum(1), acc=np.square((self.qvel[:, 6:6 + NJ] - v0) / DT)[:, :NA].sum(1))
        self.last[:] = a
        return fell, self.t >= self.limit, parts

    def observe(self) -> np.ndarray:
        """Only what the robot can measure on board: an IMU and its joint encoders."""
        q, v, r = self.qpos, self.qvel, self.rng
        o = np.concatenate([gravity_in_body(q[:, 3:7]), v[:, 3:6] * .25, (q[:, 7:7 + NA] - self.home[7:7 + NA]), v[:, 6:6 + NJ] * .05, self.last], 1)
        if self.noise:
            s = np.concatenate([np.full(3, .02), np.full(3, .05), np.full(NA, .01), np.full(NJ, .04), np.zeros(NA)])
            o = o + r.normal(0, 1, o.shape) * s * self.noise
        return o.astype(np.float32)

    def privileged(self) -> np.ndarray:
        """Base speed, height, and the passenger: mass, position, speed, and the push itself."""
        q, v = self.qpos, self.qvel
        return np.concatenate([to_body(q[:, 3:7], v[:, :3]), q[:, 2:3] - .75, self.mass[:, None] / 15, q[:, -2:] * 10, v[:, -2:], self.force / 200], 1).astype(np.float32)


def reward(w: World, fell: np.ndarray, p: dict) -> np.ndarray:
    """Stay up, stay straight, stay calm. Stepping is allowed, it is only slightly untidy."""
    q, v = w.qpos, w.qvel
    lin, ang = np.square(v[:, :2]).sum(1), np.square(v[:, 3:6]).sum(1)
    pose = np.square(q[:, 7:7 + NA] - w.home[7:7 + NA]).sum(1)
    r = (.4 + .3 * np.exp(-np.square(p["g"][:, :2]).sum(1) / .02) + .2 * np.exp(-lin / .1) + .2 * np.exp(-pose / .3) + .1 * np.exp(-np.square(q[:, 2] - .75) / .003)
         - .01 * ang - .02 * p["rate"] - .005 * p["size"] - 2e-7 * p["acc"])
    return np.where(fell, -8.0, r).astype(np.float32)
