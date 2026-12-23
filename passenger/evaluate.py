"""Exams, all taken on worlds that no policy has trained on.

push map   how hard a shove each controller survives, by direction and passenger weight
exam       ten seconds of random shoves in random worlds, then the same with one thing made worse
scale      how well the passenger's weight can be read from inside the student, over time
"""
from __future__ import annotations

import numpy as np
import torch

from .imitate import Memory, Student
from .lqr import LQR
from .ppo import Policy
from .world import DT, NJ, World, build, variants

ANGLES = np.linspace(0, 2 * np.pi, 16, endpoint=False)
FORCES = np.arange(0, 476, 25)


class Driver:
    """The same interface for every controller."""

    def __init__(self, name: str, brain, w: World):
        self.brain, self.w = brain, w
        if isinstance(brain, Student):
            self.mem = Memory(w.n)
            self.mem.clear(np.arange(w.n), torch.from_numpy(w.observe()))

    @torch.no_grad()
    def act(self) -> np.ndarray:
        w = self.w
        if self.brain is None:                                  # hold the pose
            return np.zeros((w.n, 15))
        if isinstance(self.brain, LQR):
            return self.brain.act(w)
        o = torch.from_numpy(w.observe())
        if isinstance(self.brain, Student):
            self.mem.push(o)
            return self.brain(o, self.mem.x).numpy()
        assert isinstance(self.brain, Policy)
        return self.brain.act(o, torch.from_numpy(w.privileged())).numpy()


def push_map(brain, mass: float, repeats: int = 8, seed: int = 100, seconds: float = 5.0) -> np.ndarray:
    """Share of survivors, by angle and force. One 0.2 s push on the torso, two seconds in."""
    m = build(mass)
    A, F = np.meshgrid(np.arange(len(ANGLES)), np.arange(len(FORCES)), indexing="ij")
    a, f = np.tile(A.ravel(), repeats), np.tile(F.ravel(), repeats)
    w = World([m], len(a), seed=seed, delay=.5, seconds=99)
    d, dead = Driver("", brain, w), np.zeros(len(a), bool)
    xy = np.stack([np.cos(ANGLES[a]), np.sin(ANGLES[a])], 1) * FORCES[f][:, None]
    for t in range(int(seconds / DT)):
        w.push_end[:] = -1
        w.force[:] = xy if 100 <= t < 110 else 0
        fell, _, _ = w.step(d.act())
        dead |= fell
        w.reset(np.flatnonzero(fell))                           # keep the simulator healthy, the verdict is kept
    ok = np.zeros((len(ANGLES), len(FORCES)))
    np.add.at(ok, (a, f), ~dead)
    return ok / repeats


def limit(ok: np.ndarray) -> np.ndarray:
    """Force at which survival falls below one half, for each direction, by linear interpolation."""
    out = []
    for row in ok:
        k = int(np.argmax(row < .5)) if (row < .5).any() else len(row)
        if k == 0:
            out.append(0.0)
        elif k == len(row):
            out.append(float(FORCES[-1]))
        else:
            out.append(float(FORCES[k - 1] + (row[k - 1] - .5) / (row[k - 1] - row[k]) * 25))
    return np.array(out)


HARDER = {
    "as trained": {},
    "passenger of 20 kg": dict(mass=20.0),
    "slope of 5 degrees": dict(tilt=np.radians(5)),
    "slippery floor": dict(friction=.6),
    "motors 25% weaker": dict(strength=.75),
    "restless passenger": dict(lean=1.8),
}


def exam(brain, case: dict, n: int = 1024, seed: int = 900, push: float = 200) -> float:
    """Share of robots still standing after ten seconds and three to four shoves."""
    rng = np.random.default_rng(seed)
    ms = variants(128, rng) if "mass" not in case else [build(case["mass"], float(h)) for h in rng.uniform(.05, .25, 128)]
    for m in ms:
        if "friction" in case:
            m.pair_friction[:, :2] *= case["friction"]
        if "strength" in case:
            m.actuator_gainprm[:NJ, 0] *= case["strength"]
            m.actuator_biasprm[:NJ, 1:3] *= case["strength"]
            m.actuator_forcerange[:NJ] *= case["strength"]
    w = World(ms, n, seed=seed, push=(0, push), tilt=case.get("tilt", 0), lean=case.get("lean", 1.0), seconds=10)
    d, dead = Driver("", brain, w), np.zeros(n, bool)
    for _ in range(w.limit):
        fell, _, _ = w.step(d.act())
        dead |= fell
        w.reset(np.flatnonzero(fell))
    return float(1 - dead.mean())


def scale(student: Student, n: int = 2048, seed: int = 1700, seconds: float = 4.0) -> dict:
    """Fit a straight line from the student's inner signal to the passenger's weight, test it on other passengers."""
    w = World(variants(512, np.random.default_rng(seed)), n, seed=seed, push=(0, 0), seconds=99)
    d, alive = Driver("", student, w), np.ones(n, bool)
    keep, times = [], []
    for t in range(int(seconds / DT)):
        fell, _, _ = w.step(d.act())
        alive &= ~fell
        if t % 5 == 4:
            with torch.no_grad():
                keep.append(torch.tanh(student.feel(d.mem.x)).numpy())
            times.append((t + 1) * DT)
    world = np.arange(n) % 512
    tr, te, y = alive & (world < 358), alive & (world >= 358), w.mass
    curve, last = [], None
    for x in keep:
        X = np.concatenate([x, np.ones((n, 1))], 1)
        k = np.linalg.solve(X[tr].T @ X[tr] + 1e-2 * np.eye(X.shape[1]), X[tr].T @ y[tr])
        p = X[te] @ k
        curve.append(float(np.abs(p - y[te]).mean()))
        last = (p, y[te], k)
    p, truth, k = last
    return dict(times=times, error_kg=curve, guess_kg=float(np.abs(y[te] - y[tr].mean()).mean()), r2=float(1 - np.square(p - truth).sum() / np.square(truth - truth.mean()).sum()),
                points=np.stack([truth, p], 1)[:400].round(2).tolist(), passengers=int(len(set(world[te])))) | shoved(student, n, seed + 1)


def shoved(student: Student, n: int, seed: int) -> dict:
    """The same reading in rough conditions: one line for all moments of eight seconds of shoves.

    This is the line used by the page, where people push the robot whenever they like.
    """
    w = World(variants(512, np.random.default_rng(seed)), n, seed=seed, push=(0, 200), every=(1.0, 3.0), seconds=99)
    d, alive, X, who = Driver("", student, w), np.ones(n, bool), [], []
    for t in range(400):
        fell, _, _ = w.step(d.act())
        alive &= ~fell
        if t >= 50 and t % 20 == 0:
            with torch.no_grad():
                X.append(torch.tanh(student.feel(d.mem.x)).numpy()[alive])
            who.append(np.flatnonzero(alive))
    X, who = np.concatenate(X), np.concatenate(who)
    X, y, train = np.concatenate([X, np.ones((len(X), 1))], 1), w.mass[who], who % 512 < 358
    k = np.linalg.solve(X[train].T @ X[train] + 1e-1 * np.eye(X.shape[1]), X[train].T @ y[train])
    return dict(weights=k.tolist(), shoved_kg=float(np.abs(X[~train] @ k - y[~train]).mean()))
