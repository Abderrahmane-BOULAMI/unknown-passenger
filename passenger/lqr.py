"""The classical answer: a linear quadratic regulator around the standing pose.

It reads the full, noise-free state, which the real robot never has. That is on purpose:
the learned policies must be compared with the strongest simple controller, not a weak one.
"""
from __future__ import annotations

import mujoco
import numpy as np
from scipy.linalg import solve_discrete_are

from .world import NA, NJ, SCALE, SUBSTEPS, World


def settle(m: mujoco.MjModel) -> tuple[np.ndarray, np.ndarray]:
    """Posture and joint targets for which gravity, contacts and motors cancel out."""
    d = mujoco.MjData(m)
    q = m.key_qpos[1].copy()
    leg = [[m.joint(f"{s}_{j}_joint").qposadr[0] for j in ("hip_pitch", "knee", "ankle_pitch")] for s in ("left", "right")]

    def ahead(th: float) -> float:
        """Lean the whole body by th with the feet flat; how far is the mass ahead of the ankles?"""
        q[3:7] = [np.cos(th / 2), 0, np.sin(th / 2), 0]
        for h, k, a in leg:
            q[a] = -(th + q[h] + q[k])
        d.qpos[:] = q
        mujoco.mj_forward(m, d)
        return d.subtree_com[1][0] - .5 * (d.body("left_ankle_roll_link").xpos[0] + d.body("right_ankle_roll_link").xpos[0])

    lo, hi = -.3, .3
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if ahead(mid) < .03 else (lo, mid)
    best, f = None, np.inf
    for z in np.linspace(-.03, .03, 1201):                 # height at which the floor carries the weight
        d.qpos[:] = q
        d.qpos[2] = q[2] + z
        d.qvel[:] = d.qacc[:] = 0
        mujoco.mj_forward(m, d)
        d.qacc[:] = 0
        mujoco.mj_inverse(m, d)
        if abs(d.qfrc_inverse[2]) < f:
            best, f, qf = d.qpos.copy(), abs(d.qfrc_inverse[2]), d.qfrc_inverse.copy()
    kp = m.actuator_gainprm[:NJ, 0]
    ctrl = m.key_ctrl[1].copy()
    ctrl[:NJ] = best[7:7 + NJ] + qf[6:6 + NJ] / kp        # position motors need an offset to push
    return best, ctrl


class LQR:
    """Gain computed for one passenger weight; `mass_known` says whether it is the right one."""

    def __init__(self, m: mujoco.MjModel, home: np.ndarray):
        self.q0, c0 = settle(m)
        self.u0, self.home, self.nv = c0[:NA] - home[7:7 + NA], home, m.nv
        d = mujoco.MjData(m)
        d.qpos[:], d.ctrl[:] = self.q0, c0
        nx = 2 * m.nv
        A, B = np.zeros((nx, nx)), np.zeros((nx, m.nu))
        mujoco.mjd_transitionFD(m, d, 1e-6, True, A, B, None, None)
        Ad, Bd = np.eye(nx), np.zeros((nx, m.nu))
        for _ in range(SUBSTEPS):
            Bd = A @ Bd + B
            Ad = A @ Ad
        drop = [0, 1]                                       # where the robot stands does not matter
        keep = np.array([i for i in range(nx) if i not in drop])
        Ad, Bd = Ad[np.ix_(keep, keep)], Bd[np.ix_(keep, range(NA))]
        d.qpos[:] = self.q0
        mujoco.mj_forward(m, d)
        jac, foot = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        mujoco.mj_jacSubtreeCom(m, d, jac, 1)
        for b in ("left_ankle_roll_link", "right_ankle_roll_link"):
            f = np.zeros((3, m.nv))
            mujoco.mj_jacBodyCom(m, d, f, None, m.body(b).id)
            foot += f / 2
        J = (jac - foot)[:2]
        Q = np.zeros((nx, nx))
        Q[:m.nv, :m.nv] = 2000 * J.T @ J + np.diag([0, 0, 1, 20, 20, 5] + [1.] * NJ + [0, 0])
        Q[m.nv:, m.nv:] = 100 * J.T @ J + 1e-2 * np.eye(m.nv)
        Q = Q[np.ix_(keep, keep)] + 1e-8 * np.eye(len(keep))
        Ad = Ad * .9995
        P = solve_discrete_are(Ad, Bd, Q, np.eye(NA) * 1.0)
        self.K, self.keep = np.linalg.solve(np.eye(NA) + Bd.T @ P @ Bd, Bd.T @ P @ Ad), keep
        self.closed = float(np.abs(np.linalg.eigvals(Ad - Bd @ self.K)).max())

    def act(self, w: World) -> np.ndarray:
        q, v = w.qpos, w.qvel
        # orientation error as a small rotation vector in the body frame
        a, b = self.q0[3:7] * [1, -1, -1, -1], q[:, 3:7]
        e = np.stack([a[0] * b[:, 0] - a[1] * b[:, 1] - a[2] * b[:, 2] - a[3] * b[:, 3],
                      a[0] * b[:, 1] + a[1] * b[:, 0] + a[2] * b[:, 3] - a[3] * b[:, 2],
                      a[0] * b[:, 2] - a[1] * b[:, 3] + a[2] * b[:, 0] + a[3] * b[:, 1],
                      a[0] * b[:, 3] + a[1] * b[:, 2] - a[2] * b[:, 1] + a[3] * b[:, 0]], 1)
        e *= np.where(e[:, :1] < 0, -1, 1)
        x = np.concatenate([q[:, :3] - self.q0[:3], 2 * e[:, 1:], q[:, 7:] - self.q0[7:], v], 1)[:, self.keep]
        return (self.u0 - x @ self.K.T) / SCALE
