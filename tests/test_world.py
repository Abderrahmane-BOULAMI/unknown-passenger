import mujoco
import numpy as np
import pytest
import torch

from passenger import evaluate, export, imitate, ppo
from passenger.lqr import LQR, settle
from passenger.world import DT, NA, NJ, OBS, PRIV, World, build, gravity_in_body, reward, to_body, variants


def test_passenger_weighs_what_we_say_and_sits_where_we_say():
    a, b = build(0.0), build(12.0)
    assert b.body_mass.sum() - a.body_mass.sum() == pytest.approx(12, abs=2e-3)
    i = b.body("passenger").id
    assert np.allclose(b.body_ipos[i], 0)                 # once, the mass sat twice as far back as intended
    d = mujoco.MjData(b)
    d.qpos[:] = b.key_qpos[1]
    mujoco.mj_forward(b, d)
    back = d.xipos[i] - d.body("torso_link").xpos
    assert back[0] == pytest.approx(-.12, abs=.02) and back[2] == pytest.approx(.15, abs=.02)


def test_the_browser_gets_the_same_world():
    a, b = mujoco.MjModel.from_xml_string(export.world_xml()), build(10.0)
    for f in ("body_mass", "body_ipos", "body_inertia", "actuator_gainprm", "actuator_biasprm", "actuator_forcerange", "pair_friction", "key_qpos", "dof_armature"):
        assert np.allclose(getattr(a, f), getattr(b, f), atol=1e-6), f


def test_rotations():
    q = np.array([[1, 0, 0, 0], [np.cos(.1), np.sin(.1), 0, 0]])
    assert np.allclose(gravity_in_body(q)[0], [0, 0, -1])
    assert np.allclose(gravity_in_body(q)[1], [0, -np.sin(.2), -np.cos(.2)])
    assert np.allclose(to_body(q, np.array([[0, 0, -1.]] * 2)), gravity_in_body(q))


def test_observation_holds_no_secret():
    """Two robots in the same posture with different passengers must read the same sensors."""
    w = World([build(0.0), build(15.0)], 2, noise=0, delay=0, threads=1)
    o, h = w.observe(), w.privileged()
    assert o.shape == (2, OBS) and h.shape == (2, PRIV)
    assert np.array_equal(o[0], o[1]) and h[0, 4] != h[1, 4]


def test_push_lasts_a_fifth_of_a_second_and_moves_the_robot():
    w = World([build(0.0)], 2, noise=0, delay=0, lean=0, threads=1, seconds=99)
    w.push_end[:] = -1
    for t in range(12):
        w.force[:] = [[0, 0], [0, 150]] if t < 10 else 0
        w.step(np.zeros((2, NA)))
    assert abs(w.qvel[0, 1]) < .02 and w.qvel[1, 1] > .3


def test_falls_are_seen_and_robots_stand_up_again():
    w = World([build(0.0)], 4, threads=1, push=(400, 401), every=(1.0, 1.1))
    seen = 0
    for _ in range(150):
        fell, _, p = w.step(np.zeros((4, NA)))
        assert np.all(reward(w, fell, p)[fell] == -8)
        seen += fell.sum()
        w.reset(np.flatnonzero(fell))
        assert (w.qpos[fell, 2] > .7).all()
    assert seen


def test_worlds_differ_but_are_reproducible():
    a, b = (variants(6, np.random.default_rng(3)) for _ in range(2))
    ma, mb = ([m.body("passenger").mass[0] for m in x] for x in (a, b))
    assert ma == mb and len(set(ma)) == 6 and max(ma) <= 15


def test_slope_is_gravity_of_the_same_size():
    w = World([build(0.0)], 3, tilt=np.radians(5), threads=1)
    assert all(np.linalg.norm(m.opt.gravity) == pytest.approx(9.81) for m in w.models)


def test_classical_controller_stands_and_resists():
    m = build(0.0)
    q0, _ = settle(m)
    c = LQR(m, m.key_qpos[1])
    assert c.closed < 1
    w = World([m], 8, noise=0, delay=0, lean=0, threads=1, seconds=99, push=(39, 40), every=(1.0, 1.1))
    w.qpos[:] = q0
    assert not any(w.step(c.act(w))[0].any() for _ in range(100))


def test_limit_interpolates():
    ok = np.ones((1, len(evaluate.FORCES)))
    ok[0, 5:] = 0
    assert evaluate.limit(ok)[0] == pytest.approx(112.5)
    assert evaluate.limit(np.ones_like(ok))[0] == evaluate.FORCES[-1]


def test_memory_forgets_on_reset():
    mem, o = imitate.Memory(2), torch.ones(2, OBS)
    mem.clear(np.arange(2), o * 0)
    mem.push(o)
    assert mem.x[:, -1].eq(1).all() and mem.x[:, 0].eq(0).all()
    mem.clear(np.array([1]), o * 5)
    assert mem.x[1].eq(5).all() and mem.x[0, 0].eq(0).all()


def test_training_loops_run_and_reload(tmp_path):
    p = ppo.train(ppo.SEES, tmp_path / "e.pt", 64 * 8 * 12, n=64, horizon=8)
    o, h = torch.zeros(1, OBS), torch.zeros(1, PRIV)
    assert torch.allclose(p.eval().act(o, h), ppo.load(tmp_path / "e.pt").act(o, h))
    s = imitate.dagger(p, tmp_path / "s.pt", 64 * 8 * 3, n=64, horizon=8)
    x = torch.zeros(1, imitate.PAST, OBS)
    assert torch.allclose(s(o, x), imitate.load(tmp_path / "s.pt")(o, x))
    assert NJ == 29 and DT == .02
