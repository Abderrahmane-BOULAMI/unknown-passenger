"""Everything the browser needs: the world as text, a light robot skin, and the networks as numbers."""
from __future__ import annotations

import base64
import json

import mujoco
import numpy as np

from .imitate import PAST, Student
from .lqr import LQR
from .world import NA, NJ, SCALE, build, spec_of


def b64(a: np.ndarray, kind=np.float32) -> str:
    return base64.b64encode(np.asarray(a, dtype=kind).tobytes()).decode()


def world_xml() -> str:
    """The training world, without meshes, exactly as compiled."""
    s = spec_of(10.0)
    s.compile()
    return s.to_xml()


def skin(faces: int = 600) -> list[dict]:
    """Robot meshes thinned to a few hundred faces, in the frame of the body that carries them."""
    import fast_simplification
    m = build(0.0, visual=True)
    out = []
    for g in range(m.ngeom):
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        k = m.geom_dataid[g]
        if m.mesh(k).name == "logo_link":                # the maker's name stays with the maker
            continue
        v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]].astype(np.float32)
        f = m.mesh_face[m.mesh_faceadr[k]:m.mesh_faceadr[k] + m.mesh_facenum[k]].astype(np.int64)
        name = m.body(m.geom_bodyid[g]).name
        want = faces * (4 if name in ("torso_link", "pelvis") else 2 if "knee" in name or "hip" in name else 1)
        if len(f) > want:
            v, f = fast_simplification.simplify(v, f.astype(np.int32), target_reduction=1 - want / len(f))
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, m.geom_quat[g])
        v = v @ R.reshape(3, 3).T + m.geom_pos[g]
        rgba = m.mat_rgba[m.geom_matid[g]] if m.geom_matid[g] >= 0 else m.geom_rgba[g]
        out.append(dict(body=name, dark=bool(rgba[:3].mean() < .4), v=b64(v), f=b64(f, np.uint16)))
    return out


def layers(seq) -> list[dict]:
    return [dict(w=b64(x.weight.detach().numpy()), b=b64(x.bias.detach().numpy()), shape=list(x.weight.shape)) for x in seq if hasattr(x, "weight")]


def student(s: Student, probe: list[float]) -> dict:
    return dict(past=PAST, m=b64(s.norm.m.numpy()), s=b64(s.norm.v.sqrt().numpy() + 1e-3), embed=layers(s.embed), conv=layers(s.conv), head=layers(s.head), probe=b64(np.array(probe)))


def classical(mass: float = 0.0) -> dict:
    m = build(mass)
    c = LQR(m, m.key_qpos[1])
    return dict(K=b64(c.K), rows=list(c.K.shape), q0=b64(c.q0), u0=b64(c.u0))


def bundle(s: Student, probe: list[float]) -> str:
    m = build(10.0)
    return json.dumps(dict(xml=world_xml(), skin=skin(), student=student(s, probe), lqr=classical(), scale=SCALE.tolist(), na=NA, nj=NJ,
                           home=m.key_qpos[1].tolist(), homectrl=m.key_ctrl[1].tolist()), separators=(",", ":"))
