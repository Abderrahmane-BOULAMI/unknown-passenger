"""python -m passenger train | exam | web | watch"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
MODELS, RESULTS = ROOT / "models", ROOT / "results"
MASSES = [0, 5, 10, 15, 20]


def brains() -> dict:
    from . import imitate, ppo
    from .lqr import LQR
    from .world import build
    need = [MODELS / f"{n}.pt" for n in ("expert", "reflex", "student")]
    missing = [p.name for p in need if not p.exists()]
    if missing:
        raise FileNotFoundError(f"missing {', '.join(missing)} in models/. Run: python -m passenger train")
    m = build(0.0)
    return dict(pose=None, lqr=LQR(m, m.key_qpos[1]), reflex=imitate.load(need[1]), student=imitate.load(need[2]), expert=ppo.load(need[0]))


def cmd_train(a) -> None:
    from . import imitate, ppo
    k = .02 if a.quick else 1.0
    out = MODELS / "quick" if a.quick else MODELS
    print("1/3 the expert, who sees everything")
    ppo.train(ppo.SEES, out / "stage1.pt", 14e6 * k)
    ppo.train(ppo.SEES, out / "stage2.pt", 36e6 * k, start=out / "stage1.pt", seed=6)
    # without this last lesson the robot steps backwards very well and forwards very badly
    expert = ppo.train(ppo.SEES, out / "expert.pt", 20e6 * k, start=out / "stage2.pt", seed=9, level=130, forward=.5)
    print("2/3 the student, who only feels")
    imitate.dagger(expert, out / "student.pt", 16e6 * k, push=220)
    print("3/3 the same student without memory")
    imitate.dagger(expert, out / "reflex.pt", 16e6 * k, push=220, memory=False)


def cmd_exam(a) -> None:
    from .evaluate import HARDER, exam, limit, push_map, scale
    B, R = brains(), dict(masses=MASSES, maps={}, exam={}, share={})
    for name, b in B.items():
        R["maps"][name] = [limit(push_map(b, m, repeats=2 if a.quick else 8)).round(1).tolist() for m in MASSES]
        R["exam"][name] = {c: round(exam(b, k, n=128 if a.quick else 1024), 4) for c, k in HARDER.items()}
        print(f"{name:8}", [round(sum(x) / len(x)) for x in R["maps"][name]], R["exam"][name], flush=True)
    R["scale"] = scale(B["student"], n=512 if a.quick else 2048)
    print("weight error", round(R["scale"]["error_kg"][-1], 2), "kg, blind guess", round(R["scale"]["guess_kg"], 2), "kg")
    dest = RESULTS / ("quick.json" if a.quick else "summary.json")
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(json.dumps(R, indent=1))
    print("written", dest)


def cmd_web(a) -> None:
    import subprocess

    from .export import bundle
    from .story import tell
    f = RESULTS / "summary.json"
    if not f.exists():
        raise FileNotFoundError("results/summary.json is missing. Run: python -m passenger exam")
    if not (ROOT / "web" / "node_modules").exists():
        raise FileNotFoundError("the page builder needs its packages once: cd web && npm install")
    R = json.loads(f.read_text())
    b = json.loads(bundle(brains()["student"], R["scale"]["weights"]))
    b["results"] = R | {"text": tell(R)}
    (ROOT / "web" / "bundle.json").write_text(json.dumps(b))
    subprocess.run(["node", "build.mjs", "bundle.json", "../docs/index.html", a.repo], cwd=ROOT / "web", check=True)


def cmd_watch(a) -> None:
    import time

    import mujoco
    import mujoco.viewer

    from .evaluate import Driver
    from .world import DT, World, build
    if not 0 <= a.mass <= 40:
        raise ValueError("the passenger must weigh between 0 and 40 kg")
    m = build(a.mass, visual=True)
    w = World([m], 1, push=(0, a.push), seconds=1e6, threads=1)
    d, data = Driver("", brains()[a.who], w), mujoco.MjData(m)
    with mujoco.viewer.launch_passive(m, data) as v:
        while v.is_running():
            fell, _, _ = w.step(d.act())
            if fell[0]:
                time.sleep(1)
                w.reset([0])
            data.qpos[:], data.qvel[:] = w.qpos[0], w.qvel[0]
            mujoco.mj_forward(m, data)
            v.sync()
            time.sleep(DT)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m passenger", description="A humanoid balances an unknown, fidgeting passenger.")
    s = p.add_subparsers(dest="cmd", required=True)
    for n, h in (("train", "train the expert and both students (about four hours on two CPU cores, no GPU)"), ("exam", "measure every controller (about 20 minutes)")):
        s.add_parser(n, help=h).add_argument("--quick", action="store_true", help="a smoke run of a few minutes, results are not meaningful")
    s.add_parser("web", help="build docs/index.html").add_argument("--repo", default="https://github.com/Abderrahmane-BOULAMI/unknown-passenger")
    w = s.add_parser("watch", help="open a window and watch")
    w.add_argument("--who", choices=["pose", "lqr", "reflex", "student", "expert"], default="student")
    w.add_argument("--mass", type=float, default=10)
    w.add_argument("--push", type=float, default=150)
    a = p.parse_args(argv)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    try:
        dict(train=cmd_train, exam=cmd_exam, web=cmd_web, watch=cmd_watch)[a.cmd](a)
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
