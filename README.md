<p align="center"><a href="https://abderrahmane-boulami.github.io/unknown-passenger/"><img src="docs/hero.png" alt="A humanoid robot carrying a green passenger, pushed by a red arrow, standing on a map of the pushes it can survive" width="100%"></a></p>

# Unknown passenger

**A humanoid robot carries someone. Nobody told it how heavy they are, or that they fidget. Can it stay up when you push it?**

**[Push it yourself](https://abderrahmane-boulami.github.io/unknown-passenger/)**: the page runs the real physics (MuJoCo) and the trained network live in your browser. Pick a passenger, drag on the floor, let go.

[![tests](https://github.com/Abderrahmane-BOULAMI/unknown-passenger/actions/workflows/tests.yml/badge.svg)](https://github.com/Abderrahmane-BOULAMI/unknown-passenger/actions/workflows/tests.yml)

An exoskeleton that balances on its own has this problem every day: most of what it carries is a person it cannot measure, who moves without warning. This project studies a small, clean version of it: a Unitree G1 model (33 kg, 29 joints) with a sliding mass of 0 to 15 kg on its back.

## Results

Strongest push survived, 0.2 s on the torso, averaged over 16 directions:

| Controller | What it reads | No passenger | 10 kg | 15 kg | 20 kg, never seen in training |
|---|---|---:|---:|---:|---:|
| Holds its pose | nothing | 0 N | 0 N | 0 N | 0 N |
| Classical (LQR), designed for the robot alone | the exact state | 65 N | 58 N | 0 N | 0 N |
| Student without memory | the same, present instant only | 171 N | 192 N | 173 N | 102 N |
| **Learned student** | **IMU and joint sensors, noisy** | **179 N** | **217 N** | **201 N** | **152 N** |
| Learned expert | everything, passenger included | 217 N | 254 N | 251 N | 217 N |

<p align="center"><img src="docs/pushes.png" alt="Push maps of four controllers, one line per passenger weight" width="96%"></p>

With a 10 kg passenger, the learned robot survives 217 N on average, against 58 N for a classical controller that reads the exact state of the simulator but was designed for the robot alone. The same network without its memory of the last second survives 192 N. The shape is not round: 242 N from behind, 275 N from the front. At 20 kg, a third more than it ever trained with, the learned robot still holds 152 N.

**It weighs its passenger without a scale.** The student is never told the weight and nobody asked it to work it out. Yet a straight line drawn through its inner signal reads the weight within 1.4 kg after four seconds, on 154 passengers the line had never met. Guessing the average weight every time would be 3.7 kg off. The reading is sharpest around 0.8 seconds (1.0 kg), as the robot settles under the load, then blurs when the passenger starts to fidget. Under constant shoves it is 1.6 kg off, and that is the version at the top of the page.

<p align="center"><img src="docs/scale.png" alt="Error of the weight read inside the network, over time" width="66%"></p>

**Then life gets harder.** Share of robots still standing after ten seconds of shoves up to 200 N:

| | Pose | Classical | No memory | **Student** | Expert |
|---|---:|---:|---:|---:|---:|
| as trained | 0% | 3% | 60% | 71% | 85% |
| passenger of 20 kg | 0% | 0% | 15% | 34% | 60% |
| slope of 5 degrees | 0% | 1% | 10% | 21% | 52% |
| slippery floor | 0% | 4% | 57% | 67% | 80% |
| motors 25% weaker | 0% | 3% | 22% | 29% | 44% |
| restless passenger | 0% | 2% | 58% | 68% | 79% |

## How it learns

```mermaid
flowchart LR
  A[256 different worlds<br/>passenger, floor, motors, delay] --> B[Expert<br/>sees everything<br/>reinforcement learning, PPO]
  B -- shows what it would do --> C[Student<br/>IMU and joint angles only<br/>imitation learning, DAgger]
  C --> D[Exams on unseen worlds]
  E[LQR<br/>reads the exact state] --> D
  C --> F[Your browser]
```

| File | Role |
|---|---|
| `passenger/world.py` | robot, passenger, sensors, noise, delays, reward, all robots stepped in parallel |
| `passenger/ppo.py` | reinforcement learning, written from scratch |
| `passenger/imitate.py` | the student: one second of memory, learning from the expert |
| `passenger/lqr.py` | the classical controller, linearised around the standing pose |
| `passenger/evaluate.py` | push maps, exams, and the hidden scale |
| `web/` | the live page: MuJoCo in WebAssembly, three.js, the same network in plain JavaScript |

Everything was trained on two CPU cores: about 100 million simulated steps, or 23 days of standing.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest -q                                              # 12 tests, about one minute

python -m passenger watch --mass 12 --push 200         # a window, with the trained student
python -m passenger exam                               # every number of this page
python -m passenger train                              # about four hours on two CPU cores
```

Try `--who lqr` or `--who pose` to see the others fall. Trained networks are in `models/`.

## Two mistakes worth telling

**The passenger sat in the wrong place.** Its centre of mass was twice as far back as the code said, because MuJoCo copies the body position into the inertia frame when that frame is left empty. Training still worked, only badly. It came out when the browser version and the Python version disagreed by 2.6 mm after the very first step. A test now checks where the passenger sits.

**The robot could not step forward.** After 36 million steps without a passenger it survived 225 N from the front and only 62 N from behind. The average hid it, the push map did not. A last lesson with half of the pushes from behind fixed it.

## Limits

- Simulation only. Nothing here was tested on a real robot, and it says nothing about safety with a person.
- The passenger is a sliding mass, not a body with arms and legs, and it is lighter than the robot. In an exoskeleton it is the opposite.
- The robot stands and steps to save itself. It does not walk.
- The classical controller is a plain LQR designed around the robot alone. It cannot take a step. I tried to redesign it with the 10 kg passenger in its model: it fell from the starting pose, and I did not tune it further. Predictive control with step planning would be a fairer rival.
- One training run per policy, so small differences mean nothing.
- The first 14 million steps of the expert shipped here were learned with the misplaced passenger, then corrected. `train` runs the same recipe with the right passenger from the start.

## Credits

Robot model: [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie), Unitree G1, BSD 3-Clause, visual meshes thinned. Physics: [MuJoCo](https://github.com/google-deepmind/mujoco), Apache 2.0. Page: [three.js](https://threejs.org), MIT, and the Barlow typeface, SIL Open Font License. Code of this project under MIT.
