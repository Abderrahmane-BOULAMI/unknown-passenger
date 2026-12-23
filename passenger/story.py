"""The sentences of the page, written from the results so that text and numbers cannot drift apart."""
from __future__ import annotations


def mean(x: list[float]) -> float:
    return sum(x) / len(x)


def tell(R: dict) -> dict[str, str]:
    M, i10, i20 = R["maps"], R["masses"].index(10), R["masses"].index(20)
    n = lambda who, i: round(mean(M[who][i]))
    front, back = round(M["student"][i10][0]), round(M["student"][i10][8])
    e, s = R["exam"], R["scale"]
    p = lambda v: f"{round(100 * v)}%"
    best = min(range(len(s["times"])), key=lambda k: s["error_kg"][k])
    worst = min((c for c in e["student"] if c != "as trained"), key=lambda c: e["student"][c])
    return dict(
        push=f"With a 10 kg passenger, the learned robot survives {n('student', i10)} N on average, against {n('lqr', i10)} N for a classical controller that reads the exact state of the simulator but was designed for the robot alone. "
             f"The same network without its memory of the last second survives {n('reflex', i10)} N. The shape is not round: {front} N from behind, {back} N from the front. "
             f"At 20 kg, a third more than it ever trained with, the learned robot still holds {n('student', i20)} N.",
        scale=f"The student is never told the weight and nobody asked it to work it out. Yet a straight line drawn through its inner signal reads the weight within {s['error_kg'][-1]:.1f} kg after four seconds, "
              f"on {s['passengers']} passengers the line had never met. Guessing the average weight every time would be {s['guess_kg']:.1f} kg off. The reading is sharpest around {s['times'][best]:.1f} seconds "
              f"({s['error_kg'][best]:.1f} kg), as the robot settles under the load, then blurs when the passenger starts to fidget. Under constant shoves it is {s['shoved_kg']:.1f} kg off, and that is the version at the top of the page.",
        exam=f"Each robot faces ten seconds of shoves up to 200 N, in worlds nobody trained on, then the same exam with one thing made worse. "
             f"The student keeps {p(e['student']['as trained'])} standing, its teacher {p(e['expert']['as trained'])}. Its weakest subject is the {worst}: {p(e['student'][worst])}.",
        learn1="The expert learns by reinforcement, with everything the simulator knows: the passenger's weight, where it leans, the speed of the hips, the push itself. No real robot has that.",
        learn2="The student learns by imitation. It drives, the expert says what it would have done, and the student corrects itself. It reads only an inertial sensor and the joint angles, with noise, over the last second.",
        limit1="This is a simulation. Nothing here was tested on a real robot or on a person.",
        limit2="The passenger is a sliding mass, not a human body, and the robot is a 33 kg humanoid, not an exoskeleton.",
        limit3="The robot stands and steps to save itself. It does not walk anywhere.",
        limit4="One training run per policy. A second run would move these numbers a little.",
    )
