"""Learning from demonstrations: a student with sensors only copies an expert that sees everything.

DAgger: the student drives, the expert says what it would have done, the student learns from
that. The student reads the last second of its own sensations. It is never told the
passenger's weight, so anything it knows about it has been felt.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .ppo import Norm, Policy, mlp
from .world import NA, OBS, World, variants

PAST = 25                                   # remembered frames, one every 40 ms: one second


class Student(nn.Module):
    """A small 1-D convolution over the past, then the same kind of network as the expert."""

    def __init__(self, past: int = PAST, size: int = 32, memory: bool = True):
        super().__init__()
        self.past = past
        self.norm = Norm(OBS)
        self.embed = nn.Sequential(nn.Linear(OBS, 48), nn.ELU())
        self.conv = nn.Sequential(nn.Conv1d(48, 32, 5, 2), nn.ELU(), nn.Conv1d(32, 32, 5, 2), nn.ELU(), nn.Flatten(), nn.LazyLinear(size))
        self.head = mlp(OBS + size, NA)
        self.register_buffer("memory", torch.tensor(float(memory)))      # 0 turns the past off, to measure what it is worth

    def feel(self, past: torch.Tensor) -> torch.Tensor:
        return self.conv(self.embed(self.norm(past)).transpose(1, 2))

    def forward(self, o: torch.Tensor, past: torch.Tensor) -> torch.Tensor:
        return self.head(torch.cat([self.norm(o), torch.tanh(self.feel(past)) * self.memory], 1))


class Memory:
    """The last second of sensations of n robots, refreshed every other step."""

    def __init__(self, n: int, past: int = PAST):
        self.x, self.k, self.n = torch.zeros(n, past, OBS), 0, n

    def push(self, o: torch.Tensor) -> None:
        if self.k % 2 == 0:
            self.x = torch.cat([self.x[:, 1:], o[:, None]], 1)
        self.k += 1

    def clear(self, i: np.ndarray, o: torch.Tensor) -> None:
        self.x[i] = o[i][:, None]


def dagger(expert: Policy, out: Path, steps: float, n: int = 1024, horizon: int = 24, push: float = 260, seed: int = 1, lr: float = 1e-3, memory: bool = True) -> Student:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    w = World(variants(256, rng), n, seed=seed, push=(0, push))
    s = Student(memory=memory)
    o = torch.from_numpy(w.observe())
    mem = Memory(n)
    mem.clear(np.arange(n), o)
    s(o, mem.x)
    opt = torch.optim.Adam(s.parameters(), lr=lr)
    total, curve, t0, lives, life = int(steps / (n * horizon)), [], time.time(), [], np.zeros(n)
    for it in range(total):
        mix = max(0.0, 1 - it / (total * .1))                 # the expert drives at first, then lets go
        O, H, Y = [], [], []
        with torch.no_grad():
            lead = torch.rand(n) < mix
            for _ in range(horizon):
                if it < total * .6:
                    s.norm.update(o)
                y = expert.act(o, torch.from_numpy(w.privileged())).clamp(-1.5, 1.5)
                a = torch.where(lead[:, None], y, s(o, mem.x))
                O.append(o), H.append(mem.x.clone()), Y.append(y)
                fell, late, _ = w.step(a.numpy())
                life += 1
                over = np.flatnonzero(fell | late)
                lives += list(life[over] / w.limit)
                life[over] = 0
                w.reset(over)
                o = torch.from_numpy(w.observe())
                mem.push(o)
                if len(over):
                    mem.clear(over, o)
        O, H, Y = torch.cat(O), torch.cat(H), torch.cat(Y)
        for g in opt.param_groups:
            g["lr"] = lr * max(.03, 1 - it / total)
        for i in torch.randperm(len(O)).chunk(6):
            loss = (s(O[i], H[i]) - Y[i]).square().mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(s.parameters(), 1.0)
            opt.step()
        if it % 10 == 9 and lives:
            lives = lives[-2000:]
            curve.append(dict(steps=(it + 1) * n * horizon, survival=float(np.mean(lives)), loss=float(loss.detach())))
            if it % 50 == 49:
                print(f"{curve[-1]['steps'] / 1e6:5.1f}M up {curve[-1]['survival']:.2f} loss {curve[-1]['loss']:.4f} {curve[-1]['steps'] / (time.time() - t0):.0f}/s", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(s.state_dict(), out)
    out.with_suffix(".json").write_text(json.dumps(curve))
    return s.eval()


def load(path: Path) -> Student:
    s = Student()
    s(torch.zeros(1, OBS), torch.zeros(1, PAST, OBS))
    s.load_state_dict(torch.load(path, weights_only=True))
    return s.eval()
