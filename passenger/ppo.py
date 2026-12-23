"""Proximal policy optimisation, short enough to read in one sitting."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .world import NA, OBS, PRIV, World, reward, variants

BLIND, SEES = "blind", "sees"          # what the actor reads: sensors only, or sensors and hidden truth


def mlp(i: int, o: int, w: tuple[int, ...] = (256, 128)) -> nn.Sequential:
    layers: list[nn.Module] = []
    for a, b in zip((i, *w), w, strict=False):
        layers += [nn.Linear(a, b), nn.ELU()]
    return nn.Sequential(*layers, nn.Linear(w[-1], o))


class Norm(nn.Module):
    """Running mean and spread of the inputs, frozen outside training."""

    def __init__(self, n: int):
        super().__init__()
        self.register_buffer("m", torch.zeros(n))
        self.register_buffer("v", torch.ones(n))
        self.register_buffer("k", torch.tensor(1e-2))

    def update(self, x: torch.Tensor) -> None:
        n, m, v = len(x), x.mean(0), x.var(0, unbiased=False)
        d, t = m - self.m, self.k + n
        self.v = (self.v * self.k + v * n + d * d * self.k * n / t) / t
        self.m, self.k = self.m + d * n / t, t

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return ((x - self.m) / (self.v.sqrt() + 1e-3)).clamp(-8, 8)


class Policy(nn.Module):
    def __init__(self, kind: str = SEES):
        super().__init__()
        self.kind, n = kind, OBS + (PRIV if kind == SEES else 0)
        self.na, self.nc = Norm(n), Norm(OBS + PRIV)
        self.actor, self.critic = mlp(n, NA), mlp(OBS + PRIV, 1)
        self.log_std = nn.Parameter(torch.full((NA,), -0.7))
        with torch.no_grad():
            self.actor[-1].weight *= .05
            self.actor[-1].bias *= 0

    def see(self, o: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        return torch.cat([o, h], 1) if self.kind == SEES else o

    def act(self, o: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        return self.actor(self.na(self.see(o, h)))

    def value(self, o: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        return self.critic(self.nc(torch.cat([o, h], 1))).squeeze(1)


def train(kind: str, out: Path, steps: float, n: int = 1024, horizon: int = 24, seed: int = 0, passenger: bool = True, max_push: float = 260,
          gamma: float = .98, lam: float = .95, clip: float = .2, epochs: int = 4, target_kl: float = .012, lr: float = 1e-3, start: Path | None = None, level: float = 40, forward: float = 0.0) -> Policy:
    """Train, save, and keep the learning curve. Pushes grow as the robot learns to survive them."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    w = World(variants(256, rng, randomise=passenger), n, seed=seed, push=(0, level), lean=float(passenger), forward=forward)
    pi = Policy(kind)
    if start:                                                  # keep learning from a saved policy
        pi.load_state_dict(load(start).state_dict())
        with torch.no_grad():
            pi.log_std.clamp_(min=-1.4)
    opt = torch.optim.Adam(pi.parameters(), lr=lr)
    curve, t0, total = [], time.time(), int(steps / (n * horizon))
    o, h = torch.from_numpy(w.observe()), torch.from_numpy(w.privileged())
    life = np.zeros(n)
    done_life: list[float] = []
    for it in range(total):
        B: dict[str, list] = {k: [] for k in "ohalrdvx"}
        with torch.no_grad():
            for _ in range(horizon):
                pi.na.update(pi.see(o, h)) if it < total * .7 else None
                pi.nc.update(torch.cat([o, h], 1)) if it < total * .7 else None
                mu, v = pi.act(o, h), pi.value(o, h)
                a = mu + pi.log_std.exp() * torch.randn_like(mu)
                lp = (-.5 * ((a - mu) / pi.log_std.exp()) ** 2 - pi.log_std).sum(1)
                fell, late, parts = w.step(a.numpy())
                r = reward(w, fell, parts)
                life += 1
                o2, h2 = torch.from_numpy(w.observe()), torch.from_numpy(w.privileged())
                extra = np.zeros(n, np.float32)
                cut = late & ~fell
                if cut.any():                                  # running out of time is not falling
                    extra[cut] = gamma * pi.value(o2[cut], h2[cut]).numpy()
                over = np.flatnonzero(fell | late)
                for k, x in zip("ohalrdv", (o, h, a, lp, torch.from_numpy(r + extra), torch.from_numpy((fell | late).astype(np.float32)), v), strict=True):
                    B[k].append(x)
                if len(over):
                    done_life += list(life[over] / w.limit)
                    life[over] = 0
                    w.reset(over)
                    o2, h2 = torch.from_numpy(w.observe()), torch.from_numpy(w.privileged())
                o, h = o2, h2
            nxt, adv, A = pi.value(o, h), torch.zeros(n), []
            for t in reversed(range(horizon)):
                keep = 1 - B["d"][t]
                delta = B["r"][t] + gamma * nxt * keep - B["v"][t]
                adv = delta + gamma * lam * keep * adv
                nxt = B["v"][t]
                A.append(adv)
        X = {k: torch.cat(B[k]) for k in "ohalv"}
        adv = torch.cat(A[::-1])
        ret = adv + X["v"]
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        kls = []
        for _ in range(epochs):
            for i in torch.randperm(len(adv)).chunk(4):
                mu = pi.act(X["o"][i], X["h"][i])
                lp = (-.5 * ((X["a"][i] - mu) / pi.log_std.exp()) ** 2 - pi.log_std).sum(1)
                ratio = (lp - X["l"][i]).exp()
                loss = -torch.min(ratio * adv[i], ratio.clamp(1 - clip, 1 + clip) * adv[i]).mean()
                loss = loss + .5 * (pi.value(X["o"][i], X["h"][i]) - ret[i]).square().mean() - .003 * pi.log_std.sum()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(pi.parameters(), 1.0)
                opt.step()
                with torch.no_grad():
                    kls.append(float((ratio - 1 - ratio.log()).mean()))
                    pi.log_std.clamp_(-2.5, 0)
        kl = float(np.mean(kls))
        lr = float(np.clip(lr * (1 / 1.3 if kl > 1.5 * target_kl else 1.3 if kl < target_kl / 1.5 else 1), 1e-5, 2e-3))
        cap = 2e-3 * max(.05, .5 * (1 + math.cos(math.pi * it / total)))
        for g in opt.param_groups:
            g["lr"] = min(lr, cap)
        if it % 10 == 9 and done_life:
            up = float(np.mean(done_life[-2000:]))
            if up > .72:
                level = min(max_push, level * 1.05)
                w.push = (0, level)
            curve.append(dict(steps=(it + 1) * n * horizon, survival=up, push=level, reward=float(torch.stack(B["r"]).detach().mean()), std=float(pi.log_std.detach().exp().mean()), kl=kl))
            done_life = done_life[-2000:]
            if it % 50 == 49:
                print(f"{curve[-1]['steps'] / 1e6:6.1f}M up {up:.2f} push {level:5.0f} N rew {curve[-1]['reward']:.3f} std {curve[-1]['std']:.2f} kl {kl:.3f} {curve[-1]['steps'] / (time.time() - t0):.0f}/s", flush=True)
                save(pi, out, curve)
    save(pi, out, curve)
    return pi


def save(pi: Policy, out: Path, curve: list) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(kind=pi.kind, state=pi.state_dict()), out)
    out.with_suffix(".json").write_text(json.dumps(curve))


def load(path: Path) -> Policy:
    d = torch.load(path, weights_only=True)
    pi = Policy(d["kind"])
    pi.load_state_dict(d["state"])
    return pi.eval()
