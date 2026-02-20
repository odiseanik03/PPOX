from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import gymnasium as gym
import numpy as np

from ppox.core.metrics import order_parameter


@dataclass(frozen=True)
class EnvConfig:
    adj: np.ndarray
    avg_degree: float
    clustering: float
    dt: float
    horizon_steps: int
    k_init: float
    k_min: float
    k_max: float
    pinned_nodes: list[int]
    omega: np.ndarray
    alpha: float
    beta: float
    allow_coupling_control: bool = True
    allow_pinning_control: bool = True
    allow_noise_control: bool = False
    noise_max: float = 0.0


class KuramotoControlEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, cfg: EnvConfig, seed: Optional[int] = None):
        super().__init__()
        self.cfg = cfg
        self.n = int(cfg.adj.shape[0])
        self.rng = np.random.default_rng(seed)

        act_dim = 0
        if cfg.allow_coupling_control:
            act_dim += 1
        if cfg.allow_pinning_control:
            act_dim += 1
        if cfg.allow_noise_control:
            act_dim += 1

        self.action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(act_dim,), dtype=np.float32)

        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(7,), dtype=np.float32
        )

        self._reset_state()

    def _reset_state(self):
        self.step_idx = 0
        self.theta = self.rng.uniform(low=-np.pi, high=np.pi, size=self.n).astype(np.float64)
        self.k = float(self.cfg.k_init)
        self.pin_strength = 0.0
        self.noise = 0.0
        self.cost_so_far = 0.0
        self.r_prev = order_parameter(self.theta)

    def reset(self, *, seed: Optional[int] = None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self._reset_state()
        obs = self._obs(r=self.r_prev, dr=0.0)
        return obs, {}

    def _unpack_action(self, action: np.ndarray) -> Tuple[float, float, float]:
        idx = 0
        delta_k = 0.0
        pin = 0.0
        noise = 0.0
        if self.cfg.allow_coupling_control:
            delta_k = float(np.clip(action[idx], -1.0, 1.0))
            idx += 1
        if self.cfg.allow_pinning_control:
            pin = float(np.clip((action[idx] + 1.0) / 2.0, 0.0, 1.0))
            idx += 1
        if self.cfg.allow_noise_control:
            noise = float(np.clip((action[idx] + 1.0) / 2.0, 0.0, 1.0))
        return delta_k, pin, noise

    def _obs(self, r: float, dr: float) -> np.ndarray:
        t_frac = float(self.step_idx / max(1, self.cfg.horizon_steps))
        return np.array(
            [
                r,
                dr,
                self.k,
                self.cfg.avg_degree,
                self.cfg.clustering,
                self.cost_so_far,
                t_frac,
            ],
            dtype=np.float32,
        )

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        delta_k, pin, noise = self._unpack_action(action)

        if self.cfg.allow_coupling_control:
            self.k = float(np.clip(self.k + 0.2 * delta_k, self.cfg.k_min, self.cfg.k_max))
        if self.cfg.allow_pinning_control:
            self.pin_strength = float(pin) * 2.0
        if self.cfg.allow_noise_control:
            self.noise = float(noise) * float(self.cfg.noise_max)

        s = np.sin(self.theta)
        c = np.cos(self.theta)
        sum_s = self.cfg.adj @ s
        sum_c = self.cfg.adj @ c
        coupling = (sum_s * c - sum_c * s)
        dtheta = self.cfg.omega + (self.k / self.n) * coupling

        if self.cfg.allow_pinning_control and self.cfg.pinned_nodes:
            z = np.exp(1j * self.theta).mean()
            phi = np.angle(z)
            pinned = np.asarray(self.cfg.pinned_nodes, dtype=int)
            dtheta[pinned] += self.pin_strength * np.sin(self.theta[pinned] - phi)

        if self.cfg.allow_noise_control and self.noise > 0:
            dtheta = dtheta + self.rng.normal(0.0, self.noise, size=self.n)

        self.theta = self.theta + self.cfg.dt * dtheta

        r = order_parameter(self.theta)
        dr = r - self.r_prev
        self.r_prev = r

        u_cost = 0.0
        if self.cfg.allow_coupling_control:
            u_cost += (delta_k * delta_k)
        if self.cfg.allow_pinning_control:
            u_cost += (self.pin_strength * self.pin_strength) / 4.0
        if self.cfg.allow_noise_control:
            u_cost += (self.noise * self.noise)
        self.cost_so_far += float(u_cost) * self.cfg.dt

        reward = -self.cfg.alpha * float(r) - self.cfg.beta * float(u_cost)

        self.step_idx += 1
        terminated = self.step_idx >= self.cfg.horizon_steps
        truncated = False

        obs = self._obs(r=r, dr=dr)
        info = {"R": float(r), "K": float(self.k), "cost_so_far": float(self.cost_so_far)}
        return obs, float(reward), terminated, truncated, info
