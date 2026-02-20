from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class PinningSpec:
    pinned_nodes: list[int]
    pin_strength: float


def baseline_pinning_control(
    t: np.ndarray,
    theta_t: np.ndarray,
    spec: PinningSpec,
    tau: Optional[float] = None,
) -> tuple[np.ndarray, float]:
    """Deterministic pinning control.

    Goal: suppress synchronization (lower R). This baseline adds a repulsive
    phase feedback on pinned nodes relative to the mean phase.

    u_i = +pin_strength * sin(theta_i - phi_mean) for i in pinned

    Returns:
      control_u: (T, N) piecewise-constant per t grid
      control_cost: integral u^2 dt (approx)
    """
    t = np.asarray(t)
    theta_t = np.asarray(theta_t)
    dt = float(np.mean(np.diff(t))) if len(t) > 1 else 0.0

    n = theta_t.shape[1]
    u = np.zeros((len(t), n), dtype=float)
    pinned = np.array(spec.pinned_nodes, dtype=int)
    pinned = pinned[(pinned >= 0) & (pinned < n)]

    for k in range(len(t)):
        th = theta_t[k]
        z = np.exp(1j * th).mean()
        phi_mean = np.angle(z)
        u_k = np.zeros(n, dtype=float)
        u_k[pinned] = spec.pin_strength * np.sin(th[pinned] - phi_mean)
        u[k] = u_k

        if tau is not None:
            pass

    control_cost = float(np.sum(u * u) * dt)
    return u, control_cost
