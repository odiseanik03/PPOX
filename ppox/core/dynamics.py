from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Literal, Optional

import numpy as np
from scipy.integrate import solve_ivp

from ppox.core.metrics import order_parameter


OmegaDist = Literal["Normal", "Uniform"]


@dataclass(frozen=True)
class SimSpec:
    dt: float
    t_total: float
    k_coupling: float
    omega_dist: OmegaDist = "Normal"
    omega_scale: float = 1.0
    seed: Optional[int] = None


def _make_omega(n: int, dist: OmegaDist, scale: float, rng: np.random.Generator) -> np.ndarray:
    if dist == "Normal":
        return rng.normal(loc=0.0, scale=scale, size=n)
    if dist == "Uniform":
        return rng.uniform(low=-scale, high=scale, size=n)
    raise ValueError("omega_dist must be Normal/Uniform")


def kuramoto_solve_ivp(
    adj: np.ndarray,
    spec: SimSpec,
    theta0: Optional[np.ndarray] = None,
    control_u: Optional[np.ndarray] = None,
) -> dict:
    """Simulate Kuramoto using solve_ivp.

    dtheta_i/dt = omega_i + (K/N) * sum_j A_ij * sin(theta_j - theta_i) + u_i(t)

    control_u, if provided, must be shape (T, N) aligned to t_eval grid (piecewise-constant).
    """

    n = adj.shape[0]
    if spec.dt <= 0 or spec.t_total <= 0:
        raise ValueError("dt and t_total must be > 0")

    rng = np.random.default_rng(spec.seed)
    omega = _make_omega(n, spec.omega_dist, spec.omega_scale, rng)
    if theta0 is None:
        theta0 = rng.uniform(low=-np.pi, high=np.pi, size=n)

    t_eval = np.arange(0.0, spec.t_total + 1e-12, spec.dt)

    deg = adj.sum(axis=1)

    def rhs(t, theta):
        s = np.sin(theta)
        c = np.cos(theta)
        sum_s = adj @ s
        sum_c = adj @ c
        coupling = (sum_s * c - sum_c * s)
        dtheta = omega + (spec.k_coupling / n) * coupling

        if control_u is not None:
            idx = int(np.clip(np.searchsorted(t_eval, t, side="right") - 1, 0, len(t_eval) - 1))
            dtheta = dtheta + control_u[idx]

        if not np.all(np.isfinite(dtheta)):
            raise FloatingPointError("Non-finite derivative encountered")
        return dtheta

    start = time.perf_counter()
    sol = solve_ivp(
        rhs,
        t_span=(t_eval[0], t_eval[-1]),
        y0=theta0,
        t_eval=t_eval,
        method="RK45",
        rtol=1e-6,
        atol=1e-8,
    )
    runtime = time.perf_counter() - start

    theta_t = sol.y.T
    r_t = np.array([order_parameter(th) for th in theta_t], dtype=float)

    if not np.all(np.isfinite(r_t)):
        raise FloatingPointError("Non-finite R(t). Try smaller dt or different parameters.")

    return {
        "t": t_eval,
        "theta": theta_t,
        "r_t": r_t,
        "omega": omega,
        "runtime_s": float(runtime),
        "success": bool(sol.success),
        "message": sol.message,
    }


def kuramoto_euler(
    adj: np.ndarray,
    spec: SimSpec,
    steps: Optional[int] = None,
    theta0: Optional[np.ndarray] = None,
    omega: Optional[np.ndarray] = None,
    control_cb=None,
) -> dict:
    """Euler integrator for controlled rollouts.

    control_cb signature:
      u, u_cost = control_cb(t, theta, k, step_idx)
    where u is (N,) and u_cost is a scalar cost increment (already scaled if desired).
    """
    n = adj.shape[0]
    if spec.dt <= 0 or spec.t_total <= 0:
        raise ValueError("dt and t_total must be > 0")

    if steps is None:
        steps = int(np.ceil(spec.t_total / spec.dt))
    steps = int(steps)

    rng = np.random.default_rng(spec.seed)
    if omega is None:
        omega = _make_omega(n, spec.omega_dist, spec.omega_scale, rng)
    if theta0 is None:
        theta0 = rng.uniform(low=-np.pi, high=np.pi, size=n)

    theta = np.array(theta0, dtype=float)
    omega = np.array(omega, dtype=float)

    t = np.arange(0.0, steps * spec.dt + 1e-12, spec.dt)
    if len(t) > steps:
        t = t[: steps + 1]

    theta_t = np.zeros((len(t), n), dtype=float)
    r_t = np.zeros((len(t),), dtype=float)
    u_cost_total = 0.0

    start = time.perf_counter()
    for k_step, tk in enumerate(t):
        theta_t[k_step] = theta
        r_t[k_step] = order_parameter(theta)

        if k_step == len(t) - 1:
            break

        s = np.sin(theta)
        c = np.cos(theta)
        sum_s = adj @ s
        sum_c = adj @ c
        coupling = (sum_s * c - sum_c * s)
        dtheta = omega + (spec.k_coupling / n) * coupling

        if control_cb is not None:
            u, u_cost = control_cb(tk, theta, spec.k_coupling, k_step)
            if u is not None:
                dtheta = dtheta + np.asarray(u, dtype=float)
            if u_cost is not None:
                u_cost_total += float(u_cost)

        if not np.all(np.isfinite(dtheta)):
            raise FloatingPointError("Non-finite derivative encountered")

        theta = theta + spec.dt * dtheta

    runtime = time.perf_counter() - start

    if not np.all(np.isfinite(r_t)):
        raise FloatingPointError("Non-finite R(t). Try smaller dt or different parameters.")

    return {
        "t": t,
        "theta": theta_t,
        "r_t": r_t,
        "omega": omega,
        "runtime_s": float(runtime),
        "control_cost": float(u_cost_total),
    }
