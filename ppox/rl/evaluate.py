from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from stable_baselines3 import PPO

from ppox.core.metrics import order_parameter
from ppox.storage.storage import RunRef, artifact_paths, read_json, write_json


@dataclass(frozen=True)
class EvalSpec:
    n_runs: int
    tau: float
    seed: Optional[int] = None


def _rollout_no_control(adj: np.ndarray, omega: np.ndarray, dt: float, steps: int, k: float, seed: int):
    rng = np.random.default_rng(seed)
    n = adj.shape[0]
    theta = rng.uniform(-np.pi, np.pi, size=n)
    r_curve = []
    for _ in range(steps):
        s = np.sin(theta)
        c = np.cos(theta)
        sum_s = adj @ s
        sum_c = adj @ c
        coupling = (sum_s * c - sum_c * s)
        dtheta = omega + (k / n) * coupling
        theta = theta + dt * dtheta
        r_curve.append(order_parameter(theta))
    r_curve = np.array(r_curve, dtype=float)
    return float(r_curve.mean()), float(r_curve[-1])


def _rollout_no_control_trace(
    adj: np.ndarray,
    omega: np.ndarray,
    dt: float,
    steps: int,
    k: float,
    seed: int,
    alpha: float,
    beta: float,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = adj.shape[0]
    theta = rng.uniform(-np.pi, np.pi, size=n)

    rows = []
    r_prev = order_parameter(theta)
    cost_so_far = 0.0
    for step_idx in range(int(steps)):
        s = np.sin(theta)
        c = np.cos(theta)
        sum_s = adj @ s
        sum_c = adj @ c
        coupling = (sum_s * c - sum_c * s)
        dtheta = omega + (k / n) * coupling
        theta = theta + dt * dtheta
        r = order_parameter(theta)
        u_cost = 0.0
        cost_so_far += float(u_cost) * dt
        reward = -float(alpha) * float(r) - float(beta) * float(u_cost)
        rows.append(
            {
                "scenario": "NoControl",
                "step": step_idx,
                "t": float((step_idx + 1) * dt),
                "R": float(r),
                "K": float(k),
                "pin_strength": 0.0,
                "delta_k": 0.0,
                "u_cost": float(u_cost),
                "cost_so_far": float(cost_so_far),
                "reward": float(reward),
                "dR": float(r - r_prev),
            }
        )
        r_prev = r

    return pd.DataFrame(rows)


def _rollout_baseline(adj: np.ndarray, omega: np.ndarray, dt: float, steps: int, k: float, pinned: list[int], pin_strength: float, seed: int):
    rng = np.random.default_rng(seed)
    n = adj.shape[0]
    theta = rng.uniform(-np.pi, np.pi, size=n)
    r_curve = []
    cost = 0.0
    pinned_arr = np.asarray(pinned, dtype=int) if pinned else np.array([], dtype=int)
    for _ in range(steps):
        s = np.sin(theta)
        c = np.cos(theta)
        sum_s = adj @ s
        sum_c = adj @ c
        coupling = (sum_s * c - sum_c * s)
        dtheta = omega + (k / n) * coupling
        if pinned_arr.size:
            phi = np.angle(np.exp(1j * theta).mean())
            u = np.zeros(n)
            u[pinned_arr] = pin_strength * np.sin(theta[pinned_arr] - phi)
            dtheta = dtheta + u
            cost += float(np.sum(u * u)) * dt
        theta = theta + dt * dtheta
        r_curve.append(order_parameter(theta))
    r_curve = np.array(r_curve, dtype=float)
    return float(r_curve.mean()), float(r_curve[-1]), float(cost)


def _rollout_baseline_trace(
    adj: np.ndarray,
    omega: np.ndarray,
    dt: float,
    steps: int,
    k: float,
    pinned: list[int],
    pin_strength: float,
    seed: int,
    alpha: float,
    beta: float,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = adj.shape[0]
    theta = rng.uniform(-np.pi, np.pi, size=n)
    pinned_arr = np.asarray(pinned, dtype=int) if pinned else np.array([], dtype=int)

    rows = []
    r_prev = order_parameter(theta)
    cost_so_far = 0.0
    for step_idx in range(int(steps)):
        s = np.sin(theta)
        c = np.cos(theta)
        sum_s = adj @ s
        sum_c = adj @ c
        coupling = (sum_s * c - sum_c * s)
        dtheta = omega + (k / n) * coupling

        if pinned_arr.size:
            phi = np.angle(np.exp(1j * theta).mean())
            u = np.zeros(n)
            u[pinned_arr] = pin_strength * np.sin(theta[pinned_arr] - phi)
            dtheta = dtheta + u

        theta = theta + dt * dtheta
        r = order_parameter(theta)
        u_cost = (float(pin_strength) * float(pin_strength)) / 4.0 if pinned_arr.size else 0.0
        cost_so_far += float(u_cost) * dt
        reward = -float(alpha) * float(r) - float(beta) * float(u_cost)
        rows.append(
            {
                "scenario": "Baseline",
                "step": step_idx,
                "t": float((step_idx + 1) * dt),
                "R": float(r),
                "K": float(k),
                "pin_strength": float(pin_strength),
                "delta_k": 0.0,
                "u_cost": float(u_cost),
                "cost_so_far": float(cost_so_far),
                "reward": float(reward),
                "dR": float(r - r_prev),
            }
        )
        r_prev = r

    return pd.DataFrame(rows)


def _rollout_ppo(model: PPO, adj: np.ndarray, omega: np.ndarray, dt: float, steps: int, k_init: float, pinned: list[int], seed: int):
    rng = np.random.default_rng(seed)
    n = adj.shape[0]
    theta = rng.uniform(-np.pi, np.pi, size=n)
    k = float(k_init)
    pin_strength = 0.0
    r_curve = []
    cost = 0.0
    pinned_arr = np.asarray(pinned, dtype=int) if pinned else np.array([], dtype=int)
    def obs(r, dr, cost_so_far, step_idx):
        return np.array([r, dr, k, 0.0, 0.0, cost_so_far, step_idx / max(1, steps)], dtype=np.float32)

    r_prev = order_parameter(theta)
    for step_idx in range(steps):
        action, _ = model.predict(obs(r_prev, 0.0, cost, step_idx), deterministic=True)
        action = np.asarray(action, dtype=np.float32).ravel()
        ai = 0
        if action.size >= 1:
            delta_k = float(np.clip(action[ai], -1.0, 1.0))
            k = float(np.clip(k + 0.2 * delta_k, 0.0, 3.0))
            ai += 1
        if action.size >= 2:
            pin_strength = float(np.clip((action[ai] + 1) / 2, 0.0, 1.0)) * 2.0

        s = np.sin(theta)
        c = np.cos(theta)
        sum_s = adj @ s
        sum_c = adj @ c
        coupling = (sum_s * c - sum_c * s)
        dtheta = omega + (k / n) * coupling

        if pinned_arr.size:
            phi = np.angle(np.exp(1j * theta).mean())
            u = np.zeros(n)
            u[pinned_arr] = pin_strength * np.sin(theta[pinned_arr] - phi)
            dtheta = dtheta + u
            cost += float(np.sum(u * u)) * dt

        theta = theta + dt * dtheta
        r = order_parameter(theta)
        r_curve.append(r)
        r_prev = r

    r_curve = np.array(r_curve, dtype=float)
    return float(r_curve.mean()), float(r_curve[-1]), float(cost)


def _rollout_ppo_trace(
    model: PPO,
    adj: np.ndarray,
    omega: np.ndarray,
    dt: float,
    steps: int,
    k_init: float,
    pinned: list[int],
    seed: int,
    alpha: float,
    beta: float,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = adj.shape[0]
    theta = rng.uniform(-np.pi, np.pi, size=n)
    k = float(k_init)
    pin_strength = 0.0
    pinned_arr = np.asarray(pinned, dtype=int) if pinned else np.array([], dtype=int)

    rows = []
    r_prev = order_parameter(theta)
    cost_so_far = 0.0

    def obs(r, dr, cost_so_far_local, step_idx):
        return np.array([r, dr, k, 0.0, 0.0, cost_so_far_local, step_idx / max(1, steps)], dtype=np.float32)

    for step_idx in range(int(steps)):
        action, _ = model.predict(obs(r_prev, 0.0, cost_so_far, step_idx), deterministic=True)
        action = np.asarray(action, dtype=np.float32).ravel()

        delta_k = 0.0
        if action.size >= 1:
            delta_k = float(np.clip(action[0], -1.0, 1.0))
            k = float(np.clip(k + 0.2 * delta_k, 0.0, 3.0))
        if action.size >= 2:
            pin_strength = float(np.clip((float(action[1]) + 1.0) / 2.0, 0.0, 1.0)) * 2.0

        s = np.sin(theta)
        c = np.cos(theta)
        sum_s = adj @ s
        sum_c = adj @ c
        coupling = (sum_s * c - sum_c * s)
        dtheta = omega + (k / n) * coupling

        if pinned_arr.size:
            phi = np.angle(np.exp(1j * theta).mean())
            u = np.zeros(n)
            u[pinned_arr] = pin_strength * np.sin(theta[pinned_arr] - phi)
            dtheta = dtheta + u

        theta = theta + dt * dtheta
        r = order_parameter(theta)

        u_cost = float(delta_k * delta_k) + (float(pin_strength) * float(pin_strength)) / 4.0
        cost_so_far += float(u_cost) * dt
        reward = -float(alpha) * float(r) - float(beta) * float(u_cost)
        rows.append(
            {
                "scenario": "PPO",
                "step": step_idx,
                "t": float((step_idx + 1) * dt),
                "R": float(r),
                "K": float(k),
                "pin_strength": float(pin_strength),
                "delta_k": float(delta_k),
                "u_cost": float(u_cost),
                "cost_so_far": float(cost_so_far),
                "reward": float(reward),
                "dR": float(r - r_prev),
            }
        )
        r_prev = r

    return pd.DataFrame(rows)


def representative_trajectories(
    run_ref: RunRef,
    graph_data: dict,
    sim_cfg: dict,
    baseline_cfg: dict,
    seed: int,
) -> pd.DataFrame:
    """Generate one representative per-step trajectory per scenario for plotting/reporting."""
    paths = artifact_paths(run_ref)
    cfg = read_json(paths["config"])

    ppo_train = cfg.get("ppo_train") or {}
    alpha = float(ppo_train.get("alpha", 1.0))
    beta = float(ppo_train.get("beta", 0.0))

    adj = np.array(graph_data["adj"], dtype=float)
    n = adj.shape[0]
    rng = np.random.default_rng(seed)
    omega = rng.normal(0.0, float(sim_cfg.get("omega_scale", 1.0)), size=n)

    dt = float(sim_cfg.get("dt", 0.05))
    steps = int(sim_cfg.get("horizon_steps", 200))
    k0 = float(sim_cfg.get("k_coupling", 1.5))

    pinned = list(map(int, graph_data.get("pinned_nodes", [])))
    pin_strength = float(baseline_cfg.get("pin_strength", 0.8))

    parts = [
        _rollout_no_control_trace(adj, omega, dt, steps, k0, seed=seed, alpha=alpha, beta=beta),
        _rollout_baseline_trace(adj, omega, dt, steps, k0, pinned, pin_strength, seed=seed, alpha=alpha, beta=beta),
    ]

    if paths["model"].exists():
        try:
            model = PPO.load(str(paths["model"]), device="cpu")
            parts.append(_rollout_ppo_trace(model, adj, omega, dt, steps, k0, pinned, seed=seed, alpha=alpha, beta=beta))
        except Exception:
            pass

    return pd.concat(parts, ignore_index=True)


def evaluate(run_ref: RunRef, graph_data: dict, sim_cfg: dict, baseline_cfg: dict, eval_spec: EvalSpec) -> pd.DataFrame:
    paths = artifact_paths(run_ref)

    adj = np.array(graph_data["adj"], dtype=float)
    n = adj.shape[0]

    rng = np.random.default_rng(eval_spec.seed)
    omega = rng.normal(0.0, float(sim_cfg.get("omega_scale", 1.0)), size=n)

    dt = float(sim_cfg.get("dt", 0.05))
    steps = int(sim_cfg.get("horizon_steps", 200))
    k0 = float(sim_cfg.get("k_coupling", 1.5))

    pinned = list(map(int, graph_data.get("pinned_nodes", [])))
    pin_strength = float(baseline_cfg.get("pin_strength", 0.8))

    model = None
    if paths["model"].exists():
        try:
            model = PPO.load(str(paths["model"]), device="cpu")
        except Exception:
            model = None

    rows = []
    start = time.perf_counter()
    for i in range(int(eval_spec.n_runs)):
        seed_i = int(rng.integers(0, 2**31 - 1))
        r_mean, r_final = _rollout_no_control(adj, omega, dt, steps, k0, seed_i)
        rows.append({"scenario": "NoControl", "run": i, "R_mean": r_mean, "R_final": r_final, "control_cost": 0.0})

        r_mean, r_final, cost = _rollout_baseline(adj, omega, dt, steps, k0, pinned, pin_strength, seed_i)
        rows.append({"scenario": "Baseline", "run": i, "R_mean": r_mean, "R_final": r_final, "control_cost": cost})

        if model is not None:
            r_mean, r_final, cost = _rollout_ppo(model, adj, omega, dt, steps, k0, pinned, seed_i)
            rows.append({"scenario": "PPO", "run": i, "R_mean": r_mean, "R_final": r_final, "control_cost": cost})

    runtime_s = time.perf_counter() - start
    df = pd.DataFrame(rows)

    cfg = read_json(paths["config"])
    cfg["evaluation"] = {"n_runs": int(eval_spec.n_runs), "tau": float(eval_spec.tau), "seed": eval_spec.seed, "runtime_s": float(runtime_s)}
    write_json(paths["config"], cfg)

    return df


def aggregate(df: pd.DataFrame, tau: float) -> pd.DataFrame:
    out = []
    for scenario, g in df.groupby("scenario"):
        success = float(np.mean(g["R_mean"].to_numpy() <= tau))
        out.append(
            {
                "scenario": scenario,
                "avg_R_mean": float(g["R_mean"].mean()),
                "std_R_mean": float(g["R_mean"].std(ddof=1)) if len(g) > 1 else 0.0,
                "avg_R_final": float(g["R_final"].mean()),
                "std_R_final": float(g["R_final"].std(ddof=1)) if len(g) > 1 else 0.0,
                "success_rate": success,
                "avg_control_cost": float(g["control_cost"].mean()),
            }
        )
    return pd.DataFrame(out).sort_values("scenario")
