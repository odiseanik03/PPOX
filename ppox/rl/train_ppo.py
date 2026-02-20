from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import VecMonitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from ppox.core.networks import adjacency_matrix, select_pinned_nodes, stats
from ppox.rl.env import EnvConfig, KuramotoControlEnv
from ppox.storage.storage import RunRef, artifact_paths, read_json, write_json


@dataclass(frozen=True)
class PPOTrainSpec:
    timesteps: int
    n_envs: int
    allow_coupling_control: bool
    allow_pinning_control: bool
    allow_noise_control: bool
    alpha: float
    beta: float
    seed: Optional[int] = None


def _make_env_fn(cfg: EnvConfig, seed: int):
    def _thunk():
        return KuramotoControlEnv(cfg, seed=seed)

    return _thunk


def train_ppo(
    run_ref: RunRef,
    graph_data: dict,
    sim_cfg: dict,
    train_spec: PPOTrainSpec,
) -> dict:
    """Train PPO and save model.zip + training progress artifacts.

    Writes SB3 logger output to `ppo_logs/progress.csv`, then archives it as
    `ppo_progress.csv` and `ppo_progress.parquet`, and (when possible) creates
    `plots/ppo_training_curve.png`.

    Note: This function is designed to be run from a plain Python process
    (CLI), not inside Streamlit, so SubprocVecEnv is safe on Windows.
    """

    paths = artifact_paths(run_ref)
    run_ref.path.mkdir(parents=True, exist_ok=True)
    (run_ref.path / "plots").mkdir(parents=True, exist_ok=True)

    log_dir = paths["ppo_log_dir"]
    log_dir.mkdir(parents=True, exist_ok=True)
    sb3_logger = configure(str(log_dir), ["csv"])

    adj = np.array(graph_data["adj"], dtype=float)
    net_stats = graph_data.get("stats")
    if net_stats is None:
        avg_degree = float(np.mean(adj.sum(axis=1)))
        clustering = 0.0
    else:
        avg_degree = float(net_stats["avg_degree"])
        clustering = float(net_stats["clustering"])

    n = adj.shape[0]
    rng = np.random.default_rng(train_spec.seed)
    omega = rng.normal(0.0, float(sim_cfg.get("omega_scale", 1.0)), size=n)

    pinned_nodes = graph_data.get("pinned_nodes")
    if pinned_nodes is None:
        pinned_nodes = []

    env_cfg = EnvConfig(
        adj=adj,
        avg_degree=avg_degree,
        clustering=clustering,
        dt=float(sim_cfg.get("dt", 0.05)),
        horizon_steps=int(sim_cfg.get("horizon_steps", 200)),
        k_init=float(sim_cfg.get("k_coupling", 1.5)),
        k_min=0.0,
        k_max=float(sim_cfg.get("k_max", 3.0)),
        pinned_nodes=list(map(int, pinned_nodes)),
        omega=omega,
        alpha=float(train_spec.alpha),
        beta=float(train_spec.beta),
        allow_coupling_control=bool(train_spec.allow_coupling_control),
        allow_pinning_control=bool(train_spec.allow_pinning_control),
        allow_noise_control=bool(train_spec.allow_noise_control),
        noise_max=float(sim_cfg.get("noise_max", 0.0)),
    )

    seeds = rng.integers(0, 2**31 - 1, size=train_spec.n_envs, dtype=np.int64)

    if train_spec.n_envs == 1:
        vec_env = DummyVecEnv([_make_env_fn(env_cfg, int(seeds[0]))])
    else:
        vec_env = SubprocVecEnv(
            [_make_env_fn(env_cfg, int(s)) for s in seeds],
            start_method="spawn",
        )

    vec_env = VecMonitor(vec_env)

    try:
        model = PPO(
            "MlpPolicy",
            vec_env,
            verbose=0,
            seed=train_spec.seed,
            n_steps=128,
            batch_size=128,
            learning_rate=3e-4,
            gamma=0.99,
        )
        model.set_logger(sb3_logger)

        start = time.perf_counter()
        model.learn(total_timesteps=int(train_spec.timesteps), progress_bar=False)
        train_time = time.perf_counter() - start

        model.save(str(paths["model"]))
    finally:
        vec_env.close()

    progress_csv = log_dir / "progress.csv"
    progress_df = None
    if progress_csv.exists():
        progress_df = pd.read_csv(progress_csv)
        progress_df.to_csv(paths["ppo_progress_csv"], index=False)
        progress_df.to_parquet(paths["ppo_progress_parquet"], index=False)

        x = None
        if "time/total_timesteps" in progress_df.columns:
            x = progress_df["time/total_timesteps"].to_numpy()
        elif "time/total_timesteps".replace("/", "_") in progress_df.columns:
            x = progress_df["time_total_timesteps"].to_numpy()

        y_col = None
        for candidate in ["rollout/ep_rew_mean", "rollout/ep_len_mean", "train/value_loss", "train/entropy_loss"]:
            if candidate in progress_df.columns:
                y_col = candidate
                break

        if x is not None and y_col is not None:
            import matplotlib.pyplot as plt

            plt.figure(figsize=(7, 3))
            plt.plot(x, progress_df[y_col].to_numpy())
            plt.xlabel("total_timesteps")
            plt.ylabel(y_col)
            plt.title("PPO training curve")
            plt.tight_layout()
            (paths["plots"] / "ppo_training_curve.png").parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(paths["plots"] / "ppo_training_curve.png", dpi=160)
            plt.close()

    cfg = read_json(paths["config"])
    cfg["ppo_train"] = asdict(train_spec)
    cfg["ppo_train"]["train_runtime_s"] = float(train_time)
    cfg["ppo_train"]["model_path"] = str(paths["model"].as_posix())
    if progress_df is not None:
        cfg["ppo_train"]["progress_csv"] = str(paths["ppo_progress_csv"].as_posix())
        cfg["ppo_train"]["progress_parquet"] = str(paths["ppo_progress_parquet"].as_posix())
    write_json(paths["config"], cfg)

    return {"train_runtime_s": float(train_time), "model_path": str(paths["model"].as_posix())}
