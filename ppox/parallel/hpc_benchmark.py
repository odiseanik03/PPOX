from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np
import pandas as pd
import math

from ppox.core.metrics import order_parameter

try:
    from threadpoolctl import threadpool_limits
except Exception:
    threadpool_limits = None


_G_ADJ = None
_G_OMEGA = None
_G_DT = None
_G_STEPS = None
_G_K = None
_G_NEIGHBORS = None


@dataclass(frozen=True)
class HPCSpec:
    workers: list[int]
    workload: int
    seed: Optional[int] = None


def _one_sim(adj: np.ndarray, omega: np.ndarray, dt: float, steps: int, k: float, seed: int):
    rng = np.random.default_rng(seed)
    n = adj.shape[0]
    theta = rng.uniform(-np.pi, np.pi, size=n)
    for _ in range(steps):
        s = np.sin(theta)
        c = np.cos(theta)
        sum_s = adj @ s
        sum_c = adj @ c
        coupling = (sum_s * c - sum_c * s)
        dtheta = omega + (k / n) * coupling
        theta = theta + dt * dtheta
    return order_parameter(theta)


def _init_worker(adj: np.ndarray, omega: np.ndarray, dt: float, steps: int, k: float) -> None:
    global _G_ADJ, _G_OMEGA, _G_DT, _G_STEPS, _G_K, _G_NEIGHBORS
    if threadpool_limits is not None:
        threadpool_limits(1)
    _G_ADJ = adj
    _G_OMEGA = omega
    _G_DT = float(dt)
    _G_STEPS = int(steps)
    _G_K = float(k)

    n = int(adj.shape[0])
    _G_NEIGHBORS = [np.flatnonzero(adj[i]).astype(int).tolist() for i in range(n)]


def _one_sim_seed(seed: int):
    rng = np.random.default_rng(int(seed))
    n = int(_G_ADJ.shape[0])
    theta = rng.uniform(-np.pi, np.pi, size=n)
    omega = _G_OMEGA
    dt = _G_DT
    k = _G_K
    neigh = _G_NEIGHBORS

    for _ in range(int(_G_STEPS)):
        dtheta = np.empty(n, dtype=float)
        for i in range(n):
            th_i = theta[i]
            s = 0.0
            for j in neigh[i]:
                s += math.sin(theta[j] - th_i)
            dtheta[i] = omega[i] + (k / n) * s
        theta = theta + dt * dtheta

    return order_parameter(theta)


def _one_sim_seed_batch(seed_batch):
    out = 0.0
    for s in seed_batch:
        out += float(_one_sim_seed(int(s)))
    return out


def benchmark(adj: np.ndarray, dt: float, steps: int, k: float, spec: HPCSpec) -> pd.DataFrame:
    rng = np.random.default_rng(spec.seed)
    n = adj.shape[0]
    omega = rng.normal(0.0, 1.0, size=n)

    seeds = [int(rng.integers(0, 2**31 - 1)) for _ in range(int(spec.workload))]

    rows = []
    t1 = None
    for p in spec.workers:
        if p < 1 or p > 8:
            raise ValueError("workers must be within 1..8")

        start = time.perf_counter()
        n_batches = max(p, p * 4)
        batches = [seeds[i::n_batches] for i in range(n_batches)]
        batches = [b for b in batches if b]

        with ProcessPoolExecutor(
            max_workers=p,
            initializer=_init_worker,
            initargs=(adj, omega, dt, steps, k),
        ) as ex:
            list(ex.map(_one_sim_seed_batch, batches))
        runtime = time.perf_counter() - start

        if t1 is None:
            t1 = runtime
        speedup = (t1 / runtime) if runtime > 0 else float("nan")
        eff = speedup / p

        rows.append({"workers": p, "runtime_s": float(runtime), "speedup": float(speedup), "efficiency": float(eff)})

    return pd.DataFrame(rows).sort_values("workers")
