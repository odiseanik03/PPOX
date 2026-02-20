from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


def order_parameter(theta: np.ndarray) -> float:
    z = np.exp(1j * theta).mean()
    return float(np.abs(z))


@dataclass(frozen=True)
class SummaryMetrics:
    r_mean: float
    r_final: float
    runtime_s: float
    time_to_threshold: Optional[float] = None
    control_cost: Optional[float] = None


def summarize_curve(t: np.ndarray, r_t: np.ndarray, runtime_s: float, tau: Optional[float] = None):
    r_mean = float(np.mean(r_t))
    r_final = float(r_t[-1]) if len(r_t) else float("nan")
    ttt = None
    if tau is not None:
        idx = np.where(r_t <= tau)[0]
        if len(idx):
            ttt = float(t[idx[0]])
    return SummaryMetrics(r_mean=r_mean, r_final=r_final, runtime_s=runtime_s, time_to_threshold=ttt)
