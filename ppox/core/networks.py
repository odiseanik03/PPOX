from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

import networkx as nx
import numpy as np


NetworkType = Literal["ER", "Small-World", "Scale-Free"]


@dataclass(frozen=True)
class NetworkSpec:
    type: NetworkType
    n: int
    seed: Optional[int] = None
    p: Optional[float] = None
    k: Optional[int] = None
    beta: Optional[float] = None
    m: Optional[int] = None


@dataclass(frozen=True)
class NetworkStats:
    n: int
    m_edges: int
    avg_degree: float
    clustering: float
    n_components: int
    is_connected: bool


def generate_network(spec: NetworkSpec) -> nx.Graph:
    if spec.n not in (100, 200, 300):
        raise ValueError("N must be 100/200/300")

    if spec.type == "ER":
        if spec.p is None or not (0.0 < spec.p < 1.0):
            raise ValueError("ER: p must be in (0,1)")
        g = nx.erdos_renyi_graph(spec.n, spec.p, seed=spec.seed)
    elif spec.type == "Small-World":
        if spec.k is None or spec.beta is None:
            raise ValueError("Small-World: k and beta are required")
        if spec.k <= 0 or spec.k >= spec.n:
            raise ValueError("Small-World: k must be in (0, N)")
        if spec.k % 2 != 0:
            raise ValueError("Small-World: k must be even")
        if not (0.0 <= spec.beta <= 1.0):
            raise ValueError("Small-World: beta must be in [0,1]")
        g = nx.watts_strogatz_graph(spec.n, spec.k, spec.beta, seed=spec.seed)
    elif spec.type == "Scale-Free":
        if spec.m is None:
            raise ValueError("Scale-Free: m is required")
        if spec.m < 1 or spec.m >= spec.n:
            raise ValueError("Scale-Free: m must be in [1, N-1]")
        g = nx.barabasi_albert_graph(spec.n, spec.m, seed=spec.seed)
    else:
        raise ValueError(f"Unknown type: {spec.type}")

    g = nx.convert_node_labels_to_integers(g, ordering="sorted")
    return g


def stats(g: nx.Graph) -> NetworkStats:
    n = g.number_of_nodes()
    m_edges = g.number_of_edges()
    degrees = np.array([d for _, d in g.degree()], dtype=float)
    avg_degree = float(degrees.mean()) if n else 0.0
    clustering = float(nx.average_clustering(g)) if n else 0.0
    comps = list(nx.connected_components(g))
    n_components = len(comps)
    is_connected = n_components == 1
    return NetworkStats(
        n=n,
        m_edges=m_edges,
        avg_degree=avg_degree,
        clustering=clustering,
        n_components=n_components,
        is_connected=is_connected,
    )


def adjacency_matrix(g: nx.Graph) -> np.ndarray:
    return nx.to_numpy_array(g, dtype=float)


def select_pinned_nodes(
    g: nx.Graph,
    percent: float,
    method: Literal["degree", "betweenness"] = "degree",
) -> list[int]:
    n = g.number_of_nodes()
    k = max(1, int(round(n * percent)))
    k = min(k, n - 1)

    if method == "degree":
        scores = {i: float(d) for i, d in g.degree()}
    elif method == "betweenness":
        scores = nx.betweenness_centrality(g)
        scores = {i: float(v) for i, v in scores.items()}
    else:
        raise ValueError("method must be 'degree' or 'betweenness'")

    pinned = [i for i, _ in sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:k]]
    return pinned
