from __future__ import annotations

import json
import shutil
import time
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class RunRef:
    project: str
    run_id: str

    @property
    def path(self) -> Path:
        return Path("projects") / self.project / "runs" / self.run_id


def ensure_project(project: str) -> Path:
    if not project or not project.strip():
        raise ValueError("project name is required")
    project_dir = Path("projects") / project
    (project_dir / "runs").mkdir(parents=True, exist_ok=True)
    return project_dir


def new_run(project: str, scenario: str, seed: Optional[int] = None) -> RunRef:
    ensure_project(project)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    short = uuid.uuid4().hex[:8]
    run_id = f"{ts}_{scenario}_{short}"
    run_ref = RunRef(project=project, run_id=run_id)
    run_ref.path.mkdir(parents=True, exist_ok=False)
    (run_ref.path / "plots").mkdir(parents=True, exist_ok=True)
    cfg = {
        "project": project,
        "run_id": run_id,
        "scenario": scenario,
        "seed": seed,
        "timestamp": ts,
        "created_unix": time.time(),
    }
    write_json(run_ref.path / "config.json", cfg)
    return run_ref


def write_json(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True), encoding="utf-8")


def read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def list_projects() -> list[str]:
    base = Path("projects")
    if not base.exists():
        return []
    return sorted([p.name for p in base.iterdir() if p.is_dir()])


def list_runs(project: str) -> list[RunRef]:
    runs_dir = Path("projects") / project / "runs"
    if not runs_dir.exists():
        return []
    run_ids = sorted([p.name for p in runs_dir.iterdir() if p.is_dir()], reverse=True)
    return [RunRef(project=project, run_id=rid) for rid in run_ids]


def delete_run(run_ref: RunRef) -> None:
    if run_ref.path.exists():
        shutil.rmtree(run_ref.path)


def delete_project(project: str) -> None:
    """Delete an entire project directory (all runs and artifacts)."""

    if not project or not project.strip():
        raise ValueError("project name is required")

    base = Path("projects").resolve()
    target = (Path("projects") / project).resolve()

    if base not in target.parents and target != base:
        raise ValueError("refusing to delete outside projects directory")

    if target.exists() and target.is_dir():
        shutil.rmtree(target)


def artifact_paths(run_ref: RunRef) -> dict[str, Path]:
    return {
        "config": run_ref.path / "config.json",
        "state_npz": run_ref.path / "state.npz",
        "graph_npz": run_ref.path / "graph.npz",
        "metrics_csv": run_ref.path / "metrics.csv",
        "metrics_parquet": run_ref.path / "metrics.parquet",
        "curves_parquet": run_ref.path / "curves.parquet",
        "trajectories_csv": run_ref.path / "trajectories.csv",
        "trajectories_parquet": run_ref.path / "trajectories.parquet",
        "ppo_progress_csv": run_ref.path / "ppo_progress.csv",
        "ppo_progress_parquet": run_ref.path / "ppo_progress.parquet",
        "ppo_log_dir": run_ref.path / "ppo_logs",
        "hpc_csv": run_ref.path / "hpc.csv",
        "hpc_parquet": run_ref.path / "hpc.parquet",
        "report_html": run_ref.path / "report.html",
        "report_pdf": run_ref.path / "report.pdf",
        "model": run_ref.path / "model.zip",
        "plots": run_ref.path / "plots",
    }


def save_npz(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(path), **arrays)


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(str(path), allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def save_df(df: pd.DataFrame, csv_path: Path, parquet_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)
    df.to_parquet(parquet_path, index=False)
