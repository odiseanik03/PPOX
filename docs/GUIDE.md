# PPOX Guide

## Run the app

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## End-to-end (UI)

Use the left sidebar steps:

1) **Project**: create/load a project and select a run
2) **Network**: generate a network (ER / Small-World / Scale-Free) and store it into a new run
3) **Simulate**: run no-control Kuramoto simulation and save curves + metrics
4) **Baseline**: run deterministic pinning control and save metrics + overlay plots
5) **Train PPO**: train PPO (1/2/4/8 envs) and save `model.zip`
6) **Evaluate**: multi-run comparison (NoControl vs Baseline vs PPO)
7) **HPC**: benchmark runtime/speedup/efficiency for 1/2/4/8 workers
8) **Export**: generate `report.html` + `report.pdf`

## Reproducibility

- Keep the same `seed` inputs for the same network + simulation.
- Outputs are written to: `projects/<project>/runs/<run_id>/`.
- Key artifacts:
  - `config.json` (all parameters, seeds, timestamps)
  - `metrics.csv` + `metrics.parquet`
  - `curves.parquet`
  - `trajectories.csv` + `trajectories.parquet` (representative per-step R/actions/reward from evaluation)
  - `plots/*.png`
  - `model.zip` (if PPO)
  - `ppo_progress.csv` + `ppo_progress.parquet` (if PPO)
  - `ppo_logs/progress.csv` (raw SB3 log)
  - `report.html` + `report.pdf`

## Reproducing the included example run

This workspace includes an example run folder under `projects/demo/runs/` once you execute the UI flow (or use the CLI).

## CLI (optional)

```powershell
.\.venv\Scripts\python.exe -m ppox.cli --help
```

Cross-topology evaluation (use a different run's graph for evaluation):

```powershell
.\.venv\Scripts\python.exe -m ppox.cli evaluate --project demo --run-id <model_run_id> --graph-run-id <graph_run_id>
```
