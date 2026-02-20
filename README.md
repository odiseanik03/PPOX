# PPOX

Local thesis app: complex network generation + Kuramoto synchronization simulation + baseline pinning control + PPO control, with parallel evaluation/HPC benchmarks and thesis-ready export.

## Quickstart (Windows)

1) Create a virtual environment and install dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

2) Run the Streamlit app:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## Project layout

- `app.py` Streamlit UI
- `ppox/` backend package
  - `core/` networks + dynamics + metrics + baseline
  - `rl/` gym env + PPO training + evaluation
  - `parallel/` HPC benchmark
  - `storage/` run folders + config persistence
  - `report/` HTML/PDF report generation

## Reproducibility

- Runs are seedable. If you use the same config + seed, you get the same results (within numerical tolerance).
- Output is stored under `projects/<project>/runs/<run_id>/`.

## CLI (used internally by UI for parallel runs)

You can also run tasks directly:

```powershell
.\.venv\Scripts\python.exe -m ppox.cli --help
```

## Notes

- PDF export is generated with `reportlab` (pure Python; works well on Windows). HTML report is generated with Jinja2.
