from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from ppox.core.networks import NetworkSpec, adjacency_matrix, generate_network, select_pinned_nodes, stats
from ppox.storage.storage import RunRef, artifact_paths, delete_project, delete_run, ensure_project, list_projects, list_runs, new_run, read_json, write_json


PLOTLY_TEMPLATE = "plotly_white"
SCENARIO_COLORS = {
    "NoControl": "#A78BFA",
    "Baseline": "#6EE7B7",
    "PPO": "#60A5FA",
}


def _unit_y_range(values, *, min_upper: float = 0.2) -> list[float]:
    """Nice-looking y-axis range for quantities in [0,1] (e.g., R, R_mean).

    Keeps a zero baseline and picks an upper bound based on the data so that small
    values don't look flat, while still respecting the [0, 1] domain.
    """

    try:
        vmax = float(np.nanmax(np.asarray(values, dtype=float)))
    except Exception:
        return [0.0, 1.0]
    if not np.isfinite(vmax):
        return [0.0, 1.0]
    upper = min(1.0, max(float(min_upper), float(vmax * 1.15)))
    return [0.0, upper]


def _redact_path_fields(obj):
    """Redact verbose local paths from CLI JSON outputs (UI display only)."""

    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if isinstance(k, str) and k in {"model_path", "progress_csv", "progress_parquet", "report_html", "report_pdf"}:
                try:
                    out[k] = Path(str(v)).name
                except Exception:
                    out[k] = "(redacted)"
            else:
                out[k] = _redact_path_fields(v)
        return out
    if isinstance(obj, list):
        return [_redact_path_fields(v) for v in obj]
    return obj


def _style_plotly(fig, *, title: str | None = None, x_title: str | None = None, y_title: str | None = None, height: int = 360):
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        height=height,
        title=title,
        margin=dict(l=40, r=20, t=60 if title else 30, b=40),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        transition=dict(duration=350),
    )

    if x_title:
        fig.update_xaxes(title_text=x_title)
    if y_title:
        fig.update_yaxes(title_text=y_title)

    for tr in getattr(fig, "data", []) or []:
        name = getattr(tr, "name", None)
        if not name:
            continue
        base = str(name).split(",")[0].strip()
        if base in SCENARIO_COLORS:
            color = SCENARIO_COLORS[base]
            try:
                if hasattr(tr, "marker"):
                    tr.update(marker=dict(color=color))
                if hasattr(tr, "line"):
                    tr.update(line=dict(color=color))
            except Exception:
                pass

    return fig


def _artifact_flags(run_ref: RunRef) -> dict:
    paths = artifact_paths(run_ref)
    return {
        "graph": paths["graph_npz"].exists(),
        "state": paths["state_npz"].exists(),
        "metrics": paths["metrics_parquet"].exists(),
        "model": paths["model"].exists(),
        "eval": (run_ref.path / "evaluation_summary.csv").exists(),
        "hpc": paths["hpc_parquet"].exists(),
        "ppo_log": paths.get("ppo_progress_parquet").exists() if paths.get("ppo_progress_parquet") is not None else False,
        "traj": paths.get("trajectories_parquet").exists() if paths.get("trajectories_parquet") is not None else False,
        "report": paths["report_html"].exists() and paths["report_pdf"].exists(),
    }


def _metrics_summary(run_ref: RunRef) -> dict:
    paths = artifact_paths(run_ref)
    if not paths["metrics_parquet"].exists():
        return {}
    try:
        m = pd.read_parquet(paths["metrics_parquet"])
        out = {}
        for scenario in ["NoControl", "Baseline", "PPO"]:
            g = m[m["scenario"] == scenario]
            if len(g):
                row = g.iloc[-1]
                out[f"{scenario}_R_mean"] = float(row.get("R_mean")) if pd.notna(row.get("R_mean")) else None
                out[f"{scenario}_cost"] = float(row.get("control_cost")) if pd.notna(row.get("control_cost")) else None
        return out
    except Exception:
        return {}


def _py():
    if sys.executable:
        return sys.executable
    venv_py = Path(".venv") / "Scripts" / "python.exe"
    return str(venv_py) if venv_py.exists() else "python"


def _run_cli(args: list[str]):
    cmd = [_py(), "-m", "ppox.cli"] + args
    proc = subprocess.run(
        cmd,
        cwd=Path(__file__).resolve().parent,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr or proc.stdout)
    return proc.stdout


st.set_page_config(page_title="PPOX", layout="wide")
if "project" not in st.session_state:
    st.session_state.project = None
if "run_id" not in st.session_state:
    st.session_state.run_id = None
if "busy" not in st.session_state:
    st.session_state.busy = False
if "step" not in st.session_state:
    st.session_state.step = "Project"

st.markdown(
        """
        <style>
            .ppox-title {
                font-size: 2.1rem;
                font-weight: 800;
                line-height: 1.1;
                margin: 0.2rem 0 0.3rem 0;
                background: linear-gradient(90deg, #6EE7B7, #60A5FA, #A78BFA);
                -webkit-background-clip: text;
                background-clip: text;
                color: transparent;
                animation: ppoxGlow 3.5s ease-in-out infinite;
            }
            @keyframes ppoxGlow {
                0% { filter: drop-shadow(0 0 0 rgba(96,165,250,0.0)); }
                50% { filter: drop-shadow(0 0 10px rgba(96,165,250,0.35)); }
                100% { filter: drop-shadow(0 0 0 rgba(96,165,250,0.0)); }
            }
            .ppox-subtitle {
                font-size: 0.92rem;
                opacity: 0.85;
                margin: 0 0 0.6rem 0;
            }
            .ppox-fadein {
                animation: ppoxFade 420ms ease-out;
            }
            @keyframes ppoxFade {
                from { opacity: 0; transform: translateY(4px); }
                to { opacity: 1; transform: translateY(0px); }
            }
            div[data-testid="stSidebar"] .ppox-navbtn button {
                width: 100%;
                justify-content: flex-start;
            }
            .ppox-navdesc {
                font-size: 0.78rem;
                opacity: 0.75;
                margin: -0.45rem 0 0.55rem 0;
            }
            .ppox-active {
                font-weight: 700;
            }
        </style>
        """,
        unsafe_allow_html=True,
)

st.sidebar.markdown('<div class="ppox-title">PPOX</div>', unsafe_allow_html=True)
st.sidebar.markdown(
        '<div class="ppox-subtitle">The Effect of the Proximal Policy Optimization Algorithm on Synchronization Suppression in Complex Networks: A Parallel Implementation on High-Performance Computing Systems.</div>',
        unsafe_allow_html=True,
)

STEPS = ["Project", "Network", "Simulate", "Baseline", "Train PPO", "Evaluate", "HPC", "Export"]
STEP_DESC = {
    "Project": "Create/load a project and manage runs.",
    "Network": "Generate ER / Small-World / Scale-Free networks.",
    "Simulate": "Run no-control Kuramoto simulation and store curves/metrics.",
    "Baseline": "Run academic baseline pinning control.",
    "Train PPO": "Train PPO controller (parallel envs on Windows spawn).",
    "Evaluate": "Compare NoControl vs Baseline vs PPO + trajectories.",
    "HPC": "Benchmark runtime/speedup/efficiency with parallel workers.",
    "Export": "Generate thesis-ready HTML + PDF and datasets/plots.",
}

if "step" not in st.session_state:
    st.session_state.step = "Project"

st.sidebar.markdown("---")
for s in STEPS:
    label = f"▶ {s}" if st.session_state.step == s else s
    with st.sidebar.container():
        clicked = st.button(label, key=f"nav_{s}", disabled=bool(st.session_state.get("busy", False)))
        st.caption(STEP_DESC.get(s, ""))
    if clicked:
        st.session_state.step = s
        st.rerun()

step = st.session_state.step


def _with_busy(label: str, fn):
    if st.session_state.busy:
        st.warning("A task is already running.")
        return None
    st.session_state.busy = True
    prog = st.progress(0)
    try:
        with st.spinner(label):
            prog.progress(10)
            out = fn(prog)
            prog.progress(100)
            return out
    except Exception as e:
        st.error(str(e))
        return None
    finally:
        st.session_state.busy = False


def require_run():
    if not st.session_state.project or not st.session_state.run_id:
        st.warning("Select/create a project and run first (Project screen).")
        st.stop()
    return RunRef(project=st.session_state.project, run_id=st.session_state.run_id)


if step == "Project":
    st.header("Project")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Create")
        name = st.text_input("Project name")
        if st.button("Create project", disabled=not bool(name.strip()) if name else True):
            proj_name = name.strip()
            ensure_project(proj_name)
            st.session_state.project = proj_name
            st.success(f"Selected project: {st.session_state.project}")

    with col2:
        st.subheader("Load")
        projects = list_projects()
        proj = st.selectbox("Existing projects", [""] + projects)
        if st.button("Load project", disabled=(proj == "")):
            st.session_state.project = proj
            st.success(f"Loaded: {proj}")

    if st.session_state.project:
        st.divider()
        st.subheader(f"Runs in project: {st.session_state.project}")

        runs = list_runs(st.session_state.project)
        if not runs:
            st.info("No runs yet. Go to the Network step to generate a network (this creates the first run).")

        if runs:
            rows = []
            for r in runs:
                cfg_path = artifact_paths(r)["config"]
                cfg = read_json(cfg_path) if cfg_path.exists() else {}
                flags = _artifact_flags(r)
                row = {
                    "run_id": r.run_id,
                    "datetime": cfg.get("timestamp"),
                    "scenario": cfg.get("scenario"),
                    "graph": flags["graph"],
                    "state": flags["state"],
                    "metrics": flags["metrics"],
                    "model": flags["model"],
                    "eval": flags["eval"],
                    "hpc": flags["hpc"],
                    "ppo_log": flags["ppo_log"],
                    "traj": flags["traj"],
                    "report": flags["report"],
                }
                row.update(_metrics_summary(r))
                rows.append(row)

            df = pd.DataFrame(rows)
            st.dataframe(df, use_container_width=True, hide_index=True)

            run_ids = [r.run_id for r in runs]
            pick = st.selectbox("Select run", [""] + run_ids)
            c1, c2, c3 = st.columns(3)
            with c1:
                if st.button("View", disabled=(pick == "")):
                    st.session_state.run_id = pick
                    st.success(f"Selected run: {pick}")
            with c2:
                confirm = st.checkbox("Confirm delete", value=False)
                if st.button("Delete", disabled=(pick == "") or (not confirm)):
                    delete_run(RunRef(project=st.session_state.project, run_id=pick))
                    st.rerun()
            with c3:
                st.write(" ")

        with st.expander("Danger zone", expanded=False):
            st.write("Delete the entire project (all runs and artifacts).")
            proj_name = st.session_state.project
            typed = st.text_input("Type the project name to confirm", value="", key="delete_project_typed")
            if st.button("Delete project", disabled=(typed.strip() != str(proj_name))):
                delete_project(str(proj_name))
                st.session_state.project = None
                st.session_state.run_id = None
                st.session_state.step = "Project"
                st.rerun()

elif step == "Network":
    st.header("Network Builder")
    project = st.session_state.project
    if not project:
        st.warning("Create/load a project first.")
        st.stop()

    net_type = st.selectbox("Type", ["ER", "Small-World", "Scale-Free"])
    n = st.selectbox("N", [100, 200, 300], index=1)
    seed = st.number_input("seed", min_value=0, value=123, step=1)

    st.subheader("Params")
    if net_type == "ER":
        p = st.slider("p", min_value=0.01, max_value=0.50, value=0.08, step=0.01)
        k = beta = m = None
    elif net_type == "Small-World":
        k = st.selectbox("k (even)", [6, 8, 10, 12, 14], index=2)
        beta = st.slider("beta", 0.0, 1.0, 0.2, 0.05)
        p = m = None
    else:
        m = st.selectbox("m", [1, 2, 3, 4, 5], index=1)
        p = k = beta = None

    pin_method = st.selectbox("Pinning method", ["degree", "betweenness"], index=0)
    pin_percent = st.selectbox("Percent pinned", [0.05, 0.10, 0.15], index=1)

    if st.button("Generate network", disabled=st.session_state.busy):
        def _go(prog):
            spec = NetworkSpec(type=net_type, n=int(n), seed=int(seed), p=p, k=k, beta=beta, m=m)
            g = generate_network(spec)
            stt = stats(g)
            pinned = select_pinned_nodes(g, percent=float(pin_percent), method=pin_method)
            prog.progress(40)

            import networkx as nx

            pos = nx.spring_layout(g, seed=int(seed))
            deg = dict(g.degree())
            edge_x = []
            edge_y = []
            for u, v in g.edges():
                x0, y0 = pos[u]
                x1, y1 = pos[v]
                edge_x += [x0, x1, None]
                edge_y += [y0, y1, None]

            pinned_set = set(map(int, pinned))
            node_x = []
            node_y = []
            node_color = []
            node_size = []
            node_line_w = []
            node_text = []
            for node in g.nodes():
                x0, y0 = pos[node]
                node_x.append(x0)
                node_y.append(y0)
                is_pinned = int(node) in pinned_set
                node_color.append(SCENARIO_COLORS["PPO"] if is_pinned else SCENARIO_COLORS["NoControl"])
                d = int(deg.get(node, 0))
                base = 6.0 + 1.6 * np.log1p(d)
                node_size.append(float(base + (4.0 if is_pinned else 0.0)))
                node_line_w.append(1.2 if is_pinned else 0.0)
                node_text.append(f"node={node}<br>degree={d}<br>pinned={is_pinned}")

            fig = go.Figure(
                data=[
                    go.Scatter(
                        x=edge_x,
                        y=edge_y,
                        mode="lines",
                        hoverinfo="skip",
                        line=dict(width=0.8, color=SCENARIO_COLORS["NoControl"]),
                        opacity=0.25,
                        showlegend=False,
                    ),
                    go.Scatter(
                        x=node_x,
                        y=node_y,
                        mode="markers",
                        hoverinfo="text",
                        text=node_text,
                        marker=dict(
                            size=node_size,
                            color=node_color,
                            line=dict(color=SCENARIO_COLORS["Baseline"], width=node_line_w),
                            opacity=0.95,
                        ),
                        showlegend=False,
                    ),
                ]
            )
            fig.update_layout(
                template=PLOTLY_TEMPLATE,
                height=420,
                margin=dict(l=10, r=10, t=30, b=10),
            )
            fig.update_xaxes(visible=False)
            fig.update_yaxes(visible=False, scaleanchor="x", scaleratio=1)
            st.plotly_chart(fig, use_container_width=True)

            st.write(
                {
                    "edges": stt.m_edges,
                    "avg_degree": stt.avg_degree,
                    "clustering": stt.clustering,
                    "components": stt.n_components,
                    "is_connected": stt.is_connected,
                }
            )
            if not stt.is_connected:
                st.warning("Network is disconnected.")
            run_ref = new_run(project, scenario="setup", seed=int(seed))
            st.session_state.run_id = run_ref.run_id

            paths = artifact_paths(run_ref)
            adj = adjacency_matrix(g)
            from ppox.storage.storage import save_npz

            save_npz(
                paths["graph_npz"],
                adj=adj,
                pinned_nodes=np.array(pinned, dtype=int),
                stats=np.array([stt.avg_degree, stt.clustering, stt.m_edges, stt.n_components], dtype=float),
            )
            prog.progress(70)

            cfg = read_json(paths["config"])
            cfg["network"] = {
                "type": net_type,
                "n": int(n),
                "params": {"p": p, "k": k, "beta": beta, "m": m},
                "seed": int(seed),
                "stats": {
                    "edges": stt.m_edges,
                    "avg_degree": stt.avg_degree,
                    "clustering": stt.clustering,
                    "components": stt.n_components,
                    "is_connected": stt.is_connected,
                },
                "pinned": {"method": pin_method, "percent": float(pin_percent), "nodes": pinned},
            }
            write_json(paths["config"], cfg)
            return run_ref

        run_ref = _with_busy("Generating network...", _go)
        if run_ref is not None:
            st.success(f"Created run: {run_ref.run_id}")

elif step == "Simulate":
    st.header("Simulate (No Control)")
    run_ref = require_run()

    dt = st.number_input("dt", min_value=0.001, value=0.05, step=0.01)
    t_total = st.number_input("total time T", min_value=0.5, value=10.0, step=0.5)
    k = st.number_input("coupling K", min_value=0.0, value=1.5, step=0.1)
    omega_dist = st.selectbox("omega dist", ["Normal", "Uniform"], index=0)
    omega_scale = st.number_input("omega scale", min_value=0.1, value=1.0, step=0.1)
    seed = st.number_input("seed", min_value=0, value=123, step=1)

    if st.button("Run simulation", disabled=st.session_state.busy):
        def _go(prog):
            _run_cli([
                "simulate",
                "--project", run_ref.project,
                "--run-id", run_ref.run_id,
                "--dt", str(dt),
                "--t-total", str(t_total),
                "--k", str(k),
                "--omega-dist", omega_dist,
                "--omega-scale", str(omega_scale),
                "--seed", str(int(seed)),
            ])
            prog.progress(80)

        _with_busy("Running solve_ivp...", _go)

        paths = artifact_paths(run_ref)
        st.success("Done")
        if paths["curves_parquet"].exists():
            try:
                cdf = pd.read_parquet(paths["curves_parquet"])
                if set(["t", "R"]).issubset(cdf.columns):
                    if "scenario" in cdf.columns:
                        cdf = cdf[cdf["scenario"].astype(str) == "NoControl"].copy()
                    cdf = cdf.sort_values("t", kind="mergesort").reset_index(drop=True)

                    fig = px.line(
                        cdf,
                        x="t",
                        y="R",
                        title="No Control: R(t)",
                        template=PLOTLY_TEMPLATE,
                        render_mode="webgl",
                    )
                    fig.update_traces(line=dict(color=SCENARIO_COLORS["NoControl"], width=3))
                    _style_plotly(fig, title="No Control: R(t)", x_title="t", y_title="R")
                    fig.update_yaxes(range=_unit_y_range(cdf["R"]))
                    st.plotly_chart(fig, use_container_width=True)
            except Exception:
                pass
        if (paths["plots"] / "rt_no_control.png").exists():
            with st.expander("Show saved PNG (legacy)"):
                st.image(str(paths["plots"] / "rt_no_control.png"))
        if paths["metrics_parquet"].exists():
            st.dataframe(pd.read_parquet(paths["metrics_parquet"]), use_container_width=True)

elif step == "Baseline":
    st.header("Baseline (Pinning Control)")
    run_ref = require_run()
    pin_method = st.selectbox("Pinning method", ["degree", "betweenness"], index=0)
    pin_percent = st.selectbox("Percent pinned", [0.05, 0.10, 0.15], index=1)

    pin_strength = st.slider("Pin strength", min_value=0.0, max_value=2.0, value=0.8, step=0.05)
    tau = st.number_input("tau (optional)", min_value=0.0, max_value=1.0, value=0.3, step=0.05)

    if st.button("Run baseline", disabled=st.session_state.busy):
        def _go(prog):
            import networkx as nx
            from ppox.storage.storage import load_npz, save_npz

            paths = artifact_paths(run_ref)
            gdat = load_npz(paths["graph_npz"])
            adj = np.array(gdat["adj"], dtype=float)
            g = nx.from_numpy_array(adj)
            pinned = select_pinned_nodes(g, percent=float(pin_percent), method=pin_method)
            save_npz(paths["graph_npz"], adj=adj, pinned_nodes=np.array(pinned, dtype=int), stats=gdat["stats"])

            cfg = read_json(paths["config"])
            if "network" in cfg:
                cfg["network"]["pinned"] = {"method": pin_method, "percent": float(pin_percent), "nodes": pinned}
            write_json(paths["config"], cfg)
            prog.progress(40)

            _run_cli([
                "baseline",
                "--project", run_ref.project,
                "--run-id", run_ref.run_id,
                "--pin-strength", str(pin_strength),
                "--tau", str(tau),
            ])
            prog.progress(85)

        _with_busy("Running baseline...", _go)

        paths = artifact_paths(run_ref)
        st.success("Done")
        if paths["curves_parquet"].exists():
            try:
                cdf = pd.read_parquet(paths["curves_parquet"])
                if set(["t", "R"]).issubset(cdf.columns):
                    if "scenario" not in cdf.columns:
                        cdf = cdf.copy()
                        cdf["scenario"] = "NoControl"
                    want = cdf[cdf["scenario"].astype(str).isin(["NoControl", "Baseline"])].copy()
                    if len(want):
                        fig = px.line(
                            want,
                            x="t",
                            y="R",
                            color="scenario",
                            color_discrete_map=SCENARIO_COLORS,
                            category_orders={"scenario": ["NoControl", "Baseline", "PPO"]},
                            title="R(t): NoControl vs Baseline",
                            template=PLOTLY_TEMPLATE,
                            render_mode="webgl",
                        )
                        fig.update_traces(line=dict(width=3))
                        _style_plotly(fig, title="R(t): NoControl vs Baseline", x_title="t", y_title="R")
                        fig.update_yaxes(range=_unit_y_range(want["R"]))
                        st.plotly_chart(fig, use_container_width=True)
            except Exception:
                pass
        if (paths["plots"] / "rt_baseline.png").exists():
            with st.expander("Show saved PNG (legacy)"):
                st.image(str(paths["plots"] / "rt_baseline.png"))
        if paths["metrics_parquet"].exists():
            st.dataframe(pd.read_parquet(paths["metrics_parquet"]), use_container_width=True)

elif step == "Train PPO":
    st.header("Train PPO (Multi-control)")
    run_ref = require_run()

    timesteps = st.number_input("Training timesteps", min_value=1000, value=20000, step=1000)
    n_envs = st.selectbox("Parallel envs", [1, 2, 4, 8], index=2)

    coupling_control = st.checkbox("Coupling control", value=True)
    pinning_control = st.checkbox("Pinning strength control", value=True)
    noise_control = st.checkbox("Noise control", value=False)

    alpha = st.number_input("alpha", min_value=0.0, value=1.0, step=0.1)
    beta = st.number_input("beta", min_value=0.0, value=0.05, step=0.01)
    seed = st.number_input("seed", min_value=0, value=123, step=1)

    if st.button("Train", disabled=(n_envs > 8) or st.session_state.busy):
        def _go(prog):
            out = _run_cli([
                "train",
                "--project", run_ref.project,
                "--run-id", run_ref.run_id,
                "--timesteps", str(int(timesteps)),
                "--n-envs", str(int(n_envs)),
                "--alpha", str(float(alpha)),
                "--beta", str(float(beta)),
                "--seed", str(int(seed)),
                "--coupling-control" if coupling_control else "--no-coupling-control",
                "--pinning-control" if pinning_control else "--no-pinning-control",
                "--noise-control" if noise_control else "--no-noise-control",
            ])
            prog.progress(95)
            return out

        out = _with_busy("Training PPO...", _go)
        if out is not None:
            st.success("Training finished")
            try:
                payload = json.loads(out)
                st.json(_redact_path_fields(payload))
            except Exception:
                st.code(out)

        paths = artifact_paths(run_ref)
        if paths["model"].exists():
            st.download_button(
                label="Download trained model (model.zip)",
                data=paths["model"].read_bytes(),
                file_name="model.zip",
                mime="application/zip",
            )

elif step == "Evaluate":
    st.header("Evaluate")
    run_ref = require_run()

    n_runs = st.slider("runs count", min_value=10, max_value=50, value=20, step=5)
    tau = st.slider("success threshold tau", min_value=0.0, max_value=1.0, value=0.3, step=0.05)
    seed = st.number_input("seed", min_value=0, value=123, step=1)

    cross = st.checkbox("Use different topology (graph from another run)", value=False)
    graph_run_id = None
    if cross and st.session_state.project:
        runs = list_runs(st.session_state.project)
        run_ids = [r.run_id for r in runs]
        if run_ids:
            graph_run_id = st.selectbox("Graph source run_id", run_ids, index=0)

    if st.button("Run evaluation", disabled=st.session_state.busy):
        def _go(prog):
            args = [
                "evaluate",
                "--project", run_ref.project,
                "--run-id", run_ref.run_id,
                "--n-runs", str(int(n_runs)),
                "--tau", str(float(tau)),
                "--seed", str(int(seed)),
            ]
            if cross and graph_run_id:
                args += ["--graph-run-id", str(graph_run_id)]
            out = _run_cli(args)
            prog.progress(95)
            return out

        out = _with_busy("Evaluating...", _go)
        if out is not None:
            st.success("Done")
            st.text(out)
        paths = artifact_paths(run_ref)
        eval_path = run_ref.path / "evaluation.parquet"
        if eval_path.exists():
            try:
                edf = pd.read_parquet(eval_path)
                if set(["scenario", "R_mean"]).issubset(edf.columns):
                    st.subheader("Interactive evaluation")
                    fig = px.box(
                        edf,
                        x="scenario",
                        y="R_mean",
                        points="all",
                        color="scenario",
                        color_discrete_map=SCENARIO_COLORS,
                        category_orders={"scenario": ["NoControl", "Baseline", "PPO"]},
                        title="R_mean distribution",
                        template=PLOTLY_TEMPLATE,
                    )
                    _style_plotly(fig, title="R_mean distribution", x_title="scenario", y_title="R_mean", height=380)
                    fig.update_yaxes(range=_unit_y_range(edf["R_mean"], min_upper=0.1))
                    st.plotly_chart(fig, use_container_width=True)
            except Exception:
                pass
        if (paths["plots"] / "eval_rmean_box.png").exists():
            with st.expander("Show saved PNG (legacy)"):
                st.image(str(paths["plots"] / "eval_rmean_box.png"))
        ok_path = run_ref.path / "trajectories_ok.txt"
        err_path = run_ref.path / "trajectories_error.txt"
        if ok_path.exists():
            st.subheader("Representative trajectories")
            st.code(ok_path.read_text(encoding="utf-8"))
        if err_path.exists():
            st.subheader("Trajectory generation error")
            st.code(err_path.read_text(encoding="utf-8"))

        for name in ["traj_r_overlay.png", "traj_actions.png", "traj_reward.png"]:
            p = paths["plots"] / name
            if p.exists():
                with st.expander(f"Show saved PNG: {name} (legacy)"):
                    st.image(str(p))
        if paths.get("trajectories_parquet") is not None and paths["trajectories_parquet"].exists():
            try:
                traj = pd.read_parquet(paths["trajectories_parquet"])
                st.subheader("Interactive trajectories")
                if set(["t", "R", "scenario"]).issubset(traj.columns):
                    fig_r = px.line(
                        traj,
                        x="t",
                        y="R",
                        color="scenario",
                        color_discrete_map=SCENARIO_COLORS,
                        category_orders={"scenario": ["NoControl", "Baseline", "PPO"]},
                        title="Representative R(t)",
                        template=PLOTLY_TEMPLATE,
                        render_mode="webgl",
                    )
                    fig_r.update_traces(line=dict(width=3))
                    _style_plotly(fig_r, title="Representative R(t)", x_title="t", y_title="R")
                    fig_r.update_yaxes(range=_unit_y_range(traj["R"]))
                    st.plotly_chart(fig_r, use_container_width=True)

                if set(["t", "K", "pin_strength", "scenario"]).issubset(traj.columns):
                    fig_k = px.line(
                        traj,
                        x="t",
                        y="K",
                        color="scenario",
                        color_discrete_map=SCENARIO_COLORS,
                        category_orders={"scenario": ["NoControl", "Baseline", "PPO"]},
                        title="Action: K(t)",
                        template=PLOTLY_TEMPLATE,
                        render_mode="webgl",
                    )
                    fig_k.update_traces(line=dict(width=3))
                    _style_plotly(fig_k, title="Action: K(t)", x_title="t", y_title="K", height=320)
                    st.plotly_chart(fig_k, use_container_width=True)

                    fig_pin = px.line(
                        traj,
                        x="t",
                        y="pin_strength",
                        color="scenario",
                        color_discrete_map=SCENARIO_COLORS,
                        category_orders={"scenario": ["NoControl", "Baseline", "PPO"]},
                        title="Action: pin_strength(t)",
                        template=PLOTLY_TEMPLATE,
                        render_mode="webgl",
                    )
                    fig_pin.update_traces(line=dict(width=3))
                    _style_plotly(fig_pin, title="Action: pin_strength(t)", x_title="t", y_title="pin_strength", height=320)
                    st.plotly_chart(fig_pin, use_container_width=True)

                if set(["t", "reward", "scenario"]).issubset(traj.columns):
                    fig_rew = px.line(
                        traj,
                        x="t",
                        y="reward",
                        color="scenario",
                        color_discrete_map=SCENARIO_COLORS,
                        category_orders={"scenario": ["NoControl", "Baseline", "PPO"]},
                        title="Reward(t)",
                        template=PLOTLY_TEMPLATE,
                        render_mode="webgl",
                    )
                    fig_rew.update_traces(line=dict(width=3))
                    _style_plotly(fig_rew, title="Reward(t)", x_title="t", y_title="reward", height=320)
                    st.plotly_chart(fig_rew, use_container_width=True)
            except Exception:
                pass

elif step == "HPC":
    st.header("HPC Performance")
    run_ref = require_run()

    workers = st.multiselect("worker counts", [1, 2, 4, 8], default=[1, 2, 4, 8])
    workload = st.slider("workload size", min_value=20, max_value=100, value=40, step=10)
    seed = st.number_input("seed", min_value=0, value=123, step=1)

    if st.button("Run benchmark", disabled=(len(workers) == 0) or st.session_state.busy):
        def _go(prog):
            out = _run_cli([
                "hpc",
                "--project", run_ref.project,
                "--run-id", run_ref.run_id,
                "--workers", *[str(w) for w in workers],
                "--workload", str(int(workload)),
                "--seed", str(int(seed)),
            ])
            prog.progress(95)
            return out

        out = _with_busy("Benchmarking...", _go)
        if out is not None:
            st.success("Done")
            st.text(out)
        paths = artifact_paths(run_ref)
        if paths["hpc_parquet"].exists():
            try:
                hdf = pd.read_parquet(paths["hpc_parquet"])
                st.subheader("Interactive performance")
                if set(["workers", "runtime_s"]).issubset(hdf.columns):
                    fig_rt = px.line(hdf, x="workers", y="runtime_s", markers=True, title="Runtime vs workers", template=PLOTLY_TEMPLATE)
                    fig_rt.update_traces(line=dict(width=3))
                    _style_plotly(fig_rt, title="Runtime vs workers", x_title="workers", y_title="runtime_s", height=360)
                    st.plotly_chart(fig_rt, use_container_width=True)
                if set(["workers", "speedup"]).issubset(hdf.columns):
                    fig_sp = px.line(hdf, x="workers", y="speedup", markers=True, title="Speedup", template=PLOTLY_TEMPLATE)
                    fig_sp.update_traces(line=dict(width=3))
                    _style_plotly(fig_sp, title="Speedup", x_title="workers", y_title="speedup", height=340)
                    st.plotly_chart(fig_sp, use_container_width=True)
                if set(["workers", "efficiency"]).issubset(hdf.columns):
                    fig_eff = px.line(hdf, x="workers", y="efficiency", markers=True, title="Efficiency", template=PLOTLY_TEMPLATE)
                    fig_eff.update_traces(line=dict(width=3))
                    _style_plotly(fig_eff, title="Efficiency", x_title="workers", y_title="efficiency", height=340)
                    fig_eff.update_yaxes(range=[0, 1])
                    st.plotly_chart(fig_eff, use_container_width=True)
            except Exception:
                pass
        for name in ["hpc_runtime.png", "hpc_speedup.png", "hpc_efficiency.png"]:
            p = paths["plots"] / name
            if p.exists():
                with st.expander(f"Show saved PNG: {name} (legacy)"):
                    st.image(str(p))

elif step == "Export":
    st.header("Export")
    run_ref = require_run()

    export_format = st.radio("Report format", ["HTML", "PDF"], horizontal=True)

    if st.button("Generate", disabled=st.session_state.busy):
        def _go(prog):
            fmt = "html" if export_format == "HTML" else "pdf"
            out = _run_cli([
                "export",
                "--project", run_ref.project,
                "--run-id", run_ref.run_id,
                "--format", fmt,
            ])
            prog.progress(95)
            return out

        out = _with_busy("Generating report...", _go)
        if out is not None:
            st.success("Done")
            st.code(out)

    paths = artifact_paths(run_ref)
    st.subheader("Downloads")
    if paths["model"].exists():
        st.download_button(
            label="Download model.zip",
            data=paths["model"].read_bytes(),
            file_name="model.zip",
            mime="application/zip",
        )
    if paths["report_html"].exists():
        st.download_button(
            label="Download report.html",
            data=paths["report_html"].read_bytes(),
            file_name="report.html",
            mime="text/html",
        )
    if paths["report_pdf"].exists():
        st.download_button(
            label="Download report.pdf",
            data=paths["report_pdf"].read_bytes(),
            file_name="report.pdf",
            mime="application/pdf",
        )

    st.divider()
    st.subheader("Artifact checklist")
    paths = artifact_paths(run_ref)
    checks = [
        ("config.json", paths["config"].exists()),
        ("graph.npz", paths["graph_npz"].exists()),
        ("state.npz", paths["state_npz"].exists()),
        ("metrics.parquet", paths["metrics_parquet"].exists()),
        ("curves.parquet", paths["curves_parquet"].exists()),
        ("model.zip (optional)", paths["model"].exists()),
        ("ppo_progress.parquet (if PPO)", paths.get("ppo_progress_parquet").exists() if paths.get("ppo_progress_parquet") is not None else False),
        ("evaluation_summary.csv", (run_ref.path / "evaluation_summary.csv").exists()),
        ("trajectories.parquet (if eval)", paths.get("trajectories_parquet").exists() if paths.get("trajectories_parquet") is not None else False),
        ("hpc.parquet", paths["hpc_parquet"].exists()),
        ("report.html", paths["report_html"].exists()),
        ("report.pdf", paths["report_pdf"].exists()),
    ]
    st.dataframe(pd.DataFrame([{"artifact": a, "exists": bool(e)} for a, e in checks]), use_container_width=True, hide_index=True)
