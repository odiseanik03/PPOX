from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import pandas as pd
from jinja2 import Environment, FileSystemLoader, select_autoescape
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from ppox.storage.storage import RunRef, artifact_paths, read_json


def _fmt(v):
    if v is None:
        return "-"
    if isinstance(v, bool):
        return "Yes" if v else "No"
    if isinstance(v, float):
        return f"{v:.6g}"
    if isinstance(v, (list, tuple)):
        if len(v) > 12:
            return ", ".join(map(str, v[:12])) + f" … (+{len(v) - 12})"
        return ", ".join(map(str, v))
    if isinstance(v, dict):
        return json.dumps(v, sort_keys=True)
    return str(v)


def _df_table_html(df: pd.DataFrame, *, max_rows: int | None = None) -> str:
    if max_rows is not None and len(df) > max_rows:
        df = df.head(max_rows)
    return df.to_html(index=False)


def _df_to_platypus_table(df: pd.DataFrame, *, max_rows: int | None = None) -> Table:
    if max_rows is not None and len(df) > max_rows:
        df = df.head(max_rows)
    data = [list(df.columns)] + df.astype(str).values.tolist()
    tbl = Table(data, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F0F0F0")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#DDDDDD")),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    return tbl


def _kv_to_table(kv: dict) -> pd.DataFrame:
    rows = []
    for k, v in kv.items():
        rows.append({"Field": str(k), "Value": _fmt(v)})
    return pd.DataFrame(rows)


def _plot_groups(plots_dir: Path) -> dict[str, list[str]]:
    """Map plot filenames into logical report sections."""

    groups = {
        "Simulate": ["rt_no_control.png"],
        "Baseline": ["rt_baseline.png"],
        "PPO Training": ["ppo_training_curve.png"],
        "Evaluation": ["eval_rmean_box.png"],
        "Trajectories": ["traj_r_overlay.png", "traj_actions.png", "traj_reward.png"],
        "HPC": ["hpc_runtime.png", "hpc_speedup.png", "hpc_efficiency.png"],
    }

    out: dict[str, list[str]] = {}
    assigned: set[str] = set()
    for sec, names in groups.items():
        existing = []
        for n in names:
            if (plots_dir / n).exists():
                existing.append(f"plots/{n}")
                assigned.add(n)
        if existing:
            out[sec] = existing

    if plots_dir.exists():
        others = []
        for p in sorted(plots_dir.glob("*.png")):
            if p.name not in assigned:
                others.append(f"plots/{p.name}")
        if others:
            out["Other"] = others
    return out


def _redact_config_for_report(cfg: dict) -> dict:
    """Hide noisy local path fields from the rendered report configuration.

    The on-disk config.json remains unchanged; this affects only the report view.
    """

    try:
        safe = json.loads(json.dumps(cfg))
    except Exception:
        safe = dict(cfg)

    def redact_paths(obj):
        if isinstance(obj, dict):
            return {k: redact_paths(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [redact_paths(v) for v in obj]
        if isinstance(obj, str):
            if ("\\" in obj) or ("/" in obj) or (":" in obj and len(obj) > 2):
                name = Path(obj).name
                return name or obj
        return obj

    safe = redact_paths(safe)

    ppo = safe.get("ppo_train")
    if isinstance(ppo, dict):
        for k in ["model_path", "progress_csv", "progress_parquet"]:
            if k in ppo:
                ppo.pop(k, None)
    return safe


def render_html(run_ref: RunRef, eval_df: Optional[pd.DataFrame] = None, hpc_df: Optional[pd.DataFrame] = None) -> Path:
    paths = artifact_paths(run_ref)
    cfg = read_json(paths["config"])
    cfg_report = _redact_config_for_report(cfg)

    plot_groups = _plot_groups(paths["plots"])

    env = Environment(
        loader=FileSystemLoader(str(Path(__file__).parent)),
        autoescape=select_autoescape(["html", "xml"]),
    )
    tpl = env.get_template("template.html.j2")

    eval_table_html = None
    if eval_df is not None and len(eval_df):
        eval_table_html = _df_table_html(eval_df)

    metrics_table_html = None
    if paths["metrics_parquet"].exists():
        try:
            metrics_df = pd.read_parquet(paths["metrics_parquet"])
            metrics_table_html = _df_table_html(metrics_df)
        except Exception:
            metrics_table_html = None

    hpc_table_html = None
    if hpc_df is not None and len(hpc_df):
        hpc_table_html = _df_table_html(hpc_df)

    train_table_html = None
    if paths.get("ppo_progress_parquet") is not None and paths["ppo_progress_parquet"].exists():
        try:
            train_df = pd.read_parquet(paths["ppo_progress_parquet"])
            train_table_html = _df_table_html(train_df.tail(12))
        except Exception:
            train_table_html = None

    traj_table_html = None
    if paths.get("trajectories_parquet") is not None and paths["trajectories_parquet"].exists():
        try:
            traj_df = pd.read_parquet(paths["trajectories_parquet"])
            traj_table_html = _df_table_html(traj_df.tail(12))
        except Exception:
            traj_table_html = None

    network = cfg_report.get("network") or {}
    simulate = cfg_report.get("simulate") or {}
    baseline = cfg_report.get("baseline") or {}
    ppo_train = cfg_report.get("ppo_train") or {}
    evaluation = cfg_report.get("evaluation") or {}
    hpc = cfg_report.get("hpc") or {}

    sections = [
        {
            "title": "Network",
            "inputs": {
                "type": network.get("type"),
                "n": network.get("n"),
                "seed": network.get("seed"),
                "params": network.get("params"),
                "pinned_method": (network.get("pinned") or {}).get("method"),
                "pinned_percent": (network.get("pinned") or {}).get("percent"),
                "pinned_count": len((network.get("pinned") or {}).get("nodes") or []),
                "stats": network.get("stats"),
            },
            "plots": plot_groups.get("Network", []),
        },
        {
            "title": "Simulate (No Control)",
            "inputs": {
                "dt": simulate.get("dt"),
                "t_total": simulate.get("t_total"),
                "k": simulate.get("k"),
                "omega_dist": simulate.get("omega_dist"),
                "omega_scale": simulate.get("omega_scale"),
                "seed": simulate.get("seed"),
            },
            "plots": plot_groups.get("Simulate", []),
        },
        {
            "title": "Baseline (Pinning Control)",
            "inputs": {
                "pin_strength": baseline.get("pin_strength"),
                "pinned_nodes_count": len(baseline.get("pinned_nodes") or []),
            },
            "plots": plot_groups.get("Baseline", []),
        },
        {
            "title": "PPO Training",
            "inputs": {
                "timesteps": ppo_train.get("timesteps"),
                "n_envs": ppo_train.get("n_envs"),
                "alpha": ppo_train.get("alpha"),
                "beta": ppo_train.get("beta"),
                "seed": ppo_train.get("seed"),
                "allow_coupling_control": ppo_train.get("allow_coupling_control"),
                "allow_pinning_control": ppo_train.get("allow_pinning_control"),
                "allow_noise_control": ppo_train.get("allow_noise_control"),
                "train_runtime_s": ppo_train.get("train_runtime_s"),
            },
            "plots": plot_groups.get("PPO Training", []),
        },
        {
            "title": "Evaluation",
            "inputs": {
                "n_runs": evaluation.get("n_runs"),
                "tau": evaluation.get("tau"),
                "seed": evaluation.get("seed"),
                "graph_source": evaluation.get("graph_source"),
            },
            "plots": plot_groups.get("Evaluation", []) + plot_groups.get("Trajectories", []),
        },
        {
            "title": "HPC Performance",
            "inputs": {
                "workers": hpc.get("workers"),
                "workload": hpc.get("workload"),
                "seed": hpc.get("seed"),
            },
            "plots": plot_groups.get("HPC", []),
        },
        {
            "title": "Other Plots",
            "inputs": {},
            "plots": plot_groups.get("Other", []),
        },
    ]

    html = tpl.render(
        project=cfg.get("project"),
        run_id=cfg.get("run_id"),
        timestamp=cfg.get("timestamp"),
        seed=cfg.get("seed"),
        config_json=json.dumps(cfg_report, indent=2, sort_keys=True),
        sections=sections,
        metrics_table_html=metrics_table_html,
        eval_table_html=eval_table_html,
        hpc_table_html=hpc_table_html,
        train_table_html=train_table_html,
        traj_table_html=traj_table_html,
    )

    paths["report_html"].write_text(html, encoding="utf-8")
    return paths["report_html"]


def render_pdf(run_ref: RunRef) -> Path:
    paths = artifact_paths(run_ref)
    cfg = _redact_config_for_report(read_json(paths["config"]))

    styles = getSampleStyleSheet()
    h1 = styles["Heading1"]
    h2 = styles["Heading2"]
    body = styles["BodyText"]

    doc = SimpleDocTemplate(
        str(paths["report_pdf"]),
        pagesize=letter,
        leftMargin=0.75 * inch,
        rightMargin=0.75 * inch,
        topMargin=0.75 * inch,
        bottomMargin=0.75 * inch,
        title=f"PPOX Report - {cfg.get('run_id')}",
    )

    story = []
    story.append(Paragraph("PPOX Thesis Report", h1))
    story.append(Paragraph(f"<b>Project</b>: {_fmt(cfg.get('project'))} &nbsp;&nbsp; <b>Run</b>: {_fmt(cfg.get('run_id'))} &nbsp;&nbsp; <b>Timestamp</b>: {_fmt(cfg.get('timestamp'))}", body))
    story.append(Paragraph(f"<b>Seed</b>: {_fmt(cfg.get('seed'))}", body))
    story.append(Spacer(1, 10))

    if paths["metrics_parquet"].exists():
        try:
            metrics_df = pd.read_parquet(paths["metrics_parquet"])
            story.append(Paragraph("Metrics", h2))
            story.append(_df_to_platypus_table(metrics_df))
            story.append(Spacer(1, 10))
        except Exception:
            pass

    if (run_ref.path / "evaluation_summary.csv").exists():
        try:
            eval_df = pd.read_csv(run_ref.path / "evaluation_summary.csv")
            story.append(Paragraph("Evaluation", h2))
            story.append(_df_to_platypus_table(eval_df))
            story.append(Spacer(1, 10))
        except Exception:
            pass

    if paths.get("ppo_progress_parquet") is not None and paths["ppo_progress_parquet"].exists():
        try:
            train_df = pd.read_parquet(paths["ppo_progress_parquet"]).tail(12)
            story.append(Paragraph("PPO Training (Progress)", h2))
            story.append(_df_to_platypus_table(train_df))
            story.append(Spacer(1, 10))
        except Exception:
            pass

    if paths["hpc_parquet"].exists():
        try:
            hpc_df = pd.read_parquet(paths["hpc_parquet"])
            story.append(Paragraph("HPC Performance", h2))
            story.append(_df_to_platypus_table(hpc_df))
            story.append(Spacer(1, 10))
        except Exception:
            pass

    def add_inputs(title: str, inputs: dict):
        clean = {k: v for k, v in inputs.items() if v not in (None, {}, [], "")}
        if not clean:
            return
        story.append(Paragraph(title, h2))
        story.append(_df_to_platypus_table(_kv_to_table(clean)))
        story.append(Spacer(1, 10))

    network = cfg.get("network") or {}
    simulate = cfg.get("simulate") or {}
    baseline = cfg.get("baseline") or {}
    ppo_train = cfg.get("ppo_train") or {}
    evaluation = cfg.get("evaluation") or {}
    hpc = cfg.get("hpc") or {}

    add_inputs(
        "Network Inputs",
        {
            "type": network.get("type"),
            "n": network.get("n"),
            "seed": network.get("seed"),
            "params": network.get("params"),
            "pinned_method": (network.get("pinned") or {}).get("method"),
            "pinned_percent": (network.get("pinned") or {}).get("percent"),
            "pinned_count": len((network.get("pinned") or {}).get("nodes") or []),
            "stats": network.get("stats"),
        },
    )
    add_inputs(
        "Simulation Inputs",
        {
            "dt": simulate.get("dt"),
            "t_total": simulate.get("t_total"),
            "k": simulate.get("k"),
            "omega_dist": simulate.get("omega_dist"),
            "omega_scale": simulate.get("omega_scale"),
            "seed": simulate.get("seed"),
        },
    )
    add_inputs(
        "Baseline Inputs",
        {
            "pin_strength": baseline.get("pin_strength"),
            "pinned_nodes_count": len(baseline.get("pinned_nodes") or []),
        },
    )
    add_inputs(
        "PPO Training Inputs",
        {
            "timesteps": ppo_train.get("timesteps"),
            "n_envs": ppo_train.get("n_envs"),
            "alpha": ppo_train.get("alpha"),
            "beta": ppo_train.get("beta"),
            "seed": ppo_train.get("seed"),
            "allow_coupling_control": ppo_train.get("allow_coupling_control"),
            "allow_pinning_control": ppo_train.get("allow_pinning_control"),
            "allow_noise_control": ppo_train.get("allow_noise_control"),
            "train_runtime_s": ppo_train.get("train_runtime_s"),
        },
    )
    add_inputs(
        "Evaluation Inputs",
        {
            "n_runs": evaluation.get("n_runs"),
            "tau": evaluation.get("tau"),
            "seed": evaluation.get("seed"),
            "graph_source": evaluation.get("graph_source"),
        },
    )
    add_inputs(
        "HPC Inputs",
        {
            "workers": hpc.get("workers"),
            "workload": hpc.get("workload"),
            "seed": hpc.get("seed"),
        },
    )

    plots_dir = paths["plots"]
    if plots_dir.exists():
        groups = _plot_groups(plots_dir)
        for sec, rels in groups.items():
            story.append(Paragraph(f"{sec} Plots", h2))
            for rel in rels:
                p = run_ref.path / rel
                if not p.exists():
                    continue
                img = Image(str(p))
                img._restrictSize(6.5 * inch, 4.6 * inch)
                story.append(img)
                story.append(Spacer(1, 8))

    doc.build(story)
    return paths["report_pdf"]
