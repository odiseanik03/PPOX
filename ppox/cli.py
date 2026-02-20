from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ppox.core.dynamics import SimSpec, kuramoto_euler, kuramoto_solve_ivp
from ppox.core.metrics import summarize_curve
from ppox.core.networks import NetworkSpec, adjacency_matrix, generate_network, select_pinned_nodes, stats
from ppox.storage.storage import (
    RunRef,
    artifact_paths,
    load_npz,
    new_run,
    read_json,
    save_df,
    save_npz,
    write_json,
)


def _plot_curve(t: np.ndarray, r_t: np.ndarray, out_png: Path, title: str):
    plt.figure(figsize=(7, 3))
    plt.plot(t, r_t)
    plt.ylim(0, 1)
    plt.xlabel("t")
    plt.ylabel("R(t)")
    plt.title(title)
    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=160)
    plt.close()


def _upsert_curve(paths: dict, t: np.ndarray, r_t: np.ndarray, scenario: str):
    """Persist curves to curves.parquet with a stable schema.

    Schema:
      - scenario: str
      - t: float
      - R: float

    Older runs may have curves.parquet without a scenario column; we treat those as
    NoControl and migrate in-place.
    """

    new_df = pd.DataFrame({"scenario": scenario, "t": t, "R": r_t})
    out_path = paths["curves_parquet"]
    if out_path.exists():
        df = pd.read_parquet(out_path)
        if "scenario" not in df.columns:
            df = df.copy()
            df["scenario"] = "NoControl"
        keep = df[df["scenario"].astype(str) != str(scenario)]
        df = pd.concat([keep, new_df], ignore_index=True)
    else:
        df = new_df

    df = df.sort_values(["scenario", "t"], kind="mergesort").reset_index(drop=True)
    df.to_parquet(out_path, index=False)


def cmd_new(args):
    run_ref = new_run(args.project, scenario="setup", seed=args.seed)

    net_spec = NetworkSpec(
        type=args.type,
        n=args.n,
        seed=args.seed,
        p=args.p,
        k=args.k,
        beta=args.beta,
        m=args.m,
    )
    g = generate_network(net_spec)
    st = stats(g)
    adj = adjacency_matrix(g)

    pinned = select_pinned_nodes(g, percent=float(args.pinned_percent), method=args.pinning_method)

    paths = artifact_paths(run_ref)
    save_npz(paths["graph_npz"], adj=adj, pinned_nodes=np.array(pinned, dtype=int), stats=np.array([st.avg_degree, st.clustering, st.m_edges, st.n_components], dtype=float))

    cfg = read_json(paths["config"])
    cfg["network"] = {
        "type": args.type,
        "n": args.n,
        "params": {"p": args.p, "k": args.k, "beta": args.beta, "m": args.m},
        "seed": args.seed,
        "stats": {
            "edges": st.m_edges,
            "avg_degree": st.avg_degree,
            "clustering": st.clustering,
            "components": st.n_components,
            "is_connected": st.is_connected,
        },
        "pinned": {
            "method": args.pinning_method,
            "percent": float(args.pinned_percent),
            "nodes": pinned,
        },
    }
    write_json(paths["config"], cfg)

    print(json.dumps({"project": run_ref.project, "run_id": run_ref.run_id, "path": str(run_ref.path)}, indent=2))


def cmd_simulate(args):
    run_ref = RunRef(project=args.project, run_id=args.run_id)
    paths = artifact_paths(run_ref)
    cfg = read_json(paths["config"])

    graph = load_npz(paths["graph_npz"])
    adj = np.array(graph["adj"], dtype=float)

    sim_spec = SimSpec(
        dt=float(args.dt),
        t_total=float(args.t_total),
        k_coupling=float(args.k),
        omega_dist=args.omega_dist,
        omega_scale=float(args.omega_scale),
        seed=args.seed,
    )

    out = kuramoto_solve_ivp(adj, sim_spec)
    save_npz(paths["state_npz"], omega=out["omega"], theta0=out["theta"][0])

    summ = summarize_curve(out["t"], out["r_t"], runtime_s=out["runtime_s"], tau=args.tau)
    metrics_df = pd.DataFrame([
        {
            "scenario": "NoControl",
            "R_mean": summ.r_mean,
            "R_final": summ.r_final,
            "runtime_s": summ.runtime_s,
            "control_cost": 0.0,
        }
    ])
    save_df(metrics_df, paths["metrics_csv"], paths["metrics_parquet"])

    _upsert_curve(paths, out["t"], out["r_t"], scenario="NoControl")

    _plot_curve(out["t"], out["r_t"], paths["plots"] / "rt_no_control.png", "No Control: R(t)")

    cfg["simulate"] = {
        "dt": sim_spec.dt,
        "t_total": sim_spec.t_total,
        "k": sim_spec.k_coupling,
        "omega_dist": sim_spec.omega_dist,
        "omega_scale": sim_spec.omega_scale,
        "seed": args.seed,
    }
    write_json(paths["config"], cfg)
    print("ok")


def cmd_baseline(args):
    run_ref = RunRef(project=args.project, run_id=args.run_id)
    paths = artifact_paths(run_ref)
    cfg = read_json(paths["config"])

    graph = load_npz(paths["graph_npz"])
    adj = np.array(graph["adj"], dtype=float)
    pinned = list(map(int, graph["pinned_nodes"].tolist()))

    state = load_npz(paths["state_npz"])
    omega = np.array(state["omega"], dtype=float)
    theta0 = np.array(state["theta0"], dtype=float)

    sim = cfg.get("simulate") or {}
    sim_spec = SimSpec(
        dt=float(sim.get("dt", args.dt)),
        t_total=float(sim.get("t_total", args.t_total)),
        k_coupling=float(sim.get("k", args.k)),
        omega_dist=sim.get("omega_dist", "Normal"),
        omega_scale=float(sim.get("omega_scale", 1.0)),
        seed=sim.get("seed", args.seed),
    )

    pin_strength = float(args.pin_strength)

    def control_cb(t, theta, k, step_idx):
        if not pinned:
            return np.zeros_like(theta), 0.0
        phi = np.angle(np.exp(1j * theta).mean())
        u = np.zeros_like(theta)
        u[np.array(pinned, dtype=int)] = pin_strength * np.sin(theta[np.array(pinned, dtype=int)] - phi)
        cost_inc = float(np.sum(u * u)) * sim_spec.dt
        return u, cost_inc

    out = kuramoto_euler(adj, sim_spec, theta0=theta0, omega=omega, control_cb=control_cb)
    summ = summarize_curve(out["t"], out["r_t"], runtime_s=out["runtime_s"], tau=args.tau)

    if paths["metrics_parquet"].exists():
        metrics_df = pd.read_parquet(paths["metrics_parquet"])
    else:
        metrics_df = pd.DataFrame([])

    metrics_df = pd.concat(
        [
            metrics_df,
            pd.DataFrame([
                {
                    "scenario": "Baseline",
                    "R_mean": summ.r_mean,
                    "R_final": summ.r_final,
                    "runtime_s": summ.runtime_s,
                    "control_cost": float(out["control_cost"]),
                }
            ]),
        ],
        ignore_index=True,
    )
    save_df(metrics_df, paths["metrics_csv"], paths["metrics_parquet"])

    _upsert_curve(paths, out["t"], out["r_t"], scenario="Baseline")

    _plot_curve(out["t"], out["r_t"], paths["plots"] / "rt_baseline.png", "Baseline Pinning: R(t)")

    cfg["baseline"] = {
        "pin_strength": pin_strength,
        "pinned_nodes": pinned,
    }
    write_json(paths["config"], cfg)
    print("ok")


def cmd_train(args):
    from ppox.rl.train_ppo import PPOTrainSpec, train_ppo

    run_ref = RunRef(project=args.project, run_id=args.run_id)
    paths = artifact_paths(run_ref)
    cfg = read_json(paths["config"])
    graph = load_npz(paths["graph_npz"])

    adj = np.array(graph["adj"], dtype=float)
    st_vec = np.array(graph["stats"], dtype=float)
    graph_data = {
        "adj": adj.tolist(),
        "pinned_nodes": graph["pinned_nodes"].astype(int).tolist(),
        "stats": {"avg_degree": float(st_vec[0]), "clustering": float(st_vec[1])},
    }

    sim = cfg.get("simulate") or {}
    sim_cfg = {
        "dt": float(sim.get("dt", 0.05)),
        "horizon_steps": int(args.horizon_steps),
        "k_coupling": float(sim.get("k", 1.5)),
        "omega_scale": float(sim.get("omega_scale", 1.0)),
        "k_max": float(args.k_max),
        "noise_max": float(args.noise_max),
    }

    train_spec = PPOTrainSpec(
        timesteps=int(args.timesteps),
        n_envs=int(args.n_envs),
        allow_coupling_control=bool(args.coupling_control),
        allow_pinning_control=bool(args.pinning_control),
        allow_noise_control=bool(args.noise_control),
        alpha=float(args.alpha),
        beta=float(args.beta),
        seed=args.seed,
    )

    out = train_ppo(run_ref, graph_data=graph_data, sim_cfg=sim_cfg, train_spec=train_spec)
    print(json.dumps(out, indent=2))


def cmd_evaluate(args):
    from ppox.rl.evaluate import EvalSpec, aggregate, evaluate, representative_trajectories

    run_ref = RunRef(project=args.project, run_id=args.run_id)
    paths = artifact_paths(run_ref)
    run_ref.path.mkdir(parents=True, exist_ok=True)
    paths["plots"].mkdir(parents=True, exist_ok=True)

    (run_ref.path / "evaluate_log.txt").write_text(
        json.dumps(
            {
                "cmd": "evaluate",
                "project": args.project,
                "run_id": args.run_id,
                "n_runs": int(args.n_runs),
                "tau": float(args.tau),
                "seed": int(args.seed),
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    cfg = read_json(paths["config"])
    graph_source = {"project": args.project, "run_id": args.run_id}
    if args.graph_run_id:
        src_project = args.graph_project or args.project
        src_run = RunRef(project=src_project, run_id=args.graph_run_id)
        src_paths = artifact_paths(src_run)
        graph = load_npz(src_paths["graph_npz"])
        graph_source = {"project": src_project, "run_id": args.graph_run_id}
    else:
        graph = load_npz(paths["graph_npz"])

    adj = np.array(graph["adj"], dtype=float)
    graph_data = {"adj": adj.tolist(), "pinned_nodes": graph["pinned_nodes"].astype(int).tolist()}

    sim = cfg.get("simulate") or {}
    sim_cfg = {"dt": float(sim.get("dt", args.dt)), "horizon_steps": int(args.horizon_steps), "k_coupling": float(sim.get("k", args.k)), "omega_scale": float(sim.get("omega_scale", 1.0))}

    baseline_cfg = cfg.get("baseline") or {"pin_strength": float(args.pin_strength)}

    df = evaluate(
        run_ref,
        graph_data=graph_data,
        sim_cfg=sim_cfg,
        baseline_cfg=baseline_cfg,
        eval_spec=EvalSpec(n_runs=int(args.n_runs), tau=float(args.tau), seed=args.seed),
    )

    df.to_parquet(run_ref.path / "evaluation.parquet", index=False)
    agg = aggregate(df, tau=float(args.tau))
    agg.to_csv(run_ref.path / "evaluation_summary.csv", index=False)

    import seaborn as sns

    plt.figure(figsize=(7, 3))
    sns.boxplot(data=df, x="scenario", y="R_mean")
    plt.title("R_mean distribution")
    plt.tight_layout()
    plt.savefig(paths["plots"] / "eval_rmean_box.png", dpi=160)
    plt.close()

    try:
        err_path = run_ref.path / "trajectories_error.txt"
        if err_path.exists():
            err_path.unlink()

        traj = representative_trajectories(
            run_ref,
            graph_data=graph_data,
            sim_cfg=sim_cfg,
            baseline_cfg=baseline_cfg,
            seed=int(args.seed),
        )
        traj.to_csv(paths["trajectories_csv"], index=False)
        traj.to_parquet(paths["trajectories_parquet"], index=False)

        (run_ref.path / "trajectories_ok.txt").write_text(
            json.dumps(
                {
                    "rows": int(len(traj)),
                    "scenarios": sorted(traj["scenario"].unique().tolist()) if "scenario" in traj.columns else [],
                    "csv": str(paths["trajectories_csv"].as_posix()),
                    "parquet": str(paths["trajectories_parquet"].as_posix()),
                },
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )

        plt.figure(figsize=(7, 3))
        for scenario, g in traj.groupby("scenario"):
            plt.plot(g["t"], g["R"], label=scenario)
        plt.ylim(0, 1)
        plt.xlabel("t")
        plt.ylabel("R")
        plt.title("Representative trajectory: R(t)")
        plt.legend(loc="best")
        plt.tight_layout()
        plt.savefig(paths["plots"] / "traj_r_overlay.png", dpi=160)
        plt.close()

        fig, ax = plt.subplots(2, 1, figsize=(7, 5), sharex=True)
        for scenario, g in traj.groupby("scenario"):
            ax[0].plot(g["t"], g["K"], label=scenario)
            ax[1].plot(g["t"], g["pin_strength"], label=scenario)
        ax[0].set_ylabel("K")
        ax[0].set_title("Representative trajectory: actions")
        ax[0].legend(loc="best")
        ax[1].set_ylabel("pin_strength")
        ax[1].set_xlabel("t")
        fig.tight_layout()
        fig.savefig(paths["plots"] / "traj_actions.png", dpi=160)
        plt.close(fig)

        plt.figure(figsize=(7, 3))
        for scenario, g in traj.groupby("scenario"):
            plt.plot(g["t"], g["reward"], label=scenario)
        plt.xlabel("t")
        plt.ylabel("reward")
        plt.title("Representative trajectory: reward(t)")
        plt.legend(loc="best")
        plt.tight_layout()
        plt.savefig(paths["plots"] / "traj_reward.png", dpi=160)
        plt.close()
    except Exception:
        import traceback

        (run_ref.path / "trajectories_error.txt").write_text(traceback.format_exc(), encoding="utf-8")

    cfg["evaluation"] = {"n_runs": int(args.n_runs), "tau": float(args.tau), "seed": args.seed}
    cfg["evaluation"]["graph_source"] = graph_source
    write_json(paths["config"], cfg)

    print(agg.to_string(index=False))


def cmd_hpc(args):
    from ppox.parallel.hpc_benchmark import HPCSpec, benchmark

    run_ref = RunRef(project=args.project, run_id=args.run_id)
    paths = artifact_paths(run_ref)
    cfg = read_json(paths["config"])
    graph = load_npz(paths["graph_npz"])

    adj = np.array(graph["adj"], dtype=float)

    sim = cfg.get("simulate") or {}
    dt = float(sim.get("dt", args.dt))
    steps = int(args.steps)
    k = float(sim.get("k", args.k))

    spec = HPCSpec(workers=list(map(int, args.workers)), workload=int(args.workload), seed=args.seed)
    df = benchmark(adj, dt=dt, steps=steps, k=k, spec=spec)

    save_df(df, paths["hpc_csv"], paths["hpc_parquet"])

    plt.figure(figsize=(7, 3))
    plt.plot(df["workers"], df["runtime_s"], marker="o")
    plt.xlabel("workers")
    plt.ylabel("runtime (s)")
    plt.title("Runtime vs Workers")
    plt.tight_layout()
    plt.savefig(paths["plots"] / "hpc_runtime.png", dpi=160)
    plt.close()

    plt.figure(figsize=(7, 3))
    plt.plot(df["workers"], df["speedup"], marker="o")
    plt.xlabel("workers")
    plt.ylabel("speedup")
    plt.title("Speedup")
    plt.tight_layout()
    plt.savefig(paths["plots"] / "hpc_speedup.png", dpi=160)
    plt.close()

    plt.figure(figsize=(7, 3))
    plt.plot(df["workers"], df["efficiency"], marker="o")
    plt.xlabel("workers")
    plt.ylabel("efficiency")
    plt.title("Efficiency")
    plt.tight_layout()
    plt.savefig(paths["plots"] / "hpc_efficiency.png", dpi=160)
    plt.close()

    cfg["hpc"] = {"workers": spec.workers, "workload": spec.workload, "seed": spec.seed}
    write_json(paths["config"], cfg)

    print(df.to_string(index=False))


def cmd_export(args):
    from ppox.report.report import render_html, render_pdf

    run_ref = RunRef(project=args.project, run_id=args.run_id)
    paths = artifact_paths(run_ref)

    eval_df = None
    if (run_ref.path / "evaluation_summary.csv").exists():
        eval_df = pd.read_csv(run_ref.path / "evaluation_summary.csv")

    hpc_df = None
    if paths["hpc_parquet"].exists():
        hpc_df = pd.read_parquet(paths["hpc_parquet"])

    fmt = (getattr(args, "format", None) or "all").lower()
    if fmt not in {"html", "pdf", "all"}:
        raise ValueError("--format must be one of: html, pdf, all")

    out = {}
    if fmt in {"html", "all"}:
        render_html(run_ref, eval_df=eval_df, hpc_df=hpc_df)
        out["report_html"] = str(paths["report_html"])
    if fmt in {"pdf", "all"}:
        render_pdf(run_ref)
        out["report_pdf"] = str(paths["report_pdf"])

    print(json.dumps(out, indent=2))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ppox")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_new = sub.add_parser("new", help="Create a new run with generated network")
    p_new.add_argument("--project", required=True)
    p_new.add_argument("--seed", type=int, default=123)
    p_new.add_argument("--type", choices=["ER", "Small-World", "Scale-Free"], required=True)
    p_new.add_argument("--n", type=int, choices=[100, 200, 300], default=200)
    p_new.add_argument("--p", type=float, default=0.08)
    p_new.add_argument("--k", type=int, default=10)
    p_new.add_argument("--beta", type=float, default=0.2)
    p_new.add_argument("--m", type=int, default=2)
    p_new.add_argument("--pinning-method", choices=["degree", "betweenness"], default="degree")
    p_new.add_argument("--pinned-percent", type=float, default=0.10)
    p_new.set_defaults(func=cmd_new)

    p_sim = sub.add_parser("simulate", help="Run no-control simulation")
    p_sim.add_argument("--project", required=True)
    p_sim.add_argument("--run-id", required=True)
    p_sim.add_argument("--dt", type=float, default=0.05)
    p_sim.add_argument("--t-total", type=float, default=10.0)
    p_sim.add_argument("--k", type=float, default=1.5)
    p_sim.add_argument("--omega-dist", choices=["Normal", "Uniform"], default="Normal")
    p_sim.add_argument("--omega-scale", type=float, default=1.0)
    p_sim.add_argument("--seed", type=int, default=123)
    p_sim.add_argument("--tau", type=float, default=0.3)
    p_sim.set_defaults(func=cmd_simulate)

    p_base = sub.add_parser("baseline", help="Run baseline pinning control")
    p_base.add_argument("--project", required=True)
    p_base.add_argument("--run-id", required=True)
    p_base.add_argument("--pin-strength", type=float, default=0.8)
    p_base.add_argument("--dt", type=float, default=0.05)
    p_base.add_argument("--t-total", type=float, default=10.0)
    p_base.add_argument("--k", type=float, default=1.5)
    p_base.add_argument("--seed", type=int, default=123)
    p_base.add_argument("--tau", type=float, default=0.3)
    p_base.set_defaults(func=cmd_baseline)

    p_train = sub.add_parser("train", help="Train PPO")
    p_train.add_argument("--project", required=True)
    p_train.add_argument("--run-id", required=True)
    p_train.add_argument("--timesteps", type=int, default=20000)
    p_train.add_argument("--n-envs", type=int, choices=[1, 2, 4, 8], default=4)
    p_train.add_argument("--horizon-steps", type=int, default=200)
    p_train.add_argument("--coupling-control", action=argparse.BooleanOptionalAction, default=True)
    p_train.add_argument("--pinning-control", action=argparse.BooleanOptionalAction, default=True)
    p_train.add_argument("--noise-control", action=argparse.BooleanOptionalAction, default=False)
    p_train.add_argument("--noise-max", type=float, default=0.0)
    p_train.add_argument("--k-max", type=float, default=3.0)
    p_train.add_argument("--alpha", type=float, default=1.0)
    p_train.add_argument("--beta", type=float, default=0.05)
    p_train.add_argument("--seed", type=int, default=123)
    p_train.set_defaults(func=cmd_train)

    p_eval = sub.add_parser("evaluate", help="Evaluate scenarios")
    p_eval.add_argument("--project", required=True)
    p_eval.add_argument("--run-id", required=True)
    p_eval.add_argument("--n-runs", type=int, default=20)
    p_eval.add_argument("--tau", type=float, default=0.3)
    p_eval.add_argument("--dt", type=float, default=0.05)
    p_eval.add_argument("--horizon-steps", type=int, default=200)
    p_eval.add_argument("--k", type=float, default=1.5)
    p_eval.add_argument("--pin-strength", type=float, default=0.8)
    p_eval.add_argument("--graph-project", type=str, default=None, help="Optional: project to load graph from (cross-topology)")
    p_eval.add_argument("--graph-run-id", type=str, default=None, help="Optional: run_id to load graph from (cross-topology)")
    p_eval.add_argument("--seed", type=int, default=123)
    p_eval.set_defaults(func=cmd_evaluate)

    p_hpc = sub.add_parser("hpc", help="HPC benchmark")
    p_hpc.add_argument("--project", required=True)
    p_hpc.add_argument("--run-id", required=True)
    p_hpc.add_argument("--workers", nargs="+", default=["1", "2", "4", "8"])
    p_hpc.add_argument("--workload", type=int, default=40)
    p_hpc.add_argument("--dt", type=float, default=0.05)
    p_hpc.add_argument("--steps", type=int, default=200)
    p_hpc.add_argument("--k", type=float, default=1.5)
    p_hpc.add_argument("--seed", type=int, default=123)
    p_hpc.set_defaults(func=cmd_hpc)

    p_exp = sub.add_parser("export", help="Generate report")
    p_exp.add_argument("--project", required=True)
    p_exp.add_argument("--run-id", required=True)
    p_exp.add_argument("--format", choices=["html", "pdf", "all"], default="all")
    p_exp.set_defaults(func=cmd_export)

    return p


def main():
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
