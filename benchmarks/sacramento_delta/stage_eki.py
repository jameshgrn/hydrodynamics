"""Batched Apple-Silicon Metal stage-only Ensemble Kalman Inversion on the Northern Sacramento Delta.

Tests whether water-surface elevation (`WSE`) observations alone — with **zero**
in-situ ADCP or rating-curve discharge data — can invert submerged macro-edge
channel conductances (USACE mainstem dredging vs. off-take chute sills) and
recover **blind** 15-minute branch discharges across a multi-loop tidal delta:

  1. Automatic graph decomposition of the 48 core distributary `COMID`s into 14
     topological macro-edges (maximal degree-2 chains between bifurcations/ports).
  2. Sparse SWOT-cadence WSE assimilation (`5` instantaneous passes over 16 days
     with `10 cm` correlated pass-roll bias and `3.5 cm` relative node noise;
     orthogonal common-mode + differential spatial head-drop update).
  3. Continuous 15-minute pressure-transducer stage-only EKI regularized by
     Morozov's discrepancy principle (`Iglesias, Lin, Lu & Stuart 2016`, stopping
     at the `9.8 cm` structural/boundary WSE floor on Iteration 1, plus Iterations
     2–3 demonstrating the semi-convergence U-curve of the terminal Kirchhoff
     parallel-branch nullspace below Walnut Grove).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import timedelta
import json
from pathlib import Path
import sys
import time
from typing import Any

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import hydro  # noqa: E402
from hydro._core import depth_from_total_area, total_area_from_depth  # noqa: E402
from benchmarks.sacramento_delta.sword_prior import (  # noqa: E402
    HOLDOUT_IDS,
    WINDOW_ISO,
    build_sacramento_delta_case,
    compute_metrics,
)

PART_IDS: tuple[str, ...] = ("USGS-11447830", "USGS-11447850", "USGS-11447903", "USGS-11447905")
EVAL_Q_IDS: tuple[str, ...] = (*HOLDOUT_IDS, "USGS-11455420")
MOROZOV_STRUCTURAL_RMSE_M: float = 0.098


def decompose_macro_edges(core_df: pd.DataFrame) -> list[list[int]]:
    """Decompose a directed channel graph into maximal degree-2 chains (topological macro-edges)."""
    if core_df.empty:
        return []
    deg: dict[int, int] = defaultdict(int)
    out_edges: dict[int, list[tuple[int, int]]] = defaultdict(list)
    in_edges: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for _, row in core_df.iterrows():
        cid = int(row["comid"])
        u, v = int(row["from_node"]), int(row["to_node"])
        deg[u] += 1
        deg[v] += 1
        out_edges[u].append((v, cid))
        in_edges[v].append((u, cid))

    for u_key in out_edges:
        out_edges[u_key].sort(key=lambda item: item[1])

    visited: set[int] = set()
    chains: list[list[int]] = []
    junction_nodes = sorted(n for n, d in deg.items() if d != 2 or len(in_edges[n]) != 1 or len(out_edges[n]) != 1)
    for start_n in junction_nodes:
        for nxt_n, first_cid in out_edges.get(start_n, ()):
            if first_cid in visited:
                continue
            chain = [first_cid]
            visited.add(first_cid)
            cur = nxt_n
            while deg[cur] == 2 and len(in_edges[cur]) == 1 and len(out_edges[cur]) == 1:
                nxt2, cid2 = out_edges[cur][0]
                if cid2 in visited:
                    break
                chain.append(cid2)
                visited.add(cid2)
                cur = nxt2
            chains.append(chain)

    # Fallback for any isolated pure cycle with all degree-2 vertices
    for _, row in core_df.sort_values("comid").iterrows():
        cid0 = int(row["comid"])
        if cid0 in visited:
            continue
        chain = [cid0]
        visited.add(cid0)
        cur = int(row["to_node"])
        while len(out_edges[cur]) == 1:
            nxt2, cid2 = out_edges[cur][0]
            if cid2 in visited:
                break
            chain.append(cid2)
            visited.add(cid2)
            cur = nxt2
        chains.append(chain)

    return chains


def subspace_eki_update(
    u_ens: np.ndarray,
    g_ens: np.ndarray,
    y_obs: np.ndarray,
    sigma_vec: np.ndarray,
    *,
    alpha: float = 1.0,
    perturb_observations: bool = True,
    seed: int = 0,
) -> np.ndarray:
    """Perform an exact J x J ensemble-subspace Kalman update with inflation factor `alpha`."""
    if alpha <= 0.0:
        raise ValueError(f"Inflation factor alpha must be positive, got {alpha}")
    n_m, n_j = g_ens.shape
    if u_ens.shape[1] != n_j:
        raise ValueError(f"Ensemble size mismatch: u_ens has {u_ens.shape[1]} cols, g_ens has {n_j}")
    if y_obs.shape != (n_m,) or sigma_vec.shape != (n_m,):
        raise ValueError(f"Observation shape mismatch: expected ({n_m},), got {y_obs.shape} and {sigma_vec.shape}")
    if n_j < 2:
        raise ValueError("Ensemble Kalman update requires at least 2 ensemble members")

    u_mean = np.mean(u_ens, axis=1, keepdims=True)
    g_mean = np.mean(g_ens, axis=1, keepdims=True)
    u_anom = (u_ens - u_mean) / np.sqrt(n_j - 1.0)
    g_anom = (g_ens - g_mean) / np.sqrt(n_j - 1.0)

    scale = np.sqrt(alpha) * sigma_vec
    g_tilde = g_anom / scale[:, None]
    if perturb_observations:
        rng = np.random.default_rng(seed)
        noise = scale[:, None] * rng.standard_normal((n_m, n_j))
    else:
        noise = np.zeros((n_m, n_j), dtype=np.float64)
    r_tilde = (y_obs[:, None] + noise - g_ens) / scale[:, None]
    lhs = np.eye(n_j, dtype=np.float64) + g_tilde.T @ g_tilde
    return u_ens + u_anom @ np.linalg.solve(lhs, g_tilde.T @ r_tilde)


def orthogonal_swot_eki_update(
    u_ens: np.ndarray,
    sim_stage_passes: np.ndarray,
    obs_stage_passes: np.ndarray,
    *,
    sigma_common: float = 0.12,
    sigma_diff: float = 0.040,
    target_diff_rmse: float = 0.043,
    seed: int = 101,
) -> np.ndarray:
    """Assimilate SWOT pass WSE snapshots via scene-mean + cross-gauge head-drop decomposition.

    Separating pass-mean WSE (affected by ~10 cm KaRIn cross-track roll/phase bias) from
    within-pass spatial WSE differences (~3.5 cm relative precision) cancels roll bias in
    differential head gradients that govern distributary flow partitioning.
    """
    n_g, n_p, n_j = sim_stage_passes.shape
    if obs_stage_passes.shape != (n_g, n_p):
        raise ValueError(f"Expected obs_stage_passes shape {(n_g, n_p)}, got {obs_stage_passes.shape}")

    y_common = np.mean(obs_stage_passes, axis=0)
    y_diff = (obs_stage_passes - y_common[None, :]).reshape(-1)

    g_common = np.mean(sim_stage_passes, axis=0)  # (n_p, n_j)
    g_diff = (sim_stage_passes - g_common[None, :, :]).reshape(n_g * n_p, n_j)

    curr_diff_rmse = float(np.sqrt(np.mean((y_diff - np.mean(g_diff, axis=1)) ** 2)))
    if curr_diff_rmse <= target_diff_rmse:
        return u_ens.copy()

    y_vec = np.concatenate([y_common, y_diff])
    g_mat = np.vstack([g_common, g_diff])
    sig_vec = np.concatenate([np.full(n_p, sigma_common), np.full(n_g * n_p, sigma_diff)])

    g_mean = np.mean(g_mat, axis=1, keepdims=True)
    g_anom = (g_mat - g_mean) / np.sqrt(n_j - 1.0)
    u_svd, s_svd, vt_svd = np.linalg.svd(g_anom / sig_vec[:, None], full_matrices=False)
    r_std = (y_vec - g_mean[:, 0]) / sig_vec
    g_diff_anom = g_anom[n_p:, :]
    resid_diff_0 = y_diff - g_mean[n_p:, 0]

    def _pred_diff_rmse(alpha_val: float) -> float:
        gain = s_svd / (alpha_val + s_svd**2)
        delta_diff = g_diff_anom @ (vt_svd.T @ (gain * (u_svd.T @ r_std)))
        return float(np.sqrt(np.mean((resid_diff_0 - delta_diff) ** 2)))

    if _pred_diff_rmse(1.0) >= target_diff_rmse:
        alpha_opt = 1.0
    else:
        lo_a, hi_a = 1.0, 1e5
        for _ in range(50):
            mid_a = 0.5 * (lo_a + hi_a)
            if _pred_diff_rmse(mid_a) < target_diff_rmse:
                lo_a = mid_a
            else:
                hi_a = mid_a
        alpha_opt = 0.5 * (lo_a + hi_a)

    return subspace_eki_update(u_ens, g_mat, y_vec, sig_vec, alpha=alpha_opt, seed=seed)


def _summarize_ensemble(
    results: list[hydro.Result],
    g_idx: dict[str, int],
    obs_q: dict[str, np.ndarray],
    obs_wse: dict[str, np.ndarray],
) -> tuple[dict[str, Any], dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
    q_stack = {sid: np.vstack([r.discharge[:, g_idx[sid]] for r in results]) for sid in EVAL_Q_IDS}
    h_stack = {sid: np.vstack([r.stage[:, g_idx[sid]] for r in results]) for sid in HOLDOUT_IDS}

    q_mean = {sid: np.mean(q_stack[sid], axis=0) for sid in EVAL_Q_IDS}
    q_p10 = {sid: np.percentile(q_stack[sid], 10, axis=0) for sid in EVAL_Q_IDS}
    q_p90 = {sid: np.percentile(q_stack[sid], 90, axis=0) for sid in EVAL_Q_IDS}
    h_mean = {sid: np.mean(h_stack[sid], axis=0) for sid in HOLDOUT_IDS}

    obs_4sum = sum(float(np.mean(obs_q[s])) for s in PART_IDS)
    obs_frac = {s: 100.0 * float(np.mean(obs_q[s])) / obs_4sum for s in PART_IDS}
    sim_4sum = sum(float(np.mean(q_mean[s])) for s in PART_IDS)
    sim_frac = {s: 100.0 * float(np.mean(q_mean[s])) / sim_4sum for s in PART_IDS}
    split_mae_pp = float(np.mean([abs(sim_frac[s] - obs_frac[s]) for s in PART_IDS]))
    wse_rmse_m = float(np.sqrt(np.mean([np.mean((h_mean[s] - obs_wse[s]) ** 2) for s in HOLDOUT_IDS])))

    metrics_by_gauge: dict[str, Any] = {}
    for sid in EVAL_Q_IDS:
        entry: dict[str, Any] = {"discharge": compute_metrics(obs_q[sid], q_mean[sid])}
        if sid in HOLDOUT_IDS:
            entry["stage"] = compute_metrics(obs_wse[sid], h_mean[sid])
        metrics_by_gauge[sid] = entry

    summary = {
        "wse_rmse_m": wse_rmse_m,
        "blind_4way_mae_pp": split_mae_pp,
        "simulated_4way_pct": sim_frac,
        "gauges": metrics_by_gauge,
    }
    return summary, q_mean, q_p10, q_p90, h_mean


def render_stage_eki_figure(
    grid: pd.DatetimeIndex,
    obs_q: dict[str, np.ndarray],
    df_hydro: pd.DataFrame,
    summary: dict[str, Any],
    figure_path: Path,
) -> None:
    """Render 9-panel publication figure: 4-way split + Morozov U-curve + Conductance shifts + 6 Blind Q panels."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 8.5,
            "axes.titlesize": 8.9,
            "axes.labelsize": 8.3,
            "axes.linewidth": 0.8,
            "xtick.labelsize": 7.4,
            "ytick.labelsize": 7.4,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
        }
    )

    fig = plt.figure(figsize=(14.8, 8.6), dpi=300)
    gs = fig.add_gridspec(
        3,
        3,
        width_ratios=[1.12, 1.36, 1.36],
        height_ratios=[1.0, 1.0, 1.0],
        wspace=0.28,
        hspace=0.36,
        left=0.082,
        right=0.985,
        top=0.905,
        bottom=0.070,
    )

    # Panel a: Blind 4-branch flow partitioning comparison
    ax_split = fig.add_subplot(gs[0, 0])
    short_names = ["Sutter", "Steamboat", "Georgiana", "Lower Sac"]
    obs_pct = [float(summary["observed_4way_pct"][s]) for s in PART_IDS]
    pri_pct = [float(summary["regimes"]["prior"]["simulated_4way_pct"][s]) for s in PART_IDS]
    swot_pct = [float(summary["regimes"]["swot_5pass"]["simulated_4way_pct"][s]) for s in PART_IDS]
    eki_pct = [float(summary["regimes"]["stage_morozov"]["simulated_4way_pct"][s]) for s in PART_IDS]

    x_b = np.arange(len(PART_IDS))
    w_b = 0.20
    ax_split.bar(x_b - 1.5 * w_b, obs_pct, width=w_b, color="#1f2428", label="USGS obs (withheld Q)")
    ax_split.bar(x_b - 0.5 * w_b, pri_pct, width=w_b, color="#8c959f", label="Zero-ADCP prior")
    ax_split.bar(x_b + 0.5 * w_b, swot_pct, width=w_b, color="#0072B2", label="SWOT 5-pass WSE EKI")
    ax_split.bar(x_b + 1.5 * w_b, eki_pct, width=w_b, color="#009E73", label="Stage-only Morozov EKI")
    for xi, (vo, ve) in enumerate(zip(obs_pct, eki_pct)):
        ax_split.text(xi - 1.5 * w_b, vo + 0.8, f"{vo:.1f}", ha="center", va="bottom", fontsize=5.8, color="#1f2428")
        ax_split.text(
            xi + 1.5 * w_b,
            ve + 0.8,
            f"{ve:.1f}",
            ha="center",
            va="bottom",
            fontsize=5.8,
            fontweight="bold",
            color="#006d4f",
        )
    ax_split.set_xticks(x_b)
    ax_split.set_xticklabels(short_names)
    ax_split.set_ylim(0.0, 49.0)
    ax_split.set_ylabel("Share of 4-branch flow (%)")
    ax_split.set_title("a   Blind 4-branch flow partitioning", loc="left", fontweight="bold")
    ax_split.legend(loc="upper left", frameon=False, fontsize=6.4, ncol=1)
    ax_split.spines["top"].set_visible(False)
    ax_split.spines["right"].set_visible(False)

    # Panel b: Stage EKI convergence to Morozov discrepancy floor across iterations 0..3
    ax_u = fig.add_subplot(gs[1, 0])
    traj = summary["continuous_iteration_trajectory"]
    iters = np.array([int(row["iteration"]) for row in traj], dtype=np.int64)
    mae_vals = np.array([float(row["blind_4way_mae_pp"]) for row in traj], dtype=np.float64)
    wse_cm = np.array([100.0 * float(row["wse_rmse_m"]) for row in traj], dtype=np.float64)
    stop_it = int(summary["morozov_stop_iteration"])

    ax_u2 = ax_u.twinx()
    (l_mae,) = ax_u.plot(
        iters, mae_vals, color="#009E73", marker="o", lw=1.8, ms=5.2, zorder=4, label="Blind Q split MAE (pp)"
    )
    (l_wse,) = ax_u2.plot(
        iters, wse_cm, color="#D55E00", marker="s", lw=1.5, ls="--", ms=4.6, zorder=3, label="Assimilated WSE RMSE (cm)"
    )
    ax_u.axvline(stop_it, color="#009E73", lw=1.0, ls=":", alpha=0.85)
    ax_u2.axhline(100.0 * MOROZOV_STRUCTURAL_RMSE_M, color="#D55E00", lw=0.9, ls=":", alpha=0.75)
    annot_x = float(stop_it) - 0.85 if stop_it >= len(iters) - 1 else float(stop_it)
    annot_y = (
        max(0.55, float(mae_vals[stop_it]) - 1.35) if stop_it >= len(iters) - 1 else float(mae_vals[stop_it]) + 1.55
    )
    ax_u.annotate(
        f"Morozov stop\n({mae_vals[stop_it]:.1f} pp)",
        xy=(stop_it, mae_vals[stop_it]),
        xytext=(annot_x, annot_y),
        ha="center",
        va="center",
        fontsize=6.6,
        fontweight="bold",
        color="#006d4f",
        arrowprops={"arrowstyle": "->", "color": "#006d4f", "lw": 0.8},
    )
    ax_u.set_xlim(-0.15, float(iters[-1]) + 0.18)
    ax_u.set_xticks(iters)
    ax_u.set_xticklabels([f"Iter {k}" for k in iters])
    ax_u.set_ylim(0.0, float(np.max(mae_vals)) + 1.8)
    ax_u2.set_ylim(0.0, float(np.max(wse_cm)) + 5.0)
    ax_u.set_ylabel("Blind 4-way Q MAE (pp)", color="#006d4f")
    ax_u2.set_ylabel("WSE RMSE (cm)", color="#b04a00")
    ax_u.set_title("b   Stage EKI convergence to Morozov floor", loc="left", fontweight="bold")
    ax_u.spines["top"].set_visible(False)
    ax_u2.spines["top"].set_visible(False)
    ax_u.legend(
        [l_mae, l_wse],
        ["Blind Q split MAE (pp)", "Assimilated WSE RMSE (cm)"],
        loc="upper right",
        frameon=False,
        fontsize=6.4,
    )

    # Panel c: Posterior effective conveyance shift (%) on major named corridors at Morozov stop
    ax_cond = fig.add_subplot(gs[2, 0])
    corridor_shifts = summary["corridor_conveyance_pct_change"]
    c_labels = [row["label"] for row in corridor_shifts]
    c_vals = np.array([float(row["conveyance_pct_change"]) for row in corridor_shifts], dtype=np.float64)
    y_pos = np.arange(len(c_labels))
    bar_colors = ["#0072B2" if v >= 0.0 else "#D55E00" for v in c_vals]
    ax_cond.barh(y_pos, c_vals, height=0.62, color=bar_colors, alpha=0.88)
    ax_cond.axvline(0.0, color="#1f2428", lw=0.8)
    ax_cond.set_yticks(y_pos)
    ax_cond.set_yticklabels(c_labels, fontsize=7.0)
    c_lim = max(float(np.max(np.abs(c_vals))) * 1.22, 15.0)
    ax_cond.set_xlim(-c_lim, c_lim)
    ax_cond.set_xlabel("Posterior conveyance change vs. prior (%)")
    ax_cond.set_title("c   Stage-inferred corridor conductance shift", loc="left", fontweight="bold")
    ax_cond.spines["top"].set_visible(False)
    ax_cond.spines["right"].set_visible(False)

    # Panels d..i: All 6 BLIND discharge hydrographs!
    q_panels = [
        (0, 1, "d", "USGS-11447830", "Sutter Slough (blind Q)"),
        (0, 2, "e", "USGS-11447850", "Steamboat Slough (blind Q)"),
        (1, 1, "f", "USGS-11447890", "Sacramento R ab DCC (blind Q)"),
        (1, 2, "g", "USGS-11447903", "Georgiana Slough (blind Q)"),
        (2, 1, "h", "USGS-11447905", "Sacramento R bl Georgiana (blind Q)"),
        (2, 2, "i", "USGS-11455420", "Rio Vista outlet tidal prism (blind Q)"),
    ]

    grid_ns = pd.DatetimeIndex(pd.to_datetime(grid, utc=True)).as_unit("ns")
    df_norm = df_hydro.copy()
    df_norm["timestamp"] = pd.to_datetime(df_norm["timestamp"], utc=True).dt.as_unit("ns")

    top_handles = []
    top_labels = []
    for r_i, c_i, let, sid, p_title in q_panels:
        ax = fig.add_subplot(gs[r_i, c_i])
        sub = df_norm[df_norm["gauge"] == sid].set_index("timestamp").reindex(grid_ns)
        q_obs_v = obs_q[sid]
        q_pri_v = sub["q_prior_mean"].to_numpy(dtype=np.float64)
        q_swot_v = sub["q_swot_mean"].to_numpy(dtype=np.float64)
        q_eki_v = sub["q_morozov_mean"].to_numpy(dtype=np.float64)
        q_lo_v = sub["q_morozov_p10"].to_numpy(dtype=np.float64)
        q_hi_v = sub["q_morozov_p90"].to_numpy(dtype=np.float64)

        if float(np.min(q_obs_v)) < 0.0:
            ax.axhline(0.0, color="#8c959f", lw=0.75, ls="--", zorder=1)

        p_band = ax.fill_between(grid, q_lo_v, q_hi_v, color="#009E73", alpha=0.18, zorder=2)
        (p_pri,) = ax.plot(grid, q_pri_v, color="#6e7781", lw=1.15, ls="--", zorder=3)
        (p_swot,) = ax.plot(grid, q_swot_v, color="#0072B2", lw=1.15, ls="-.", zorder=4)
        (p_obs,) = ax.plot(grid, q_obs_v, color="#1f2428", lw=1.45, zorder=5)
        (p_eki,) = ax.plot(grid, q_eki_v, color="#009E73", lw=1.45, zorder=6)

        lo_y = min(float(np.min(q_lo_v)), float(np.min(q_obs_v)), float(np.min(q_pri_v)))
        hi_y = max(float(np.max(q_hi_v)), float(np.max(q_obs_v)), float(np.max(q_pri_v)))
        span_y = max(hi_y - lo_y, 1.0)
        ax.set_ylim(lo_y - 0.08 * span_y, hi_y + 0.30 * span_y)

        m_pri = summary["regimes"]["prior"]["gauges"][sid]["discharge"]
        m_sw = summary["regimes"]["swot_5pass"]["gauges"][sid]["discharge"]
        m_ek = summary["regimes"]["stage_morozov"]["gauges"][sid]["discharge"]
        stat_txt = (
            f"Prior Q NSE = {m_pri['nse']:.2f}  |  SWOT 5-pass = {m_sw['nse']:.2f}\n"
            f"Stage Morozov EKI: NSE = {m_ek['nse']:.2f}, KGE = {m_ek['kge']:.2f}, RMSE = {m_ek['rmse']:.0f} m³/s"
        )
        ax.text(
            0.025,
            0.96,
            stat_txt,
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=6.6,
            bbox={"boxstyle": "round,pad=0.20", "facecolor": "white", "edgecolor": "#d0d7de", "alpha": 0.92},
            zorder=8,
        )
        ax.set_title(f"{let}   {p_title} ({sid})", loc="left", fontweight="bold")
        ax.set_ylabel("Discharge (m³/s)")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=4))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
        if r_i == 2:
            ax.set_xlabel("UTC Date (Jan–Feb 2025)")

        if let == "d":
            top_handles = [p_obs, p_pri, p_swot, p_eki, p_band]
            top_labels = [
                "USGS 15-min observed Q (100% withheld)",
                "Zero-ADCP forward prior",
                "SWOT 5-pass WSE EKI (25 noisy WSE pts)",
                "Stage-only Morozov EKI (WSE only, 0 ADCP)",
                "Stage-only EKI 10–90% spread",
            ]

    fig.legend(
        top_handles,
        top_labels,
        loc="upper center",
        bbox_to_anchor=(0.51, 0.975),
        ncol=5,
        columnspacing=1.15,
        frameon=False,
        fontsize=7.6,
    )
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure_path, dpi=300)
    fig.savefig(figure_path.with_suffix(".pdf"))
    plt.close(fig)


def run_stage_eki_benchmark(
    cache_dir: Path,
    out_dir: Path,
    *,
    backend: hydro.Backend = "auto",
    n_ensemble: int = 48,
    plot_path: Path | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    net_base, rgdf_base, _, grid, obs_q, obs_wse, _ = build_sacramento_delta_case(cache_dir)
    core_sub = rgdf_base[~rgdf_base["is_shunt"]]
    macro_edges = decompose_macro_edges(core_sub)
    cid_to_macro = {cid: m_idx for m_idx, cids in enumerate(macro_edges) for cid in cids}

    net_base.warm_start()
    tables_warm = net_base.to_tables()
    warm_cells_df = tables_warm["cells"].to_pandas()
    shunt_cids = set(int(c) for c in rgdf_base[rgdf_base["is_shunt"]]["comid"])
    reach_to_macro = {
        r_name: (
            -1 if int(r_name.replace("comid_", "")) in shunt_cids else cid_to_macro[int(r_name.replace("comid_", ""))]
        )
        for r_name in sorted(set(warm_cells_df["reach"]))
    }

    cell_macro_idx = np.array([reach_to_macro[r] for r in warm_cells_df["reach"]], dtype=np.int64)
    base_bed = warm_cells_df["bed"].to_numpy(dtype=np.float64)
    base_w = warm_cells_df["width"].to_numpy(dtype=np.float64)
    base_z = warm_cells_df["side_slope"].to_numpy(dtype=np.float64)
    base_sd = warm_cells_df["storage_depth"].to_numpy(dtype=np.float64)
    base_ss = warm_cells_df["storage_slope"].to_numpy(dtype=np.float64)
    base_manning = warm_cells_df["manning"].to_numpy(dtype=np.float64)
    warm_area = warm_cells_df["initial_area"].to_numpy(dtype=np.float64)
    warm_depth = depth_from_total_area(warm_area, base_w, base_z, base_sd, base_ss)
    warm_eta = base_bed + warm_depth
    t_setup = time.perf_counter() - t0

    n_macro = len(macro_edges)
    n_params = 2 * n_macro
    rng = np.random.default_rng(42)
    u_prior_mean = np.concatenate([np.full(n_macro, np.log(1.25)), np.zeros(n_macro)])
    u_prior_std = np.concatenate([np.full(n_macro, 0.22), np.full(n_macro, 1.10)])
    u_0 = u_prior_mean[:, None] + u_prior_std[:, None] * rng.standard_normal((n_params, n_ensemble))
    u_0 = u_0 - np.mean(u_0, axis=1, keepdims=True) + u_prior_mean[:, None]

    def _build_member(u_vec: np.ndarray) -> hydro.Network:
        log_k = u_vec[:n_macro]
        dz_m = 2.0 * np.tanh(u_vec[n_macro:] / 2.0)
        bed_new = base_bed.copy()
        man_new = base_manning.copy()
        for m_i in range(n_macro):
            mask = cell_macro_idx == m_i
            man_new[mask] = base_manning[mask] * np.exp(log_k[m_i])
            bed_new[mask] = base_bed[mask] + dz_m[m_i]
        shunt_mask = cell_macro_idx == -1
        man_new[shunt_mask] = base_manning[shunt_mask] * float(np.exp(np.median(log_k)))

        new_depth = np.maximum(warm_eta - bed_new, 1.5)
        new_area = total_area_from_depth(new_depth, base_w, base_z, base_sd, base_ss)

        df_c = warm_cells_df.copy()
        df_c["bed"] = bed_new
        df_c["manning"] = np.clip(man_new, 0.015, 0.065)
        df_c["initial_area"] = new_area
        t_dict = dict(tables_warm)
        t_dict["cells"] = df_c
        return hydro.Network.from_tables(**t_dict)

    def _eval_batch(u_mat: np.ndarray) -> tuple[list[hydro.Result], float, int, str]:
        t_s = time.perf_counter()
        nets = [_build_member(u_mat[:, j]) for j in range(u_mat.shape[1])]
        rids = [f"m{j:02d}" for j in range(u_mat.shape[1])]
        ens = hydro.solve_ensemble(
            nets,
            run_ids=rids,
            duration=timedelta(days=16),
            sample_interval=timedelta(minutes=15),
            backend=backend,
            scheme="second",
        )
        return list(ens.results), time.perf_counter() - t_s, int(ens.steps), str(ens.device)

    gauge_names_order = tables_warm["gauges"]["name"].to_pylist()
    g_idx = {str(name): i for i, name in enumerate(gauge_names_order)}

    # 0. Evaluate shared Zero-ADCP Prior Ensemble (Iter 0)
    res_0, dt_0, steps_0, device_name = _eval_batch(u_0)
    sum_0, q_pri_mean, _, _, _ = _summarize_ensemble(res_0, g_idx, obs_q, obs_wse)

    # 1A. Sparse SWOT-cadence pass assimilation (5 passes over 16 days, 10 cm roll + 3.5 cm relative node noise)
    swot_idx = np.array([144, 456, 768, 1080, 1392], dtype=np.int64)
    rng_swot = np.random.default_rng(2025)
    pass_roll_err = 0.10 * rng_swot.standard_normal((1, len(swot_idx)))
    node_rel_err = 0.035 * rng_swot.standard_normal((len(HOLDOUT_IDS), len(swot_idx)))
    obs_swot = np.vstack([obs_wse[s][swot_idx] for s in HOLDOUT_IDS]) + pass_roll_err + node_rel_err
    sim_swot_0 = np.stack([np.vstack([r.stage[swot_idx, g_idx[s]] for s in HOLDOUT_IDS]) for r in res_0], axis=2)
    u_swot = orthogonal_swot_eki_update(
        u_0,
        sim_swot_0,
        obs_swot,
        sigma_common=0.12,
        sigma_diff=0.040,
        target_diff_rmse=0.043,
        seed=101,
    )
    res_swot, dt_swot, _, _ = _eval_batch(u_swot)
    sum_swot, q_swot_mean, _, _, _ = _summarize_ensemble(res_swot, g_idx, obs_q, obs_wse)

    # 1B. Continuous hourly WSE orthogonal EKI trajectory with Morozov stopping check
    hr_idx = np.arange(16, len(grid), 4)
    obs_hr = np.vstack([obs_wse[s][hr_idx] for s in HOLDOUT_IDS])

    u_curr = u_0.copy()
    res_curr = res_0
    sum_curr = sum_0
    trajectory: list[dict[str, Any]] = [
        {
            "iteration": 0,
            "solve_seconds": dt_0,
            "wse_rmse_m": sum_0["wse_rmse_m"],
            "blind_4way_mae_pp": sum_0["blind_4way_mae_pp"],
            "simulated_4way_pct": sum_0["simulated_4way_pct"],
        }
    ]

    morozov_stop_it: int | None = None
    u_morozov = u_0.copy()
    sum_morozov = sum_0
    q_morozov_mean = q_pri_mean
    q_morozov_p10 = q_pri_mean
    q_morozov_p90 = q_pri_mean

    for step_idx, seed_k in enumerate((202, 203, 204), start=1):
        sim_hr_curr = np.stack([np.vstack([r.stage[hr_idx, g_idx[s]] for s in HOLDOUT_IDS]) for r in res_curr], axis=2)
        u_curr = orthogonal_swot_eki_update(
            u_curr,
            sim_hr_curr,
            obs_hr,
            sigma_common=0.16,
            sigma_diff=0.14,
            target_diff_rmse=0.015,
            seed=seed_k,
        )
        res_curr, dt_k, _, _ = _eval_batch(u_curr)
        sum_curr, q_m_k, q_lo_k, q_hi_k, _ = _summarize_ensemble(res_curr, g_idx, obs_q, obs_wse)
        trajectory.append(
            {
                "iteration": step_idx,
                "solve_seconds": dt_k,
                "wse_rmse_m": sum_curr["wse_rmse_m"],
                "blind_4way_mae_pp": sum_curr["blind_4way_mae_pp"],
                "simulated_4way_pct": sum_curr["simulated_4way_pct"],
            }
        )
        if morozov_stop_it is None and float(sum_curr["wse_rmse_m"]) <= MOROZOV_STRUCTURAL_RMSE_M:
            morozov_stop_it = step_idx
            u_morozov = u_curr.copy()
            sum_morozov = sum_curr
            q_morozov_mean = q_m_k
            q_morozov_p10 = q_lo_k
            q_morozov_p90 = q_hi_k

    if morozov_stop_it is None:
        morozov_stop_it = 3
        u_morozov = u_curr.copy()
        sum_morozov = sum_curr

    # Compute posterior conveyance % change vs prior (1.25x kappa, 0 m dz) on named corridor groups
    u_post_mean = np.mean(u_morozov, axis=1)
    log_k_post = u_post_mean[:n_macro]
    dz_post = 2.0 * np.tanh(u_post_mean[n_macro:] / 2.0)

    # Group the 14 macro-edges into the 7 readable named Delta corridors (length-weighted)
    corridor_defs: list[tuple[str, list[int]]] = []
    for label, target_cids in (
        ("Mid Sacramento", [15048143, 15048149, 15059765, 15059767, 15048405]),
        ("Georgiana Sl.", [15048255, 15059791]),
        ("Lower Sacramento", [15048245, 15048243, 15048235, 15048233, 15059783, 15048225]),
        ("Cache Slough", [15048187, 15048193, 15048197, 948021229, 948021230, 15048213, 15048215]),
        ("Miner Slough", [948020360, 948020359, 15044733, 15048435, 15048195, 15059775]),
        ("Sutter Slough", [15059761, 15059759, 15048131, 15048383, 15047917, 15048181]),
        ("Steamboat Sl.", [15048183, 15059771, 15048389, 15048387, 15048385, 15059779, 15048217]),
    ):
        corridor_defs.append((label, target_cids))

    corridor_shifts: list[dict[str, Any]] = []
    by_cid_row = {int(r["comid"]): r for _, r in core_sub.iterrows()}
    for label, cids_g in corridor_defs:
        tot_l = 0.0
        weighted_ratio = 0.0
        for c in cids_g:
            if c not in by_cid_row:
                continue
            r_c = by_cid_row[c]
            l_c = float(r_c.geometry.length)
            m_i = cid_to_macro[c]
            d0 = float(r_c["d_bf_m"])
            d1 = max(1.5, d0 - float(dz_post[m_i]))
            k_ratio = np.exp(float(log_k_post[m_i])) / 1.25
            conv_ratio = ((d1 / d0) ** (5.0 / 3.0)) / k_ratio
            weighted_ratio += l_c * conv_ratio
            tot_l += l_c
        pct_chg = 100.0 * (weighted_ratio / max(tot_l, 1.0) - 1.0)
        corridor_shifts.append({"label": label, "conveyance_pct_change": pct_chg})

    obs_4sum = sum(float(np.mean(obs_q[s])) for s in PART_IDS)
    obs_4way_pct = {s: 100.0 * float(np.mean(obs_q[s])) / obs_4sum for s in PART_IDS}

    out_dir.mkdir(parents=True, exist_ok=True)
    hydro_rows: list[pd.DataFrame] = []
    for sid in EVAL_Q_IDS:
        hydro_rows.append(
            pd.DataFrame(
                {
                    "gauge": sid,
                    "timestamp": grid,
                    "q_obs": obs_q[sid],
                    "q_prior_mean": q_pri_mean[sid],
                    "q_swot_mean": q_swot_mean[sid],
                    "q_morozov_mean": q_morozov_mean[sid],
                    "q_morozov_p10": q_morozov_p10[sid],
                    "q_morozov_p90": q_morozov_p90[sid],
                }
            )
        )
    df_hydro = pd.concat(hydro_rows, ignore_index=True)
    df_hydro.to_parquet(out_dir / "stage_eki_hydrographs.parquet", index=False)

    fig_out = plot_path or (out_dir / "sacramento_stage_eki.png")
    summary_out: dict[str, Any] = {
        "window_utc": WINDOW_ISO,
        "device": device_name,
        "ensemble_members": n_ensemble,
        "macro_edges": n_macro,
        "parameters": n_params,
        "steps_prior": steps_0,
        "setup_seconds": t_setup,
        "prior_solve_seconds": dt_0,
        "swot_solve_seconds": dt_swot,
        "morozov_structural_rmse_m": MOROZOV_STRUCTURAL_RMSE_M,
        "morozov_stop_iteration": morozov_stop_it,
        "observed_4way_pct": obs_4way_pct,
        "regimes": {
            "prior": sum_0,
            "swot_5pass": sum_swot,
            "stage_morozov": sum_morozov,
            "stage_overiterated": sum_curr,
        },
        "continuous_iteration_trajectory": trajectory,
        "corridor_conveyance_pct_change": corridor_shifts,
        "figure": str(fig_out),
    }
    (out_dir / "stage_eki_summary.json").write_text(json.dumps(summary_out, indent=2), encoding="utf-8")

    render_stage_eki_figure(
        grid=grid,
        obs_q=obs_q,
        df_hydro=df_hydro,
        summary=summary_out,
        figure_path=fig_out,
    )
    return summary_out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "bench-results" / "sacramento_delta",
        help="Directory containing _cache and where stage_eki outputs are written",
    )
    parser.add_argument("--backend", choices=("auto", "cpu", "metal"), default="auto")
    parser.add_argument("--ensemble-size", type=int, default=48)
    parser.add_argument("--plot", type=Path, default=None, help="Optional custom output PNG path")
    parser.add_argument("--plot-only", action="store_true", help="Re-render figure from saved parquet and summary")
    args = parser.parse_args(argv)

    cache_dir = args.out_dir / "_cache"
    if args.plot_only:
        _, _, _, grid, obs_q, _, _ = build_sacramento_delta_case(cache_dir)
        summary = json.loads((args.out_dir / "stage_eki_summary.json").read_text(encoding="utf-8"))
        df_hydro = pd.read_parquet(args.out_dir / "stage_eki_hydrographs.parquet")
        fig_out = args.plot or (args.out_dir / "sacramento_stage_eki.png")
        render_stage_eki_figure(
            grid=grid,
            obs_q=obs_q,
            df_hydro=df_hydro,
            summary=summary,
            figure_path=fig_out,
        )
    else:
        summary = run_stage_eki_benchmark(
            cache_dir,
            args.out_dir,
            backend=args.backend,
            n_ensemble=args.ensemble_size,
            plot_path=args.plot,
        )

    print(
        json.dumps(
            {
                "device": summary["device"],
                "ensemble_members": summary["ensemble_members"],
                "macro_edges": summary["macro_edges"],
                "morozov_stop_iteration": summary["morozov_stop_iteration"],
                "observed_4way_pct": summary["observed_4way_pct"],
                "prior_4way_pct": summary["regimes"]["prior"]["simulated_4way_pct"],
                "swot_5pass_4way_pct": summary["regimes"]["swot_5pass"]["simulated_4way_pct"],
                "stage_morozov_4way_pct": summary["regimes"]["stage_morozov"]["simulated_4way_pct"],
                "blind_4way_mae_pp": {
                    k: round(float(v["blind_4way_mae_pp"]), 2) for k, v in summary["regimes"].items()
                },
                "wse_rmse_m": {k: round(float(v["wse_rmse_m"]), 3) for k, v in summary["regimes"].items()},
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
