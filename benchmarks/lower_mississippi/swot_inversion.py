"""Invert synthetic SWOT WSE passes on the Spring 2025 Lower Mississippi via ES-MDA + GPU ensembles."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
import time
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

import hydro  # noqa: E402

DAY_S = 86_400.0
SEA_STAGE_M = 0.30
BELLE_CHASSE_CHAINAGE_M = 151_522.14
EAST_PASSES_CHAINAGE_M = 67_923.34
LOWER_PASSES_CHAINAGE_M = 45_423.34
HEAD_PASSES_CHAINAGE_M = 28_923.34

LOWER_FRAC_FIXED = 0.12
HEAD_FRAC_FIXED = 0.32


def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-x))


def _logit(p: float) -> float:
    return float(np.log(p / (1.0 - p)))


def unconstrained_to_physical(u: np.ndarray) -> dict[str, np.ndarray]:
    """Map unconstrained latent vectors (4, N_e) to bounded physical parameters."""
    # u[0]: log(n_upper_scale), u[1]: log(n_lower_scale), u[2]: bed_offset_m, u[3]: logit east_frac in [0.08, 0.48]
    n_upper_scale = np.exp(np.clip(u[0], -0.8, 0.8))
    n_lower_scale = np.exp(np.clip(u[1], -0.8, 0.8))
    bed_offset_m = np.clip(u[2], -4.5, 4.5)
    east_frac = 0.08 + 0.40 * np.asarray(_sigmoid(np.clip(u[3], -6.0, 6.0)), dtype=np.float64)
    return {
        "n_upper_scale": n_upper_scale,
        "n_lower_scale": n_lower_scale,
        "bed_offset_m": bed_offset_m,
        "east_frac": east_frac,
    }


def physical_to_unconstrained(
    n_upper_scale: float,
    n_lower_scale: float,
    bed_offset_m: float,
    east_frac: float,
) -> np.ndarray:
    norm_east = (east_frac - 0.08) / 0.40
    return np.array(
        [
            np.log(n_upper_scale),
            np.log(n_lower_scale),
            bed_offset_m,
            _logit(norm_east),
        ],
        dtype=np.float64,
    )


def load_lower_mississippi_template(case_dir: Path) -> dict[str, np.ndarray | float]:
    manifest = json.loads((case_dir / "case.json").read_text(encoding="utf-8"))
    reach_dx_map: dict[str, float] = {}
    total_len = 0.0
    for name, up_m, down_m, cnt in manifest["main_reaches"]:
        reach_dx_map[name] = (float(up_m) - float(down_m)) / int(cnt)
        total_len = max(total_len, float(up_m))

    chainage, bed, width, side_slope, manning, dx = [], [], [], [], [], []
    with (case_dir / "cells.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            r_name = row["reach"]
            chainage.append(float(row["chainage_m"]))
            bed.append(float(row["invert_m"]))
            width.append(float(row["width_m"]))
            side_slope.append(float(row["side_slope"]))
            manning.append(float(row["n"]))
            dx.append(reach_dx_map[r_name])

    inflow_t, inflow_q = [], []
    with (case_dir / "inflow.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            inflow_t.append(float(row["time_s"]))
            inflow_q.append(float(row["discharge_m3_s"]))

    return {
        "total_length_m": total_len,
        "chainage_m": np.asarray(chainage, dtype=np.float64),
        "dx": np.asarray(dx, dtype=np.float64),
        "bed": np.asarray(bed, dtype=np.float64),
        "width": np.asarray(width, dtype=np.float64),
        "side_slope": np.asarray(side_slope, dtype=np.float64),
        "manning": np.asarray(manning, dtype=np.float64),
        "inflow_t": np.asarray(inflow_t, dtype=np.float64),
        "inflow_q": np.asarray(inflow_q, dtype=np.float64),
    }


def build_realization(
    tpl: dict[str, np.ndarray | float],
    *,
    n_upper_scale: float,
    n_lower_scale: float,
    bed_offset_m: float,
    east_frac: float,
    swot_chainages_m: np.ndarray,
    initial_area: np.ndarray | None = None,
    initial_discharge: np.ndarray | None = None,
) -> hydro.Network:
    total_len = float(tpl["total_length_m"])
    chainage = np.asarray(tpl["chainage_m"])
    dx = np.asarray(tpl["dx"])
    bed = np.asarray(tpl["bed"]) + bed_offset_m
    width = np.asarray(tpl["width"])
    side_slope = np.asarray(tpl["side_slope"])
    base_n = np.asarray(tpl["manning"])
    inflow_t = np.asarray(tpl["inflow_t"])
    inflow_q = np.asarray(tpl["inflow_q"])

    # Smooth 10 km transition across Belle Chasse matching replay.py
    blend_upper = np.clip((chainage - BELLE_CHASSE_CHAINAGE_M + 5_000.0) / 10_000.0, 0.0, 1.0)
    manning = base_n * (n_lower_scale + (n_upper_scale - n_lower_scale) * blend_upper)

    net = hydro.Network()
    if initial_area is not None and initial_discharge is not None:
        net.add_reach(
            "mississippi",
            dx=dx,
            bed=bed,
            width=width,
            side_slope=side_slope,
            manning=manning,
            initial_area=initial_area,
            initial_discharge=initial_discharge,
        )
    else:
        # Linear initial stage ramp before warm_start()
        init_stage = np.maximum(SEA_STAGE_M + 8.0 * (chainage / total_len), bed + 4.0)
        net.add_reach(
            "mississippi",
            dx=dx,
            bed=bed,
            width=width,
            side_slope=side_slope,
            manning=manning,
            initial_stage=init_stage,
            initial_discharge=float(inflow_q[0]),
        )

    net.add_series_boundary("mississippi", "left", "discharge", times=inflow_t, values=inflow_q)
    net.add_pulse_boundary("mississippi", "right", "stage", base=SEA_STAGE_M)

    # Lagged distributary outflows via native lateral sinks (< 0)
    days = inflow_t / DAY_S
    q_east = -east_frac * np.interp(days - 1.5, days, inflow_q, left=inflow_q[0])
    q_lower = -LOWER_FRAC_FIXED * np.interp(days - 1.75, days, inflow_q, left=inflow_q[0])
    q_head = -HEAD_FRAC_FIXED * np.interp(days - 2.0, days, inflow_q, left=inflow_q[0])

    net.add_lateral_series(
        "mississippi",
        times=inflow_t,
        values=q_east,
        distance_m=total_len - EAST_PASSES_CHAINAGE_M,
        name="east_passes",
    )
    net.add_lateral_series(
        "mississippi",
        times=inflow_t,
        values=q_lower,
        distance_m=total_len - LOWER_PASSES_CHAINAGE_M,
        name="lower_passes",
    )
    net.add_lateral_series(
        "mississippi",
        times=inflow_t,
        values=q_head,
        distance_m=total_len - HEAD_PASSES_CHAINAGE_M,
        name="head_passes",
    )

    for idx, ch_m in enumerate(swot_chainages_m):
        net.add_gauge(f"swot_{idx:02d}", "mississippi", distance_m=total_len - float(ch_m))

    if initial_area is None:
        net.warm_start(t0=0.0)
    return net


def es_mda_step(
    u_ens: np.ndarray,
    y_pred: np.ndarray,
    y_obs: np.ndarray,
    obs_sigma: float,
    alpha: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Perform one subspace-regularized ES-MDA Kalman update."""
    n_par, n_ens = u_ens.shape
    n_obs = y_obs.shape[0]
    u_mean = np.mean(u_ens, axis=1, keepdims=True)
    y_mean = np.mean(y_pred, axis=1, keepdims=True)
    du = (u_ens - u_mean) / np.sqrt(n_ens - 1.0)
    dy = (y_pred - y_mean) / np.sqrt(n_ens - 1.0)

    # Perturbed SWOT observations with inflated covariance alpha * R
    y_pert = y_obs[:, None] + np.sqrt(alpha) * obs_sigma * rng.standard_normal((n_obs, n_ens))
    innov = y_pert - y_pred

    # SVD of scaled observation anomalies dy / sqrt(alpha * sigma^2) for numerical stability
    s_scale = np.sqrt(alpha) * obs_sigma
    dy_scaled = dy / s_scale
    u_svd, sing, _ = np.linalg.svd(dy_scaled, full_matrices=False)
    # Retain dominant singular modes (Emerick & Reynolds subspace regularization)
    keep = sing > 0.02 * sing[0]
    u_k = u_svd[:, keep]
    s_k = sing[keep]
    # (dy dy^T + alpha R)^-1 innov = (1 / s_scale) * U_k diag(1 / (s_k^2 + 1)) U_k^T (innov / s_scale)
    proj = u_k.T @ (innov / s_scale)
    weighted = u_k @ (proj / (s_k[:, None] ** 2 + 1.0))
    gain_applied = dy_scaled.T @ weighted
    assert du.shape == (n_par, n_ens)
    return u_ens + du @ gain_applied


def render_figure(
    out_png: Path,
    out_pdf: Path,
    swot_km: np.ndarray,
    pass_days: np.ndarray,
    true_stage: np.ndarray,
    y_obs_grid: np.ndarray,
    prior_stage: np.ndarray,
    post_stage: np.ndarray,
    history_phys: list[dict[str, np.ndarray]],
    truth_phys: dict[str, float],
) -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 9,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 7.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "axes.linewidth": 0.8,
            "lines.linewidth": 1.5,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "xtick.major.size": 3,
            "ytick.major.size": 3,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )

    fig = plt.figure(figsize=(7.2, 5.8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.30, 1.0], width_ratios=[1.22, 1.0], hspace=0.40, wspace=0.34)
    ax_prof = fig.add_subplot(gs[0, :])
    ax_res = fig.add_subplot(gs[1, 0])
    ax_par = fig.add_subplot(gs[1, 1])

    low_i = 0  # Day 5 (low pre-crest flow)
    crest_i = 3  # Day 38 (flood crest ~35,113 m3/s)

    prior_col = "#8c8c8c"
    post_col = "#2b6cb0"
    obs_col = "#b35806"
    true_col = "#1a1a1a"

    crest_pr_hi = np.percentile(prior_stage[:, crest_i, :], 95, axis=0)
    y_top = float(np.max(crest_pr_hi)) * 1.08

    # --- Panel a: Longitudinal WSE profiles (low flow + flood crest) ---
    for p_idx in (crest_i, low_i):
        pr_lo, pr_hi = np.percentile(prior_stage[:, p_idx, :], [5, 95], axis=0)
        po_lo, po_hi = np.percentile(post_stage[:, p_idx, :], [5, 95], axis=0)
        po_med = np.median(post_stage[:, p_idx, :], axis=0)

        ax_prof.fill_between(swot_km, pr_lo, pr_hi, color=prior_col, alpha=0.20, linewidth=0)
        ax_prof.fill_between(swot_km, po_lo, po_hi, color=post_col, alpha=0.32, linewidth=0)
        ax_prof.plot(swot_km, po_med, color=post_col, linewidth=1.5)
        ax_prof.plot(swot_km, true_stage[p_idx], color=true_col, linestyle="--", linewidth=1.0)
        ax_prof.scatter(
            swot_km,
            y_obs_grid[p_idx],
            s=11,
            facecolors="none",
            edgecolors=obs_col,
            linewidths=0.8,
            zorder=4,
        )

    # Direct labels placed in open white space away from curves, scatter marks, and bands
    idx_crest_lbl = int(np.argmin(np.abs(swot_km - 213.0)))
    idx_low_lbl = int(np.argmin(np.abs(swot_km - 293.0)))
    crest_band_top = float(np.percentile(prior_stage[:, crest_i, idx_crest_lbl], 95))
    low_band_bot = float(np.percentile(prior_stage[:, low_i, idx_low_lbl], 5))
    ax_prof.text(
        swot_km[idx_crest_lbl],
        crest_band_top + 0.95,
        f"Flood crest (day {int(pass_days[crest_i])})",
        fontsize=7.8,
        ha="center",
        va="bottom",
        color=true_col,
    )
    ax_prof.text(
        swot_km[idx_low_lbl],
        low_band_bot - 0.65,
        f"Low flow (day {int(pass_days[low_i])})",
        fontsize=7.8,
        ha="center",
        va="top",
        color=true_col,
    )

    # Vertical landmark reference lines (rotated labels prevent horizontal overlap)
    for km_loc, lm_name in (
        (BELLE_CHASSE_CHAINAGE_M / 1e3, "Belle Chasse"),
        (EAST_PASSES_CHAINAGE_M / 1e3, "Neptune / East passes"),
        (HEAD_PASSES_CHAINAGE_M / 1e3, "Head of Passes"),
    ):
        ax_prof.axvline(km_loc, color="#cccccc", linestyle=":", linewidth=0.75, zorder=0)
        ax_prof.text(
            km_loc + 2.0,
            y_top * 0.97,
            lm_name,
            fontsize=7.0,
            color="#555555",
            rotation=90,
            ha="right",
            va="top",
        )

    # Frameless legend placed in open upper-middle whitespace left of Belle Chasse
    ax_prof.plot([], [], color=prior_col, alpha=0.40, linewidth=5, label="Prior 5–95%")
    ax_prof.plot([], [], color=post_col, linewidth=1.6, label="Posterior median & 5–95%")
    ax_prof.plot([], [], color=true_col, linestyle="--", linewidth=1.0, label="True profile")
    ax_prof.scatter([], [], s=14, facecolors="none", edgecolors=obs_col, linewidths=0.9, label="SWOT pass (σ = 0.10 m)")
    ax_prof.legend(loc="upper left", bbox_to_anchor=(0.28, 1.02), fontsize=7.3, frameon=False)

    ax_prof.set_xlim(405.0, -5.0)
    ax_prof.set_ylim(-0.6, y_top)
    ax_prof.set_xlabel("Upstream chainage from Southwest Pass (km)")
    ax_prof.set_ylabel("Water-surface elevation (m NAVD88)")
    ax_prof.text(-0.085, 1.06, "a", transform=ax_prof.transAxes, fontsize=10, fontweight="bold", va="top")

    # --- Panel b: Zoomed cm-scale posterior crest residual vs noisy SWOT pass ---
    po_err = post_stage[:, crest_i, :] - true_stage[crest_i][None, :]
    obs_err = y_obs_grid[crest_i] - true_stage[crest_i]
    po_lo = np.percentile(po_err, 5, axis=0)
    po_hi = np.percentile(po_err, 95, axis=0)
    res_lim = max(0.32, float(np.max(np.abs(obs_err))) * 1.22)

    ax_res.axhspan(-0.10, 0.10, color=obs_col, alpha=0.10, zorder=0)
    ax_res.axhline(0.0, color=true_col, linestyle="--", linewidth=0.8, zorder=2)
    ax_res.fill_between(swot_km, po_lo, po_hi, color=post_col, alpha=0.35, linewidth=0, zorder=3)
    ax_res.plot(swot_km, np.median(po_err, axis=0), color=post_col, linewidth=1.4, zorder=4)
    ax_res.scatter(swot_km, obs_err, s=12, facecolors="none", edgecolors=obs_col, linewidths=0.8, zorder=5)
    ax_res.set_xlim(405.0, -5.0)
    ax_res.set_ylim(-res_lim, res_lim)
    ax_res.set_xlabel("Upstream chainage (km)")
    ax_res.set_ylabel("Crest WSE residual (m)")
    ax_res.text(395.0, res_lim * 0.72, "SWOT pass (±1σ = 0.10 m)", fontsize=7.2, color=obs_col, va="bottom")
    ax_res.text(395.0, -res_lim * 0.84, "Posterior median & 5–95%", fontsize=7.2, color=post_col, va="bottom")
    ax_res.text(-0.17, 1.06, "b", transform=ax_res.transAxes, fontsize=10, fontweight="bold", va="top")

    # --- Panel c: Normalized parameter convergence across ES-MDA rounds ---
    specs = [
        ("n_upper_scale", "Upper n", -0.18, "#1a1a1a", "o"),
        ("n_lower_scale", "Lower n", -0.06, "#2b6cb0", "s"),
        ("bed_offset_m", "Bed Δz", 0.06, "#b35806", "^"),
        ("east_frac", "East split", 0.18, "#4d9221", "D"),
    ]
    rounds = np.arange(len(history_phys), dtype=np.float64)
    ax_par.axhline(0.0, color=true_col, linestyle="--", linewidth=0.8)
    max_par_extent = 2.0
    for key, short_lbl, x_off, col, marker in specs:
        t_val = truth_phys[key]
        p0_std = float(np.std(history_phys[0][key]))
        meds, lo_q, hi_q = [], [], []
        for h_step in history_phys:
            norm_err = (h_step[key] - t_val) / p0_std
            q16, q50, q84 = np.percentile(norm_err, [16, 50, 84])
            meds.append(q50)
            lo_q.append(q50 - q16)
            hi_q.append(q84 - q50)
            max_par_extent = max(max_par_extent, abs(float(q16)), abs(float(q84)))
        xs = rounds + x_off
        ax_par.errorbar(
            xs,
            meds,
            yerr=[lo_q, hi_q],
            fmt=marker + "-",
            color=col,
            markersize=3.8,
            linewidth=1.1,
            elinewidth=0.9,
            capsize=0,
            label=short_lbl,
        )

    par_lim = max_par_extent * 1.14
    ax_par.set_xticks(rounds)
    ax_par.set_xticklabels(["Prior"] + [f"R{i}" for i in range(1, len(history_phys))])
    ax_par.set_ylim(-par_lim, par_lim)
    ax_par.set_xlabel("ES-MDA assimilation step")
    ax_par.set_ylabel("Error / prior SD")
    ax_par.legend(loc="upper right", fontsize=7.2, frameon=False, ncol=2, columnspacing=0.8)
    ax_par.text(-0.17, 1.06, "c", transform=ax_par.transAxes, fontsize=10, fontweight="bold", va="top")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case-dir",
        type=Path,
        default=REPO_ROOT / "bench-results" / "lower-mississippi" / "checked",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "bench-results" / "lower-mississippi" / "swot-inversion",
    )
    parser.add_argument("--ensemble-size", type=int, default=96)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--noise-m", type=float, default=0.10)
    parser.add_argument("--backend", default="metal", choices=("auto", "metal", "cpu", "cpu-fp32"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--replot", action="store_true", help="Re-render figure from cached plot_cache.npz.")
    args = parser.parse_args()

    out_png = args.out_dir / "swot_inversion.png"
    out_pdf = args.out_dir / "swot_inversion.pdf"
    cache_npz = args.out_dir / "plot_cache.npz"
    if args.replot:
        with np.load(cache_npz) as z:
            n_steps = int(z["n_steps"])
            history_phys = [
                {k: z[f"hist_{s}_{k}"] for k in ("n_upper_scale", "n_lower_scale", "bed_offset_m", "east_frac")}
                for s in range(n_steps)
            ]
            truth_phys = {
                k: float(z[f"truth_{k}"]) for k in ("n_upper_scale", "n_lower_scale", "bed_offset_m", "east_frac")
            }
            render_figure(
                out_png,
                out_pdf,
                swot_km=z["swot_km"],
                pass_days=z["pass_days"],
                true_stage=z["true_stage"],
                y_obs_grid=z["y_obs_grid"],
                prior_stage=z["prior_stage"],
                post_stage=z["post_stage"],
                history_phys=history_phys,
                truth_phys=truth_phys,
            )
        print(f"Re-rendered figure to {out_png}", flush=True)
        return

    tpl = load_lower_mississippi_template(args.case_dir)
    # 39 SWOT virtual nodes spaced every 10 km from 393 km down to 13 km
    swot_chainages_m = np.arange(393_000.0, 10_000.0, -10_000.0)
    swot_km = swot_chainages_m / 1_000.0

    # 66-day simulation sampled every 24 h (67 samples: day 0..66)
    duration_s = 66.0 * DAY_S
    sample_interval_s = DAY_S
    # 6 SWOT satellite overpasses (~11-day revisit across rising limb, crest, and recession)
    pass_days = np.array([5, 16, 27, 38, 49, 60], dtype=np.int64)

    truth_phys = {
        "n_upper_scale": 1.15,
        "n_lower_scale": 0.86,
        "bed_offset_m": -1.35,
        "east_frac": 0.35,
    }

    print("1. Generating synthetic SWOT passes from hidden ground-truth Lower Mississippi...", flush=True)
    true_net = build_realization(
        tpl,
        n_upper_scale=truth_phys["n_upper_scale"],
        n_lower_scale=truth_phys["n_lower_scale"],
        bed_offset_m=truth_phys["bed_offset_m"],
        east_frac=truth_phys["east_frac"],
        swot_chainages_m=swot_chainages_m,
    )
    diags = true_net.inspect(duration=duration_s)
    errors = [d for d in diags if d.severity == "error"]
    if errors:
        raise RuntimeError(f"ground-truth network failed pre-flight inspection: {errors}")

    true_res = true_net.solve(
        duration=duration_s,
        sample_interval=sample_interval_s,
        backend=args.backend,
        scheme="second",
    )
    true_stage = true_res.stage[pass_days, :]  # (6, 39)

    rng = np.random.default_rng(args.seed)
    y_obs_grid = true_stage + args.noise_m * rng.standard_normal(true_stage.shape)
    y_obs = y_obs_grid.ravel()

    n_ens = args.ensemble_size
    n_rounds = args.rounds
    alpha = float(n_rounds)  # Uniform ES-MDA weights sum(1/alpha) = 1

    # Broad uninformative prior centered away from truth:
    # n_upper ~ 1.00 (truth 1.15), n_lower ~ 1.00 (truth 0.86), bed_offset ~ +0.40 m (truth -1.35 m), east_frac ~ 0.24 (truth 0.35)
    prior_mean = physical_to_unconstrained(1.00, 1.00, 0.40, 0.24)
    prior_sd = np.array([0.18, 0.18, 1.15, 0.75], dtype=np.float64)
    u_ens = prior_mean[:, None] + prior_sd[:, None] * rng.standard_normal((4, n_ens))

    history_phys: list[dict[str, np.ndarray]] = []
    prior_stage_passes: np.ndarray | None = None
    post_stage_passes: np.ndarray | None = None
    total_gpu_s = 0.0
    total_wall_s = 0.0

    # Evaluate N_a ES-MDA assimilation rounds + 1 final posterior verification forward pass
    for step in range(n_rounds + 1):
        phys = unconstrained_to_physical(u_ens)
        history_phys.append(phys)
        t_build0 = time.perf_counter()
        nets = [
            build_realization(
                tpl,
                n_upper_scale=float(phys["n_upper_scale"][j]),
                n_lower_scale=float(phys["n_lower_scale"][j]),
                bed_offset_m=float(phys["bed_offset_m"][j]),
                east_frac=float(phys["east_frac"][j]),
                swot_chainages_m=swot_chainages_m,
            )
            for j in range(n_ens)
        ]
        warm_s = time.perf_counter() - t_build0

        t_solve0 = time.perf_counter()
        ens = hydro.solve_ensemble(
            nets,
            duration=duration_s,
            sample_interval=sample_interval_s,
            backend=args.backend,
            scheme="second",
        )
        wall_s = time.perf_counter() - t_solve0
        total_wall_s += wall_s
        total_gpu_s += ens.gpu_seconds

        # Extract SWOT pass predictions: (N_e, 6, 39)
        pred_passes = ens.stage[:, pass_days, :]
        if step == 0:
            prior_stage_passes = pred_passes
        if step == n_rounds:
            post_stage_passes = pred_passes

        y_pred = pred_passes.reshape(n_ens, -1).T  # (M, N_e)
        ens_med_profile = np.median(pred_passes, axis=0)
        rmse_vs_true = float(np.sqrt(np.mean((ens_med_profile - true_stage) ** 2)))
        rmse_vs_obs = float(np.sqrt(np.mean((ens_med_profile - y_obs_grid) ** 2)))

        label = "Prior    " if step == 0 else (f"Round {step}  " if step < n_rounds else "Posterior")
        print(
            f"[{label}] {n_ens} runs in {wall_s:.2f}s ({ens.gpu_seconds:.2f}s GPU, warm={warm_s:.2f}s) | "
            f"WSE RMSE={rmse_vs_true:.3f}m (obs={rmse_vs_obs:.3f}m) | "
            f"n_up={np.median(phys['n_upper_scale']):.3f}±{np.std(phys['n_upper_scale']):.3f} "
            f"n_lo={np.median(phys['n_lower_scale']):.3f}±{np.std(phys['n_lower_scale']):.3f} "
            f"dz={np.median(phys['bed_offset_m']):+.2f}±{np.std(phys['bed_offset_m']):.2f}m "
            f"east={100 * np.median(phys['east_frac']):.1f}±{100 * np.std(phys['east_frac']):.1f}%",
            flush=True,
        )

        if step < n_rounds:
            u_ens = es_mda_step(u_ens, y_pred, y_obs, args.noise_m, alpha, rng)

    assert prior_stage_passes is not None and post_stage_passes is not None
    args.out_dir.mkdir(parents=True, exist_ok=True)
    npz_payload: dict[str, Any] = {
        "swot_km": swot_km,
        "pass_days": pass_days,
        "true_stage": true_stage,
        "y_obs_grid": y_obs_grid,
        "prior_stage": prior_stage_passes,
        "post_stage": post_stage_passes,
        "n_steps": len(history_phys),
    }
    for k, v in truth_phys.items():
        npz_payload[f"truth_{k}"] = v
    for s_idx, h_dict in enumerate(history_phys):
        for k, arr in h_dict.items():
            npz_payload[f"hist_{s_idx}_{k}"] = arr
    np.savez(cache_npz, **npz_payload)
    render_figure(
        out_png,
        out_pdf,
        swot_km=swot_km,
        pass_days=pass_days,
        true_stage=true_stage,
        y_obs_grid=y_obs_grid,
        prior_stage=prior_stage_passes,
        post_stage=post_stage_passes,
        history_phys=history_phys,
        truth_phys=truth_phys,
    )

    final_p = history_phys[-1]
    summary = {
        "ensemble_size": n_ens,
        "rounds": n_rounds,
        "total_forward_runs": (n_rounds + 1) * n_ens + 1,
        "total_solver_wall_s": total_wall_s,
        "total_gpu_s": total_gpu_s,
        "swot_passes": int(len(pass_days)),
        "swot_nodes": int(len(swot_chainages_m)),
        "swot_noise_m": args.noise_m,
        "truth": truth_phys,
        "prior_median": {k: float(np.median(history_phys[0][k])) for k in truth_phys},
        "posterior_median": {k: float(np.median(final_p[k])) for k in truth_phys},
        "posterior_sd": {k: float(np.std(final_p[k])) for k in truth_phys},
        "prior_wse_rmse_m": float(np.sqrt(np.mean((np.median(prior_stage_passes, axis=0) - true_stage) ** 2))),
        "posterior_wse_rmse_m": float(np.sqrt(np.mean((np.median(post_stage_passes, axis=0) - true_stage) ** 2))),
        "figure_png": str(out_png),
        "figure_pdf": str(out_pdf),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"\nDone: {(n_rounds + 1) * n_ens} unsteady 66-day Lower Mississippi runs in {total_wall_s:.2f}s Metal "
        f"({1000.0 * total_wall_s / ((n_rounds + 1) * n_ens):.1f} ms/run). Figure saved to {out_png}",
        flush=True,
    )


if __name__ == "__main__":
    main()
