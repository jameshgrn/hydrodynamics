"""Blind real-SWOT ES-MDA inversion on the Lower Mississippi (Dec 2024 - May 2025).

Assimilates only cookbook-screened real SWOT L2_HR_RiverSP_node_D passes (40 partial-swath
overpasses, 929 5-km super-observations), SWORD/GRWL Landsat prior widths, USGS Baton Rouge
hourly inflow (07374000), and NOAA Pilots Station East hourly Gulf stage (8760922).

Holds out all bathymetry and interior gauges, then validates blind posterior predictions against:
  1. USGS ADCP hydraulic depth A/W at Belle Chasse (21.1 m) & Baton Rouge (12.8 m) vs algebraic pair-inversion,
  2. CoNED / USACE eHydro surveyed hydraulic bed profile along the 392 km corridor, and
  3. Held-out USGS 07374525 Belle Chasse continuous hourly stage and index-velocity discharge.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any

import duckdb
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

import hydro  # noqa: E402

HOUR_S = 3_600.0
DAY_S = 86_400.0

X_UP_KM = 381.36  # USGS 07374000 Baton Rouge
X_DOWN_KM = -10.86  # Southwest Pass / Pilots Station East
TOTAL_LEN_M = (X_UP_KM - X_DOWN_KM) * 1_000.0  # 392,220 m
N_CELLS = 392

X_BELLE_CHASSE_KM = 134.03
X_BOHEMIA_KM = 85.00  # Downstream end of East Bank artificial levee (RM 45)
X_EAST_PASSES_KM = 50.40
X_VENICE_PASSES_KM = 28.00
X_HEAD_PASSES_KM = 11.39
CELERITY_KM_PER_DAY = 156.5

# Belle Chasse 00065 stage -> EGM2008 conversion (verified from 63160 overlap -2.097m + GEOID -0.0793m)
BELLE_CHASSE_STAGE_TO_EGM08_M = -2.097 - 0.0793

# Smooth RBF control knots (Belle Chasse 134 km sits midway between 160 km and 105 km knots)
BED_KNOTS_KM = np.array([381.36, 325.0, 270.0, 215.0, 160.0, 105.0, 50.0, -10.86], dtype=np.float64)
MANNING_KNOTS_KM = np.array([381.36, 200.0, -10.86], dtype=np.float64)

DEFAULT_G2_PARQUET = (
    Path.home() / ".backwater/g2-us-coastal-20261012-01/outputs/g2_nodes/outlet_reach_id=74300100025/data_0.parquet"
)
DEFAULT_SWOT_BACKWATER = REPO_ROOT.parent / "swot-backwater"


def _sigmoid(x: np.ndarray | float) -> np.ndarray:
    return np.asarray(1.0 / (1.0 + np.exp(-np.clip(x, -12.0, 12.0))), dtype=np.float64)


def _logit(p: float) -> float:
    return float(np.log(p / (1.0 - p)))


def rbf_weights(x_eval_km: np.ndarray, knots_km: np.ndarray, length_scale_km: float) -> np.ndarray:
    """Partition-of-unity Gaussian RBF basis (N_eval, N_knots), C^inf and overshoot-free."""
    diff = (x_eval_km[:, None] - knots_km[None, :]) / length_scale_km
    raw = np.exp(-0.5 * diff * diff)
    return raw / np.sum(raw, axis=1, keepdims=True)


def unconstrained_to_physical(u: np.ndarray) -> dict[str, np.ndarray]:
    """Map unconstrained latent vectors (16, N_e) to bounded physical parameters."""
    # u[0:8]: low-flow hydraulic depth knots H_low in [5.0, 33.0] m
    h_low_knots = 5.0 + 28.0 * _sigmoid(u[0:8])
    # u[8:11]: Alluvial sand-bed Manning roughness knots in [0.019, 0.036] s/m^(1/3)
    n_knots = 0.019 + 0.017 * _sigmoid(u[8:11])
    # u[11]: Overbank Bohemia / Mardi Gras high-flow spill fraction above 18,000 m3/s in [0.02, 0.30]
    f_bohemia_flood = 0.02 + 0.28 * _sigmoid(u[11])
    # u[12]: GRWL optical width multiplier in [0.92, 1.14]
    width_scale = 0.92 + 0.22 * _sigmoid(u[12])
    # u[13]: Upper birdfoot delta loss fraction (Fort St. Philip / Baptiste Collette) in [0.10, 0.44]
    f_upper_delta = 0.10 + 0.34 * _sigmoid(u[13])
    # u[14]: Lower birdfoot / Head of Passes loss fraction in [0.15, 0.46]
    f_lower_raw = 0.15 + 0.31 * _sigmoid(u[14])
    tot_div = f_upper_delta + f_lower_raw
    scale_div = np.minimum(1.0, 0.78 / np.maximum(tot_div, 1e-6))
    f_upper_delta = f_upper_delta * scale_div
    f_lower_delta = f_lower_raw * scale_div
    # u[15]: Coastal MSL -> EGM2008 offset at Pilots Station East in [-0.50, -0.05] m
    sea_datum_m = -0.50 + 0.45 * _sigmoid(u[15])
    return {
        "h_low_knots": h_low_knots,
        "n_knots": n_knots,
        "f_bohemia_flood": f_bohemia_flood,
        "width_scale": width_scale,
        "f_upper_delta": f_upper_delta,
        "f_lower_delta": f_lower_delta,
        "sea_datum_m": sea_datum_m,
    }


def sample_blind_prior(n_ens: int, rng: np.random.Generator) -> np.ndarray:
    """Sample broad, spatially flat, bathymetry-blind prior ensemble (16, N_e)."""
    # Flat 14.0 m low-flow hydraulic depth everywhere along the 392 km corridor
    h0 = _logit((14.0 - 5.0) / 28.0)
    # Flat n = 0.025 everywhere
    n0 = _logit((0.025 - 0.019) / 0.017)
    fb0 = _logit((0.12 - 0.02) / 0.28)
    w0 = _logit((1.00 - 0.92) / 0.22)
    fu0 = _logit((0.24 - 0.10) / 0.34)
    fl0 = _logit((0.30 - 0.15) / 0.31)
    s0 = _logit((-0.25 - (-0.50)) / 0.45)

    u = np.zeros((16, n_ens), dtype=np.float64)
    # Correlated Gaussian prior across the 8 depth knots (corr length 90 km) for smooth prior draws
    d_kn = (BED_KNOTS_KM[:, None] - BED_KNOTS_KM[None, :]) / 90.0
    cov_h = (0.85**2) * np.exp(-0.5 * d_kn * d_kn) + 0.10**2 * np.eye(len(BED_KNOTS_KM))
    chol_h = np.linalg.cholesky(cov_h)
    u[0:8] = h0 + chol_h @ rng.standard_normal((8, n_ens))

    d_n = (MANNING_KNOTS_KM[:, None] - MANNING_KNOTS_KM[None, :]) / 160.0
    cov_n = (0.50**2) * np.exp(-0.5 * d_n * d_n) + 0.06**2 * np.eye(len(MANNING_KNOTS_KM))
    chol_n = np.linalg.cholesky(cov_n)
    u[8:11] = n0 + chol_n @ rng.standard_normal((3, n_ens))

    u[11] = fb0 + 0.65 * rng.standard_normal(n_ens)
    u[12] = w0 + 0.40 * rng.standard_normal(n_ens)
    u[13] = fu0 + 0.55 * rng.standard_normal(n_ens)
    u[14] = fl0 + 0.55 * rng.standard_normal(n_ens)
    u[15] = s0 + 0.50 * rng.standard_normal(n_ens)
    return u


def load_real_mississippi_inputs(
    g2_parquet: Path,
    swot_backwater_dir: Path,
    checked_cells_csv: Path,
) -> dict[str, Any]:
    """Load real SWOT passes, SWORD/GRWL widths, boundary series, and held-out validation data."""
    iso_parquet = swot_backwater_dir / "data/derived/us_gauged/isolines/mississippi_river_74300100025/isolines.parquet"
    ov_parquet = swot_backwater_dir / "data/derived/us_gauged/isolines/mississippi_river_74300100025/overpasses.parquet"
    gated_parquet = (
        swot_backwater_dir / "data/derived/us_gauged/isolines/mississippi_river_74300100025/gated_cells.parquet"
    )
    br_q_parquet = swot_backwater_dir / "data/derived/gauges/iv/USGS_07374000_00060_iv.parquet"
    bc_q_parquet = swot_backwater_dir / "data/derived/gauges/iv/USGS_07374525_00060_iv.parquet"
    bc_h_parquet = swot_backwater_dir / "data/derived/gauges/iv/USGS_07374525_00065_iv.parquet"
    noaa_parquet = swot_backwater_dir / "data/derived/gauges/noaa/NOAA_8760922_hourly.parquet"
    adcp_csv = swot_backwater_dir / "workshop/depth_inversion/mississippi_depth_compare.csv"

    t_start_iso = "2024-12-18T00:00:00Z"
    t_end_iso = "2025-05-19T00:00:00Z"
    t0_epoch = datetime(2024, 12, 18, 0, 0, tzinfo=timezone.utc).timestamp()
    t1_epoch = datetime(2025, 5, 19, 0, 0, tzinfo=timezone.utc).timestamp()
    n_hours = int(round((t1_epoch - t0_epoch) / HOUR_S)) + 1
    grid_times_s = np.arange(n_hours, dtype=np.float64) * HOUR_S

    con = duckdb.connect()

    # 1. SWORD/GRWL static Landsat prior width + SWOT low/median WSE envelope along 392 cells
    node_stats = con.execute(
        f"""
        WITH xmap AS (
            SELECT DISTINCT node_id, x_km
            FROM read_parquet({str(iso_parquet)!r})
            WHERE x_km BETWEEN {X_DOWN_KM} AND {X_UP_KM}
        ),
        dedup AS (
            SELECT g.node_id, x.x_km, g.p_width, g.wse,
                   ROW_NUMBER() OVER (
                       PARTITION BY g.node_id, g.cycle, g."pass" ORDER BY g.filename ASC
                   ) AS rn
            FROM read_parquet({str(g2_parquet)!r}) g
            JOIN xmap x USING (node_id)
            WHERE g.cycle <= 100
              AND g.time > 0
              AND g.node_q_b < 4194304
              AND g.xovr_cal_q < 2
              AND g.dark_frac <= 0.5
              AND ABS(g.xtrk_dist) BETWEEN 10000.0 AND 60000.0
              AND isfinite(g.wse) AND g.p_width > 50.0
        )
        SELECT x_km,
               MEDIAN(p_width) AS p_width_m,
               QUANTILE_CONT(wse, 0.08) AS wse_low_m,
               MEDIAN(wse) AS wse_med_m
        FROM dedup WHERE rn = 1
        GROUP BY x_km
        ORDER BY x_km ASC
        """
    ).fetchnumpy()

    node_x_km = np.asarray(node_stats["x_km"], dtype=np.float64)
    raw_p_width = np.asarray(node_stats["p_width_m"], dtype=np.float64)
    # Clamp Head-of-Passes / Cubits Gap multi-branch GRWL polygon merger (< 30 km) before 10 km rolling median
    raw_p_width = np.where((node_x_km < 30.0) & (raw_p_width > 1_150.0), 950.0, raw_p_width)
    raw_p_width = np.clip(raw_p_width, 450.0, 1_300.0)

    dx_m = TOTAL_LEN_M / N_CELLS
    cell_dist_m = (np.arange(N_CELLS, dtype=np.float64) + 0.5) * dx_m
    cell_x_km = X_UP_KM - cell_dist_m / 1_000.0  # Decreasing from 380.86 down to -10.36

    cell_grwl_width = np.empty(N_CELLS, dtype=np.float64)
    cell_wse_low = np.empty(N_CELLS, dtype=np.float64)
    cell_wse_med = np.empty(N_CELLS, dtype=np.float64)
    for i, xk in enumerate(cell_x_km):
        mask = np.abs(node_x_km - xk) <= 5.0
        if not np.any(mask):
            mask = np.abs(node_x_km - xk) <= 12.0
        cell_grwl_width[i] = float(np.median(raw_p_width[mask]))
        cell_wse_low[i] = float(np.median(np.asarray(node_stats["wse_low_m"])[mask]))
        cell_wse_med[i] = float(np.median(np.asarray(node_stats["wse_med_m"])[mask]))

    # Smooth wse_low & wse_med monotonically with 15 km Gaussian kernel so satellite reference has zero jitter
    w_kern = rbf_weights(cell_x_km, cell_x_km, 12.0)
    cell_wse_low = w_kern @ cell_wse_low
    cell_wse_med = w_kern @ cell_wse_med
    cell_grwl_width = w_kern @ cell_grwl_width

    # 2. Cookbook-screened real SWOT 5-km super-observations in [t_start_iso, t_end_iso]
    # 78 bins centered from -7.5 km up to 377.5 km
    bin_centers_km = -7.5 + 5.0 * np.arange(78, dtype=np.float64)
    swot_rows = con.execute(
        f"""
        WITH xmap AS (
            SELECT DISTINCT node_id, x_km
            FROM read_parquet({str(iso_parquet)!r})
            WHERE x_km BETWEEN {X_DOWN_KM} AND {X_UP_KM}
        ),
        good_ov AS (
            SELECT cycle_id AS cycle, pass_id AS "pass"
            FROM read_parquet({str(ov_parquet)!r}) WHERE used
        ),
        bad_cells AS (
            SELECT node_id, cycle_id AS cycle, pass_id AS "pass"
            FROM read_parquet({str(gated_parquet)!r})
        ),
        dedup AS (
            SELECT g.*, x.x_km,
                   ROW_NUMBER() OVER (
                       PARTITION BY g.node_id, g.cycle, g."pass" ORDER BY g.filename ASC
                   ) AS rn
            FROM read_parquet({str(g2_parquet)!r}) g
            JOIN xmap x USING (node_id)
            JOIN good_ov USING (cycle, "pass")
            LEFT JOIN bad_cells b
              ON g.node_id = b.node_id AND g.cycle = b.cycle AND g."pass" = b."pass"
            WHERE b.node_id IS NULL
              AND g.cycle <= 100
              AND g.time > 0
              AND g.time_str BETWEEN {t_start_iso!r} AND {t_end_iso!r}
              AND g.node_q_b < 4194304
              AND g.xovr_cal_q < 2
              AND g.dark_frac <= 0.5
              AND ABS(g.xtrk_dist) BETWEEN 10000.0 AND 60000.0
              AND g.area_total > 0 AND (g.area_detct / g.area_total) > 0.50
              AND g.n_good_pix >= 20
              AND ABS(g.wse - g.p_wse) < 10.0
              AND NOT (g.ice_clim_f > 0) AND NOT (g.ice_dyn_f > 0)
              AND isfinite(g.wse)
              AND g.wse > -0.45
        )
        SELECT cycle, "pass" AS pass_id,
               CAST(FLOOR((x_km + 10.0) / 5.0) AS INTEGER) AS bin_id,
               EPOCH(MEDIAN(try_cast(time_str AS TIMESTAMPTZ))) - {t0_epoch} AS t_sec,
               COUNT(*) AS n_pts,
               MEDIAN(wse) AS wse_m,
               MAD(wse) AS wse_mad_m
        FROM dedup
        WHERE rn = 1 AND x_km >= -10.0 AND x_km < 380.0
        GROUP BY 1, 2, 3
        HAVING COUNT(*) >= 8 AND MAD(wse) < 0.20
        ORDER BY cycle ASC, pass_id ASC, bin_id ASC
        """
    ).fetchnumpy()

    obs_cycle = np.asarray(swot_rows["cycle"], dtype=np.int64)
    obs_pass = np.asarray(swot_rows["pass_id"], dtype=np.int64)
    obs_bin = np.asarray(swot_rows["bin_id"], dtype=np.int64)
    obs_t_sec = np.asarray(swot_rows["t_sec"], dtype=np.float64)
    obs_wse = np.asarray(swot_rows["wse_m"], dtype=np.float64)
    obs_mad = np.asarray(swot_rows["wse_mad_m"], dtype=np.float64)
    obs_npts = np.asarray(swot_rows["n_pts"], dtype=np.float64)
    # Swath-block variance inflation (Stewart et al. 2008): m_p bins on the same overpass share
    # correlated pass/hydrograph/1D structural error (~0.24 m), so diagonal R scales by sqrt(m_p)
    pass_bin_counts = np.zeros_like(obs_npts)
    for cyc_u, pas_u in set(zip(obs_cycle.tolist(), obs_pass.tolist())):
        pm = (obs_cycle == cyc_u) & (obs_pass == pas_u)
        pass_bin_counts[pm] = float(np.sum(pm))
    obs_sigma = np.sqrt(pass_bin_counts * (0.24**2) + 0.08**2 + (1.4826 * obs_mad / np.sqrt(obs_npts)) ** 2)

    # 3. Hourly boundary series (Baton Rouge Q + NOAA 8760922 stage)
    br_q_rows = con.execute(
        f"""
        SELECT EPOCH(date_trunc('hour', time_utc)) - {t0_epoch} AS t_sec, AVG(Q) AS q_m3s
        FROM read_parquet({str(br_q_parquet)!r})
        WHERE time_utc >= TIMESTAMPTZ {t_start_iso!r} AND time_utc <= TIMESTAMPTZ {t_end_iso!r}
          AND isfinite(Q)
        GROUP BY 1 ORDER BY 1
        """
    ).fetchnumpy()
    inflow_q = np.interp(
        grid_times_s,
        np.asarray(br_q_rows["t_sec"], dtype=np.float64),
        np.asarray(br_q_rows["q_m3s"], dtype=np.float64),
    )

    noaa_rows = con.execute(
        f"""
        SELECT EPOCH(date_trunc('hour', time_utc)) - {t0_epoch} AS t_sec, AVG(water_level_m) AS wl_m
        FROM read_parquet({str(noaa_parquet)!r})
        WHERE time_utc >= TIMESTAMPTZ {t_start_iso!r} AND time_utc <= TIMESTAMPTZ {t_end_iso!r}
          AND isfinite(water_level_m)
        GROUP BY 1 ORDER BY 1
        """
    ).fetchnumpy()
    sea_msl_m = np.interp(
        grid_times_s,
        np.asarray(noaa_rows["t_sec"], dtype=np.float64),
        np.asarray(noaa_rows["wl_m"], dtype=np.float64),
    )

    # 4. Held-out validation datasets (NEVER passed into assimilation!)
    bc_q_rows = con.execute(
        f"""
        SELECT CAST(ROUND((EPOCH(date_trunc('hour', time_utc)) - {t0_epoch}) / {HOUR_S}) AS INTEGER) AS h_idx,
               AVG(Q) AS q_m3s
        FROM read_parquet({str(bc_q_parquet)!r})
        WHERE time_utc >= TIMESTAMPTZ {t_start_iso!r} AND time_utc <= TIMESTAMPTZ {t_end_iso!r}
          AND isfinite(Q)
        GROUP BY 1 ORDER BY 1
        """
    ).fetchnumpy()
    bc_q_obs = np.full(n_hours, np.nan, dtype=np.float64)
    valid_q_idx = np.asarray(bc_q_rows["h_idx"], dtype=np.int64)
    keep_q = (valid_q_idx >= 0) & (valid_q_idx < n_hours)
    bc_q_obs[valid_q_idx[keep_q]] = np.asarray(bc_q_rows["q_m3s"], dtype=np.float64)[keep_q]

    bc_h_rows = con.execute(
        f"""
        SELECT CAST(ROUND((EPOCH(date_trunc('hour', time_utc)) - {t0_epoch}) / {HOUR_S}) AS INTEGER) AS h_idx,
               AVG(stage_m + {BELLE_CHASSE_STAGE_TO_EGM08_M}) AS wse_egm08_m
        FROM read_parquet({str(bc_h_parquet)!r})
        WHERE time_utc >= TIMESTAMPTZ {t_start_iso!r} AND time_utc <= TIMESTAMPTZ {t_end_iso!r}
          AND isfinite(stage_m)
        GROUP BY 1 ORDER BY 1
        """
    ).fetchnumpy()
    bc_h_obs = np.full(n_hours, np.nan, dtype=np.float64)
    valid_h_idx = np.asarray(bc_h_rows["h_idx"], dtype=np.int64)
    keep_h = (valid_h_idx >= 0) & (valid_h_idx < n_hours)
    bc_h_obs[valid_h_idx[keep_h]] = np.asarray(bc_h_rows["wse_egm08_m"], dtype=np.float64)[keep_h]

    # CoNED / USACE eHydro surveyed hydraulic depth at Q50 stage along the 392 km corridor
    coned = con.execute(f"SELECT * FROM read_csv_auto({str(checked_cells_csv)!r})").fetchnumpy()
    coned_x_km = np.asarray(coned["chainage_m"], dtype=np.float64) / 1_000.0 - 17.50
    # Convert NAVD88 invert to EGM2008 using linear geoid tilt (-0.352m at 381 km -> -0.079m at 134 km)
    geoid_shift = np.interp(coned_x_km, [134.03, 381.36], [-0.0793, -0.3519])
    coned_inv_egm = np.asarray(coned["invert_m"], dtype=np.float64) + geoid_shift
    coned_w0 = np.asarray(coned["width_m"], dtype=np.float64)
    coned_ss = np.asarray(coned["side_slope"], dtype=np.float64)
    coned_wse_med = np.interp(coned_x_km, cell_x_km[::-1], cell_wse_med[::-1])
    coned_d = np.maximum(coned_wse_med - coned_inv_egm, 1.0)
    coned_area = (coned_w0 + coned_ss * coned_d) * coned_d
    coned_topw = coned_w0 + 2.0 * coned_ss * coned_d
    coned_h_med = coned_area / coned_topw
    # Smooth CoNED hydraulic depth onto 10 km rolling window for clean cross-section comparison
    coned_kern = rbf_weights(cell_x_km, coned_x_km, 6.0)
    heldout_coned_h_med = coned_kern @ coned_h_med

    adcp_rows = con.execute(
        f"SELECT site, x_km, H_meas_Q50, H_est_all FROM read_csv_auto({str(adcp_csv)!r}) WHERE x_km <= 400"
    ).fetchall()

    return {
        "dx_m": dx_m,
        "cell_dist_m": cell_dist_m,
        "cell_x_km": cell_x_km,
        "cell_grwl_width": cell_grwl_width,
        "cell_wse_low": cell_wse_low,
        "cell_wse_med": cell_wse_med,
        "bin_centers_km": bin_centers_km,
        "grid_times_s": grid_times_s,
        "inflow_q": inflow_q,
        "sea_msl_m": sea_msl_m,
        "obs_cycle": obs_cycle,
        "obs_pass": obs_pass,
        "obs_bin": obs_bin,
        "obs_t_sec": obs_t_sec,
        "obs_wse": obs_wse,
        "obs_sigma": obs_sigma,
        "bc_q_obs": bc_q_obs,
        "bc_h_obs": bc_h_obs,
        "heldout_coned_h_med": heldout_coned_h_med,
        "adcp_benchmarks": adcp_rows,
        "bed_basis": rbf_weights(cell_x_km, BED_KNOTS_KM, 38.0),
        "manning_basis": rbf_weights(cell_x_km, MANNING_KNOTS_KM, 75.0),
    }


def cells_from_member(
    inp: dict[str, Any],
    h_low_knots: np.ndarray,
    n_knots: np.ndarray,
    width_scale: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute trapezoid (bed_invert, bottom_width, side_slope, manning, h_med_hyd) for one member."""
    h_low = inp["bed_basis"] @ h_low_knots  # Hydraulic depth A/W at low-flow SWOT envelope
    z_hyd_bed = inp["cell_wse_low"] - h_low  # Effective hydraulic mean bed (m EGM2008)
    h_med_hyd = np.maximum(inp["cell_wse_med"] - z_hyd_bed, 4.0)

    w_sat = width_scale * inp["cell_grwl_width"]
    # Adaptive alluvial bank slope: allows wide levee-to-levee flood expansion while keeping 4*z*H <= 0.84*W
    side_sl = np.minimum(12.0, 0.21 * w_sat / h_med_hyd)
    disc = np.maximum(w_sat * w_sat - 4.0 * side_sl * w_sat * h_med_hyd, (0.35 * w_sat) ** 2)
    d_med = (w_sat - np.sqrt(disc)) / (2.0 * side_sl)
    w_bottom = np.maximum(w_sat - 2.0 * side_sl * d_med, 80.0)
    bed_invert = inp["cell_wse_med"] - d_med

    manning = inp["manning_basis"] @ n_knots
    return bed_invert, w_bottom, side_sl, manning, h_med_hyd


def build_member_network(
    inp: dict[str, Any],
    *,
    h_low_knots: np.ndarray,
    n_knots: np.ndarray,
    f_bohemia_flood: float,
    width_scale: float,
    f_upper_delta: float,
    f_lower_delta: float,
    sea_datum_m: float,
) -> hydro.Network:
    bed_invert, w_bottom, side_sl, manning, _ = cells_from_member(inp, h_low_knots, n_knots, width_scale)
    t_s = inp["grid_times_s"]
    q_br = inp["inflow_q"]
    sea_stage = inp["sea_msl_m"] + sea_datum_m

    init_stage = np.maximum(inp["cell_wse_med"], bed_invert + 5.0)
    net = hydro.Network()
    net.add_reach(
        "mississippi",
        dx=float(inp["dx_m"]),
        bed=bed_invert,
        width=w_bottom,
        side_slope=side_sl,
        manning=manning,
        initial_stage=init_stage,
        initial_discharge=float(q_br[0]),
    )
    net.add_series_boundary("mississippi", "left", "discharge", times=t_s, values=q_br)
    net.add_series_boundary("mississippi", "right", "stage", times=t_s, values=sea_stage)

    # Celerity-lagged birdfoot distributary sinks + Bohemia un-leveed overbank flood spill above 18,000 m3/s
    days = t_s / DAY_S
    lag_boh = (X_UP_KM - X_BOHEMIA_KM) / CELERITY_KM_PER_DAY
    lag_east = (X_UP_KM - X_EAST_PASSES_KM) / CELERITY_KM_PER_DAY
    lag_ven = (X_UP_KM - X_VENICE_PASSES_KM) / CELERITY_KM_PER_DAY
    lag_head = (X_UP_KM - X_HEAD_PASSES_KM) / CELERITY_KM_PER_DAY

    q_boh_in = np.interp(days - lag_boh, days, q_br, left=q_br[0])
    boh_excess = np.clip((q_boh_in - 18_000.0) / 18_000.0, 0.0, 1.2)
    q_bohemia = -f_bohemia_flood * boh_excess * q_boh_in

    rem_scale = np.maximum(1.0 - f_bohemia_flood * boh_excess, 0.65)
    q_east = -f_upper_delta * rem_scale * np.interp(days - lag_east, days, q_br, left=q_br[0])
    q_ven = -(0.27 * f_lower_delta) * rem_scale * np.interp(days - lag_ven, days, q_br, left=q_br[0])
    q_head = -(0.73 * f_lower_delta) * rem_scale * np.interp(days - lag_head, days, q_br, left=q_br[0])

    net.add_lateral_series(
        "mississippi",
        times=t_s,
        values=q_bohemia,
        distance_m=(X_UP_KM - X_BOHEMIA_KM) * 1_000.0,
        name="bohemia_spill",
    )

    net.add_lateral_series(
        "mississippi",
        times=t_s,
        values=q_east,
        distance_m=(X_UP_KM - X_EAST_PASSES_KM) * 1_000.0,
        name="east_passes",
    )
    net.add_lateral_series(
        "mississippi",
        times=t_s,
        values=q_ven,
        distance_m=(X_UP_KM - X_VENICE_PASSES_KM) * 1_000.0,
        name="venice_passes",
    )
    net.add_lateral_series(
        "mississippi",
        times=t_s,
        values=q_head,
        distance_m=(X_UP_KM - X_HEAD_PASSES_KM) * 1_000.0,
        name="head_passes",
    )

    # Gauges 0..77: 5-km SWOT observation bins
    for idx, xk in enumerate(inp["bin_centers_km"]):
        dist_m = np.clip((X_UP_KM - float(xk)) * 1_000.0, 1.0, TOTAL_LEN_M - 1.0)
        net.add_gauge(f"swot_{idx:02d}", "mississippi", distance_m=float(dist_m))

    # Gauge 78: Passive held-out validation gauge at USGS 07374525 Belle Chasse (never assimilated!)
    net.add_gauge(
        "belle_chasse_val",
        "mississippi",
        distance_m=(X_UP_KM - X_BELLE_CHASSE_KM) * 1_000.0,
    )

    net.warm_start(t0=0.0)
    return net


def extract_swot_predictions(
    ens_stage: np.ndarray,
    obs_t_sec: np.ndarray,
    obs_bin: np.ndarray,
) -> np.ndarray:
    """Time-interpolate hourly ensemble stage (N_e, N_t, N_g) to exact SWOT overpass instants -> (M, N_e)."""
    f_idx = obs_t_sec / HOUR_S
    i0 = np.clip(np.floor(f_idx).astype(np.int64), 0, ens_stage.shape[1] - 2)
    w1 = f_idx - i0
    s0 = ens_stage[:, i0, obs_bin]  # (N_e, M)
    s1 = ens_stage[:, i0 + 1, obs_bin]
    return ((1.0 - w1)[None, :] * s0 + w1[None, :] * s1).T


def es_mda_update(
    u_ens: np.ndarray,
    y_pred: np.ndarray,
    y_obs: np.ndarray,
    obs_sigma: np.ndarray,
    alpha: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Subspace-regularized ES-MDA Kalman update with heteroscedastic observation errors."""
    n_par, n_ens = u_ens.shape
    n_obs = y_obs.shape[0]
    u_mean = np.mean(u_ens, axis=1, keepdims=True)
    y_mean = np.mean(y_pred, axis=1, keepdims=True)
    du = (u_ens - u_mean) / np.sqrt(n_ens - 1.0)
    dy = (y_pred - y_mean) / np.sqrt(n_ens - 1.0)

    s_vec = np.sqrt(alpha) * obs_sigma[:, None]
    y_pert = y_obs[:, None] + s_vec * rng.standard_normal((n_obs, n_ens))
    innov_scaled = (y_pert - y_pred) / s_vec
    dy_scaled = dy / s_vec

    u_svd, sing, _ = np.linalg.svd(dy_scaled, full_matrices=False)
    keep = sing > 0.05 * sing[0]
    u_k = u_svd[:, keep]
    s_k = sing[keep]
    proj = u_k.T @ innov_scaled
    weighted = u_k @ (proj / (s_k[:, None] ** 2 + 1.0))
    gain_applied = dy_scaled.T @ weighted
    assert du.shape == (n_par, n_ens)
    delta_u = np.clip(du @ gain_applied, -1.6, 1.6)
    return u_ens + delta_u


def nse_score(sim: np.ndarray, obs: np.ndarray) -> float:
    mask = np.isfinite(obs) & np.isfinite(sim)
    s_m = sim[mask]
    o_m = obs[mask]
    return float(1.0 - np.sum((s_m - o_m) ** 2) / np.sum((o_m - np.mean(o_m)) ** 2))


def render_figure(
    out_png: Path,
    out_pdf: Path,
    *,
    cell_x_km: np.ndarray,
    bin_centers_km: np.ndarray,
    prior_h_med: np.ndarray,
    post_h_med: np.ndarray,
    heldout_coned_h_med: np.ndarray,
    adcp_x_km: np.ndarray,
    adcp_h_m: np.ndarray,
    adcp_pair_est_m: np.ndarray,
    pass_low_km: np.ndarray,
    pass_low_wse: np.ndarray,
    pass_crest_km: np.ndarray,
    pass_crest_wse: np.ndarray,
    prior_low_prof: np.ndarray,
    post_low_prof: np.ndarray,
    prior_crest_prof: np.ndarray,
    post_crest_prof: np.ndarray,
    days: np.ndarray,
    bc_h_obs: np.ndarray,
    bc_h_prior: np.ndarray,
    bc_h_post: np.ndarray,
    bc_q_obs: np.ndarray,
    bc_q_post: np.ndarray,
) -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 9,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 7.3,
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

    fig = plt.figure(figsize=(7.4, 6.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], hspace=0.38, wspace=0.30)
    ax_wse = fig.add_subplot(gs[0, 0])
    ax_bed = fig.add_subplot(gs[0, 1])
    ax_bch = fig.add_subplot(gs[1, 0])
    ax_bcq = fig.add_subplot(gs[1, 1])

    prior_col = "#8c8c8c"
    post_col = "#2b6cb0"
    obs_col = "#b35806"
    true_col = "#1a1a1a"

    # --- Panel a: Real partial-swath SWOT WSE passes (low flow vs Spring 2025 flood crest) ---
    for pr_p, po_p, km_pts, wse_pts in (
        (prior_crest_prof, post_crest_prof, pass_crest_km, pass_crest_wse),
        (prior_low_prof, post_low_prof, pass_low_km, pass_low_wse),
    ):
        pr_lo, pr_hi = np.percentile(pr_p, [5, 95], axis=0)
        po_lo, po_hi = np.percentile(po_p, [5, 95], axis=0)
        ax_wse.fill_between(bin_centers_km, pr_lo, pr_hi, color=prior_col, alpha=0.20, linewidth=0)
        ax_wse.fill_between(bin_centers_km, po_lo, po_hi, color=post_col, alpha=0.35, linewidth=0)
        ax_wse.plot(bin_centers_km, np.median(po_p, axis=0), color=post_col, linewidth=1.5)
        ax_wse.scatter(
            km_pts,
            wse_pts,
            s=11,
            facecolors="none",
            edgecolors=obs_col,
            linewidths=0.8,
            zorder=5,
        )

    ax_wse.axvline(X_BELLE_CHASSE_KM, color="#cccccc", linestyle=":", linewidth=0.75, zorder=0)
    ax_wse.text(
        X_BELLE_CHASSE_KM - 6.0,
        5.8,
        "Belle Chasse",
        fontsize=7.0,
        color="#555555",
        rotation=90,
        ha="left",
        va="bottom",
    )
    ax_wse.text(384.0, 4.6, "Flood crest (2025-05-06)", fontsize=7.0, color=true_col, ha="left")
    ax_wse.text(384.0, 0.2, "Low flow (2025-01-20)", fontsize=7.0, color=true_col, ha="left")
    ax_wse.plot([], [], color=prior_col, alpha=0.40, linewidth=5, label="Blind prior 5–95%")
    ax_wse.plot([], [], color=post_col, linewidth=1.6, label="Posterior median & 5–95%")
    ax_wse.scatter([], [], s=12, facecolors="none", edgecolors=obs_col, linewidths=0.8, label="Real SWOT 5 km bins")
    ax_wse.legend(loc="upper right", bbox_to_anchor=(1.01, 1.01), fontsize=6.9, frameon=False)
    ax_wse.set_xlim(390.0, -18.0)
    ax_wse.set_ylim(-0.8, 21.5)
    ax_wse.set_xlabel("SWORD river distance (km)")
    ax_wse.set_ylabel("Water-surface elevation (m EGM2008)")
    ax_wse.text(-0.18, 1.06, "a", transform=ax_wse.transAxes, fontsize=10, fontweight="bold", va="top")

    # --- Panel b: Blind hydraulic depth A/W recovery vs held-out ADCP & CoNED/eHydro ---
    pr_h_lo, pr_h_hi = np.percentile(prior_h_med, [5, 95], axis=0)
    po_h_lo, po_h_hi = np.percentile(post_h_med, [5, 95], axis=0)
    ax_bed.fill_between(
        cell_x_km, pr_h_lo, pr_h_hi, color=prior_col, alpha=0.18, linewidth=0, label="Blind flat prior 5–95%"
    )
    ax_bed.fill_between(cell_x_km, po_h_lo, po_h_hi, color=post_col, alpha=0.30, linewidth=0)
    ax_bed.plot(
        cell_x_km, np.median(post_h_med, axis=0), color=post_col, linewidth=1.6, label="Posterior H (SWOT only)"
    )
    ax_bed.plot(
        cell_x_km,
        heldout_coned_h_med,
        color=true_col,
        linestyle="--",
        linewidth=1.1,
        label="Held-out CoNED/eHydro",
    )
    ax_bed.scatter(adcp_x_km, adcp_h_m, s=28, color=true_col, marker="o", zorder=6, label="Held-out USGS ADCP")
    ax_bed.scatter(
        adcp_x_km,
        adcp_pair_est_m,
        s=28,
        facecolors="none",
        edgecolors="#c51b7d",
        marker="v",
        linewidths=1.1,
        zorder=6,
        label="Normal-flow pair est.",
    )
    ax_bed.axvline(X_BELLE_CHASSE_KM, color="#cccccc", linestyle=":", linewidth=0.75, zorder=0)
    ax_bed.text(
        X_BELLE_CHASSE_KM - 6.0,
        8.8,
        "Belle Chasse",
        fontsize=7.0,
        color="#555555",
        rotation=90,
        ha="left",
        va="bottom",
    )
    ax_bed.set_xlim(390.0, -18.0)
    ax_bed.set_ylim(5.0, 35.0)
    ax_bed.set_xlabel("SWORD river distance (km)")
    ax_bed.set_ylabel("Median hydraulic depth A/W (m)")
    ax_bed.legend(
        loc="upper left", bbox_to_anchor=(-0.01, 1.02), fontsize=6.6, frameon=False, ncol=2, columnspacing=0.7
    )
    ax_bed.text(-0.18, 1.06, "b", transform=ax_bed.transAxes, fontsize=10, fontweight="bold", va="top")

    # --- Panel c: Out-of-sample hourly stage at Belle Chasse (USGS 07374525) ---
    _ = bc_h_prior
    po_bc_lo, po_bc_hi = np.percentile(bc_h_post, [5, 95], axis=0)
    po_bc_med = np.median(bc_h_post, axis=0)
    nse_h = nse_score(po_bc_med, bc_h_obs)
    rmse_h = float(np.nanmean((po_bc_med - bc_h_obs) ** 2) ** 0.5)

    ax_bch.fill_between(days, po_bc_lo, po_bc_hi, color=post_col, alpha=0.32, linewidth=0)
    ax_bch.plot(days, bc_h_obs, color=true_col, linewidth=0.85, alpha=0.85, label="Held-out USGS 07374525")
    ax_bch.plot(days, po_bc_med, color=post_col, linewidth=1.3, label="Posterior median & 5–95%")
    ax_bch.text(
        5.0,
        3.85,
        f"RMSE = {100 * rmse_h:.1f} cm, NSE = {nse_h:.2f}",
        fontsize=7.3,
        color=post_col,
    )
    ax_bch.set_xlim(0.0, float(days[-1]))
    ax_bch.set_ylim(-0.3, 4.35)
    ax_bch.set_xlabel("Days since 2024-12-18")
    ax_bch.set_ylabel("Belle Chasse stage (m EGM2008)")
    ax_bch.legend(loc="upper left", bbox_to_anchor=(0.0, 0.89), fontsize=7.0, frameon=False)
    ax_bch.text(-0.18, 1.06, "c", transform=ax_bch.transAxes, fontsize=10, fontweight="bold", va="top")

    # --- Panel d: Out-of-sample hourly discharge routing at Belle Chasse ---
    po_q_lo, po_q_hi = np.percentile(bc_q_post, [5, 95], axis=0) / 1e3
    po_q_med = np.median(bc_q_post, axis=0) / 1e3
    nse_q = nse_score(np.median(bc_q_post, axis=0), bc_q_obs)
    rmse_q = float(np.nanmean((np.median(bc_q_post, axis=0) - bc_q_obs) ** 2) ** 0.5)

    ax_bcq.plot(days, bc_q_obs / 1e3, color=true_col, linewidth=0.8, alpha=0.80, label="Held-out ADVM Q (15 min)")
    ax_bcq.fill_between(days, po_q_lo, po_q_hi, color=post_col, alpha=0.35, linewidth=0)
    ax_bcq.plot(days, po_q_med, color=post_col, linewidth=1.4, label="Posterior routed Q")
    ax_bcq.text(
        6.0,
        35.8,
        f"RMSE = {rmse_q:,.0f} m³/s, NSE = {nse_q:.2f}",
        fontsize=7.3,
        color=post_col,
    )
    ax_bcq.set_xlim(0.0, float(days[-1]))
    ax_bcq.set_ylim(2.0, 39.0)
    ax_bcq.set_xlabel("Days since 2024-12-18")
    ax_bcq.set_ylabel("Belle Chasse Q (10³ m³/s)")
    ax_bcq.legend(loc="lower right", fontsize=7.0, frameon=False)
    ax_bcq.text(-0.18, 1.06, "d", transform=ax_bcq.transAxes, fontsize=10, fontweight="bold", va="top")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--g2-parquet", type=Path, default=DEFAULT_G2_PARQUET)
    parser.add_argument("--swot-backwater-dir", type=Path, default=DEFAULT_SWOT_BACKWATER)
    parser.add_argument(
        "--checked-cells-csv",
        type=Path,
        default=REPO_ROOT / "bench-results" / "lower-mississippi" / "checked" / "cells.csv",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "bench-results" / "lower-mississippi" / "swot-real-inversion",
    )
    parser.add_argument("--ensemble-size", type=int, default=96)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--backend", default="metal", choices=("auto", "metal", "cpu", "cpu-fp32"))
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--replot", action="store_true")
    args = parser.parse_args()

    out_png = args.out_dir / "swot_real_inversion.png"
    out_pdf = args.out_dir / "swot_real_inversion.pdf"
    cache_npz = args.out_dir / "plot_cache.npz"

    if args.replot:
        with np.load(cache_npz) as z:
            render_figure(
                out_png,
                out_pdf,
                cell_x_km=z["cell_x_km"],
                bin_centers_km=z["bin_centers_km"],
                prior_h_med=z["prior_h_med"],
                post_h_med=z["post_h_med"],
                heldout_coned_h_med=z["heldout_coned_h_med"],
                adcp_x_km=z["adcp_x_km"],
                adcp_h_m=z["adcp_h_m"],
                adcp_pair_est_m=z["adcp_pair_est_m"],
                pass_low_km=z["pass_low_km"],
                pass_low_wse=z["pass_low_wse"],
                pass_crest_km=z["pass_crest_km"],
                pass_crest_wse=z["pass_crest_wse"],
                prior_low_prof=z["prior_low_prof"],
                post_low_prof=z["post_low_prof"],
                prior_crest_prof=z["prior_crest_prof"],
                post_crest_prof=z["post_crest_prof"],
                days=z["days"],
                bc_h_obs=z["bc_h_obs"],
                bc_h_prior=z["bc_h_prior"],
                bc_h_post=z["bc_h_post"],
                bc_q_obs=z["bc_q_obs"],
                bc_q_post=z["bc_q_post"],
            )
        print(f"Re-rendered figure to {out_png}", flush=True)
        return

    print("1. Loading real SWOT L2_HR_RiverSP passes, SWORD/GRWL widths, and boundary series...", flush=True)
    inp = load_real_mississippi_inputs(args.g2_parquet, args.swot_backwater_dir, args.checked_cells_csv)
    n_obs = len(inp["obs_wse"])
    n_passes = len(set(zip(inp["obs_cycle"].tolist(), inp["obs_pass"].tolist())))
    duration_s = float(inp["grid_times_s"][-1])
    print(
        f"   Loaded {n_obs} SWOT 5-km super-observations across {n_passes} overpasses "
        f"({duration_s / DAY_S:.1f} days, Q = {inp['inflow_q'].min():,.0f}..{inp['inflow_q'].max():,.0f} m³/s).",
        flush=True,
    )

    rng = np.random.default_rng(args.seed)
    n_ens = args.ensemble_size
    n_rounds = args.rounds
    # Geometric decreasing ES-MDA weights (Emerick & Reynolds 2013): sum(1 / alphas) = 1.0
    raw_geom = 2.0 ** np.arange(n_rounds - 1, -1, -1, dtype=np.float64)
    alphas = raw_geom * float(np.sum(1.0 / raw_geom))
    u_ens = sample_blind_prior(n_ens, rng)

    bc_cell_idx = int(np.argmin(np.abs(inp["cell_x_km"] - X_BELLE_CHASSE_KM)))
    br_cell_idx = int(np.argmin(np.abs(inp["cell_x_km"] - X_UP_KM)))

    prior_stage_ens: np.ndarray | None = None
    post_stage_ens: np.ndarray | None = None
    post_q_bc: np.ndarray | None = None
    prior_h_med_ens: np.ndarray | None = None
    post_h_med_ens: np.ndarray | None = None
    total_wall_s = 0.0
    total_gpu_s = 0.0

    for step in range(n_rounds + 1):
        phys = unconstrained_to_physical(u_ens)
        h_med_members = np.empty((n_ens, N_CELLS), dtype=np.float64)
        t_w0 = time.perf_counter()
        nets: list[hydro.Network] = []
        for j in range(n_ens):
            _, _, _, _, h_med_j = cells_from_member(
                inp,
                phys["h_low_knots"][:, j],
                phys["n_knots"][:, j],
                float(phys["width_scale"][j]),
            )
            h_med_members[j] = h_med_j
            nets.append(
                build_member_network(
                    inp,
                    h_low_knots=phys["h_low_knots"][:, j],
                    n_knots=phys["n_knots"][:, j],
                    f_bohemia_flood=float(phys["f_bohemia_flood"][j]),
                    width_scale=float(phys["width_scale"][j]),
                    f_upper_delta=float(phys["f_upper_delta"][j]),
                    f_lower_delta=float(phys["f_lower_delta"][j]),
                    sea_datum_m=float(phys["sea_datum_m"][j]),
                )
            )
        warm_s = time.perf_counter() - t_w0

        if step == 0:
            diags = nets[0].inspect(duration=duration_s)
            errs = [d for d in diags if d.severity == "error"]
            if errs:
                raise RuntimeError(f"member[0] failed pre-flight inspection: {errs}")

        t_s0 = time.perf_counter()
        ens = hydro.solve_ensemble(
            nets,
            duration=duration_s,
            sample_interval=HOUR_S,
            backend=args.backend,
            scheme="second",
        )
        wall_s = time.perf_counter() - t_s0
        total_wall_s += wall_s
        total_gpu_s += ens.gpu_seconds

        y_pred = extract_swot_predictions(ens.stage[:, :, :78], inp["obs_t_sec"], inp["obs_bin"])
        swot_rmse = float(np.sqrt(np.mean((np.median(y_pred, axis=1) - inp["obs_wse"]) ** 2)))

        bc_stage_med = np.median(ens.stage[:, :, 78], axis=0)
        bc_rmse = float(np.sqrt(np.nanmean((bc_stage_med - inp["bc_h_obs"]) ** 2)))
        bc_nse = nse_score(bc_stage_med, inp["bc_h_obs"])

        h_bc_med = float(np.median(h_med_members[:, bc_cell_idx]))
        h_bc_sd = float(np.std(h_med_members[:, bc_cell_idx]))
        h_br_med = float(np.median(h_med_members[:, br_cell_idx]))
        tot_div_pct = 100.0 * float(np.median(phys["f_upper_delta"] + phys["f_lower_delta"]))

        if step == 0:
            prior_stage_ens = ens.stage.copy()
            prior_h_med_ens = h_med_members.copy()
        if step == n_rounds:
            post_stage_ens = ens.stage.copy()
            post_q_bc = ens.discharge[:, :, 78].copy()
            post_h_med_ens = h_med_members.copy()

        lbl = "Prior    " if step == 0 else (f"Round {step}  " if step < n_rounds else "Posterior")
        print(
            f"[{lbl}] {n_ens} runs in {wall_s:.2f}s ({ens.gpu_seconds:.2f}s GPU, warm={warm_s:.2f}s) | "
            f"SWOT RMSE={swot_rmse:.3f}m | Held-out BC stage RMSE={bc_rmse:.3f}m (NSE={bc_nse:.2f}) | "
            f"H_BC={h_bc_med:.1f}±{h_bc_sd:.1f}m (ADCP 21.1m) H_BR={h_br_med:.1f}m (ADCP 12.8m) "
            f"div={tot_div_pct:.1f}%",
            flush=True,
        )

        if step < n_rounds:
            u_ens = es_mda_update(
                u_ens,
                y_pred,
                inp["obs_wse"],
                inp["obs_sigma"],
                float(alphas[step]),
                rng,
            )

    assert (
        prior_stage_ens is not None
        and post_stage_ens is not None
        and post_q_bc is not None
        and prior_h_med_ens is not None
        and post_h_med_ens is not None
    )

    # Select two clean single-track overpasses for Panel a (exact UTC-matched model profiles):
    # Low flow: Cycle 27 Pass 203 (2025-01-20, -7.5..207.5 km)
    # Flood crest: Cycle 32 Pass 244 (2025-05-06, 97.5..377.5 km with real 30 km nadir gap)
    low_mask = (inp["obs_cycle"] == 27) & (inp["obs_pass"] == 203)
    crest_mask = (inp["obs_cycle"] == 32) & (inp["obs_pass"] == 244)
    h_low_idx = int(round(float(np.median(inp["obs_t_sec"][low_mask])) / HOUR_S))
    h_crest_idx = int(round(float(np.median(inp["obs_t_sec"][crest_mask])) / HOUR_S))

    adcp_x = np.array([float(r[1]) for r in inp["adcp_benchmarks"]], dtype=np.float64)
    adcp_h = np.array([float(r[2]) for r in inp["adcp_benchmarks"]], dtype=np.float64)
    adcp_pair = np.array([float(r[3]) for r in inp["adcp_benchmarks"]], dtype=np.float64)

    days = inp["grid_times_s"] / DAY_S
    args.out_dir.mkdir(parents=True, exist_ok=True)

    npz_payload: dict[str, Any] = {
        "cell_x_km": inp["cell_x_km"],
        "bin_centers_km": inp["bin_centers_km"],
        "prior_h_med": prior_h_med_ens,
        "post_h_med": post_h_med_ens,
        "heldout_coned_h_med": inp["heldout_coned_h_med"],
        "adcp_x_km": adcp_x,
        "adcp_h_m": adcp_h,
        "adcp_pair_est_m": adcp_pair,
        "pass_low_km": inp["bin_centers_km"][inp["obs_bin"][low_mask]],
        "pass_low_wse": inp["obs_wse"][low_mask],
        "pass_crest_km": inp["bin_centers_km"][inp["obs_bin"][crest_mask]],
        "pass_crest_wse": inp["obs_wse"][crest_mask],
        "prior_low_prof": prior_stage_ens[:, h_low_idx, :78],
        "post_low_prof": post_stage_ens[:, h_low_idx, :78],
        "prior_crest_prof": prior_stage_ens[:, h_crest_idx, :78],
        "post_crest_prof": post_stage_ens[:, h_crest_idx, :78],
        "days": days,
        "bc_h_obs": inp["bc_h_obs"],
        "bc_h_prior": prior_stage_ens[:, :, 78],
        "bc_h_post": post_stage_ens[:, :, 78],
        "bc_q_obs": inp["bc_q_obs"],
        "bc_q_post": post_q_bc,
    }
    np.savez(cache_npz, **npz_payload)

    render_figure(out_png, out_pdf, **npz_payload)

    final_phys = unconstrained_to_physical(u_ens)
    bc_h_med_series = np.median(post_stage_ens[:, :, 78], axis=0)
    bc_q_med_series = np.median(post_q_bc, axis=0)
    post_y = extract_swot_predictions(post_stage_ens[:, :, :78], inp["obs_t_sec"], inp["obs_bin"])
    prior_y = extract_swot_predictions(prior_stage_ens[:, :, :78], inp["obs_t_sec"], inp["obs_bin"])

    summary = {
        "ensemble_size": n_ens,
        "rounds": n_rounds,
        "total_forward_runs": (n_rounds + 1) * n_ens,
        "duration_days": duration_s / DAY_S,
        "swot_passes": n_passes,
        "swot_super_obs": n_obs,
        "total_solver_wall_s": total_wall_s,
        "total_gpu_s": total_gpu_s,
        "prior_swot_rmse_m": float(np.sqrt(np.mean((np.median(prior_y, axis=1) - inp["obs_wse"]) ** 2))),
        "posterior_swot_rmse_m": float(np.sqrt(np.mean((np.median(post_y, axis=1) - inp["obs_wse"]) ** 2))),
        "heldout_belle_chasse": {
            "adcp_H_Q50_m": 21.1,
            "algebraic_pair_H_Q50_m": 11.1,
            "prior_H_Q50_median_m": float(np.median(prior_h_med_ens[:, bc_cell_idx])),
            "posterior_H_Q50_median_m": float(np.median(post_h_med_ens[:, bc_cell_idx])),
            "posterior_H_Q50_sd_m": float(np.std(post_h_med_ens[:, bc_cell_idx])),
            "stage_rmse_m": float(np.sqrt(np.nanmean((bc_h_med_series - inp["bc_h_obs"]) ** 2))),
            "stage_nse": nse_score(bc_h_med_series, inp["bc_h_obs"]),
            "discharge_rmse_m3s": float(np.sqrt(np.nanmean((bc_q_med_series - inp["bc_q_obs"]) ** 2))),
            "discharge_nse": nse_score(bc_q_med_series, inp["bc_q_obs"]),
        },
        "heldout_baton_rouge": {
            "adcp_H_Q50_m": 12.8,
            "posterior_H_Q50_median_m": float(np.median(post_h_med_ens[:, br_cell_idx])),
            "posterior_H_Q50_sd_m": float(np.std(post_h_med_ens[:, br_cell_idx])),
        },
        "posterior_coned_profile_rmse_m": float(
            np.sqrt(np.mean((np.median(post_h_med_ens, axis=0) - inp["heldout_coned_h_med"]) ** 2))
        ),
        "posterior_params_median": {
            "width_scale": float(np.median(final_phys["width_scale"])),
            "f_bohemia_flood": float(np.median(final_phys["f_bohemia_flood"])),
            "f_upper_delta": float(np.median(final_phys["f_upper_delta"])),
            "f_lower_delta": float(np.median(final_phys["f_lower_delta"])),
            "total_delta_diversion_frac": float(np.median(final_phys["f_upper_delta"] + final_phys["f_lower_delta"])),
            "sea_datum_m": float(np.median(final_phys["sea_datum_m"])),
            "manning_knots_s_m13": [float(v) for v in np.median(final_phys["n_knots"], axis=1)],
        },
        "figure_png": str(out_png),
        "figure_pdf": str(out_pdf),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved summary and figure to {out_png}", flush=True)


if __name__ == "__main__":
    main()
