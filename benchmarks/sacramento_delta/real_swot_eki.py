"""Blind real-SWOT RiverSP Node Ensemble Kalman Inversion on the Northern Sacramento Delta.

Assimilates **only** real Collection-D SWOT `L2_HR_RiverSP_Node` satellite swaths pulled from
River (`SLURM job 8789`, `DOI: 10.5067/SWOT-RIVERSP-D`) across four overpasses during the
January 28 – February 14, 2025 tidal-reversal-to-flood event:
  - Cycle 27 Pass 580 (`2025-02-03T09:48Z`, rising limb)
  - Cycle 28 Pass 011 (`2025-02-03T23:02Z`, rising limb, opposite semidiurnal tide)
  - Cycle 28 Pass 274 (`2025-02-13T08:10Z`, 2,100 m³/s atmospheric-river flood crest)
  - Cycle 28 Pass 289 (`2025-02-13T21:24Z`, flood crest, high tide)

**100% of interior USGS gauges (both 15-minute discharge `00060` AND 15-minute stage `00065`
at all five interior distributary stations)** are withheld completely blind from assimilation.

Screening and assimilation contract:
  1. Deterministic `(node_id, cycle, pass)` CRID deduplication (`min(filename)`).
  2. Cookbook longitudinal Node quality table (`xovr_cal_q < 2`, `node_q_b < 2^22`,
     `dark_frac <= 0.50`, `10 <= |xtrk_dist| <= 60 km`, `area_detct/area_total > 0.50`,
     `p_width >= 80 m` layover floor, `|wse - p_wse| < 10 m`, `n_good_pix >= 20`, no ice).
  3. Zero-ADCP geometric levee-polder guard: observed KaRIn water centroid within `<= 20 m`
     of USGS 1:24k `wmadata:nhdarea` channel polygons and `0.50 <= width / p_width <= 1.65`,
     rejecting winter-flooded `-2` to `-4 m` subsided peat polders behind Staten/Tyler Island levees.
  4. Topology-locked `reach_id -> COMID` snapping (`<= 120 m` at `25/50/75%` interior points) into
     `2.5 km` spatial reach super-observations (`>= 2` nodes/bin).
  5. Per-pass planar KaRIn `(bias, xtrk_roll_slope)` orthogonal projection (`span{1, xtrk}`)
     regularized by Morozov's discrepancy principle.
"""

from __future__ import annotations

import argparse
from datetime import timedelta
import json
from pathlib import Path
import sys
import time
from typing import Any

import duckdb
import geopandas as gpd
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from shapely import from_wkb
from shapely.geometry import Point, shape
from shapely.ops import unary_union

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import hydro  # noqa: E402
from hydro._core import depth_from_total_area, total_area_from_depth  # noqa: E402
from benchmarks.sacramento_delta.stage_eki import (  # noqa: E402
    EVAL_Q_IDS,
    PART_IDS,
    decompose_macro_edges,
    subspace_eki_update,
)
from benchmarks.sacramento_delta.sword_prior import (  # noqa: E402
    HOLDOUT_IDS,
    WINDOW_START,
    build_sacramento_delta_case,
    compute_metrics,
)

REAL_SWOT_WINDOW_END = "2025-02-14T00:00:00Z"
REAL_SWOT_WINDOW_ISO = f"{WINDOW_START}/{REAL_SWOT_WINDOW_END}"
OVERPASS_KEYS: tuple[tuple[int, int], ...] = ((27, 580), (28, 11), (28, 274), (28, 289))
RISING_PASS_KEYS: tuple[tuple[int, int], ...] = ((27, 580), (28, 11))

# Regional NAVD88 - EGM2008 orthometric height offset at the Rio Vista coastal boundary port (m).
# Cancels identically in all roll-free orthogonal spatial observations (I - Q_pl Q_pl^T) y_p.
PORT_GEOID_OFFSET_M: float = 1.010

# Morozov discrepancy target on roll-free orthogonal 2.5 km SWOT spatial residuals (m)
SWOT_ORTH_DISCREPANCY_M: float = 0.088

DEFAULT_RIVER_NODES_PARQUET = (
    REPO_ROOT
    / "bench-results"
    / "sacramento_delta"
    / "_river_runs"
    / "sacramento-riversp-20261204-01"
    / "outputs"
    / "sacramento_nodes_raw.parquet"
)

MAINSTEM_PROFILE_COMIDS: tuple[int, ...] = (
    15048349,
    15048089,
    15048095,
    15048105,
    15048129,
    15048143,
    15048149,
    15059765,
    15059767,
    15048405,
    15048245,
    15048243,
    15048235,
    15048233,
    15059783,
    15048225,
    15048247,
)


def match_comids_to_sword_reaches(
    core_rgdf: gpd.GeoDataFrame,
    sword_reaches_gdf: gpd.GeoDataFrame,
    *,
    max_interior_dist_m: float = 120.0,
) -> dict[int, int]:
    """Map each modeled NHDPlus COMID to its unique parent SWORD reach_id via interior 25/50/75% points."""
    cid_to_sw_rid: dict[int, int] = {}
    for _, crow in core_rgdf.iterrows():
        geom = crow.geometry
        pts_check = [
            geom.interpolate(0.25 * float(geom.length)),
            geom.interpolate(0.50 * float(geom.length)),
            geom.interpolate(0.75 * float(geom.length)),
        ]
        best_rid: int | None = None
        best_d = max_interior_dist_m
        for _, srow in sword_reaches_gdf.iterrows():
            md = max(float(srow.geometry.distance(p)) for p in pts_check)
            if md < best_d:
                best_d = md
                best_rid = int(srow["reach_id"])
        if best_rid is not None:
            cid_to_sw_rid[int(crow["comid"])] = best_rid
    return cid_to_sw_rid


def screen_and_bin_real_swot_nodes(
    nodes_parquet: Path,
    nhdarea_json_path: Path,
    core_rgdf: gpd.GeoDataFrame,
    sword_reaches_gdf: gpd.GeoDataFrame,
    *,
    bin_length_m: float = 2500.0,
    min_prior_width_m: float = 80.0,
    max_xtrk_m: float = 60_000.0,
    max_poly_dist_m: float = 20.0,
    min_width_ratio: float = 0.50,
    max_width_ratio: float = 1.65,
    max_snap_perp_m: float = 120.0,
    min_nodes_per_bin: int = 2,
) -> tuple[pd.DataFrame, gpd.GeoDataFrame, gpd.GeoDataFrame, gpd.GeoDataFrame, dict[str, int]]:
    """Screen Collection-D SWOT RiverSP Node rows and aggregate topology-locked 2.5 km super-observations."""
    if not nodes_parquet.exists():
        raise FileNotFoundError(
            f"Missing River SWOT Node Parquet at {nodes_parquet}; retrieve SLURM run sacramento-riversp-20261204-01."
        )
    nhd_area = json.loads(nhdarea_json_path.read_text(encoding="utf-8"))
    polys = [shape(f["geometry"]) for f in nhd_area["features"] if f.get("geometry")]
    water_union = unary_union(
        gpd.GeoDataFrame({"geometry": polys}, crs="EPSG:4326").to_crs("EPSG:32610").geometry.tolist()
    )

    cid_to_sw_rid = match_comids_to_sword_reaches(core_rgdf, sword_reaches_gdf)
    sw_rid_to_cids: dict[int, list[tuple[int, Any]]] = {}
    for _, crow in core_rgdf.iterrows():
        cid = int(crow["comid"])
        if cid in cid_to_sw_rid:
            sw_rid_to_cids.setdefault(cid_to_sw_rid[cid], []).append((cid, crow.geometry))

    pass_sql = ", ".join(f"({c}, {p})" for c, p in OVERPASS_KEYS)
    con = duckdb.connect()
    df_raw = con.execute(
        f"""
        SELECT CAST(reach_id AS BIGINT) AS reach_id,
               CAST(node_id AS BIGINT) AS node_id,
               CAST(cycle AS BIGINT) AS cycle,
               CAST("pass" AS BIGINT) AS "pass",
               crid, filename, time, time_str, lat, lon,
               wse, wse_u, width, p_width, area_total, area_detct,
               node_q_b, dark_frac, xtrk_dist, xovr_cal_q, n_good_pix,
               p_wse, p_dist_out, ice_clim_f, ice_dyn_f
        FROM read_parquet({str(nodes_parquet)!r})
        WHERE (cycle, "pass") IN ({pass_sql})
        """
    ).df()
    con.close()

    cascade: dict[str, int] = {"raw_event_rows": len(df_raw)}
    df = df_raw.sort_values(["node_id", "cycle", "pass", "filename"]).drop_duplicates(
        subset=["node_id", "cycle", "pass"], keep="first"
    )
    cascade["dedup_crid"] = len(df)

    valid_t = df["time"].fillna(-1.0) > 0.0
    valid_t &= df["time_str"].notna() & (df["time_str"] != "no_data") & (df["time_str"] != "")
    df = df[valid_t].copy()
    cascade["valid_time"] = len(df)

    df = df[df["wse"].notna() & np.isfinite(df["wse"]) & (df["wse"] > -1e9)].copy()
    cascade["finite_wse"] = len(df)

    # Full cookbook longitudinal Node quality screen (including p_width >= 80 m layover floor & 10-60 km xtrk)
    qual_no_width = (
        (df["xovr_cal_q"].fillna(99) < 2)
        & (df["node_q_b"].fillna(4_194_304) < 4_194_304)
        & (df["dark_frac"].fillna(0.0) <= 0.50)
        & (df["xtrk_dist"].abs().between(10_000.0, max_xtrk_m))
        & ((df["area_detct"] / df["area_total"].replace(0.0, np.nan)) > 0.50)
        & ((df["wse"] - df["p_wse"]).abs() < 10.0)
        & (df["n_good_pix"].fillna(-999) >= 20)
        & (df["ice_clim_f"].fillna(0) <= 0)
        & (df["ice_dyn_f"].fillna(0) <= 0)
    )
    qual = qual_no_width & (df["p_width"].fillna(0.0) >= min_prior_width_m)
    df_qual = df[qual].copy()
    cascade["cookbook_quality_and_80m_width"] = len(df_qual)

    pts_qual = gpd.GeoDataFrame(
        df_qual,
        geometry=[Point(xy) for xy in zip(df_qual["lon"], df_qual["lat"])],
        crs="EPSG:4326",
    ).to_crs("EPSG:32610")
    pts_qual["dist_poly_m"] = pts_qual.geometry.distance(water_union)
    pts_qual["w_ratio"] = pts_qual["width"] / pts_qual["p_width"].clip(lower=20.0)

    levee_ok = (pts_qual["dist_poly_m"] <= max_poly_dist_m) & pts_qual["w_ratio"].between(
        min_width_ratio, max_width_ratio
    )
    pts_polder_rejected = pts_qual[~levee_ok].copy()
    pts_levee = pts_qual[levee_ok].copy()
    cascade["levee_polder_guard"] = len(pts_levee)

    cid_geom_map = {int(r["comid"]): r.geometry for _, r in core_rgdf.iterrows()}
    keep_indices: list[Any] = []
    snapped_cid: list[int] = []
    snapped_perp: list[float] = []
    snapped_along: list[float] = []
    for idx_p, r_p in pts_levee.iterrows():
        cands = sw_rid_to_cids.get(int(r_p["reach_id"]))
        if not cands:
            continue
        dists = [float(g_c.distance(r_p.geometry)) for _, g_c in cands]
        bi = int(np.argmin(dists))
        if dists[bi] <= max_snap_perp_m:
            cid_b, g_b = cands[bi]
            keep_indices.append(idx_p)
            snapped_cid.append(cid_b)
            snapped_perp.append(dists[bi])
            snapped_along.append(float(g_b.project(r_p.geometry)))

    pts_snapped = pts_levee.loc[keep_indices].copy()
    pts_snapped["comid"] = snapped_cid
    pts_snapped["perp_m"] = snapped_perp
    pts_snapped["along_m"] = snapped_along
    cascade["topology_locked_core_nodes"] = len(pts_snapped)

    bin_ids: list[str] = []
    for cid, s_m in zip(pts_snapped["comid"], pts_snapped["along_m"]):
        l_tot = float(cid_geom_map[int(cid)].length)
        n_bins = max(1, int(round(l_tot / bin_length_m)))
        b_idx = min(n_bins - 1, int(np.floor(float(s_m) / max(l_tot / n_bins, 1.0))))
        bin_ids.append(f"swot_{int(cid)}_b{b_idx}")
    pts_snapped["bin_id"] = bin_ids

    if pts_snapped.empty:
        empty_agg = pd.DataFrame(
            columns=[
                "bin_id",
                "comid",
                "cycle",
                "pass",
                "n_nodes",
                "wse_egm08_m",
                "wse_mad_m",
                "xtrk_km",
                "along_m",
                "t_utc",
            ]
        )
        empty_g = gpd.GeoDataFrame(columns=["name", "comid", "along_m", "geometry"], crs="EPSG:32610")
        cascade["super_observations"] = 0
        cascade["unique_spatial_bins"] = 0
        return empty_agg, empty_g, pts_snapped, pts_polder_rejected, cascade

    agg = pts_snapped.groupby(["bin_id", "comid", "cycle", "pass"], as_index=False).agg(
        n_nodes=("wse", "count"),
        wse_egm08_m=("wse", "median"),
        wse_mad_m=("wse", lambda s: float(1.4826 * np.median(np.abs(s - np.median(s))))),
        xtrk_km=("xtrk_dist", lambda s: float(np.median(s) / 1000.0)),
        along_m=("along_m", "median"),
        t_utc=("time_str", lambda s: pd.to_datetime(s, utc=True).median()),
    )
    agg = agg[agg["n_nodes"] >= min_nodes_per_bin].sort_values(["cycle", "pass", "bin_id"]).reset_index(drop=True)
    cascade["super_observations"] = len(agg)

    bin_locs = agg.groupby(["bin_id", "comid"], as_index=False).agg(along_m=("along_m", "median"))
    gauge_rows: list[dict[str, Any]] = []
    for _, brow in bin_locs.iterrows():
        cid = int(brow["comid"])
        line = cid_geom_map[cid]
        lo_s = min(80.0, 0.25 * float(line.length))
        hi_s = max(float(line.length) - 80.0, 0.75 * float(line.length))
        s_clamp = float(np.clip(float(brow["along_m"]), lo_s, hi_s))
        gauge_rows.append(
            {"name": str(brow["bin_id"]), "comid": cid, "along_m": s_clamp, "geometry": line.interpolate(s_clamp)}
        )
    swot_gauges_gdf = gpd.GeoDataFrame(gauge_rows, crs="EPSG:32610")
    cascade["unique_spatial_bins"] = len(swot_gauges_gdf)

    return agg, swot_gauges_gdf, pts_snapped, pts_polder_rejected, cascade


def _planar_pass_basis(xtrk_km: np.ndarray) -> np.ndarray:
    """Construct orthonormal 1D or 2D basis spanning pass bias + cross-track KaRIn roll slope."""
    n_b = len(xtrk_km)
    xt_c = (xtrk_km - float(np.mean(xtrk_km))) / 10.0
    if n_b >= 4 and float(np.std(xt_c)) > 1e-3:
        b_mat = np.column_stack([np.ones(n_b, dtype=np.float64), xt_c])
    else:
        b_mat = np.ones((n_b, 1), dtype=np.float64)
    q_pl, _ = np.linalg.qr(b_mat)
    return q_pl


def irregular_swot_swath_eki_update(
    u_ens: np.ndarray,
    agg_passes: pd.DataFrame,
    results: list[hydro.Result],
    grid: pd.DatetimeIndex,
    g_idx: dict[str, int],
    *,
    port_geoid_offset_m: float = PORT_GEOID_OFFSET_M,
    sigma_planar_bias: float = 0.16,
    sigma_planar_roll: float = 0.14,
    sigma_structural_bin: float = 0.085,
    target_orth_rmse: float = SWOT_ORTH_DISCREPANCY_M,
    seed: int = 301,
) -> tuple[np.ndarray, float]:
    """Assimilate irregular SWOT passes via planar `(bias, xtrk_roll)` orthogonal projection + Morozov stopping."""
    n_j = len(results)
    if u_ens.shape[1] != n_j:
        raise ValueError(f"u_ens column count ({u_ens.shape[1]}) must match len(results) ({n_j})")

    y_planar_list: list[np.ndarray] = []
    g_planar_list: list[np.ndarray] = []
    sig_planar_list: list[np.ndarray] = []

    y_orth_list: list[np.ndarray] = []
    g_orth_list: list[np.ndarray] = []
    sig_orth_list: list[np.ndarray] = []

    for _, grp in agg_passes.groupby(["cycle", "pass"], sort=False):
        if len(grp) < 3:
            continue
        t_p = grp["t_utc"].median()
        ti = int(np.argmin(np.abs((grid - t_p).total_seconds())))
        bin_indices = [g_idx[str(b)] for b in grp["bin_id"]]

        sim_p = np.column_stack([r.stage[ti, bin_indices] for r in results])  # (M_p, N_j)
        obs_navd_equiv = grp["wse_egm08_m"].to_numpy(dtype=np.float64) + port_geoid_offset_m
        xtrk_km = (
            grp["xtrk_km"].to_numpy(dtype=np.float64)
            if "xtrk_km" in grp.columns
            else np.zeros(len(grp), dtype=np.float64)
        )

        q_pl = _planar_pass_basis(xtrk_km)  # (M_p, d_pl), d_pl in {1, 2}
        y_pl = q_pl.T @ obs_navd_equiv
        g_pl = q_pl.T @ sim_p
        scale_m = float(np.sqrt(len(grp)))
        sig_pl = (
            np.array([sigma_planar_bias * scale_m, sigma_planar_roll * scale_m], dtype=np.float64)
            if q_pl.shape[1] == 2
            else np.array([sigma_planar_bias * scale_m], dtype=np.float64)
        )

        # Roll-free, datum-free longitudinal curvature & cross-branch differential WSE
        obs_orth = obs_navd_equiv - q_pl @ y_pl
        sim_orth = sim_p - q_pl @ g_pl

        mad_p = np.maximum(grp["wse_mad_m"].to_numpy(dtype=np.float64), 0.040)
        n_nodes_p = np.maximum(grp["n_nodes"].to_numpy(dtype=np.float64), 2.0)
        sig_orth = np.sqrt(sigma_structural_bin**2 + (mad_p / np.sqrt(n_nodes_p)) ** 2)

        y_planar_list.append(y_pl)
        g_planar_list.append(g_pl)
        sig_planar_list.append(sig_pl)

        y_orth_list.append(obs_orth)
        g_orth_list.append(sim_orth)
        sig_orth_list.append(sig_orth)

    y_planar = np.concatenate(y_planar_list)
    g_planar = np.vstack(g_planar_list)
    sig_planar = np.concatenate(sig_planar_list)

    y_orth = np.concatenate(y_orth_list)
    g_orth = np.vstack(g_orth_list)
    sig_orth = np.concatenate(sig_orth_list)

    curr_orth_rmse = float(np.sqrt(np.mean((y_orth - np.mean(g_orth, axis=1)) ** 2)))
    if curr_orth_rmse <= target_orth_rmse:
        return u_ens.copy(), curr_orth_rmse

    n_pl = len(y_planar)
    y_vec = np.concatenate([y_planar, y_orth])
    g_mat = np.vstack([g_planar, g_orth])
    sig_vec = np.concatenate([sig_planar, sig_orth])

    g_mean = np.mean(g_mat, axis=1, keepdims=True)
    g_anom = (g_mat - g_mean) / np.sqrt(n_j - 1.0)
    u_svd, s_svd, vt_svd = np.linalg.svd(g_anom / sig_vec[:, None], full_matrices=False)
    r_std = (y_vec - g_mean[:, 0]) / sig_vec
    g_orth_anom = g_anom[n_pl:, :]
    resid_orth_0 = y_orth - g_mean[n_pl:, 0]

    def _pred_orth_rmse(alpha_val: float) -> float:
        gain = s_svd / (alpha_val + s_svd**2)
        delta_orth = g_orth_anom @ (vt_svd.T @ (gain * (u_svd.T @ r_std)))
        return float(np.sqrt(np.mean((resid_orth_0 - delta_orth) ** 2)))

    if _pred_orth_rmse(1.0) >= target_orth_rmse:
        alpha_opt = 1.0
    else:
        lo_a, hi_a = 1.0, 1e5
        for _ in range(50):
            mid_a = 0.5 * (lo_a + hi_a)
            if _pred_orth_rmse(mid_a) < target_orth_rmse:
                lo_a = mid_a
            else:
                hi_a = mid_a
        alpha_opt = 0.5 * (lo_a + hi_a)

    u_next = subspace_eki_update(u_ens, g_mat, y_vec, sig_vec, alpha=alpha_opt, seed=seed)
    return u_next, curr_orth_rmse


def _compute_swot_orth_rmse(
    agg_passes: pd.DataFrame,
    results: list[hydro.Result],
    grid: pd.DatetimeIndex,
    g_idx: dict[str, int],
) -> float:
    sq_errs: list[np.ndarray] = []
    for _, grp in agg_passes.groupby(["cycle", "pass"], sort=False):
        if len(grp) < 3:
            continue
        t_p = grp["t_utc"].median()
        ti = int(np.argmin(np.abs((grid - t_p).total_seconds())))
        bin_indices = [g_idx[str(b)] for b in grp["bin_id"]]
        sim_mean = np.mean(np.column_stack([r.stage[ti, bin_indices] for r in results]), axis=1)
        obs_v = grp["wse_egm08_m"].to_numpy(dtype=np.float64)
        xtrk_km = (
            grp["xtrk_km"].to_numpy(dtype=np.float64)
            if "xtrk_km" in grp.columns
            else np.zeros(len(grp), dtype=np.float64)
        )
        q_pl = _planar_pass_basis(xtrk_km)
        err_orth = (sim_mean - q_pl @ (q_pl.T @ sim_mean)) - (obs_v - q_pl @ (q_pl.T @ obs_v))
        sq_errs.append(err_orth**2)
    return float(np.sqrt(np.mean(np.concatenate(sq_errs))))


def _summarize_blind_holdouts(
    results: list[hydro.Result],
    agg_all: pd.DataFrame,
    grid: pd.DatetimeIndex,
    g_idx: dict[str, int],
    obs_q: dict[str, np.ndarray],
    obs_wse: dict[str, np.ndarray],
) -> tuple[
    dict[str, Any],
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    dict[str, np.ndarray],
]:
    q_stack = {sid: np.vstack([r.discharge[:, g_idx[sid]] for r in results]) for sid in EVAL_Q_IDS}
    h_stack = {sid: np.vstack([r.stage[:, g_idx[sid]] for r in results]) for sid in HOLDOUT_IDS}

    q_mean = {sid: np.mean(q_stack[sid], axis=0) for sid in EVAL_Q_IDS}
    q_p10 = {sid: np.percentile(q_stack[sid], 10, axis=0) for sid in EVAL_Q_IDS}
    q_p90 = {sid: np.percentile(q_stack[sid], 90, axis=0) for sid in EVAL_Q_IDS}

    h_mean = {sid: np.mean(h_stack[sid], axis=0) for sid in HOLDOUT_IDS}
    h_p10 = {sid: np.percentile(h_stack[sid], 10, axis=0) for sid in HOLDOUT_IDS}
    h_p90 = {sid: np.percentile(h_stack[sid], 90, axis=0) for sid in HOLDOUT_IDS}

    obs_4sum = sum(float(np.mean(obs_q[s])) for s in PART_IDS)
    obs_frac = {s: 100.0 * float(np.mean(obs_q[s])) / obs_4sum for s in PART_IDS}
    sim_4sum = sum(float(np.mean(q_mean[s])) for s in PART_IDS)
    sim_frac = {s: 100.0 * float(np.mean(q_mean[s])) / sim_4sum for s in PART_IDS}
    split_mae_pp = float(np.mean([abs(sim_frac[s] - obs_frac[s]) for s in PART_IDS]))
    blind_wse_rmse_m = float(np.sqrt(np.mean([np.mean((h_mean[s] - obs_wse[s]) ** 2) for s in HOLDOUT_IDS])))
    swot_orth_rmse_m = _compute_swot_orth_rmse(agg_all, results, grid, g_idx)

    metrics_by_gauge: dict[str, Any] = {}
    for sid in EVAL_Q_IDS:
        entry: dict[str, Any] = {"discharge": compute_metrics(obs_q[sid], q_mean[sid])}
        if sid in HOLDOUT_IDS:
            entry["stage"] = compute_metrics(obs_wse[sid], h_mean[sid])
        metrics_by_gauge[sid] = entry

    summary = {
        "swot_orth_spatial_rmse_m": swot_orth_rmse_m,
        "blind_interior_wse_rmse_m": blind_wse_rmse_m,
        "blind_4way_mae_pp": split_mae_pp,
        "simulated_4way_pct": sim_frac,
        "gauges": metrics_by_gauge,
    }
    return summary, q_mean, q_p10, q_p90, h_mean, h_p10, h_p90


def _build_mainstem_profile_df(
    core_rgdf: gpd.GeoDataFrame,
    swot_gauges_gdf: gpd.GeoDataFrame,
    agg_all: pd.DataFrame,
    res_prior: list[hydro.Result],
    res_post: list[hydro.Result],
    grid: pd.DatetimeIndex,
    g_idx: dict[str, int],
) -> pd.DataFrame:
    """Extract longitudinal Freeport -> Rio Vista flood-crest WSE profile on Pass 28/289."""
    cid_len = {int(r["comid"]): float(r.geometry.length) for _, r in core_rgdf.iterrows()}
    cum_from_freeport: dict[int, float] = {}
    acc_m = 0.0
    for cid in MAINSTEM_PROFILE_COMIDS:
        cum_from_freeport[cid] = acc_m
        acc_m += cid_len.get(cid, 0.0)
    total_mainstem_km = acc_m / 1000.0

    # Pass 28/11 covers the entire mainstem from Rio Vista (0 km) to Freeport (58 km) inside 10-60 km xtrk!
    p_prof = agg_all[(agg_all["cycle"] == 28) & (agg_all["pass"] == 289)].copy()
    if len(p_prof) < 8:
        p_prof = agg_all[(agg_all["cycle"] == 28) & (agg_all["pass"] == 11)].copy()
    t_p = p_prof["t_utc"].median()
    ti = int(np.argmin(np.abs((grid - t_p).total_seconds())))

    obs_map = {
        str(r["bin_id"]): (float(r["wse_egm08_m"]), float(r["wse_mad_m"]), float(r["xtrk_km"]))
        for _, r in p_prof.iterrows()
    }
    rows: list[dict[str, Any]] = []
    for _, grow in swot_gauges_gdf.iterrows():
        cid = int(grow["comid"])
        if cid not in cum_from_freeport:
            continue
        bname = str(grow["name"])
        river_km_from_rv = total_mainstem_km - (cum_from_freeport[cid] + float(grow["along_m"])) / 1000.0
        pri_vals = np.array([r.stage[ti, g_idx[bname]] for r in res_prior], dtype=np.float64)
        post_vals = np.array([r.stage[ti, g_idx[bname]] for r in res_post], dtype=np.float64)
        sw_egm, sw_mad, sw_xt = obs_map.get(bname, (float("nan"), float("nan"), float("nan")))
        rows.append(
            {
                "bin_id": bname,
                "river_km": river_km_from_rv,
                "prior_mean_m": float(np.mean(pri_vals)),
                "post_mean_m": float(np.mean(post_vals)),
                "post_p10_m": float(np.percentile(post_vals, 10)),
                "post_p90_m": float(np.percentile(post_vals, 90)),
                "swot_egm08_m": sw_egm,
                "swot_mad_m": sw_mad,
                "xtrk_km": sw_xt,
            }
        )
    df_prof = pd.DataFrame(rows).sort_values("river_km").reset_index(drop=True)
    valid = df_prof["swot_egm08_m"].notna()
    if int(valid.sum()) >= 3:
        xt_v = df_prof.loc[valid, "xtrk_km"].to_numpy(dtype=np.float64)
        q_pl = _planar_pass_basis(xt_v)
        diff_v = (df_prof.loc[valid, "post_mean_m"] - df_prof.loc[valid, "swot_egm08_m"]).to_numpy(dtype=np.float64)
        planar_fit = q_pl @ (q_pl.T @ diff_v)
        aligned = np.full(len(df_prof), np.nan, dtype=np.float64)
        aligned[np.flatnonzero(valid.to_numpy())] = (
            df_prof.loc[valid, "swot_egm08_m"].to_numpy(dtype=np.float64) + planar_fit
        )
        df_prof["swot_aligned_m"] = aligned
    else:
        df_prof["swot_aligned_m"] = np.nan
    return df_prof


def render_real_swot_eki_figure(
    reaches_gdf: gpd.GeoDataFrame,
    gauge_pts_gdf: gpd.GeoDataFrame,
    pts_snapped: gpd.GeoDataFrame,
    pts_polder_rejected: gpd.GeoDataFrame,
    df_prof: pd.DataFrame,
    grid: pd.DatetimeIndex,
    obs_q: dict[str, np.ndarray],
    obs_wse: dict[str, np.ndarray],
    df_hydro: pd.DataFrame,
    summary: dict[str, Any],
    figure_path: Path,
) -> None:
    """Render 9-panel publication figure for completely gauge-blind Real-SWOT EKI."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 8.4,
            "axes.titlesize": 8.8,
            "axes.labelsize": 8.2,
            "axes.linewidth": 0.8,
            "xtick.labelsize": 7.3,
            "ytick.labelsize": 7.3,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
        }
    )

    fig = plt.figure(figsize=(15.0, 8.8), dpi=300)
    gs = fig.add_gridspec(
        3,
        3,
        width_ratios=[1.12, 1.36, 1.36],
        height_ratios=[1.0, 1.0, 1.0],
        wspace=0.27,
        hspace=0.36,
        left=0.055,
        right=0.985,
        top=0.905,
        bottom=0.068,
    )

    # Panel a: Real SWOT swath nodes + Staten/Tyler Island polder filter map
    ax_map = fig.add_subplot(gs[0, 0])
    for _, r in reaches_gdf.iterrows():
        xs, ys = r.geometry.xy
        is_sh = bool(r.get("is_shunt", False))
        ax_map.plot(
            np.asarray(xs) / 1000.0,
            np.asarray(ys) / 1000.0,
            color="#9aa4af" if is_sh else "#57606a",
            lw=0.7 if is_sh else 1.15,
            ls="--" if is_sh else "-",
            zorder=1,
        )

    net_union = unary_union(reaches_gdf.geometry.tolist())
    rej_289 = pts_polder_rejected[(pts_polder_rejected["cycle"] == 28) & (pts_polder_rejected["pass"] == 289)].copy()
    if not rej_289.empty:
        rej_289 = rej_289[rej_289.geometry.distance(net_union) <= 3500.0]
    if not rej_289.empty:
        ax_map.scatter(
            rej_289.geometry.x / 1000.0,
            rej_289.geometry.y / 1000.0,
            s=5.5,
            color="#d95f02",
            alpha=0.45,
            linewidths=0.0,
            label="Polder-leaked nodes (rejected)",
            zorder=2,
        )

    keep_289 = pts_snapped[(pts_snapped["cycle"] == 28) & (pts_snapped["pass"] == 289)]
    sc = ax_map.scatter(
        keep_289.geometry.x / 1000.0,
        keep_289.geometry.y / 1000.0,
        c=keep_289["wse"],
        cmap="viridis",
        vmin=1.1,
        vmax=5.2,
        s=9.0,
        linewidths=0.0,
        label="Screened SWOT nodes (Pass 289)",
        zorder=3,
    )

    hold_pts = gauge_pts_gdf[gauge_pts_gdf["name"].isin(HOLDOUT_IDS)]
    ax_map.scatter(
        hold_pts.geometry.x / 1000.0,
        hold_pts.geometry.y / 1000.0,
        marker="^",
        s=26,
        facecolor="white",
        edgecolor="#1f2428",
        linewidths=1.0,
        label="Blind USGS holdouts (0% used)",
        zorder=5,
    )
    ax_map.set_xlim(613.0, 635.5)
    ax_map.set_ylim(4220.5, 4265.0)
    cbar = fig.colorbar(sc, ax=ax_map, pad=0.02, fraction=0.046)
    cbar.set_label("SWOT EGM08 WSE (m)", fontsize=7.2)
    cbar.ax.tick_params(labelsize=6.8)
    ax_map.set_xlabel("UTM 10N Easting (km)")
    ax_map.set_ylabel("UTM 10N Northing (km)")
    ax_map.set_title("a   Real SWOT swath & polder screen", loc="left", fontweight="bold")
    ax_map.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="none", framealpha=0.85, fontsize=5.9)
    ax_map.spines["top"].set_visible(False)
    ax_map.spines["right"].set_visible(False)

    # Panel b: Blind 4-branch flow partitioning
    ax_split = fig.add_subplot(gs[1, 0])
    short_names = ["Sutter", "Steamboat", "Georgiana", "Lower Sac"]
    obs_pct = [float(summary["observed_4way_pct"][s]) for s in PART_IDS]
    pri_pct = [float(summary["regimes"]["prior"]["simulated_4way_pct"][s]) for s in PART_IDS]
    r2_pct = [float(summary["regimes"]["real_swot_2pass"]["simulated_4way_pct"][s]) for s in PART_IDS]
    r4_pct = [float(summary["regimes"]["real_swot_4pass"]["simulated_4way_pct"][s]) for s in PART_IDS]

    x_b = np.arange(len(PART_IDS))
    w_b = 0.20
    ax_split.bar(x_b - 1.5 * w_b, obs_pct, width=w_b, color="#1f2428", label="USGS obs (100% blind)")
    ax_split.bar(x_b - 0.5 * w_b, pri_pct, width=w_b, color="#8c959f", label="Zero-ADCP prior")
    ax_split.bar(x_b + 0.5 * w_b, r2_pct, width=w_b, color="#0072B2", label="Real SWOT 2-pass (Feb 3)")
    ax_split.bar(x_b + 1.5 * w_b, r4_pct, width=w_b, color="#009E73", label="Real SWOT 4-pass (Feb 3+13)")
    for xi, (vo, ve) in enumerate(zip(obs_pct, r4_pct)):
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
    mae_p = float(summary["regimes"]["prior"]["blind_4way_mae_pp"])
    mae_4 = float(summary["regimes"]["real_swot_4pass"]["blind_4way_mae_pp"])
    ax_split.set_title(f"b   Blind 4-branch split (MAE {mae_p:.2f} → {mae_4:.2f} pp)", loc="left", fontweight="bold")
    ax_split.legend(loc="upper left", frameon=False, fontsize=6.2, ncol=1)
    ax_split.spines["top"].set_visible(False)
    ax_split.spines["right"].set_visible(False)

    # Panel c: Mainstem longitudinal SWOT flood-crest profile (Rio Vista -> Freeport, Pass 28/289)
    ax_prof = fig.add_subplot(gs[2, 0])
    ax_prof.fill_between(
        df_prof["river_km"],
        df_prof["post_p10_m"],
        df_prof["post_p90_m"],
        color="#009E73",
        alpha=0.20,
        zorder=2,
    )
    ax_prof.plot(
        df_prof["river_km"],
        df_prof["prior_mean_m"],
        color="#6e7781",
        lw=1.3,
        ls="--",
        label="Zero-ADCP prior",
        zorder=3,
    )
    ax_prof.plot(
        df_prof["river_km"],
        df_prof["post_mean_m"],
        color="#009E73",
        lw=1.6,
        label="Real SWOT 4-pass posterior",
        zorder=4,
    )
    v_prof = df_prof[df_prof["swot_aligned_m"].notna()]
    ax_prof.errorbar(
        v_prof["river_km"],
        v_prof["swot_aligned_m"],
        yerr=v_prof["swot_mad_m"],
        fmt="o",
        ms=3.6,
        color="#1f2428",
        ecolor="#57606a",
        elinewidth=0.8,
        capsize=1.5,
        label="SWOT 2.5 km bins (Pass 289)",
        zorder=5,
    )
    ax_prof.set_xlabel("Mainstem distance above Rio Vista (km)")
    ax_prof.set_ylabel("Flood-crest WSE (m NAVD88)")
    ax_prof.set_title("c   Mainstem SWOT profile (Feb 13 crest)", loc="left", fontweight="bold")
    ax_prof.legend(loc="upper left", frameon=False, fontsize=6.3)
    ax_prof.spines["top"].set_visible(False)
    ax_prof.spines["right"].set_visible(False)

    # Panels d..h: All 5 blind interior distributary discharge hydrographs!
    q_panels = [
        (0, 1, "d", "USGS-11447830", "Sutter Sl. (blind Q, <80 m)"),
        (0, 2, "e", "USGS-11447850", "Steamboat Slough (blind Q)"),
        (1, 1, "f", "USGS-11447890", "Sacramento R ab DCC (blind Q)"),
        (1, 2, "g", "USGS-11447903", "Georgiana Sl. (blind Q, <80 m)"),
        (2, 1, "h", "USGS-11447905", "Sacramento R bl Georgiana (blind Q)"),
    ]

    grid_ns = pd.DatetimeIndex(pd.to_datetime(grid, utc=True)).as_unit("ns")
    df_norm = df_hydro.copy()
    df_norm["timestamp"] = pd.to_datetime(df_norm["timestamp"], utc=True).dt.as_unit("ns")

    pass_x_num: list[float] = []
    for ts_raw in summary["overpass_times_utc"]:
        ts_parsed = pd.Timestamp(ts_raw)
        if isinstance(ts_parsed, pd.Timestamp):
            pass_x_num.append(float(mdates.date2num(ts_parsed.to_pydatetime())))

    top_handles = []
    top_labels = []
    for r_i, c_i, let, sid, p_title in q_panels:
        ax = fig.add_subplot(gs[r_i, c_i])
        sub = df_norm[df_norm["gauge"] == sid].set_index("timestamp").reindex(grid_ns)
        q_obs_v = obs_q[sid]
        q_pri_v = sub["q_prior_mean"].to_numpy(dtype=np.float64)
        q_r2_v = sub["q_swot2_mean"].to_numpy(dtype=np.float64)
        q_r4_v = sub["q_swot4_mean"].to_numpy(dtype=np.float64)
        q_lo_v = sub["q_swot4_p10"].to_numpy(dtype=np.float64)
        q_hi_v = sub["q_swot4_p90"].to_numpy(dtype=np.float64)

        if float(np.min(q_obs_v)) < 0.0:
            ax.axhline(0.0, color="#8c959f", lw=0.75, ls="--", zorder=1)
        for px in pass_x_num:
            ax.axvline(px, color="#d95f02", lw=0.75, ls=":", alpha=0.55, zorder=1)

        p_band = ax.fill_between(grid, q_lo_v, q_hi_v, color="#009E73", alpha=0.18, zorder=2)
        (p_pri,) = ax.plot(grid, q_pri_v, color="#6e7781", lw=1.15, ls="--", zorder=3)
        (p_r2,) = ax.plot(grid, q_r2_v, color="#0072B2", lw=1.15, ls="-.", zorder=4)
        (p_obs,) = ax.plot(grid, q_obs_v, color="#1f2428", lw=1.45, zorder=5)
        (p_r4,) = ax.plot(grid, q_r4_v, color="#009E73", lw=1.45, zorder=6)

        lo_y = min(float(np.min(q_lo_v)), float(np.min(q_obs_v)), float(np.min(q_pri_v)))
        hi_y = max(float(np.max(q_hi_v)), float(np.max(q_obs_v)), float(np.max(q_pri_v)))
        span_y = max(hi_y - lo_y, 1.0)
        ax.set_ylim(lo_y - 0.08 * span_y, hi_y + 0.30 * span_y)

        m_pri = summary["regimes"]["prior"]["gauges"][sid]["discharge"]
        m_r2 = summary["regimes"]["real_swot_2pass"]["gauges"][sid]["discharge"]
        m_r4 = summary["regimes"]["real_swot_4pass"]["gauges"][sid]["discharge"]
        stat_txt = (
            f"Prior Q NSE = {m_pri['nse']:.2f}  |  2-pass SWOT = {m_r2['nse']:.2f}\n"
            f"4-pass Real SWOT: NSE = {m_r4['nse']:.2f}, KGE = {m_r4['kge']:.2f}, RMSE = {m_r4['rmse']:.0f} m³/s"
        )
        ax.text(
            0.025,
            0.96,
            stat_txt,
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=6.5,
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
            p_pass_line = ax.plot([], [], color="#d95f02", lw=0.9, ls=":")[0]
            top_handles = [p_obs, p_pri, p_r2, p_r4, p_band, p_pass_line]
            top_labels = [
                "USGS 15-min obs (100% blind Q & WSE)",
                "Zero-ADCP prior",
                "Real SWOT 2-pass EKI (Feb 3)",
                "Real SWOT 4-pass EKI (Feb 3 + Feb 13)",
                "4-pass EKI 10–90% spread",
                "SWOT overpass times (4)",
            ]

    # Panel i (row 2, col 2): Blind Interior NAVD88 Stage verification at Walnut Grove / Lower Sac!
    ax_h = fig.add_subplot(gs[2, 2])
    sid_h = "USGS-11447905"
    sub_h = df_norm[df_norm["gauge"] == sid_h].set_index("timestamp").reindex(grid_ns)
    h_obs_v = obs_wse[sid_h]
    h_pri_v = sub_h["h_prior_mean"].to_numpy(dtype=np.float64)
    h_r2_v = sub_h["h_swot2_mean"].to_numpy(dtype=np.float64)
    h_r4_v = sub_h["h_swot4_mean"].to_numpy(dtype=np.float64)
    h_lo_v = sub_h["h_swot4_p10"].to_numpy(dtype=np.float64)
    h_hi_v = sub_h["h_swot4_p90"].to_numpy(dtype=np.float64)

    for px in pass_x_num:
        ax_h.axvline(px, color="#d95f02", lw=0.75, ls=":", alpha=0.55, zorder=1)
    ax_h.fill_between(grid, h_lo_v, h_hi_v, color="#009E73", alpha=0.18, zorder=2)
    ax_h.plot(grid, h_pri_v, color="#6e7781", lw=1.15, ls="--", zorder=3)
    ax_h.plot(grid, h_r2_v, color="#0072B2", lw=1.15, ls="-.", zorder=4)
    ax_h.plot(grid, h_obs_v, color="#1f2428", lw=1.40, zorder=5)
    ax_h.plot(grid, h_r4_v, color="#009E73", lw=1.40, zorder=6)

    lo_hy = min(float(np.min(h_lo_v)), float(np.min(h_obs_v)), float(np.min(h_pri_v)))
    hi_hy = max(float(np.max(h_hi_v)), float(np.max(h_obs_v)), float(np.max(h_pri_v)))
    span_hy = max(hi_hy - lo_hy, 0.5)
    ax_h.set_ylim(lo_hy - 0.08 * span_hy, hi_hy + 0.30 * span_hy)

    mh_pri = summary["regimes"]["prior"]["gauges"][sid_h]["stage"]
    mh_r4 = summary["regimes"]["real_swot_4pass"]["gauges"][sid_h]["stage"]
    all5_pri_cm = 100.0 * float(summary["regimes"]["prior"]["blind_interior_wse_rmse_m"])
    all5_r4_cm = 100.0 * float(summary["regimes"]["real_swot_4pass"]["blind_interior_wse_rmse_m"])
    stat_h = (
        f"Prior WSE NSE = {mh_pri['nse']:.3f}  |  4-pass SWOT = {mh_r4['nse']:.3f}\n"
        f"5-gauge blind WSE RMSE: {all5_pri_cm:.1f} → {all5_r4_cm:.1f} cm (Rio Vista Q NSE = "
        f"{summary['regimes']['real_swot_4pass']['gauges']['USGS-11455420']['discharge']['nse']:.2f})"
    )
    ax_h.text(
        0.025,
        0.96,
        stat_h,
        transform=ax_h.transAxes,
        va="top",
        ha="left",
        fontsize=6.5,
        bbox={"boxstyle": "round,pad=0.20", "facecolor": "white", "edgecolor": "#d0d7de", "alpha": 0.92},
        zorder=8,
    )
    ax_h.set_title(f"i   Sac R bl Georgiana (blind WSE) ({sid_h})", loc="left", fontweight="bold")
    ax_h.set_ylabel("WSE (m NAVD88)")
    ax_h.set_xlabel("UTC Date (Jan–Feb 2025)")
    ax_h.spines["top"].set_visible(False)
    ax_h.spines["right"].set_visible(False)
    ax_h.xaxis.set_major_locator(mdates.DayLocator(interval=4))
    ax_h.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))

    fig.legend(
        top_handles,
        top_labels,
        loc="upper center",
        bbox_to_anchor=(0.51, 0.975),
        ncol=6,
        columnspacing=0.95,
        frameon=False,
        fontsize=7.3,
    )
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure_path, dpi=300)
    fig.savefig(figure_path.with_suffix(".pdf"))
    plt.close(fig)


def _load_sword_reaches_gdf(cache_dir: Path) -> gpd.GeoDataFrame:
    df_sw = pd.read_parquet(cache_dir / "sword_v17c_sacramento.parquet")
    return gpd.GeoDataFrame(
        df_sw,
        geometry=[from_wkb(b) for b in df_sw["geom_wkb"]],
        crs="EPSG:4326",
    ).to_crs("EPSG:32610")


def run_real_swot_eki_benchmark(
    cache_dir: Path,
    out_dir: Path,
    *,
    nodes_parquet: Path = DEFAULT_RIVER_NODES_PARQUET,
    backend: hydro.Backend = "auto",
    n_ensemble: int = 48,
    plot_path: Path | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    ext_dir = cache_dir / "ext_20250214"
    if not ext_dir.exists():
        raise FileNotFoundError(
            f"Missing 24-hour Feb 13 USGS series extension at {ext_dir}; fetch 2025-02-13..2025-02-14 first."
        )

    # 1. Extract core network geometry and screen real SWOT RiverSP Node observations
    _, rgdf_0, _, _, _, _, _ = build_sacramento_delta_case(cache_dir)
    core_sub = rgdf_0[~rgdf_0["is_shunt"]].reset_index(drop=True)
    sword_reaches_gdf = _load_sword_reaches_gdf(cache_dir)
    agg_all, swot_gauges_gdf, pts_snapped, pts_polder_rejected, cascade = screen_and_bin_real_swot_nodes(
        nodes_parquet=nodes_parquet,
        nhdarea_json_path=cache_dir / "nhdarea_bbox.json",
        core_rgdf=core_sub,
        sword_reaches_gdf=sword_reaches_gdf,
    )

    # 2. Build 17-day Saint-Venant network with all topology-locked SWOT super-node gauges + 6 withheld USGS gauges
    net_base, rgdf_base, gauge_pts_gdf, grid, obs_q, obs_wse, _ = build_sacramento_delta_case(
        cache_dir,
        window_end=REAL_SWOT_WINDOW_END,
        extra_series_dir=ext_dir,
        extra_gauges=swot_gauges_gdf,
    )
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
    # Conductance-focused prior: log_kappa std=0.28, dz std=0.35 m (4 instantaneous passes resolve macro-conductance
    # without independently resolving +/-2 m bed steps at unmonitored junctions)
    u_prior_mean = np.concatenate([np.full(n_macro, np.log(1.25)), np.zeros(n_macro)])
    u_prior_std = np.concatenate([np.full(n_macro, 0.28), np.full(n_macro, 0.35)])
    u_0 = u_prior_mean[:, None] + u_prior_std[:, None] * rng.standard_normal((n_params, n_ensemble))
    u_0 = u_0 - np.mean(u_0, axis=1, keepdims=True) + u_prior_mean[:, None]

    def _build_member(u_vec: np.ndarray) -> hydro.Network:
        log_k = u_vec[:n_macro]
        dz_m = 0.70 * np.tanh(u_vec[n_macro:] / 0.70)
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
            duration=timedelta(days=17),
            sample_interval=timedelta(minutes=15),
            backend=backend,
            scheme="second",
        )
        return list(ens.results), time.perf_counter() - t_s, int(ens.steps), str(ens.device)

    gauge_names_order = tables_warm["gauges"]["name"].to_pylist()
    g_idx = {str(name): i for i, name in enumerate(gauge_names_order)}

    # Regime 0: Zero-ADCP Prior (0 SWOT passes, 0 interior gauges)
    res_0, dt_0, steps_0, device_name = _eval_batch(u_0)
    sum_0, q_pri_mean, _, _, h_pri_mean, _, _ = _summarize_blind_holdouts(res_0, agg_all, grid, g_idx, obs_q, obs_wse)

    # Regime 1: 2-Pass Rising-Limb Real SWOT EKI (Feb 3 passes 27/580 & 28/011)
    agg_rising = agg_all[
        agg_all.apply(lambda r: (int(r["cycle"]), int(r["pass"])) in RISING_PASS_KEYS, axis=1)
    ].reset_index(drop=True)
    u_swot2, _ = irregular_swot_swath_eki_update(u_0, agg_rising, res_0, grid, g_idx, seed=301)
    res_swot2, dt_swot2, _, _ = _eval_batch(u_swot2)
    sum_swot2, q_swot2_mean, _, _, h_swot2_mean, _, _ = _summarize_blind_holdouts(
        res_swot2, agg_all, grid, g_idx, obs_q, obs_wse
    )

    # Regime 2: 4-Pass Full-Event Real SWOT EKI (Feb 3 + Feb 13 passes, Morozov discrepancy stopping)
    u_curr = u_0.copy()
    res_curr = res_0
    sum_curr = sum_0
    q_r4_mean = q_pri_mean
    q_r4_p10 = q_pri_mean
    q_r4_p90 = q_pri_mean
    h_r4_mean = h_pri_mean
    h_r4_p10 = h_pri_mean
    h_r4_p90 = h_pri_mean

    trajectory: list[dict[str, Any]] = [
        {
            "iteration": 0,
            "solve_seconds": dt_0,
            "swot_orth_spatial_rmse_m": sum_0["swot_orth_spatial_rmse_m"],
            "blind_interior_wse_rmse_m": sum_0["blind_interior_wse_rmse_m"],
            "blind_4way_mae_pp": sum_0["blind_4way_mae_pp"],
        }
    ]
    for it_k, seed_k in enumerate((401, 402), start=1):
        if float(sum_curr["swot_orth_spatial_rmse_m"]) <= SWOT_ORTH_DISCREPANCY_M:
            break
        u_curr, _ = irregular_swot_swath_eki_update(u_curr, agg_all, res_curr, grid, g_idx, seed=seed_k)
        res_curr, dt_k, _, _ = _eval_batch(u_curr)
        sum_curr, q_r4_mean, q_r4_p10, q_r4_p90, h_r4_mean, h_r4_p10, h_r4_p90 = _summarize_blind_holdouts(
            res_curr, agg_all, grid, g_idx, obs_q, obs_wse
        )
        trajectory.append(
            {
                "iteration": it_k,
                "solve_seconds": dt_k,
                "swot_orth_spatial_rmse_m": sum_curr["swot_orth_spatial_rmse_m"],
                "blind_interior_wse_rmse_m": sum_curr["blind_interior_wse_rmse_m"],
                "blind_4way_mae_pp": sum_curr["blind_4way_mae_pp"],
            }
        )

    df_prof = _build_mainstem_profile_df(core_sub, swot_gauges_gdf, agg_all, res_0, res_curr, grid, g_idx)

    obs_4sum = sum(float(np.mean(obs_q[s])) for s in PART_IDS)
    obs_4way_pct = {s: 100.0 * float(np.mean(obs_q[s])) / obs_4sum for s in PART_IDS}
    overpass_times_utc = [
        agg_all[(agg_all["cycle"] == c) & (agg_all["pass"] == p)]["t_utc"].median().isoformat()
        for c, p in OVERPASS_KEYS
    ]

    out_dir.mkdir(parents=True, exist_ok=True)
    hydro_rows: list[pd.DataFrame] = []
    for sid in EVAL_Q_IDS:
        row_dict: dict[str, Any] = {
            "gauge": sid,
            "timestamp": grid,
            "q_obs": obs_q[sid],
            "q_prior_mean": q_pri_mean[sid],
            "q_swot2_mean": q_swot2_mean[sid],
            "q_swot4_mean": q_r4_mean[sid],
            "q_swot4_p10": q_r4_p10[sid],
            "q_swot4_p90": q_r4_p90[sid],
        }
        if sid in HOLDOUT_IDS:
            row_dict["h_obs"] = obs_wse[sid]
            row_dict["h_prior_mean"] = h_pri_mean[sid]
            row_dict["h_swot2_mean"] = h_swot2_mean[sid]
            row_dict["h_swot4_mean"] = h_r4_mean[sid]
            row_dict["h_swot4_p10"] = h_r4_p10[sid]
            row_dict["h_swot4_p90"] = h_r4_p90[sid]
        else:
            for hk in ("h_obs", "h_prior_mean", "h_swot2_mean", "h_swot4_mean", "h_swot4_p10", "h_swot4_p90"):
                row_dict[hk] = np.nan
        hydro_rows.append(pd.DataFrame(row_dict))
    df_hydro = pd.concat(hydro_rows, ignore_index=True)
    df_hydro.to_parquet(out_dir / "real_swot_eki_hydrographs.parquet", index=False)
    df_prof.to_parquet(out_dir / "real_swot_mainstem_profile.parquet", index=False)

    fig_out = plot_path or (out_dir / "sacramento_real_swot_eki.png")
    summary_out: dict[str, Any] = {
        "window_utc": REAL_SWOT_WINDOW_ISO,
        "upstream_swot_doi": "10.5067/SWOT-RIVERSP-D",
        "river_run_id": "sacramento-riversp-20261204-01",
        "river_slurm_job_id": 8789,
        "device": device_name,
        "ensemble_members": n_ensemble,
        "macro_edges": n_macro,
        "parameters": n_params,
        "steps_prior": steps_0,
        "setup_seconds": t_setup,
        "swot_2pass_solve_seconds": dt_swot2,
        "screening_cascade": cascade,
        "overpass_keys": [f"c{c}_p{p:03d}" for c, p in OVERPASS_KEYS],
        "overpass_times_utc": overpass_times_utc,
        "swot_orth_discrepancy_m": SWOT_ORTH_DISCREPANCY_M,
        "observed_4way_pct": obs_4way_pct,
        "regimes": {
            "prior": sum_0,
            "real_swot_2pass": sum_swot2,
            "real_swot_4pass": sum_curr,
        },
        "iteration_trajectory": trajectory,
        "figure": str(fig_out),
    }
    (out_dir / "real_swot_eki_summary.json").write_text(json.dumps(summary_out, indent=2), encoding="utf-8")

    render_real_swot_eki_figure(
        reaches_gdf=rgdf_base,
        gauge_pts_gdf=gauge_pts_gdf,
        pts_snapped=pts_snapped,
        pts_polder_rejected=pts_polder_rejected,
        df_prof=df_prof,
        grid=grid,
        obs_q=obs_q,
        obs_wse=obs_wse,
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
        help="Directory containing _cache and where real_swot_eki outputs are written",
    )
    parser.add_argument(
        "--nodes-parquet",
        type=Path,
        default=DEFAULT_RIVER_NODES_PARQUET,
        help="Path to raw Collection-D SWOT RiverSP Node Parquet extracted on River",
    )
    parser.add_argument("--backend", choices=("auto", "cpu", "metal"), default="auto")
    parser.add_argument("--ensemble-size", type=int, default=48)
    parser.add_argument("--plot", type=Path, default=None, help="Optional custom output PNG path")
    parser.add_argument("--plot-only", action="store_true", help="Re-render figure from saved parquet and summary")
    args = parser.parse_args(argv)

    cache_dir = args.out_dir / "_cache"
    if args.plot_only:
        ext_dir = cache_dir / "ext_20250214"
        _, rgdf_0, _, _, _, _, _ = build_sacramento_delta_case(cache_dir)
        core_sub = rgdf_0[~rgdf_0["is_shunt"]].reset_index(drop=True)
        sword_reaches_gdf = _load_sword_reaches_gdf(cache_dir)
        _, swot_gauges_gdf, pts_snapped, pts_polder_rejected, _ = screen_and_bin_real_swot_nodes(
            nodes_parquet=args.nodes_parquet,
            nhdarea_json_path=cache_dir / "nhdarea_bbox.json",
            core_rgdf=core_sub,
            sword_reaches_gdf=sword_reaches_gdf,
        )
        _, rgdf_base, gauge_pts_gdf, grid, obs_q, obs_wse, _ = build_sacramento_delta_case(
            cache_dir,
            window_end=REAL_SWOT_WINDOW_END,
            extra_series_dir=ext_dir,
            extra_gauges=swot_gauges_gdf,
        )
        summary = json.loads((args.out_dir / "real_swot_eki_summary.json").read_text(encoding="utf-8"))
        df_hydro = pd.read_parquet(args.out_dir / "real_swot_eki_hydrographs.parquet")
        df_prof = pd.read_parquet(args.out_dir / "real_swot_mainstem_profile.parquet")
        fig_out = args.plot or (args.out_dir / "sacramento_real_swot_eki.png")
        render_real_swot_eki_figure(
            reaches_gdf=rgdf_base,
            gauge_pts_gdf=gauge_pts_gdf,
            pts_snapped=pts_snapped,
            pts_polder_rejected=pts_polder_rejected,
            df_prof=df_prof,
            grid=grid,
            obs_q=obs_q,
            obs_wse=obs_wse,
            df_hydro=df_hydro,
            summary=summary,
            figure_path=fig_out,
        )
    else:
        summary = run_real_swot_eki_benchmark(
            cache_dir,
            args.out_dir,
            nodes_parquet=args.nodes_parquet,
            backend=args.backend,
            n_ensemble=args.ensemble_size,
            plot_path=args.plot,
        )

    print(
        json.dumps(
            {
                "device": summary["device"],
                "river_slurm_job_id": summary["river_slurm_job_id"],
                "screening_cascade": summary["screening_cascade"],
                "observed_4way_pct": summary["observed_4way_pct"],
                "prior_4way_pct": summary["regimes"]["prior"]["simulated_4way_pct"],
                "real_swot_2pass_4way_pct": summary["regimes"]["real_swot_2pass"]["simulated_4way_pct"],
                "real_swot_4pass_4way_pct": summary["regimes"]["real_swot_4pass"]["simulated_4way_pct"],
                "blind_4way_mae_pp": {
                    k: round(float(v["blind_4way_mae_pp"]), 2) for k, v in summary["regimes"].items()
                },
                "blind_interior_wse_rmse_m": {
                    k: round(float(v["blind_interior_wse_rmse_m"]), 3) for k, v in summary["regimes"].items()
                },
                "swot_orth_spatial_rmse_m": {
                    k: round(float(v["swot_orth_spatial_rmse_m"]), 3) for k, v in summary["regimes"].items()
                },
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
