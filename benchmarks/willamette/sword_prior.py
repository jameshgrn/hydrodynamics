"""Zero-ADCP SWORD v17c + rivercircuits + BASED prior benchmark on the Willamette River.

Replaces all 1,590 local USGS field ADCP channel measurements in `replay.py` with
a purely remote-sensing / regional-prior parameterization built on the
`rivercircuits` (`projects/resistance`) head-resistance framework:

  1. SWORD v17c co-quantile hydraulic geometry (`wse_obs_p10..p90`, `width_obs_p10..p90`)
     for mainstem Willamette and Santiam reaches, gated by `slope_obs_reliable`.
  2. Regional BASED bankfull discharge (`Q_bf` vs drainage area, strictly excluding
     the three holdout gauges) + BASED v2 bankfull depth (`d_bar_bf`).
  3. Reliability-weighted graph-Laplacian log-resistance regularization across the
     154-COMID network (`r_bf = R_eta / L = S / Q_bf`), bridging backwater pools
     (Newberg Pool) and noisy DEM steps without manual window tuning.
  4. Exact algebraic conversion `kappa = g_bf * sqrt((R_eta / L) / Q_bf)` and
     compound off-channel meander-belt dead storage (`storage_depth`, `storage_slope`
     from Williams 1986 `W_belt = 4.3 * W_90^1.12` above SWOT bar-crest stage) into
     `hydro.Network.from_hydrography`, evaluated blind at Corvallis, Albany, and Salem
     head-to-head against the in-situ USGS-ADCP-parameterized run.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import timedelta
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import duckdb
import geopandas as gpd
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve
from shapely import from_wkb
from shapely.geometry import LineString, MultiLineString, Point, shape
from shapely.ops import linemerge

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import hydro  # noqa: E402 -- allow direct python3 invocation without editable install
from benchmarks.willamette.replay import (  # noqa: E402 -- reuse shared gauge & metric definitions
    ALL_GAUGE_LABELS,
    ALL_IDS,
    CFS,
    FT,
    HOLDOUT_GAUGES,
    HOLDOUT_IDS,
    INFLOW_IDS,
    NGVD29_TO_NAVD88_M,
    OUTLET_GAUGE,
    OUTLET_ID,
    WINDOW_END,
    WINDOW_ISO,
    WINDOW_START,
    _load_series_15min,
    compute_metrics,
)

HOLDOUT_SITE_NOS: frozenset[str] = frozenset(sid.replace("USGS-", "") for sid in HOLDOUT_IDS)


def _excess_kurtosis(values: np.ndarray) -> float:
    centered = values - np.mean(values)
    var = float(np.mean(centered * centered))
    return float(np.mean(centered**4) / (var * var) - 3.0) if var > 0.0 else 0.0


def _normal_depth_trapezoid(
    q_m3s: np.ndarray,
    w0_m: np.ndarray,
    z_slope: np.ndarray,
    kappa: np.ndarray,
    s_bed: np.ndarray,
) -> np.ndarray:
    """Solve exact Manning normal depth for a trapezoidal channel via vectorized bisection."""
    lo = np.full_like(q_m3s, 0.05, dtype=np.float64)
    hi = np.full_like(q_m3s, 25.0, dtype=np.float64)
    rhs = q_m3s * kappa / np.sqrt(s_bed)
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        area = mid * (w0_m + z_slope * mid)
        perim = w0_m + 2.0 * mid * np.sqrt(1.0 + z_slope * z_slope)
        conveyance = area * ((area / perim) ** (2.0 / 3.0))
        lo = np.where(conveyance < rhs, mid, lo)
        hi = np.where(conveyance >= rhs, mid, hi)
    return 0.5 * (lo + hi)


def _eval_based_v2(model_json: dict[str, Any], q_m3s: np.ndarray, w_m: np.ndarray, s_mm: np.ndarray) -> np.ndarray:
    """Evaluate the exported BASED v2 XGBoost regressor (`based_model_v2.json`) in pure NumPy."""
    base_raw = model_json["learner"]["learner_model_param"]["base_score"]
    base_score = float(str(base_raw).strip("[]"))
    trees = model_json["learner"]["gradient_booster"]["model"]["trees"]
    feats = np.column_stack([np.log10(q_m3s), np.log10(w_m), np.log10(s_mm)])
    out = np.full(len(q_m3s), base_score, dtype=np.float64)
    for tree in trees:
        left = tree["left_children"]
        right = tree["right_children"]
        split_idx = tree["split_indices"]
        split_cond = tree["split_conditions"]
        base_weights = tree["base_weights"]
        for i in range(len(q_m3s)):
            node = 0
            while left[node] != -1:
                if feats[i, split_idx[node]] < split_cond[node]:
                    node = left[node]
                else:
                    node = right[node]
            out[i] += base_weights[node]
    return np.asarray(10.0**out, dtype=np.float64)


def stage_sword_and_based_priors(cache_dir: Path, sword_db: Path, based_dir: Path) -> None:
    """Extract Willamette SWORD v17c reaches (read-only) and BASED priors into `cache_dir`."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    if not sword_db.exists():
        raise FileNotFoundError(f"SWORD v17c DuckDB not found at {sword_db}; set RIVERCIRCUITS_SWORD_DB or --sword-db")
    if not based_dir.exists():
        raise FileNotFoundError(f"BASED directory not found at {based_dir}; set RIVERCIRCUITS_BASED_DIR or --based-dir")

    with duckdb.connect(str(sword_db), read_only=True) as con:
        con.execute("INSTALL spatial; LOAD spatial;")
        df_sword = con.execute(
            """
            SELECT
                reach_id, subnetwork_id, river_name_en, x, y, reach_length, width, wse,
                slope, facc, lakeflag, obstr_type, is_mainstem, end_reach,
                n_rch_up, n_rch_down, rch_id_up_1, rch_id_up_2, rch_id_dn_1, rch_id_dn_2,
                wse_obs_p10, wse_obs_p50, wse_obs_p90, wse_obs_mad,
                width_obs_p10, width_obs_p50, width_obs_p90, width_obs_mad,
                slope_obs_adj, slope_obs_p50, slope_obs_reliable, slope_obs_quality,
                ST_AsWKB(geom) AS geom_wkb
            FROM reaches
            WHERE x BETWEEN -123.65 AND -122.55
              AND y BETWEEN 44.10 AND 45.65
            ORDER BY facc DESC
            """
        ).fetchdf()
    df_sword["geom_wkb"] = [bytes(b) for b in df_sword["geom_wkb"]]
    df_sword.to_parquet(cache_dir / "sword_v17c_willamette.parquet", index=False)

    df_qbf = pd.read_parquet(based_dir / "data" / "qbf_lp3.parquet")
    df_qbf["site_no"] = df_qbf["site_no"].astype(str).str.zfill(8)
    df_qbf[df_qbf["site_no"].str.startswith(("141", "142"))].to_parquet(
        cache_dir / "based_qbf_willamette.parquet", index=False
    )

    out_json = cache_dir / "based_model_v2.json"
    if not out_json.exists():
        dump_code = (
            f"import xgboost as xgb; b = xgb.Booster(); b.load_model('based_model_v2.ubj'); "
            f"b.save_model({str(out_json.resolve())!r})"
        )
        subprocess.run(
            ["uv", "run", "--project", str(based_dir), "python", "-c", dump_code],
            cwd=str(based_dir),
            check=True,
        )


def _require_sword_cache(cache_dir: Path) -> None:
    required = [
        cache_dir / "monitoring_locations.json",
        cache_dir / "nhdflowline_tree_all.json",
        cache_dir / "sword_v17c_willamette.parquet",
        cache_dir / "based_qbf_willamette.parquet",
        cache_dir / "based_model_v2.json",
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing cached SWORD/BASED input ({missing[0]}); run `replay.py --fetch` and `sword_prior.py --stage-priors`"
        )


def build_sword_prior_case(
    cache_dir: Path,
) -> tuple[
    hydro.Network,
    gpd.GeoDataFrame,
    gpd.GeoDataFrame,
    pd.DatetimeIndex,
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    dict[str, Any],
]:
    """Construct the 154-COMID Willamette `Network` purely from SWORD v17c + rivercircuits + BASED."""
    _require_sword_cache(cache_dir)
    nhd_feats = json.loads((cache_dir / "nhdflowline_tree_all.json").read_text(encoding="utf-8"))["features"]
    locs: dict[str, dict[str, Any]] = {
        str(f["id"]): f
        for f in json.loads((cache_dir / "monitoring_locations.json").read_text(encoding="utf-8"))["features"]
    }
    grid = pd.date_range(WINDOW_START, WINDOW_END, freq="15min")

    obs_q: dict[str, np.ndarray] = {}
    obs_wse: dict[str, np.ndarray] = {}
    site_comid: dict[str, int] = {}
    for sid in ALL_IDS:
        obs_q[sid] = _load_series_15min(cache_dir, sid, "00060", grid) * CFS
        gh_m = _load_series_15min(cache_dir, sid, "00065", grid) * FT
        p = locs[sid]["properties"]
        alt_ft = float(p["altitude"]) if p.get("altitude") is not None else 0.0
        datum = alt_ft * FT + (NGVD29_TO_NAVD88_M if p.get("vertical_datum") == "NGVD29" else 0.0)
        obs_wse[sid] = datum + gh_m
        nldi_site = json.loads((cache_dir / f"nldi_site_{sid}.json").read_text(encoding="utf-8"))
        site_comid[sid] = int(nldi_site["features"][0]["properties"]["comid"])

    # Build NHDPlus GeoDataFrame in EPSG:32610
    rows_nhd: list[dict[str, Any]] = []
    for f in nhd_feats:
        p = f["properties"]
        raw_g = shape(f["geometry"])
        geom = linemerge(raw_g) if isinstance(raw_g, MultiLineString) else raw_g
        rows_nhd.append(
            {
                "comid": int(p["comid"]),
                "gnis_name": str(p.get("gnis_name") or ""),
                "fromnode": int(round(float(p["fromnode"]))),
                "tonode": int(round(float(p["tonode"]))),
                "length_m": float(p["lengthkm"]) * 1000.0,
                "slope_nhd": max(float(p["slope"]), 1e-5),
                "totdasqkm": max(float(p["totdasqkm"]), 1.0),
                "qe_ma_m3s": max(float(p["qe_ma"]) * CFS, 1.0),
                "maxelevsmo_m": float(p["maxelevsmo"]) / 100.0,
                "minelevsmo_m": float(p["minelevsmo"]) / 100.0,
                "geometry": geom,
            }
        )
    gdf_nhd = gpd.GeoDataFrame(rows_nhd, crs="EPSG:4269").to_crs("EPSG:32610")

    # Load SWORD v17c reaches above Willamette Falls and match to NHDPlus COMIDs
    df_sw = pd.read_parquet(cache_dir / "sword_v17c_willamette.parquet")
    df_sw["geometry"] = [from_wkb(bytes(b)) for b in df_sw["geom_wkb"]]
    gdf_sw = gpd.GeoDataFrame(df_sw.drop(columns=["geom_wkb"]), geometry="geometry", crs="EPSG:4326").to_crs(
        "EPSG:32610"
    )
    gdf_sw = gdf_sw[(gdf_sw["facc"] < 50_000) & gdf_sw["wse_obs_p10"].notna() & (gdf_sw["wse_obs_p10"] > 10.0)].copy()

    matched_sw: dict[int, pd.Series] = {}
    for _, nrow in gdf_nhd.iterrows():
        if float(nrow["totdasqkm"]) < 1500.0:
            continue
        mid_pt = nrow.geometry.interpolate(0.5, normalized=True)
        dists = gdf_sw.geometry.distance(mid_pt)
        near = gdf_sw[dists <= 2500.0]
        if not near.empty:
            facc_ratio = near["facc"] / float(nrow["totdasqkm"])
            compat = near[(facc_ratio >= 0.65) & (facc_ratio <= 1.50)]
            if not compat.empty:
                matched_sw[int(nrow["comid"])] = gdf_sw.loc[dists.loc[compat.index].idxmin()]

    # Fit regional BASED Qbf-vs-area strictly on boundary gauges (zero holdout data!)
    df_qbf = pd.read_parquet(cache_dir / "based_qbf_willamette.parquet")
    da_by_sno = {
        sid.replace("USGS-", ""): float(locs[sid]["properties"]["drainage_area"]) * 2.589988
        for sid in ALL_IDS
        if locs[sid]["properties"].get("drainage_area")
    }
    qbf_pts = [
        (da_by_sno[str(r["site_no"])], float(r["qbf_m3s"]))
        for _, r in df_qbf.iterrows()
        if str(r["site_no"]) not in HOLDOUT_SITE_NOS and str(r["site_no"]) in da_by_sno and float(r["qbf_m3s"]) > 0.0
    ]
    b_qbf, a_qbf = np.polyfit(np.log10([p[0] for p in qbf_pts]), np.log10([p[1] for p in qbf_pts]), 1)
    qbf_pred_log = a_qbf + b_qbf * np.log10([p[0] for p in qbf_pts])
    qbf_rmse_dex = float(np.sqrt(np.mean((np.log10([p[1] for p in qbf_pts]) - qbf_pred_log) ** 2)))

    n_reaches = len(gdf_nhd)
    totda_arr = gdf_nhd["totdasqkm"].to_numpy(dtype=np.float64)
    qbf_arr = (10.0**a_qbf) * (totda_arr**b_qbf)
    qma_arr = gdf_nhd["qe_ma_m3s"].to_numpy(dtype=np.float64)

    w10_arr = np.zeros(n_reaches, dtype=np.float64)
    w90_arr = np.zeros(n_reaches, dtype=np.float64)
    dh_90_10 = np.zeros(n_reaches, dtype=np.float64)
    slope_prior = np.zeros(n_reaches, dtype=np.float64)
    rel_weight = np.zeros(n_reaches, dtype=np.float64)
    n_reliable_sword = 0

    comid_arr = gdf_nhd["comid"].to_numpy(dtype=np.int64)
    slope_nhd_arr = gdf_nhd["slope_nhd"].to_numpy(dtype=np.float64)

    for i in range(n_reaches):
        cid = int(comid_arr[i])
        if cid in matched_sw:
            sw = matched_sw[cid]
            w10_arr[i] = float(sw["width_obs_p10"])
            w90_arr[i] = float(sw["width_obs_p90"])
            dh_90_10[i] = max(float(sw["wse_obs_p90"] - sw["wse_obs_p10"]), 0.40)
            s_obs = float(sw["slope_obs_adj"]) if pd.notna(sw["slope_obs_adj"]) else 0.0
            is_rel = bool(sw["slope_obs_reliable"]) if pd.notna(sw["slope_obs_reliable"]) else False
            if is_rel and s_obs > 0.0:
                slope_prior[i] = s_obs
                rel_weight[i] = 1.0
                n_reliable_sword += 1
            else:
                slope_prior[i] = max(s_obs, float(sw["slope"]) / 1000.0, 2.0e-5)
                rel_weight[i] = 0.05
        else:
            # Global Moody & Troutman (2002) bankfull width prior for sub-50 m tributaries below SWORD threshold
            w_bf = max(2.6 * (qbf_arr[i] ** 0.50), 10.0)
            w90_arr[i] = w_bf
            w10_arr[i] = 0.52 * w_bf
            dh_90_10[i] = 1.80
            slope_prior[i] = max(float(slope_nhd_arr[i]), 5e-5)
            rel_weight[i] = 0.50

    # Reliability-weighted graph-Laplacian regularization on specific head resistance r_bf = R_eta / L = S / Q_bf
    log_r_bf = np.log(slope_prior / qbf_arr)
    u_nodes = gdf_nhd["fromnode"].to_numpy(dtype=np.int64)
    v_nodes = gdf_nhd["tonode"].to_numpy(dtype=np.int64)
    edges_at_node: dict[int, list[int]] = defaultdict(list)
    for idx, (u, v) in enumerate(zip(u_nodes, v_nodes)):
        edges_at_node[int(u)].append(idx)
        edges_at_node[int(v)].append(idx)

    smoothness = 0.60
    mat = lil_matrix((n_reaches, n_reaches), dtype=np.float64)
    rhs = np.zeros(n_reaches, dtype=np.float64)
    for i in range(n_reaches):
        mat[i, i] += rel_weight[i]
        rhs[i] = rel_weight[i] * log_r_bf[i]
    for inc in edges_at_node.values():
        for a_i in range(len(inc)):
            for b_i in range(a_i + 1, len(inc)):
                i, j = inc[a_i], inc[b_i]
                ratio = totda_arr[i] / totda_arr[j]
                if 0.33 <= ratio <= 3.0:
                    mat[i, i] += smoothness
                    mat[j, j] += smoothness
                    mat[i, j] -= smoothness
                    mat[j, i] -= smoothness

    r_bf_reg = np.exp(np.asarray(spsolve(mat.tocsr(), rhs), dtype=np.float64))
    s_eff_reg = np.maximum(r_bf_reg * qbf_arr, 2.0e-5)

    # Preserve SWOT-observed bank flaring z_SWOT = (W90 - W10) / (2 * dh_90_10) directly
    z_arr = np.clip(0.5 * (w90_arr - w10_arr) / dh_90_10, 2.5, 28.0)

    # Extrapolate bankfull width W_bf from 90th-percentile daily SWOT width W90 to 2-yr Q_bf
    q90_est = np.minimum(qbf_arr, 2.0 * qma_arr)
    w_bf_est = w90_arr * ((qbf_arr / q90_est) ** 0.22)

    # BASED v2 bankfull hydraulic mean depth d_bar_bf = A_bf / W_bf at matched (Q_bf, W_bf, S_eff)
    based_json = json.loads((cache_dir / "based_model_v2.json").read_text(encoding="utf-8"))
    d_bar_bf = _eval_based_v2(based_json, qbf_arr, w_bf_est, s_eff_reg)
    a_bf = w_bf_est * d_bar_bf

    # Low-flow depth d_low below NHDPlus DEM water surface:
    # Normal-flow scaling d ~ Q^0.42 in free-flowing reaches, bounded below by backwater pool sill depth (d_bar_bf - 1.1*dh)
    d_normal_low = d_bar_bf * ((0.50 * qma_arr / qbf_arr) ** 0.42)
    d_pool_low = d_bar_bf - 1.10 * dh_90_10
    d_low = np.clip(np.maximum(d_normal_low, d_pool_low), 0.75, 8.5)

    # Bottom width W0 anchored to SWOT low-flow width W10, then exact bankfull depth d_bf_trap for A_bf
    w0_arr = np.maximum(0.55 * w10_arr, w10_arr - 2.0 * z_arr * (0.35 * d_low))
    d_bf_trap = (-w0_arr + np.sqrt(w0_arr**2 + 4.0 * z_arr * a_bf)) / (2.0 * z_arr)

    # Exact algebraic mapping from rivercircuits regularized R_eta -> hydro friction parameter kappa:
    # g_bf = A_bf * R_h,bf^(2/3),  kappa = g_bf * sqrt((R_eta / L) / Q_bf)
    p_bf = w0_arr + 2.0 * d_bf_trap * np.sqrt(1.0 + z_arr**2)
    g_bf = a_bf * ((a_bf / p_bf) ** (2.0 / 3.0))
    kappa_prior = g_bf * np.sqrt(r_bf_reg / qbf_arr)

    # Continuous low-flow DEM water-surface profile across graph
    cids = gdf_nhd["comid"].to_numpy(dtype=np.int64)
    node_wse: dict[int, float] = {}
    for i in range(n_reaches):
        u, v = int(u_nodes[i]), int(v_nodes[i])
        node_wse[u] = max(node_wse.get(u, -1e9), float(gdf_nhd["maxelevsmo_m"].iloc[i]))
        node_wse[v] = max(node_wse.get(v, -1e9), float(gdf_nhd["minelevsmo_m"].iloc[i]))
    for _ in range(n_reaches):
        for i in range(n_reaches):
            u, v = int(u_nodes[i]), int(v_nodes[i])
            min_drop = float(gdf_nhd["length_m"].iloc[i]) * float(gdf_nhd["slope_nhd"].iloc[i])
            if node_wse[u] < node_wse[v] + min_drop:
                node_wse[u] = node_wse[v] + min_drop

    inc_dlow: dict[int, float] = defaultdict(float)
    for i in range(n_reaches):
        u, v = int(u_nodes[i]), int(v_nodes[i])
        inc_dlow[u] = max(inc_dlow[u], float(d_low[i]))
        inc_dlow[v] = max(inc_dlow[v], float(d_low[i]))
    node_bed = {n: node_wse[n] - inc_dlow[n] for n in node_wse}
    up_bed_arr = np.array([node_bed[int(u)] for u in u_nodes], dtype=np.float64)
    dn_bed_arr = np.array([node_bed[int(v)] for v in v_nodes], dtype=np.float64)
    len_arr = gdf_nhd.geometry.length.to_numpy(dtype=np.float64)
    s_bed_arr = np.maximum((up_bed_arr - dn_bed_arr) / np.maximum(len_arr, 1.0), 2.0e-5)

    # Compound off-channel dead storage above incipient overbank spill depth h(Q_spill),
    # where Q_spill = sqrt(Q_90 * Q_bf) is the log-space midpoint between SWOT 90th-percentile
    # in-channel flow and BASED 2-yr bankfull flood, and W_belt = 4.3 * W_90^1.12 (Williams 1986,
    # J. Hydrol. 88:79-106) sets unconfined alluvial meander-belt width above Newberg Pool.
    q_spill = np.sqrt(q90_est * qbf_arr)
    h_spill = _normal_depth_trapezoid(q_spill, w0_arr, z_arr, 1.25 * kappa_prior, s_bed_arr)
    storage_depth_arr = h_spill
    w_spill = w0_arr + 2.0 * z_arr * h_spill
    unconfined = np.clip((s_bed_arr - 6.0e-5) / 1.5e-4, 0.0, 1.0) * (qma_arr >= 150.0).astype(np.float64)
    w_belt = 4.3 * (w90_arr**1.12)
    storage_slope_arr = unconfined * np.maximum(0.0, (w_belt - w_spill) / (2.0 * np.maximum(0.5 * h_spill, 2.0)))

    reaches_gdf = gpd.GeoDataFrame(
        {
            "reach": [f"comid_{int(c)}" for c in cids],
            "comid": cids,
            "gnis_name": gdf_nhd["gnis_name"],
            "qe_ma_m3s": qma_arr,
            "from_node": u_nodes,
            "to_node": v_nodes,
            "up_bed": up_bed_arr,
            "dn_bed": dn_bed_arr,
            "width": w0_arr,
            "side_slope": z_arr,
            "manning": kappa_prior,
            "storage_depth": storage_depth_arr,
            "storage_slope": storage_slope_arr,
            "resistance_head_s_m2": r_bf_reg * len_arr,
            "geometry": gdf_nhd.geometry,
        },
        crs="EPSG:32610",
    )
    dz_arr = np.abs(up_bed_arr - dn_bed_arr)
    reaches_gdf["cells"] = np.maximum(1, np.maximum(np.ceil(len_arr / 400.0), np.ceil(dz_arr / 0.40)).astype(int))

    b_rows: list[dict[str, Any]] = []
    for sid in INFLOW_IDS:
        r_name = f"comid_{site_comid[sid]}"
        for ts, qv in zip(grid, obs_q[sid]):
            b_rows.append({"reach": r_name, "end": "left", "kind": "discharge", "timestamp": ts, "value": float(qv)})
    outlet_r = f"comid_{site_comid[OUTLET_ID]}"
    for ts, wv in zip(grid, obs_wse[OUTLET_ID]):
        b_rows.append({"reach": outlet_r, "end": "right", "kind": "stage", "timestamp": ts, "value": float(wv)})
    boundary_series_df = pd.DataFrame(b_rows)

    all_gauge_points = gpd.GeoDataFrame(
        [
            {
                "name": sid,
                "label": ALL_GAUGE_LABELS[sid],
                "role": "holdout" if sid in HOLDOUT_IDS else ("outlet" if sid == OUTLET_ID else "inflow"),
                "geometry": Point(*locs[sid]["geometry"]["coordinates"]),
            }
            for sid in ALL_IDS
        ],
        crs="EPSG:4326",
    ).to_crs("EPSG:32610")

    eval_gauges_gdf = all_gauge_points[all_gauge_points["role"].isin(["holdout", "outlet"])][
        ["name", "geometry"]
    ].reset_index(drop=True)

    net = hydro.Network.from_hydrography(
        reaches_gdf,
        min_reach_length_m=200.0,
        boundary_series=boundary_series_df,
        gauges=eval_gauges_gdf,
        max_snap_distance_m=250.0,
    )

    prior_meta: dict[str, Any] = {
        "sword_matched_comids": len(matched_sw),
        "sword_reliable_slope_comids": n_reliable_sword,
        "based_qbf_coef": float(10.0**a_qbf),
        "based_qbf_exp": float(b_qbf),
        "based_qbf_rmse_dex": qbf_rmse_dex,
        "laplacian_smoothness": smoothness,
        "kappa_mainstem_median": float(np.median(kappa_prior[totda_arr >= 1500.0])),
        "kappa_tributary_median": float(np.median(kappa_prior[totda_arr < 1500.0])),
        "storage_depth_mainstem_median_m": float(np.median(storage_depth_arr[totda_arr >= 1500.0])),
        "storage_slope_mainstem_median": float(np.median(storage_slope_arr[totda_arr >= 1500.0])),
    }
    return net, reaches_gdf, all_gauge_points, grid, obs_q, obs_wse, prior_meta


def render_head_to_head_figure(
    reaches_gdf: gpd.GeoDataFrame,
    gauge_points_gdf: gpd.GeoDataFrame,
    df_sword_ens: pd.DataFrame,
    df_adcp_ens: pd.DataFrame | None,
    grid: pd.DatetimeIndex,
    obs_q: dict[str, np.ndarray],
    obs_wse: dict[str, np.ndarray],
    sword_metrics: dict[str, dict[str, dict[str, float]]],
    adcp_metrics: dict[str, dict[str, dict[str, float]]] | None,
    sword_run: str,
    adcp_run: str,
    figure_path: Path,
) -> None:
    """Render a 3-column head-to-head figure: R_eta prior map + Holdout Q & WSE vs ADCP."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 8.5,
            "axes.titlesize": 9.0,
            "axes.labelsize": 8.5,
            "axes.linewidth": 0.8,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
        }
    )

    fig = plt.figure(figsize=(14.0, 7.8), dpi=300)
    gs = fig.add_gridspec(
        3,
        3,
        width_ratios=[1.14, 1.36, 1.36],
        wspace=0.28,
        hspace=0.32,
        left=0.055,
        right=0.985,
        top=0.905,
        bottom=0.080,
    )
    ax_map = fig.add_subplot(gs[:, 0])

    # Panel A: Regularized rivercircuits specific head resistance log10(R_eta / L) along the network
    r_per_km = reaches_gdf["resistance_head_s_m2"].to_numpy() / (reaches_gdf.geometry.length.to_numpy() / 1000.0)
    log_r = np.log10(np.maximum(r_per_km, 1e-6))
    vmin, vmax = float(np.percentile(log_r, 5)), float(np.percentile(log_r, 95))
    base_cmap = plt.get_cmap("YlGnBu_r")
    cmap = LinearSegmentedColormap.from_list("sword_r", base_cmap(np.linspace(0.05, 0.78, 256)))
    norm = plt.Normalize(vmin=vmin, vmax=vmax)

    q_ma = reaches_gdf["qe_ma_m3s"].to_numpy()
    lw = np.clip(1.1 + 2.0 * (np.log10(np.maximum(q_ma, 5.0)) - 0.7) / 2.2, 1.1, 3.2)
    for geom, width_pt, lr_val in zip(reaches_gdf.geometry, lw, log_r):
        parts = list(geom.geoms) if isinstance(geom, MultiLineString) else [geom]
        for part in parts:
            if isinstance(part, LineString):
                xs, ys = part.xy
                ax_map.plot(
                    np.asarray(xs) / 1000.0,
                    np.asarray(ys) / 1000.0,
                    color=cmap(norm(float(lr_val))),
                    linewidth=float(width_pt),
                    solid_capstyle="round",
                    zorder=2,
                )

    hold_pts = gauge_points_gdf[gauge_points_gdf["role"] == "holdout"]
    ax_map.scatter(
        hold_pts.geometry.x / 1000.0,
        hold_pts.geometry.y / 1000.0,
        marker="o",
        s=68,
        facecolor="#D55E00",
        edgecolor="white",
        linewidth=0.9,
        label="Withheld evaluation gauges",
        zorder=6,
    )
    end_pts = gauge_points_gdf[gauge_points_gdf["name"].isin(["USGS-14166000", "USGS-14197900"])]
    ax_map.scatter(
        end_pts.geometry.x / 1000.0,
        end_pts.geometry.y / 1000.0,
        marker="s",
        s=46,
        facecolor="#1f2428",
        edgecolor="white",
        linewidth=0.8,
        label="Mainstem boundary gauges",
        zorder=5,
    )
    map_labels = {
        "USGS-14166000": ("Harrisburg (inflow)", -2.2, -0.5, "right", False),
        "USGS-14171600": ("Corvallis (holdout)", 2.4, -0.8, "left", True),
        "USGS-14174000": ("Albany (holdout)", 2.4, 0.4, "left", True),
        "USGS-14191000": ("Salem (holdout)", 2.4, -0.4, "left", True),
        "USGS-14197900": ("Newberg (stage)", 2.2, -1.0, "left", False),
    }
    for _, grow in gauge_points_gdf.iterrows():
        sid_g = str(grow["name"])
        if sid_g in map_labels:
            txt_lbl, dx_k, dy_k, ha_lbl, is_h = map_labels[sid_g]
            ax_map.text(
                float(grow.geometry.x) / 1000.0 + dx_k,
                float(grow.geometry.y) / 1000.0 + dy_k,
                txt_lbl,
                fontsize=7.4 if is_h else 6.9,
                fontweight="bold" if is_h else "normal",
                color="#9e3d00" if is_h else "#1f2428",
                ha=ha_lbl,
                va="center",
                bbox={"boxstyle": "round,pad=0.14", "facecolor": "white", "edgecolor": "none", "alpha": 0.85},
                zorder=7,
            )

    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cbar = fig.colorbar(sm, ax=ax_map, orientation="horizontal", fraction=0.038, pad=0.07, aspect=26)
    cbar.set_label(
        r"Regularized $\log_{10}(R_\eta / L)$  $[\mathrm{s\,m^{-2}\,km^{-1}}]$  (navy = high conductance)", fontsize=7.5
    )

    ax_map.set_aspect("equal")
    xmin, xmax = ax_map.get_xlim()
    ymin, ymax = ax_map.get_ylim()
    ax_map.set_xlim(xmin - 20.0, xmax + 27.0)
    ax_map.set_ylim(ymin - 6.0, ymax + 9.0)
    ax_map.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#d0d7de", fontsize=7.0)

    sb_x1 = xmax + 23.0
    sb_y0 = ymin - 2.0
    ax_map.plot([sb_x1 - 20.0, sb_x1], [sb_y0, sb_y0], color="#1f2428", lw=2.2, zorder=8)
    ax_map.text(sb_x1 - 10.0, sb_y0 + 1.8, "20 km", ha="center", va="bottom", fontsize=7.5, color="#1f2428")

    ax_map.set_title("a   SWORD + rivercircuits prior conductance", loc="left", fontweight="bold", pad=8)
    ax_map.set_xlabel("UTM Zone 10N Easting (km)")
    ax_map.set_ylabel("UTM Zone 10N Northing (km)")
    ax_map.grid(True, color="#eaeef2", linewidth=0.6, zorder=0)
    ax_map.spines["top"].set_visible(False)
    ax_map.spines["right"].set_visible(False)

    grid_ns = pd.DatetimeIndex(pd.to_datetime(grid, utc=True)).as_unit("ns")
    panel_pairs = (("b", "c"), ("d", "e"), ("f", "g"))
    legend_handles = []
    legend_labels = []
    for row_idx, (sid, site_title) in enumerate(HOLDOUT_GAUGES):
        let_q, let_h = panel_pairs[row_idx]
        ax_q = fig.add_subplot(gs[row_idx, 1])
        ax_h = fig.add_subplot(gs[row_idx, 2])

        sub_sw = df_sword_ens[df_sword_ens["gauge"] == sid].copy()
        sub_sw["timestamp"] = pd.to_datetime(sub_sw["timestamp"], utc=True).dt.as_unit("ns")
        piv_q_sw = sub_sw.pivot(index="timestamp", columns="run_id", values="discharge_m3_s").reindex(grid_ns)
        piv_h_sw = sub_sw.pivot(index="timestamp", columns="run_id", values="stage_m").reindex(grid_ns)

        q_min = piv_q_sw.min(axis=1).to_numpy()
        q_max = piv_q_sw.max(axis=1).to_numpy()
        q_sw = piv_q_sw[sword_run].to_numpy()

        h_min = piv_h_sw.min(axis=1).to_numpy()
        h_max = piv_h_sw.max(axis=1).to_numpy()
        h_sw = piv_h_sw[sword_run].to_numpy()

        p_band = ax_q.fill_between(grid, q_min, q_max, color="#009E73", alpha=0.18)
        (p_obs,) = ax_q.plot(grid, obs_q[sid], color="#1f2428", lw=1.65, zorder=4)
        (p_sw_q,) = ax_q.plot(grid, q_sw, color="#009E73", lw=1.55, zorder=5)

        p_adcp_q = None
        adcp_q_vals = None
        adcp_h_vals = None
        if df_adcp_ens is not None:
            sub_ad = df_adcp_ens[(df_adcp_ens["gauge"] == sid) & (df_adcp_ens["run_id"] == adcp_run)].sort_values(
                "timestamp"
            )
            if not sub_ad.empty:
                adcp_q_vals = sub_ad["discharge_m3_s"].to_numpy()
                adcp_h_vals = sub_ad["stage_m"].to_numpy()
                (p_adcp_q,) = ax_q.plot(grid, adcp_q_vals, color="#D55E00", lw=1.3, ls="--", zorder=3)

        q_cands_lo = [float(np.min(q_min)), float(np.min(obs_q[sid]))]
        q_cands_hi = [float(np.max(q_max)), float(np.max(obs_q[sid]))]
        if adcp_q_vals is not None:
            q_cands_lo.append(float(np.min(adcp_q_vals)))
            q_cands_hi.append(float(np.max(adcp_q_vals)))
        q_lo, q_hi = min(q_cands_lo), max(q_cands_hi)
        q_span = max(q_hi - q_lo, 1.0)
        ax_q.set_ylim(max(0.0, q_lo - 0.08 * q_span), q_hi + 0.28 * q_span)

        mq_sw = sword_metrics[sid]["discharge"]
        txt_q = f"SWORD prior: NSE = {mq_sw['nse']:.2f}, KGE = {mq_sw['kge']:.2f}, RMSE = {mq_sw['rmse']:.0f} m³/s"
        if adcp_metrics is not None and sid in adcp_metrics:
            mq_ad = adcp_metrics[sid]["discharge"]
            txt_q += (
                f"\nIn-situ ADCP: NSE = {mq_ad['nse']:.2f}, KGE = {mq_ad['kge']:.2f}, RMSE = {mq_ad['rmse']:.0f} m³/s"
            )
        ax_q.text(
            0.025,
            0.95,
            txt_q,
            transform=ax_q.transAxes,
            va="top",
            ha="left",
            fontsize=7.0,
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": "#d0d7de", "alpha": 0.92},
        )
        ax_q.set_title(f"{let_q}   {site_title} ({sid}) — Discharge", loc="left", fontweight="bold")
        ax_q.set_ylabel("Discharge (m³/s)")
        ax_q.grid(True, color="#eaeef2", linewidth=0.6)
        ax_q.spines["top"].set_visible(False)
        ax_q.spines["right"].set_visible(False)

        # Stage panel
        ax_h.fill_between(grid, h_min, h_max, color="#009E73", alpha=0.18)
        ax_h.plot(grid, obs_wse[sid], color="#1f2428", lw=1.65, zorder=4)
        ax_h.plot(grid, h_sw, color="#009E73", lw=1.55, zorder=5)
        if adcp_h_vals is not None:
            ax_h.plot(grid, adcp_h_vals, color="#D55E00", lw=1.3, ls="--", zorder=3)

        h_cands_lo = [float(np.min(h_min)), float(np.min(obs_wse[sid]))]
        h_cands_hi = [float(np.max(h_max)), float(np.max(obs_wse[sid]))]
        if adcp_h_vals is not None:
            h_cands_lo.append(float(np.min(adcp_h_vals)))
            h_cands_hi.append(float(np.max(adcp_h_vals)))
        h_lo, h_hi = min(h_cands_lo), max(h_cands_hi)
        h_span = max(h_hi - h_lo, 0.5)
        ax_h.set_ylim(h_lo - 0.08 * h_span, h_hi + 0.28 * h_span)

        mh_sw = sword_metrics[sid]["stage"]
        txt_h = (
            f"SWORD prior: NSE = {mh_sw['nse']:.2f}, Wave RMSE = {mh_sw['anom_rmse']:.2f} m ({mh_sw['bias']:+.2f} m)"
        )
        if adcp_metrics is not None and sid in adcp_metrics:
            mh_ad = adcp_metrics[sid]["stage"]
            txt_h += f"\nIn-situ ADCP: NSE = {mh_ad['nse']:.2f}, Wave RMSE = {mh_ad['anom_rmse']:.2f} m ({mh_ad['bias']:+.2f} m)"
        ax_h.text(
            0.025,
            0.95,
            txt_h,
            transform=ax_h.transAxes,
            va="top",
            ha="left",
            fontsize=7.0,
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": "#d0d7de", "alpha": 0.92},
        )
        ax_h.set_title(f"{let_h}   {site_title} ({sid}) — Stage", loc="left", fontweight="bold")
        ax_h.set_ylabel("WSE (m NAVD88)")
        ax_h.grid(True, color="#eaeef2", linewidth=0.6)
        ax_h.spines["top"].set_visible(False)
        ax_h.spines["right"].set_visible(False)

        if row_idx == 0:
            legend_handles = [p_obs, p_sw_q, p_band]
            legend_labels = [
                "USGS 15-min observed",
                r"Zero-ADCP SWORD + rivercircuits prior ($1.25\times\,\kappa$)",
                r"SWORD prior ensemble ($0.85\text{–}1.55\times\,\kappa$)",
            ]
            if p_adcp_q is not None:
                legend_handles.append(p_adcp_q)
                legend_labels.append("In-situ USGS ADCP benchmark (1,590 transects)")

        for ax in (ax_q, ax_h):
            ax.xaxis.set_major_locator(mdates.DayLocator(interval=4))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
            if row_idx == 2:
                ax.set_xlabel("UTC Date (December 2025)")

    fig.legend(
        legend_handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.972),
        ncol=len(legend_handles),
        columnspacing=1.3,
        frameon=False,
        fontsize=7.8,
    )
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure_path, dpi=300)
    fig.savefig(figure_path.with_suffix(".pdf"))
    plt.close(fig)


def run_sword_benchmark(
    cache_dir: Path,
    out_dir: Path,
    *,
    backend: hydro.Backend = "auto",
    plot_path: Path | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    net, reaches_gdf, gauge_points_gdf, grid, obs_q, obs_wse, prior_meta = build_sword_prior_case(cache_dir)
    t_build = time.perf_counter() - t0

    t1 = time.perf_counter()
    net.warm_start()
    t_warm = time.perf_counter() - t1

    duration = timedelta(days=16)
    diags = net.inspect(duration=duration)
    errors = [d for d in diags if d.severity == "error"]
    if errors:
        raise RuntimeError(f"SWORD-prior Willamette network failed pre-flight inspection: {errors}")

    out_dir.mkdir(parents=True, exist_ok=True)
    net.save(out_dir / "sword_prior_bundle")

    # Sample prior resistance spread (~0.11 dex from BASED Qbf + SWORD width MAD)
    scales = [0.85, 1.00, 1.25, 1.55]
    run_ids = [f"sword_x{s:.2f}" for s in scales]
    baseline_run = "sword_x1.25"
    params = {"run_id": run_ids, "manning_scale": scales}

    t2 = time.perf_counter()
    ens = hydro.sweep_ensemble(
        net,
        params,
        duration=duration,
        sample_interval=timedelta(minutes=15),
        backend=backend,
        scheme="second",
    )
    t_solve = time.perf_counter() - t2

    con = duckdb.connect()
    df_ens = con.sql(
        "SELECT run_id, gauge, timestamp, stage_m, discharge_m3_s, froude FROM ens ORDER BY run_id, gauge, timestamp"
    ).df()
    df_ens.to_parquet(out_dir / "sword_prior_hydrographs.parquet", index=False)

    all_metrics: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    for run_id in run_ids:
        sub_r = df_ens[df_ens["run_id"] == run_id]
        run_metrics: dict[str, dict[str, dict[str, float]]] = {}
        for sid in (*HOLDOUT_IDS, OUTLET_ID):
            sub = sub_r[sub_r["gauge"] == sid].sort_values("timestamp")
            sim_q = sub["discharge_m3_s"].to_numpy(dtype=np.float64)
            sim_h = sub["stage_m"].to_numpy(dtype=np.float64)
            q_m = compute_metrics(obs_q[sid], sim_q, grid)
            q_m["kurtosis_obs"] = _excess_kurtosis(obs_q[sid])
            q_m["kurtosis_sim"] = _excess_kurtosis(sim_q)
            h_m = compute_metrics(obs_wse[sid], sim_h, grid)
            h_m["kurtosis_obs"] = _excess_kurtosis(obs_wse[sid])
            h_m["kurtosis_sim"] = _excess_kurtosis(sim_h)
            run_metrics[sid] = {
                "discharge": q_m,
                "stage": h_m,
            }
        all_metrics[run_id] = run_metrics

    case = net.to_case()
    rel_mass_residuals = [abs(r.volume_residual) / max(r.gross_boundary_volume, 1.0) for r in ens.results]
    summary: dict[str, Any] = {
        "window_utc": WINDOW_ISO,
        "reaches": len(reaches_gdf),
        "cells": int(len(case.cells)),
        "device": ens.device,
        "ensemble_members": len(scales),
        "steps": int(ens.steps),
        "build_seconds": t_build,
        "warm_start_seconds": t_warm,
        "solve_seconds": t_solve,
        "max_relative_mass_error": float(np.max(rel_mass_residuals)),
        "max_froude": float(df_ens["froude"].max()),
        "prior_metadata": prior_meta,
        "baseline_run": baseline_run,
        "metrics": all_metrics,
    }
    (out_dir / "sword_prior_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if plot_path is not None:
        adcp_parquet = out_dir / "ensemble_hydrographs.parquet"
        adcp_summary_path = out_dir / "summary.json"
        df_adcp = pd.read_parquet(adcp_parquet) if adcp_parquet.exists() else None
        adcp_summary = json.loads(adcp_summary_path.read_text(encoding="utf-8")) if adcp_summary_path.exists() else None
        adcp_run = str(adcp_summary["baseline_run"]) if adcp_summary is not None else "adcp_x1.4"
        adcp_m = adcp_summary["metrics"][adcp_run] if adcp_summary is not None else None
        render_head_to_head_figure(
            reaches_gdf=reaches_gdf,
            gauge_points_gdf=gauge_points_gdf,
            df_sword_ens=df_ens,
            df_adcp_ens=df_adcp,
            grid=grid,
            obs_q=obs_q,
            obs_wse=obs_wse,
            sword_metrics=all_metrics[baseline_run],
            adcp_metrics=adcp_m,
            sword_run=baseline_run,
            adcp_run=adcp_run,
            figure_path=plot_path,
        )

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=Path("bench-results/willamette/_cache"))
    parser.add_argument("--out-dir", type=Path, default=Path("bench-results/willamette"))
    parser.add_argument("--backend", choices=("auto", "cpu", "metal"), default="auto")
    parser.add_argument(
        "--plot",
        type=Path,
        default=Path("bench-results/willamette/willamette_sword_vs_adcp.png"),
    )
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--stage-priors", action="store_true", help="Extract SWORD v17c and BASED priors into cache")
    parser.add_argument(
        "--sword-db",
        type=Path,
        default=Path(
            os.environ.get("RIVERCIRCUITS_SWORD_DB", str(Path.home() / "projects/SWORD/data/duckdb/sword_v17c.duckdb"))
        ),
    )
    parser.add_argument(
        "--based-dir",
        type=Path,
        default=Path(os.environ.get("RIVERCIRCUITS_BASED_DIR", str(Path.home() / "projects/based_api"))),
    )
    parser.add_argument("--baseline-run", default="sword_x1.25")
    args = parser.parse_args()

    if args.stage_priors:
        stage_sword_and_based_priors(args.cache_dir, args.sword_db, args.based_dir)

    if args.plot_only:
        _, reaches_gdf, gauge_points_gdf, grid, obs_q, obs_wse, _ = build_sword_prior_case(args.cache_dir)
        summary = json.loads((args.out_dir / "sword_prior_summary.json").read_text(encoding="utf-8"))
        df_ens = pd.read_parquet(args.out_dir / "sword_prior_hydrographs.parquet")
        adcp_parquet = args.out_dir / "ensemble_hydrographs.parquet"
        adcp_summary_path = args.out_dir / "summary.json"
        df_adcp = pd.read_parquet(adcp_parquet) if adcp_parquet.exists() else None
        adcp_summary = json.loads(adcp_summary_path.read_text(encoding="utf-8")) if adcp_summary_path.exists() else None
        adcp_run = str(adcp_summary["baseline_run"]) if adcp_summary is not None else "adcp_x1.4"
        adcp_m = adcp_summary["metrics"][adcp_run] if adcp_summary is not None else None
        render_head_to_head_figure(
            reaches_gdf=reaches_gdf,
            gauge_points_gdf=gauge_points_gdf,
            df_sword_ens=df_ens,
            df_adcp_ens=df_adcp,
            grid=grid,
            obs_q=obs_q,
            obs_wse=obs_wse,
            sword_metrics=summary["metrics"][args.baseline_run],
            adcp_metrics=adcp_m,
            sword_run=args.baseline_run,
            adcp_run=adcp_run,
            figure_path=args.plot,
        )
    else:
        summary = run_sword_benchmark(
            args.cache_dir,
            args.out_dir,
            backend=args.backend,
            plot_path=args.plot,
        )

    for run_id, run_m in summary["metrics"].items():
        print(f"\n=== {run_id} ===")
        for sid, label in (*HOLDOUT_GAUGES, OUTLET_GAUGE):
            mq, mh = run_m[sid]["discharge"], run_m[sid]["stage"]
            role = "HOLDOUT" if sid in HOLDOUT_IDS else "OUTLET "
            print(
                f"  [{role}] {sid} ({label:25s}) | "
                f"Q: NSE={mq['nse']:.3f} KGE={mq['kge']:.3f} RMSE={mq['rmse']:5.1f} | "
                f"WSE: NSE={mh['nse']:.3f} wave_RMSE={mh['anom_rmse']:.2f}m KGE={mh['kge']:.3f} offset={mh['bias']:+.2f}m"
            )


if __name__ == "__main__":
    main()
