"""Zero-ADCP SWORD v17c + rivercircuits + BASED prior benchmark on the Northern Sacramento Delta.

Tests unsteady 1D Saint-Venant flow partitioning, tidal backwater propagation, and
semidiurnal flow reversals across a 64-COMID (48 core distributary COMIDs + 16
open-water dead-end tidal shunt slough COMIDs, 173.3 km total) multi-loop,
multi-outlet distributary delta network (January 28 - February 13, 2025 UTC)
with ZERO local USGS ADCP channel measurements:

  1. Remote-sensing channel widths from SWORD v17c co-quantile geometry
     (`width_obs_p10..p90`, `wse_obs_p10..p90`, `slope_obs_adj`) supplemented on
     sub-80 m sloughs (Sutter, Miner) by 1:24,000 USGS NHDPlus `StreamRiver`
     water-surface bank polygons.
  2. Regional Sacramento Basin (HUC-1802) BASED `qbf_lp3` 2-year flood scaling
     (strictly excluding all Delta tidal gauges) + BASED v2 bankfull depth priors.
  3. Coupled `rivercircuits` + `BASED v2` steady bankfull circuit equilibrium
     across all four bifurcations and two closed island loops, anchored only to
     reliable SWORD v17c slopes (`slope_obs_reliable == True`) via graph-Laplacian
     regularization (`R_eta = L * kappa^2 * Q_bf / g_bf^2`).
  4. Blind 15-minute evaluation of both tidal flow reversals (Days 1-5) and flood
     branch flow-partitioning fractions (Days 6-16) at five completely withheld
     interior distributary gauges: Sutter Slough (`USGS-11447830`), Steamboat
     Slough (`USGS-11447850`), Sacramento above DCC (`USGS-11447890`), Georgiana
     Slough (`USGS-11447903`), and Sacramento below Georgiana (`USGS-11447905`).
"""

from __future__ import annotations

import argparse
from collections import defaultdict, deque
from datetime import timedelta
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any
import urllib.parse
import urllib.request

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
from shapely.ops import linemerge, substring, unary_union

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import hydro  # noqa: E402 -- allow direct python3 invocation without editable install

OGC = "https://api.waterdata.usgs.gov/ogcapi/v0/collections"
WFS = "https://api.water.usgs.gov/geoserver/wmadata/ows"

FT = 0.3048
CFS = FT**3
WINDOW_START = "2025-01-28T00:00:00Z"
WINDOW_END = "2025-02-13T00:00:00Z"
WINDOW_ISO = f"{WINDOW_START}/{WINDOW_END}"

BBOX_WGS84 = (-121.71, 38.09, -121.48, 38.48)

INFLOW_GAUGE = ("USGS-11447650", "Sacramento R at Freeport")
STAGE_BOUNDARY_GAUGES: tuple[tuple[str, str, str], ...] = (
    ("USGS-11455315", "Cache Slough at S Liberty Island", "63160"),
    ("USGS-11455420", "Sacramento R at Rio Vista", "00065"),
    ("USGS-11336790", "Little Potato Slough at Terminous", "63160"),
)
HOLDOUT_GAUGES: tuple[tuple[str, str], ...] = (
    ("USGS-11447830", "Sutter Slough at Courtland"),
    ("USGS-11447850", "Steamboat Slough nr Walnut Grove"),
    ("USGS-11447890", "Sacramento R ab Delta Cross Ch"),
    ("USGS-11447903", "Georgiana Slough nr Sacramento R"),
    ("USGS-11447905", "Sacramento R bl Georgiana Slough"),
)
GATE_CHECK_GAUGE = ("USGS-11336600", "Delta Cross Channel nr Walnut Grove")

HOLDOUT_IDS: tuple[str, ...] = tuple(sid for sid, _ in HOLDOUT_GAUGES)
BOUNDARY_IDS: tuple[str, ...] = (INFLOW_GAUGE[0], *(sid for sid, _, _ in STAGE_BOUNDARY_GAUGES))
ALL_IDS: tuple[str, ...] = (*BOUNDARY_IDS, *HOLDOUT_IDS, GATE_CHECK_GAUGE[0])
ALL_LABELS: dict[str, str] = {
    INFLOW_GAUGE[0]: INFLOW_GAUGE[1],
    **{sid: lbl for sid, lbl, _ in STAGE_BOUNDARY_GAUGES},
    **dict(HOLDOUT_GAUGES),
    GATE_CHECK_GAUGE[0]: GATE_CHECK_GAUGE[1],
}

# Three NHDPlus V2 Sutter Slough intake segments digitized eastward toward Sacramento River
FLIP_SUTTER_INTAKE_COMIDS: frozenset[int] = frozenset({15059761, 15059759, 15048131})
# Gated closed intakes (Elk Slough flapgate; Delta Cross Channel closed winter gates) and
# two 15-m recreational boat-marina oxbows on Lower Sacramento (Ida Island / Owl Harbor)
EXCLUDED_COMIDS: frozenset[int] = frozenset(
    {
        15048097,  # Elk Slough gated culvert
        15048403,  # Delta Cross Channel gated intake
        15059805,  # Delta Cross Channel canal
        15048241,  # Owl Harbor marina loop
        15048239,  # Ida Island marina loop
        15046507,
        15046469,
        15048237,
        15048227,
    }
)


def _fetch_json(url: str, cache_path: Path) -> dict[str, Any]:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))
    req = urllib.request.Request(url, headers={"User-Agent": "hydro-sacramento-benchmark/0.1"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data: dict[str, Any] = json.load(resp)
    cache_path.write_text(json.dumps(data), encoding="utf-8")
    time.sleep(0.20)
    return data


def _fetch_paginated_features(url: str, cache_dir: Path, prefix: str) -> list[dict[str, Any]]:
    features: list[dict[str, Any]] = []
    page = 0
    next_url: str | None = url
    while next_url is not None:
        data = _fetch_json(next_url, cache_dir / f"{prefix}_p{page}.json")
        features.extend(data.get("features", []))
        next_url = None
        for link in data.get("links", []):
            if link.get("rel") == "next" and link.get("href"):
                next_url = str(link["href"])
                break
        page += 1
    return features


def fetch_inputs(cache_dir: Path) -> None:
    """Download and cache NHDPlus V2 flowlines/polygons and 15-min USGS OGC hydrographs."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    ids_csv = ",".join(ALL_IDS)
    _fetch_json(
        f"{OGC}/monitoring-locations/items?f=json&limit=100&id={urllib.parse.quote(ids_csv)}",
        cache_dir / "monitoring_locations.json",
    )

    xmin, ymin, xmax, ymax = BBOX_WGS84
    cql_bbox = f"BBOX(the_geom,{xmin},{ymin},{xmax},{ymax},'EPSG:4326')"
    for layer, fname in (
        ("wmadata:nhdflowline_network", "nhdflowline_bbox.json"),
        ("wmadata:nhdarea", "nhdarea_bbox.json"),
    ):
        url = (
            f"{WFS}?service=WFS&version=2.0.0&request=GetFeature"
            f"&typeNames={layer}&outputFormat=application/json"
            f"&CQL_FILTER={urllib.parse.quote(cql_bbox)}"
        )
        _fetch_json(url, cache_dir / fname)

    # Fetch 15-minute discharge (00060) and stage (00065 / 63160) series
    series_specs: list[tuple[str, str]] = [
        (INFLOW_GAUGE[0], "00060"),
        (GATE_CHECK_GAUGE[0], "00060"),
        ("USGS-11455420", "00060"),
    ]
    for sid, _, pcode in STAGE_BOUNDARY_GAUGES:
        series_specs.append((sid, pcode))
    for sid in HOLDOUT_IDS:
        series_specs.append((sid, "00060"))
        series_specs.append((sid, "00065"))

    for sid, pcode in series_specs:
        if not list(cache_dir.glob(f"cont_{sid}_{pcode}_p*.json")):
            url = (
                f"{OGC}/continuous/items?f=json&limit=10000"
                f"&monitoring_location_id={sid}&parameter_code={pcode}&time={urllib.parse.quote(WINDOW_ISO)}"
            )
            _fetch_paginated_features(url, cache_dir, f"cont_{sid}_{pcode}")


def stage_sword_and_based_priors(cache_dir: Path, sword_db: Path, based_dir: Path) -> None:
    """Extract Northern Sacramento SWORD v17c reaches (read-only) and HUC-1802 BASED priors."""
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
            WHERE x BETWEEN -121.75 AND -121.45
              AND y BETWEEN 38.08 AND 38.52
            ORDER BY y DESC
            """
        ).fetchdf()
    df_sword["geom_wkb"] = [bytes(b) for b in df_sword["geom_wkb"]]
    df_sword.to_parquet(cache_dir / "sword_v17c_sacramento.parquet", index=False)

    # Regional Sacramento Valley (HUC-1802: 1137*..1145*) BASED Qbf records + USGS drainage areas
    df_qbf = pd.read_parquet(based_dir / "data" / "qbf_lp3.parquet")
    df_qbf["site_no"] = df_qbf["site_no"].astype(str).str.zfill(8)
    sac_prefixes = tuple(f"{p}" for p in range(1137, 1146))
    delta_exclude = {sid.replace("USGS-", "") for sid in ALL_IDS}
    df_sac = df_qbf[df_qbf["site_no"].str.startswith(sac_prefixes) & (~df_qbf["site_no"].isin(delta_exclude))].copy()

    sids_qbf = [f"USGS-{s}" for s in df_sac["site_no"].tolist()]
    locs_qbf = _fetch_json(
        f"{OGC}/monitoring-locations/items?f=json&limit=200&id={urllib.parse.quote(','.join(sids_qbf[:95]))}",
        cache_dir / "based_qbf_locations.json",
    )
    da_lookup: dict[str, float] = {}
    for feat in locs_qbf.get("features", []):
        props = feat["properties"]
        sno = str(feat["id"]).replace("USGS-", "")
        if props.get("drainage_area") is not None:
            da_lookup[sno] = float(props["drainage_area"]) * 2.589988
    df_sac["da_km2"] = df_sac["site_no"].map(da_lookup)
    df_sac = df_sac[df_sac["da_km2"].notna() & (df_sac["da_km2"] >= 500.0) & (df_sac["qbf_m3s"] >= 30.0)].copy()
    df_sac.to_parquet(cache_dir / "based_qbf_sacramento.parquet", index=False)

    out_json = cache_dir / "based_model_v2.json"
    willamette_cached_json = REPO_ROOT / "bench-results" / "willamette" / "_cache" / "based_model_v2.json"
    if not out_json.exists():
        if willamette_cached_json.exists():
            shutil.copyfile(willamette_cached_json, out_json)
        else:
            dump_code = (
                f"import xgboost as xgb; b = xgb.Booster(); b.load_model('based_model_v2.ubj'); "
                f"b.save_model({str(out_json.resolve())!r})"
            )
            subprocess.run(
                ["uv", "run", "--project", str(based_dir), "python", "-c", dump_code],
                cwd=str(based_dir),
                check=True,
            )


def _require_cache(cache_dir: Path) -> None:
    required = [
        cache_dir / "monitoring_locations.json",
        cache_dir / "nhdflowline_bbox.json",
        cache_dir / "nhdarea_bbox.json",
        cache_dir / "sword_v17c_sacramento.parquet",
        cache_dir / "based_qbf_sacramento.parquet",
        cache_dir / "based_model_v2.json",
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing cached Sacramento Delta input ({missing[0]}); run with `--fetch --stage-priors` first."
        )


def _load_series_15min(
    cache_dir: Path,
    site_id: str,
    pcode: str,
    grid: pd.DatetimeIndex,
    *,
    extra_dir: Path | None = None,
) -> np.ndarray:
    files = sorted(cache_dir.glob(f"cont_{site_id}_{pcode}_p*.json"))
    if extra_dir is not None and extra_dir.exists():
        files = [*files, *sorted(extra_dir.glob(f"cont_{site_id}_{pcode}_p*.json"))]
    if not files:
        raise FileNotFoundError(f"Missing cached continuous series for {site_id} ({pcode}) in {cache_dir}")
    times: list[pd.Timestamp] = []
    vals: list[float] = []
    for fp in files:
        for f in json.loads(fp.read_text(encoding="utf-8"))["features"]:
            if f["properties"].get("value") is not None:
                ts_val = pd.Timestamp(f["properties"]["time"]).tz_convert("UTC")
                if isinstance(ts_val, pd.Timestamp):
                    times.append(ts_val)
                    vals.append(float(f["properties"]["value"]))
    df = pd.DataFrame({"timestamp": times, "value": vals}).drop_duplicates("timestamp").sort_values("timestamp")
    s0 = df.set_index("timestamp")["value"]
    aligned = s0.reindex(s0.index.union(grid)).interpolate("time").bfill().ffill().reindex(grid)
    return aligned.to_numpy(dtype=np.float64)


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


def _isotonic_increasing(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Project `y` onto the monotone non-decreasing cone ordered by `x` (Pool-Adjacent-Violators)."""
    order = np.argsort(x, kind="mergesort")
    y_sorted = y[order].astype(np.float64)
    # Pool-adjacent-violators L2 isotonic regression
    blocks: list[list[float]] = [[float(v), 1.0] for v in y_sorted]  # [sum, count]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] / blocks[i][1] > blocks[i + 1][0] / blocks[i + 1][1]:
            blocks[i][0] += blocks[i + 1][0]
            blocks[i][1] += blocks[i + 1][1]
            blocks.pop(i + 1)
            if i > 0:
                i -= 1
        else:
            i += 1
    fitted_sorted = np.empty_like(y_sorted)
    pos = 0
    for total, cnt in blocks:
        n_b = int(round(cnt))
        fitted_sorted[pos : pos + n_b] = total / cnt
        pos += n_b
    out = np.empty_like(y_sorted)
    out[order] = fitted_sorted
    return out


def _apex_anchored_estuarine_depths(
    w90_arr: np.ndarray,
    w90_apex: float,
    d_apex_bar: float,
    *,
    f_exp: float = 0.38,
    b_w_exp: float = 0.85,
    max_width_ratio: float = 1.35,
) -> np.ndarray:
    """Scale estuarine distributary bankfull mean depth from the river-dominated delta apex."""
    if w90_apex <= 0.0 or d_apex_bar <= 0.0:
        raise ValueError(
            f"Estuarine depth scaling requires positive apex width ({w90_apex}) and depth ({d_apex_bar}); "
            "check apex COMID geometry and BASED v2 evaluation."
        )
    if np.any(w90_arr <= 0.0):
        raise ValueError(
            f"Estuarine depth scaling requires all reach widths w90_arr > 0 (min={float(np.min(w90_arr)):.3f}); "
            "check SWORD/NHDArea width conditioning."
        )
    w90_eff = np.minimum(w90_arr, max_width_ratio * w90_apex)
    return d_apex_bar * ((w90_eff / w90_apex) ** (f_exp / b_w_exp))


def _sample_water_polygon_width(line: LineString, water_poly: Any) -> float:
    length = float(line.length)
    if length < 5.0:
        return float("nan")
    widths: list[float] = []
    for frac in np.linspace(0.05, 0.95, 19):
        d = float(frac) * length
        p0 = line.interpolate(d)
        pa = line.interpolate(max(0.0, d - 15.0))
        pb = line.interpolate(min(length, d + 15.0))
        dx, dy = pb.x - pa.x, pb.y - pa.y
        norm = float(np.hypot(dx, dy))
        if norm < 1e-6:
            continue
        nx_v, ny_v = -dy / norm, dx / norm
        ray = LineString([(p0.x - 450.0 * nx_v, p0.y - 450.0 * ny_v), (p0.x + 450.0 * nx_v, p0.y + 450.0 * ny_v)])
        inter = ray.intersection(water_poly)
        segs = [inter] if inter.geom_type == "LineString" else (list(inter.geoms) if hasattr(inter, "geoms") else [])
        containing = [float(s.length) for s in segs if s.geom_type == "LineString" and float(s.distance(p0)) < 12.0]
        if containing:
            widths.append(min(containing))
    return float(np.median(widths)) if widths else float("nan")


def _solve_steady_circuit(
    nodes: list[int],
    u_arr: np.ndarray,
    v_arr: np.ndarray,
    conductance: np.ndarray,
    inflows: dict[int, float],
    dirichlet_heads: dict[int, float],
) -> np.ndarray:
    """Solve linear steady `rivercircuits` nodal equation `L(G) * eta = q_ext`."""
    n_idx = {n: i for i, n in enumerate(nodes)}
    nv = len(nodes)
    mat = lil_matrix((nv, nv), dtype=np.float64)
    rhs = np.zeros(nv, dtype=np.float64)
    for n, q_in in inflows.items():
        rhs[n_idx[n]] += q_in
    for e_i in range(len(u_arr)):
        ia = n_idx[int(u_arr[e_i])]
        ib = n_idx[int(v_arr[e_i])]
        g = float(conductance[e_i])
        mat[ia, ia] += g
        mat[ib, ib] += g
        mat[ia, ib] -= g
        mat[ib, ia] -= g
    for n, h_fixed in dirichlet_heads.items():
        idx = n_idx[n]
        mat.rows[idx] = [idx]
        mat.data[idx] = [1.0]
        rhs[idx] = h_fixed
    return np.asarray(spsolve(mat.tocsr(), rhs), dtype=np.float64)


def compute_metrics(obs: np.ndarray, sim: np.ndarray) -> dict[str, float]:
    """Compute NSE, KGE, RMSE, Wave (anomaly) RMSE, and bias on full 15-minute series."""
    err = sim - obs
    rmse = float(np.sqrt(np.mean(err**2)))
    bias = float(np.mean(err))
    anom_err = (sim - np.mean(sim)) - (obs - np.mean(obs))
    anom_rmse = float(np.sqrt(np.mean(anom_err**2)))
    denom = float(np.sum((obs - np.mean(obs)) ** 2))
    nse = 1.0 - float(np.sum(err**2)) / denom if denom > 0.0 else float("nan")
    r = float(np.corrcoef(obs, sim)[0, 1]) if np.std(sim) > 0.0 and np.std(obs) > 0.0 else 0.0
    alpha = float(np.std(sim) / np.std(obs)) if np.std(obs) > 0.0 else 1.0
    beta = float(np.mean(sim) / np.mean(obs)) if abs(float(np.mean(obs))) > 1e-9 else 1.0
    kge = float(1.0 - np.sqrt((r - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2))
    pct_bias = 100.0 * bias / float(np.mean(obs)) if abs(float(np.mean(obs))) > 1e-9 else float("nan")
    return {
        "nse": nse,
        "kge": kge,
        "rmse": rmse,
        "anom_rmse": anom_rmse,
        "bias": bias,
        "pct_bias": pct_bias,
        "obs_min": float(np.min(obs)),
        "obs_mean": float(np.mean(obs)),
        "obs_max": float(np.max(obs)),
        "sim_min": float(np.min(sim)),
        "sim_mean": float(np.mean(sim)),
        "sim_max": float(np.max(sim)),
    }


def _extract_dead_end_shunt_components(
    candidate_edges: list[tuple[int, int, int, float]],
    core_nodes: set[int],
    boundary_nodes: set[int],
    *,
    min_leaf_m: float = 800.0,
    min_component_m: float = 2000.0,
) -> list[tuple[int, list[int]]]:
    """Extract tree-rooted dead-end shunt sloughs touching strictly one interior core node.

    Components touching >= 2 core nodes (unmodeled weir bypass loops) or external boundary
    ports are excluded, and short degree-1 leaf stubs (< min_leaf_m) are iteratively pruned
    so junction-bounded stubs cannot restrict the global explicit CFL step.
    """
    edge_by_cid: dict[int, tuple[int, int, float]] = {}
    undir_adj: dict[int, list[int]] = defaultdict(list)
    for cid, u, v, length_m in candidate_edges:
        edge_by_cid[cid] = (u, v, length_m)
        undir_adj[u].append(cid)
        undir_adj[v].append(cid)

    seen: set[int] = set()
    retained: list[tuple[int, list[int]]] = []
    for start_cid in sorted(edge_by_cid):
        if start_cid in seen:
            continue
        comp_cids: set[int] = {start_cid}
        seen.add(start_cid)
        touched_core: set[int] = set()
        touched_boundary: set[int] = set()
        queue: deque[int] = deque([start_cid])
        while queue:
            cur = queue.popleft()
            cu, cv, _ = edge_by_cid[cur]
            for node in (cu, cv):
                if node in boundary_nodes:
                    touched_boundary.add(node)
                elif node in core_nodes:
                    touched_core.add(node)
                else:
                    for nxt_cid in undir_adj.get(node, ()):
                        if nxt_cid not in comp_cids:
                            comp_cids.add(nxt_cid)
                            seen.add(nxt_cid)
                            queue.append(nxt_cid)

        if len(touched_core) != 1 or touched_boundary:
            continue
        root_node = next(iter(touched_core))

        active = set(comp_cids)
        changed = True
        while changed:
            changed = False
            deg: dict[int, int] = defaultdict(int)
            for cid in active:
                cu, cv, _ = edge_by_cid[cid]
                deg[cu] += 1
                deg[cv] += 1
            for cid in list(active):
                cu, cv, length_m = edge_by_cid[cid]
                is_leaf = (cu != root_node and deg[cu] == 1) or (cv != root_node and deg[cv] == 1)
                if is_leaf and length_m < min_leaf_m:
                    active.remove(cid)
                    changed = True

        total_m = sum(edge_by_cid[cid][2] for cid in active)
        if active and total_m >= min_component_m:
            retained.append((root_node, sorted(active)))

    return retained


def build_sacramento_delta_case(
    cache_dir: Path,
    *,
    window_end: str = WINDOW_END,
    extra_series_dir: Path | None = None,
    extra_gauges: gpd.GeoDataFrame | None = None,
) -> tuple[
    hydro.Network,
    gpd.GeoDataFrame,
    gpd.GeoDataFrame,
    pd.DatetimeIndex,
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    dict[str, Any],
]:
    """Assemble the 48-COMID Northern Sacramento distributary & loop network from SWORD + rivercircuits + BASED."""
    _require_cache(cache_dir)
    nhd_feats = json.loads((cache_dir / "nhdflowline_bbox.json").read_text(encoding="utf-8"))["features"]
    area_feats = json.loads((cache_dir / "nhdarea_bbox.json").read_text(encoding="utf-8"))["features"]
    locs: dict[str, dict[str, Any]] = {
        str(f["id"]): f
        for f in json.loads((cache_dir / "monitoring_locations.json").read_text(encoding="utf-8"))["features"]
    }
    grid = pd.date_range(WINDOW_START, window_end, freq="15min")

    # Load 15-minute USGS boundary and holdout series
    obs_q: dict[str, np.ndarray] = {}
    obs_wse: dict[str, np.ndarray] = {}
    obs_q[INFLOW_GAUGE[0]] = (
        _load_series_15min(cache_dir, INFLOW_GAUGE[0], "00060", grid, extra_dir=extra_series_dir) * CFS
    )
    obs_q[GATE_CHECK_GAUGE[0]] = (
        _load_series_15min(cache_dir, GATE_CHECK_GAUGE[0], "00060", grid, extra_dir=extra_series_dir) * CFS
    )
    obs_q["USGS-11455420"] = (
        _load_series_15min(cache_dir, "USGS-11455420", "00060", grid, extra_dir=extra_series_dir) * CFS
    )
    for sid, _, pcode in STAGE_BOUNDARY_GAUGES:
        obs_wse[sid] = _load_series_15min(cache_dir, sid, pcode, grid, extra_dir=extra_series_dir) * FT
    for sid in HOLDOUT_IDS:
        obs_q[sid] = _load_series_15min(cache_dir, sid, "00060", grid, extra_dir=extra_series_dir) * CFS
        obs_wse[sid] = _load_series_15min(cache_dir, sid, "00065", grid, extra_dir=extra_series_dir) * FT

    # Verify Delta Cross Channel gates are closed over the entire window
    max_dcc_q = float(np.max(np.abs(obs_q[GATE_CHECK_GAUGE[0]])))
    if max_dcc_q > 1.0:
        raise ValueError(f"Expected closed Delta Cross Channel gates, found |Q|={max_dcc_q:.2f} m3/s")

    # 1. Extract clean connected directed subgraph from NHDPlus V2
    by_cid: dict[int, dict[str, Any]] = {}
    fwd_adj: dict[int, list[int]] = defaultdict(list)
    bwd_adj: dict[int, list[int]] = defaultdict(list)
    directed_edges: list[tuple[int, int, int]] = []
    for f in nhd_feats:
        p = f["properties"]
        cid = int(p["comid"])
        if cid in EXCLUDED_COMIDS:
            continue
        u = int(round(float(p["fromnode"])))
        v = int(round(float(p["tonode"])))
        raw_g = shape(f["geometry"])
        geom = linemerge(raw_g) if isinstance(raw_g, MultiLineString) else raw_g
        if not isinstance(geom, LineString):
            continue
        if cid in FLIP_SUTTER_INTAKE_COMIDS:
            u, v = v, u
            geom = LineString(list(geom.coords)[::-1])
        by_cid[cid] = {
            "comid": cid,
            "gnis_name": str(p.get("gnis_name") or ("Sutter Slough" if cid in FLIP_SUTTER_INTAKE_COMIDS else "")),
            "ftype": str(p.get("ftype") or ""),
            "u": u,
            "v": v,
            "totdasqkm": max(float(p.get("totdasqkm") or 1.0), 1.0),
            "geometry": geom,
        }
        fwd_adj[u].append(v)
        bwd_adj[v].append(u)
        directed_edges.append((u, v, cid))

    def _reachable(adj: dict[int, list[int]], seeds: tuple[int, ...]) -> set[int]:
        seen: set[int] = set(seeds)
        q: deque[int] = deque(seeds)
        while q:
            cur = q.popleft()
            for nxt in adj.get(cur, ()):
                if nxt not in seen:
                    seen.add(nxt)
                    q.append(nxt)
        return seen

    # Directed reachability between external ports:
    # Sources: Freeport (10045726), Cache Slough at S Liberty Island (10045671)
    # Sinks: Rio Vista (10045700), Georgiana Slough mouth at Mokelumne (10004167)
    fwd_nodes = _reachable(fwd_adj, (10045726, 10045671))
    bwd_nodes = _reachable(bwd_adj, (10045700, 10004167))
    core_nodes_set = fwd_nodes & bwd_nodes
    core_cids = sorted(cid for u, v, cid in directed_edges if u in core_nodes_set and v in core_nodes_set)

    gdf_nhd = gpd.GeoDataFrame([by_cid[c] for c in core_cids], crs="EPSG:4269").to_crs("EPSG:32610")

    # Project all gauge points to EPSG:32610 and trim entry/exit reaches to exact gauge coordinates
    gauge_pts_gdf = gpd.GeoDataFrame(
        [
            {
                "name": sid,
                "label": ALL_LABELS[sid],
                "role": (
                    "inflow"
                    if sid == INFLOW_GAUGE[0]
                    else ("stage_boundary" if sid in BOUNDARY_IDS else ("holdout" if sid in HOLDOUT_IDS else "gate"))
                ),
                "geometry": Point(*locs[sid]["geometry"]["coordinates"]),
            }
            for sid in ALL_IDS
        ],
        crs="EPSG:4326",
    ).to_crs("EPSG:32610")
    pt_by_sid = {str(r["name"]): r.geometry for _, r in gauge_pts_gdf.iterrows()}

    # Trim Freeport (15048349 left), S Liberty Island (15048187 left), and Rio Vista (15048247 right)
    # so boundary conditions apply at 0 m offset from each station
    trimmed_geoms = list(gdf_nhd.geometry)
    cid_to_idx = {int(c): i for i, c in enumerate(gdf_nhd["comid"].tolist())}
    for trim_cid, trim_sid, keep_side in (
        (15048349, "USGS-11447650", "downstream"),
        (15048187, "USGS-11455315", "downstream"),
        (15048247, "USGS-11455420", "upstream"),
    ):
        idx = cid_to_idx[trim_cid]
        g_line = trimmed_geoms[idx]
        d_proj = float(g_line.project(pt_by_sid[trim_sid]))
        if keep_side == "downstream" and 0.0 < d_proj < g_line.length - 50.0:
            sub_g = substring(g_line, d_proj, g_line.length)
            if isinstance(sub_g, LineString):
                trimmed_geoms[idx] = sub_g
        elif keep_side == "upstream" and 50.0 < d_proj < g_line.length:
            sub_g = substring(g_line, 0.0, d_proj)
            if isinstance(sub_g, LineString):
                trimmed_geoms[idx] = sub_g
    gdf_nhd["geometry"] = trimmed_geoms

    # 2. Remote-sensing channel widths: SWORD v17c primary + USGS NHDPlus water-polygon bank fallback
    gdf_area = gpd.GeoDataFrame(
        [
            {
                "ftype": str(f["properties"].get("ftype") or ""),
                "areasqkm": float(f["properties"].get("areasqkm") or 0.0),
                "geometry": shape(f["geometry"]),
            }
            for f in area_feats
        ],
        crs="EPSG:4326",
    ).to_crs("EPSG:32610")
    water_poly = unary_union(
        gdf_area[
            (gdf_area["ftype"].isin(["StreamRiver", "CanalDitch"])) & (gdf_area["areasqkm"] >= 0.25)
        ].geometry.tolist()
    )

    n_reaches = len(gdf_nhd)
    u_arr = gdf_nhd["u"].to_numpy(dtype=np.int64)
    v_arr = gdf_nhd["v"].to_numpy(dtype=np.int64)
    len_arr = gdf_nhd.geometry.length.to_numpy(dtype=np.float64)
    cids_arr = gdf_nhd["comid"].to_numpy(dtype=np.int64)

    poly_w = np.array([_sample_water_polygon_width(g, water_poly) for g in gdf_nhd.geometry], dtype=np.float64)
    # Fill any short bridge/polygon-tile NaNs via graph-Laplacian interpolation on log(width)
    edges_at_node: dict[int, list[int]] = defaultdict(list)
    for i, (u, v) in enumerate(zip(u_arr, v_arr)):
        edges_at_node[int(u)].append(i)
        edges_at_node[int(v)].append(i)

    w_mat = lil_matrix((n_reaches, n_reaches), dtype=np.float64)
    w_rhs = np.zeros(n_reaches, dtype=np.float64)
    for i in range(n_reaches):
        if np.isfinite(poly_w[i]) and poly_w[i] > 15.0:
            # Downweight short confluence-polygon stubs (<250 m) whose ray crosses wide confluences
            wt = 1.0 if len_arr[i] >= 250.0 else 0.05
            w_mat[i, i] += wt
            w_rhs[i] = wt * np.log(poly_w[i])
        else:
            w_mat[i, i] += 1e-4
            w_rhs[i] = 1e-4 * np.log(80.0)
    for inc in edges_at_node.values():
        if len(inc) == 2:
            a_i, b_i = inc[0], inc[1]
            w_mat[a_i, a_i] += 0.5
            w_mat[b_i, b_i] += 0.5
            w_mat[a_i, b_i] -= 0.5
            w_mat[b_i, a_i] -= 0.5
        elif len(inc) >= 3:
            for a_k in range(len(inc)):
                for b_k in range(a_k + 1, len(inc)):
                    a_i, b_i = inc[a_k], inc[b_k]
                    w_mat[a_i, a_i] += 0.05
                    w_mat[b_i, b_i] += 0.05
                    w_mat[a_i, b_i] -= 0.05
                    w_mat[b_i, a_i] -= 0.05
    poly_w_filled = np.exp(np.asarray(spsolve(w_mat.tocsr(), w_rhs), dtype=np.float64))
    for i in range(n_reaches):
        if not np.isfinite(poly_w[i]) or len_arr[i] < 200.0:
            poly_w[i] = poly_w_filled[i]

    # Match SWORD v17c reaches strictly by multi-point centerline proximity (<= 140 m)
    df_sw = pd.read_parquet(cache_dir / "sword_v17c_sacramento.parquet")
    df_sw["geometry"] = [from_wkb(bytes(b)) for b in df_sw["geom_wkb"]]
    gdf_sw = gpd.GeoDataFrame(df_sw.drop(columns=["geom_wkb"]), geometry="geometry", crs="EPSG:4326").to_crs(
        "EPSG:32610"
    )
    gdf_sw = gdf_sw[gdf_sw["wse_obs_p50"].notna() & gdf_sw["width_obs_p90"].notna()].copy()

    matched_rows: list[pd.Series | None] = [None] * n_reaches
    w90_to_poly_ratios: list[float] = []
    for i in range(n_reaches):
        if len_arr[i] < 250.0:
            continue
        g_i = gdf_nhd.geometry.iloc[i]
        sample_pts = [g_i.interpolate(f, normalized=True) for f in (0.25, 0.50, 0.75)]
        med_dists = gdf_sw.geometry.apply(lambda sg: float(np.median([sg.distance(p) for p in sample_pts])))
        best_idx = med_dists.idxmin()
        if float(med_dists.loc[best_idx]) <= 140.0:
            cand = gdf_sw.loc[best_idx]
            w_ratio = float(cand["width_obs_p90"]) / max(poly_w[i], 15.0)
            if 0.65 <= w_ratio <= 1.85:
                matched_rows[i] = cand
                w90_to_poly_ratios.append(w_ratio)

    # Empirical bankfull-to-MLLW polygon width ratio learned directly from matched SWORD reaches
    poly_to_w90 = float(np.median(w90_to_poly_ratios)) if w90_to_poly_ratios else 1.20

    w10_arr = np.zeros(n_reaches, dtype=np.float64)
    w10_sw_raw = np.zeros(n_reaches, dtype=np.float64)
    w90_arr = np.zeros(n_reaches, dtype=np.float64)
    dh_arr = np.zeros(n_reaches, dtype=np.float64)
    sw_wse_p90 = np.full(n_reaches, np.nan, dtype=np.float64)
    sw_slope = np.full(n_reaches, np.nan, dtype=np.float64)
    sw_reliable = np.zeros(n_reaches, dtype=bool)
    is_tidal_sword = bool((gdf_sw["lakeflag"] == 3).mean() > 0.5)
    matched_sword_count = 0

    for i in range(n_reaches):
        matched_row = matched_rows[i]
        if matched_row is not None:
            matched_sword_count += 1
            w90_arr[i] = float(matched_row["width_obs_p90"])
            w10_sw_raw[i] = max(float(matched_row["width_obs_p10"]), 0.50 * poly_w[i])
            # Guard narrow tree-lined reaches against KaRIn low-flow dark-water layover drop-outs
            w10_arr[i] = max(float(matched_row["width_obs_p10"]), 0.75 * min(float(matched_row["width"]), poly_w[i]))
            dh_arr[i] = float(np.clip(float(matched_row["wse_obs_p90"] - matched_row["wse_obs_p10"]), 0.80, 4.0))
            if pd.notna(matched_row["wse_obs_p90"]):
                sw_wse_p90[i] = float(matched_row["wse_obs_p90"])
            if pd.notna(matched_row["slope_obs_adj"]) and float(matched_row["slope_obs_adj"]) > 0.0:
                sw_slope[i] = float(matched_row["slope_obs_adj"])
                sw_reliable[i] = bool(matched_row["slope_obs_reliable"])
        else:
            # USGS 1:24k NHDPlus polygons represent MLLW low-water shoreline (`W_10`)
            w10_arr[i] = poly_w[i]
            w10_sw_raw[i] = poly_w[i]
            w90_arr[i] = poly_to_w90 * poly_w[i]
            dh_arr[i] = 1.80

    # Engineered riprap levee side-slopes across Delta channels (`1.5H:1V` to `3.5H:1V`);
    # any SWOT-observed intertidal width expansion beyond `z_arr` enters compound dead storage (`z_swot_excess`)
    z_arr = np.clip(0.5 * (w90_arr - w10_arr) / dh_arr, 1.5, 3.5)
    z_swot_raw = np.where(
        [m is not None for m in matched_rows],
        0.5 * np.maximum(0.0, w90_arr - w10_sw_raw) / dh_arr,
        z_arr,
    )
    core_storage_slope = np.clip(z_swot_raw - z_arr, 0.0, 20.0)

    # 3. Regional Sacramento Valley BASED Q_bf(A_d) fit (strictly outside the Delta!)
    df_qbf = pd.read_parquet(cache_dir / "based_qbf_sacramento.parquet")
    log_da = np.log10(df_qbf["da_km2"].to_numpy(dtype=np.float64))
    log_qbf = np.log10(df_qbf["qbf_m3s"].to_numpy(dtype=np.float64))
    b_qbf, a_qbf = np.polyfit(log_da, log_qbf, 1)
    qbf_rmse_dex = float(np.sqrt(np.mean((log_qbf - (a_qbf + b_qbf * log_da)) ** 2)))
    freeport_da_km2 = float(gdf_nhd.loc[cid_to_idx[15048349], "totdasqkm"])
    qbf_apex = float((10.0**a_qbf) * (freeport_da_km2**b_qbf))

    # Geoid-to-NAVD88 anchor strictly at the Rio Vista tidal outlet boundary (`77443000025` + `USGS-11455420`)
    rv_sw = gdf_sw[gdf_sw["reach_id"] == 77443000025].iloc[0]
    rv_low_navd88 = float(np.percentile(obs_wse["USGS-11455420"], 50))
    geoid_shift_m = rv_low_navd88 - float(rv_sw["wse_obs_p50"])
    eta_out_bf = float(rv_sw["wse_obs_p90"]) + geoid_shift_m

    # 4. Savenije tidal-river width scaling + monotone BASED v2 bathymetry + SWORD longitudinal WSE anchor
    based_json = json.loads((cache_dir / "based_model_v2.json").read_text(encoding="utf-8"))
    nodes_sorted = sorted(core_nodes_set)
    n_idx_map = {n: i for i, n in enumerate(nodes_sorted)}

    # Savenije (2005) estuarine hydraulic geometry (b_w = 0.85 => Q_bf ~ W^1.18) when SWORD `lakeflag == 3`
    # vs upland Leopold-Maddock scaling (b_w = 0.60 => Q_bf ~ W^1.65) on non-tidal networks
    width_q_exp = 1.18 if is_tidal_sword else 1.65
    w90_apex = float(w90_arr[cid_to_idx[15048349]])
    q_bf_geom = np.minimum(qbf_apex * ((w90_arr / w90_apex) ** width_q_exp), 1.15 * qbf_apex)

    q_50_geom = 0.35 * q_bf_geom
    s_50_prior = np.where(sw_reliable & np.isfinite(sw_slope), sw_slope, 2.2e-5)
    s_bf_prior = np.clip(s_50_prior * 3.0, 4.5e-5, 2.5e-4)

    if is_tidal_sword:
        # Evaluate BASED v2 strictly at the river-dominated delta apex (Freeport) where unidirectional
        # flood scaling holds, then scale tidal distributary mean depth via Savenije-Parker regime
        # geometry d_bar_bf = d_apex * (W_eff / W_apex)^(f / b_w), with f = 0.38, b_w = 0.85
        apex_idx = cid_to_idx[15048349]
        d_apex_bar = float(
            _eval_based_v2(
                based_json,
                np.array([qbf_apex], dtype=np.float64),
                np.array([w90_apex], dtype=np.float64),
                np.array([float(s_bf_prior[apex_idx])], dtype=np.float64),
            )[0]
        )
        d_bar_bf = _apex_anchored_estuarine_depths(w90_arr, w90_apex, d_apex_bar)
    else:
        # Project BASED v2 depths onto monotone non-decreasing depth(W_90) on upland networks
        d_bar_raw = _eval_based_v2(based_json, q_bf_geom, w90_arr, s_bf_prior)
        w90_eff_for_depth = np.minimum(w90_arr, 1.25 * w90_apex)
        d_bar_bf = _isotonic_increasing(w90_eff_for_depth, d_bar_raw)

    a_bf = w90_arr * d_bar_bf
    w0_arr = np.maximum(0.72 * w10_arr, w90_arr - 2.0 * z_arr * (0.55 * d_bar_bf))
    d_bf_trap = (-w0_arr + np.sqrt(w0_arr**2 + 4.0 * z_arr * a_bf)) / (2.0 * z_arr)
    p_bf = w0_arr + 2.0 * d_bf_trap * np.sqrt(1.0 + z_arr**2)
    g_bf = a_bf * ((a_bf / p_bf) ** (2.0 / 3.0))

    # Quantile-consistent SWOT + BASED friction on reliable SWORD reaches at median flow (Q_50, W_50, S_50)
    d_50_est = np.maximum(0.68 * d_bf_trap, d_bf_trap - 0.85 * dh_arr)
    a_50_est = d_50_est * (w0_arr + z_arr * d_50_est)
    p_50_est = w0_arr + 2.0 * d_50_est * np.sqrt(1.0 + z_arr**2)
    g_50_est = a_50_est * ((a_50_est / p_50_est) ** (2.0 / 3.0))

    rel_mask = sw_reliable & np.isfinite(sw_slope)
    kappa_rel = g_50_est[rel_mask] * np.sqrt(sw_slope[rel_mask]) / np.maximum(q_50_geom[rel_mask], 25.0)
    kappa_med_rel = float(np.clip(np.median(kappa_rel), 0.018, 0.042)) if len(kappa_rel) > 0 else 0.027

    smoothness = 0.60
    k_mat = lil_matrix((n_reaches, n_reaches), dtype=np.float64)
    k_rhs = np.zeros(n_reaches, dtype=np.float64)
    for i in range(n_reaches):
        if rel_mask[i]:
            ki = float(np.clip(g_50_est[i] * np.sqrt(sw_slope[i]) / max(q_50_geom[i], 25.0), 0.017, 0.045))
            k_mat[i, i] += 1.0
            k_rhs[i] = 1.0 * np.log(ki)
        else:
            k_mat[i, i] += 0.05
            k_rhs[i] = 0.05 * np.log(kappa_med_rel)
    for inc in edges_at_node.values():
        for a_k in range(len(inc)):
            for b_k in range(a_k + 1, len(inc)):
                ia, ib = inc[a_k], inc[b_k]
                k_mat[ia, ia] += smoothness
                k_mat[ib, ib] += smoothness
                k_mat[ia, ib] -= smoothness
                k_mat[ib, ia] -= smoothness
    kappa_prior = np.exp(np.asarray(spsolve(k_mat.tocsr(), k_rhs), dtype=np.float64))

    # Smooth nodal bankfull water-surface profile anchored directly to SWORD `wse_obs_p90 + geoid_shift`
    # (extrapolated by +0.35 * dh_90_10 from 90th-percentile daily SWOT stage to 2-yr bankfull flood stage)
    nv = len(nodes_sorted)
    h_mat = lil_matrix((nv, nv), dtype=np.float64)
    h_rhs = np.zeros(nv, dtype=np.float64)
    for e_i in range(n_reaches):
        ia = n_idx_map[int(u_arr[e_i])]
        ib = n_idx_map[int(v_arr[e_i])]
        wt_len = 1000.0 / max(float(len_arr[e_i]), 100.0)
        h_mat[ia, ia] += wt_len
        h_mat[ib, ib] += wt_len
        h_mat[ia, ib] -= wt_len
        h_mat[ib, ia] -= wt_len
        if np.isfinite(sw_wse_p90[e_i]):
            h_sw_bf = float(sw_wse_p90[e_i]) + geoid_shift_m + 0.35 * float(dh_arr[e_i])
            h_mat[ia, ia] += 0.5
            h_mat[ib, ib] += 0.5
            h_rhs[ia] += 0.5 * h_sw_bf
            h_rhs[ib] += 0.5 * h_sw_bf
    for out_n, h_fix in ((10045700, eta_out_bf), (10004167, eta_out_bf - 0.06)):
        idx_o = n_idx_map[out_n]
        h_mat.rows[idx_o] = [idx_o]
        h_mat.data[idx_o] = [1.0]
        h_rhs[idx_o] = h_fix
    eta_sword_bf = np.asarray(spsolve(h_mat.tocsr(), h_rhs), dtype=np.float64)

    # Solve strictly convex `rivercircuits` Manning-secant circuit for prior flow-partitioning diagnostics
    inflows_bf = {10045726: qbf_apex, 10045671: 0.08 * qbf_apex}
    dirichlet_bf = {10045700: eta_out_bf, 10004167: eta_out_bf - 0.06}

    q_bf_edge = q_bf_geom.copy()
    r_eta_edge = np.zeros(n_reaches, dtype=np.float64)
    for _ in range(15):
        r_eta_edge = (
            (kappa_prior**2) * np.maximum(q_bf_edge, 15.0) * np.maximum(len_arr, 25.0) / np.maximum(g_bf**2, 1.0)
        )
        cond_edge = 1.0 / np.maximum(r_eta_edge, 1e-8)
        eta_rc = _solve_steady_circuit(nodes_sorted, u_arr, v_arr, cond_edge, inflows_bf, dirichlet_bf)
        d_eta = np.array([eta_rc[n_idx_map[int(u)]] - eta_rc[n_idx_map[int(v)]] for u, v in zip(u_arr, v_arr)])
        q_bf_new = np.abs(d_eta) * cond_edge
        q_bf_edge = 0.5 * q_bf_edge + 0.5 * np.maximum(q_bf_new, 10.0)

    # Submerged estuarine bed elevation anchored to SWORD longitudinal flood profile: eta_bed = eta_SWORD_bf - d_bf_trap
    up_bed = np.array([eta_sword_bf[n_idx_map[int(u)]] for u in u_arr], dtype=np.float64) - d_bf_trap
    dn_bed = np.array([eta_sword_bf[n_idx_map[int(v)]] for v in v_arr], dtype=np.float64) - d_bf_trap

    core_gdf = gpd.GeoDataFrame(
        {
            "reach": [f"comid_{int(c)}" for c in cids_arr],
            "comid": cids_arr,
            "gnis_name": gdf_nhd["gnis_name"].tolist(),
            "from_node": u_arr,
            "to_node": v_arr,
            "up_bed": up_bed,
            "dn_bed": dn_bed,
            "width": w0_arr,
            "w90_m": w90_arr,
            "side_slope": z_arr,
            "manning": kappa_prior,
            "storage_depth": 0.60 * d_bf_trap,
            "storage_slope": core_storage_slope,
            "q_bf_m3s": q_bf_edge,
            "d_bf_m": d_bf_trap,
            "resistance_head_s_m2": r_eta_edge,
            "cells": np.maximum(1, np.ceil(len_arr / 350.0).astype(int)),
            "is_shunt": np.zeros(n_reaches, dtype=bool),
            "geometry": gdf_nhd.geometry,
        },
        crs="EPSG:32610",
    )

    # 5. Attach open-water (`ArtificialPath`) dead-end tidal shunt sloughs (Prospect Slough,
    # Shag Slough / Liberty Island, Lower Elk Slough) without perturbing 48-COMID steady priors
    boundary_nodes = {10045726, 10045671, 10045700, 10004167}
    core_cids_set = set(int(c) for c in core_cids)
    shunt_cands_4269 = [
        by_cid[cid] for cid in sorted(by_cid) if cid not in core_cids_set and by_cid[cid]["ftype"] == "ArtificialPath"
    ]
    shunt_rows: list[dict[str, Any]] = []
    if shunt_cands_4269:
        gdf_shunt_all = gpd.GeoDataFrame(shunt_cands_4269, crs="EPSG:4269").to_crs("EPSG:32610")
        shunt_geom_map = {int(r["comid"]): r.geometry for _, r in gdf_shunt_all.iterrows()}
        cand_tuples = [
            (int(r["comid"]), int(r["u"]), int(r["v"]), float(r.geometry.length)) for _, r in gdf_shunt_all.iterrows()
        ]
        shunt_water_poly = unary_union(
            gdf_area[
                gdf_area["ftype"].isin(["StreamRiver", "CanalDitch"]) & (gdf_area["areasqkm"] >= 0.05)
            ].geometry.tolist()
        )
        kappa_shunt = float(np.median(kappa_prior))
        shunt_comps = _extract_dead_end_shunt_components(cand_tuples, core_nodes_set, boundary_nodes)
        for root_node, comp_cids in shunt_comps:
            pw_comp = np.array(
                [_sample_water_polygon_width(shunt_geom_map[c], shunt_water_poly) for c in comp_cids],
                dtype=np.float64,
            )
            valid_pw = pw_comp[np.isfinite(pw_comp) & (pw_comp >= 20.0)]
            if len(valid_pw) == 0:
                continue
            med_pw = float(np.median(valid_pw))
            pw_comp = np.where(np.isfinite(pw_comp) & (pw_comp >= 20.0), pw_comp, med_pw)
            eta_root = float(eta_sword_bf[n_idx_map[root_node]])
            for cid_s, pw_s in zip(comp_cids, pw_comp):
                info_s = by_cid[cid_s]
                geom_s = shunt_geom_map[cid_s]
                len_s = float(geom_s.length)
                d_s = float(np.clip(2.2 + 0.022 * float(pw_s), 3.5, 5.5))
                w0_s = 0.78 * float(pw_s)
                w90_s = 1.18 * float(pw_s)
                a_s = d_s * (w0_s + 2.5 * d_s)
                p_s = w0_s + 2.0 * d_s * np.sqrt(1.0 + 2.5**2)
                g_s = a_s * ((a_s / p_s) ** (2.0 / 3.0))
                r_eta_s = (kappa_shunt**2) * 35.0 * max(len_s, 25.0) / max(g_s**2, 1.0)
                shunt_rows.append(
                    {
                        "reach": f"comid_{cid_s}",
                        "comid": cid_s,
                        "gnis_name": str(info_s["gnis_name"]).strip() or "Tidal shunt slough",
                        "from_node": int(info_s["u"]),
                        "to_node": int(info_s["v"]),
                        "up_bed": eta_root - d_s,
                        "dn_bed": eta_root - d_s,
                        "width": w0_s,
                        "w90_m": w90_s,
                        "side_slope": 2.5,
                        "manning": kappa_shunt,
                        "storage_depth": 0.60 * d_s,
                        "storage_slope": 12.0,
                        "q_bf_m3s": 0.0,
                        "d_bf_m": d_s,
                        "resistance_head_s_m2": r_eta_s,
                        "cells": max(1, int(np.ceil(len_s / 350.0))),
                        "is_shunt": True,
                        "geometry": geom_s,
                    }
                )

    if shunt_rows:
        reaches_gdf = gpd.GeoDataFrame(
            pd.concat([core_gdf, gpd.GeoDataFrame(shunt_rows, crs="EPSG:32610")], ignore_index=True),
            crs="EPSG:32610",
        )
    else:
        reaches_gdf = core_gdf

    # Reflecting wall boundaries on degree-1 blind shunt tips
    node_endpoints: dict[int, list[tuple[str, str]]] = defaultdict(list)
    for _, r in reaches_gdf.iterrows():
        node_endpoints[int(r["from_node"])].append((str(r["reach"]), "left"))
        node_endpoints[int(r["to_node"])].append((str(r["reach"]), "right"))
    wall_rows = [
        {"reach": r_name, "end": side, "kind": "wall"}
        for node_id, eps in node_endpoints.items()
        if len(eps) == 1 and node_id not in boundary_nodes
        for r_name, side in eps
    ]
    wall_df = pd.DataFrame(wall_rows) if wall_rows else None

    # Build 15-minute boundary_series DataFrame (strictly external boundaries only!)
    b_rows: list[dict[str, Any]] = []
    for ts, qv in zip(grid, obs_q["USGS-11447650"]):
        b_rows.append(
            {"reach": "comid_15048349", "end": "left", "kind": "discharge", "timestamp": ts, "value": float(qv)}
        )
    for ts, hv in zip(grid, obs_wse["USGS-11455315"]):
        b_rows.append({"reach": "comid_15048187", "end": "left", "kind": "stage", "timestamp": ts, "value": float(hv)})
    for ts, hv in zip(grid, obs_wse["USGS-11455420"]):
        b_rows.append({"reach": "comid_15048247", "end": "right", "kind": "stage", "timestamp": ts, "value": float(hv)})
    for ts, hv in zip(grid, obs_wse["USGS-11336790"]):
        b_rows.append({"reach": "comid_15059791", "end": "right", "kind": "stage", "timestamp": ts, "value": float(hv)})
    boundary_series_df = pd.DataFrame(b_rows)

    eval_gauges_gdf = gauge_pts_gdf[gauge_pts_gdf["name"].isin((*HOLDOUT_IDS, "USGS-11455420"))][
        ["name", "geometry"]
    ].reset_index(drop=True)
    if extra_gauges is not None and not extra_gauges.empty:
        eval_gauges_gdf = gpd.GeoDataFrame(
            pd.concat([eval_gauges_gdf, extra_gauges[["name", "geometry"]]], ignore_index=True),
            crs="EPSG:32610",
        )

    net = hydro.Network.from_hydrography(
        reaches_gdf,
        min_reach_length_m=200.0,
        boundaries=wall_df,
        boundary_series=boundary_series_df,
        gauges=eval_gauges_gdf,
        max_snap_distance_m=250.0,
    )

    # Record steady `rivercircuits` linear partition fractions at the holdout COMIDs for comparison!
    holdout_comids = {
        "USGS-11447830": 15059759,
        "USGS-11447850": 15059771,
        "USGS-11447890": 15059765,
        "USGS-11447903": 15059791,
        "USGS-11447905": 15048245,
    }
    steady_circuit_qbf = {sid: float(q_bf_edge[cid_to_idx[cid]]) for sid, cid in holdout_comids.items()}
    steady_sum_4way = (
        steady_circuit_qbf["USGS-11447830"]
        + steady_circuit_qbf["USGS-11447850"]
        + steady_circuit_qbf["USGS-11447903"]
        + steady_circuit_qbf["USGS-11447905"]
    )
    steady_fractions = {
        sid: steady_circuit_qbf[sid] / steady_sum_4way
        for sid in ("USGS-11447830", "USGS-11447850", "USGS-11447903", "USGS-11447905")
    }

    tables = net.to_tables()
    coalesced_reach_count = len(set(tables["cells"].column("reach").to_pylist()))
    serial_link_count = tables["links"].num_rows if "links" in tables else 0

    prior_meta: dict[str, Any] = {
        "raw_comids": len(reaches_gdf),
        "core_comids": n_reaches,
        "shunt_comids": len(shunt_rows),
        "wall_boundaries": len(wall_rows),
        "coalesced_reaches": coalesced_reach_count,
        "serial_links": serial_link_count,
        "sword_matched_comids": matched_sword_count,
        "sword_reliable_comids": int(np.sum(sw_reliable)),
        "based_huc1802_gauges": len(df_qbf),
        "based_qbf_coef": float(10.0**a_qbf),
        "based_qbf_exp": float(b_qbf),
        "based_qbf_rmse_dex": qbf_rmse_dex,
        "freeport_qbf_prior_m3s": qbf_apex,
        "rio_vista_geoid_shift_m": geoid_shift_m,
        "kappa_median": float(np.median(kappa_prior)),
        "kappa_min": float(np.min(kappa_prior)),
        "kappa_max": float(np.max(kappa_prior)),
        "steady_rivercircuits_qbf_m3s": steady_circuit_qbf,
        "steady_rivercircuits_4way_fractions": steady_fractions,
    }
    return net, reaches_gdf, gauge_pts_gdf, grid, obs_q, obs_wse, prior_meta


def render_distributary_figure(
    reaches_gdf: gpd.GeoDataFrame,
    gauge_pts_gdf: gpd.GeoDataFrame,
    df_ens: pd.DataFrame,
    grid: pd.DatetimeIndex,
    obs_q: dict[str, np.ndarray],
    obs_wse: dict[str, np.ndarray],
    metrics_base: dict[str, dict[str, dict[str, float]]],
    prior_meta: dict[str, Any],
    baseline_run: str,
    figure_path: Path,
) -> None:
    """Render publication-grade 3-column figure: Conductance map + 4-way split + Tidal/Flood hydrographs."""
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
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
        }
    )

    fig = plt.figure(figsize=(14.2, 8.2), dpi=300)
    gs = fig.add_gridspec(
        3,
        3,
        width_ratios=[1.12, 1.38, 1.38],
        height_ratios=[1.0, 1.0, 1.0],
        wspace=0.27,
        hspace=0.34,
        left=0.052,
        right=0.985,
        top=0.905,
        bottom=0.075,
    )

    # Panel a (rows 0..1, col 0): Network map colored by regularized specific head resistance log10(R_eta / L)
    ax_map = fig.add_subplot(gs[0:2, 0])
    is_shunt_arr = (
        reaches_gdf["is_shunt"].to_numpy(dtype=bool)
        if "is_shunt" in reaches_gdf.columns
        else np.zeros(len(reaches_gdf), dtype=bool)
    )
    r_per_km = reaches_gdf["resistance_head_s_m2"].to_numpy() / (reaches_gdf.geometry.length.to_numpy() / 1000.0)
    log_r = np.log10(np.maximum(r_per_km, 1e-6))
    core_log_r = log_r[~is_shunt_arr] if np.any(~is_shunt_arr) else log_r
    vmin, vmax = float(np.percentile(core_log_r, 5)), float(np.percentile(core_log_r, 95))
    base_cmap = plt.get_cmap("YlGnBu_r")
    cmap = LinearSegmentedColormap.from_list("sac_r", base_cmap(np.linspace(0.05, 0.78, 256)))
    norm = plt.Normalize(vmin=vmin, vmax=vmax)

    w90 = reaches_gdf["w90_m"].to_numpy()
    lw = np.clip(1.2 + 2.3 * (np.log10(np.maximum(w90, 35.0)) - 1.54) / 1.1, 1.2, 3.6)
    shunt_labeled = False
    for geom, width_pt, lr_val, shunt_flag in zip(reaches_gdf.geometry, lw, log_r, is_shunt_arr):
        parts = list(geom.geoms) if isinstance(geom, MultiLineString) else [geom]
        for part in parts:
            if isinstance(part, LineString):
                xs, ys = part.xy
                if shunt_flag:
                    ax_map.plot(
                        np.asarray(xs) / 1000.0,
                        np.asarray(ys) / 1000.0,
                        color="#6c8599",
                        linewidth=1.25,
                        linestyle=(0, (3.2, 1.8)),
                        alpha=0.85,
                        label="Dead-end tidal shunts" if not shunt_labeled else None,
                        zorder=1,
                    )
                    shunt_labeled = True
                else:
                    ax_map.plot(
                        np.asarray(xs) / 1000.0,
                        np.asarray(ys) / 1000.0,
                        color=cmap(norm(float(lr_val))),
                        linewidth=float(width_pt),
                        solid_capstyle="round",
                        zorder=2,
                    )

    hold_pts = gauge_pts_gdf[gauge_pts_gdf["role"] == "holdout"]
    ax_map.scatter(
        hold_pts.geometry.x / 1000.0,
        hold_pts.geometry.y / 1000.0,
        marker="o",
        s=58,
        facecolor="#b85600",
        edgecolor="white",
        linewidth=0.9,
        label="Withheld branch gauges (5)",
        zorder=6,
    )

    # Plot the 4 external boundary ports at their exact network port endpoints
    cid_geom = {int(r["comid"]): r.geometry for _, r in reaches_gdf.iterrows()}
    port_specs = [
        ("Freeport (Q in)", Point(cid_geom[15048349].coords[0]), 1.2, 0.3, "left"),
        ("Liberty Isl. (tide)", Point(cid_geom[15048187].coords[0]), -1.2, 0.7, "right"),
        ("Rio Vista (tide)", Point(cid_geom[15048247].coords[-1]), -1.1, -1.1, "right"),
        ("Mokelumne tide", Point(cid_geom[15059791].coords[-1]), 1.2, -0.3, "left"),
    ]
    ax_map.scatter(
        [p.x / 1000.0 for _, p, _, _, _ in port_specs],
        [p.y / 1000.0 for _, p, _, _, _ in port_specs],
        marker="s",
        s=44,
        facecolor="#1f2428",
        edgecolor="white",
        linewidth=0.8,
        label="External Q / tide ports (4)",
        zorder=5,
    )
    for txt_p, pt_p, dx_p, dy_p, ha_p in port_specs:
        ax_map.text(
            pt_p.x / 1000.0 + dx_p,
            pt_p.y / 1000.0 + dy_p,
            txt_p,
            fontsize=6.6,
            color="#1f2428",
            ha=ha_p,
            va="center",
            bbox={"boxstyle": "round,pad=0.12", "facecolor": "white", "edgecolor": "none", "alpha": 0.86},
            zorder=7,
        )

    hold_labels = {
        "USGS-11447830": ("Sutter Sl.", 1.3, 0.4, "left"),
        "USGS-11447850": ("Steamboat Sl.", -1.3, -0.4, "right"),
        "USGS-11447890": ("Sac ab DCC", 1.2, 0.6, "left"),
        "USGS-11447903": ("Georgiana Sl.", 1.2, -0.7, "left"),
        "USGS-11447905": ("Sac bl Georg.", -1.5, -0.9, "right"),
    }
    for _, grow in hold_pts.iterrows():
        sid_g = str(grow["name"])
        if sid_g in hold_labels:
            txt_lbl, dx_k, dy_k, ha_lbl = hold_labels[sid_g]
            ax_map.text(
                float(grow.geometry.x) / 1000.0 + dx_k,
                float(grow.geometry.y) / 1000.0 + dy_k,
                txt_lbl,
                fontsize=7.0,
                fontweight="bold",
                color="#8c3d00",
                ha=ha_lbl,
                va="center",
                bbox={"boxstyle": "round,pad=0.13", "facecolor": "white", "edgecolor": "none", "alpha": 0.86},
                zorder=7,
            )

    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cbar = fig.colorbar(sm, ax=ax_map, orientation="horizontal", fraction=0.045, pad=0.13, aspect=24)
    cbar.set_label(r"Regularized $\log_{10}(R_\eta / L)$  $[\mathrm{s\,m^{-2}\,km^{-1}}]$", fontsize=7.4)
    ax_map.set_aspect("equal")
    xmin_m, xmax_m = ax_map.get_xlim()
    ymin_m, ymax_m = ax_map.get_ylim()
    ax_map.set_xlim(xmin_m - 14.5, xmax_m + 12.5)
    ax_map.set_ylim(ymin_m - 3.0, ymax_m + 5.5)
    ax_map.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#d0d7de", fontsize=6.6)

    sb_x0 = xmin_m - 12.5
    sb_y0 = ymin_m - 1.0
    ax_map.plot([sb_x0, sb_x0 + 5.0], [sb_y0, sb_y0], color="#1f2428", lw=2.0, zorder=8)
    ax_map.text(sb_x0 + 2.5, sb_y0 + 0.8, "5 km", ha="center", va="bottom", fontsize=7.2, color="#1f2428")

    ax_map.set_title("a   Multi-loop Delta prior conductance", loc="left", fontweight="bold", pad=6)
    ax_map.set_xlabel("UTM Zone 10N Easting (km)")
    ax_map.set_ylabel("UTM Zone 10N Northing (km)")
    ax_map.spines["top"].set_visible(False)
    ax_map.spines["right"].set_visible(False)

    # Panel b (row 2, col 0): Blind 4-branch flow partitioning comparison
    ax_bar = fig.add_subplot(gs[2, 0])
    part_ids = ("USGS-11447830", "USGS-11447850", "USGS-11447903", "USGS-11447905")
    part_short = ["Sutter", "Steamboat", "Georgiana", "Lower Sac"]
    obs_means = np.array([float(np.mean(obs_q[s])) for s in part_ids])
    obs_frac = 100.0 * obs_means / float(np.sum(obs_means))

    sim_means = np.array(
        [
            float(
                df_ens[(df_ens["run_id"] == baseline_run) & (df_ens["gauge"] == s)]
                .sort_values("timestamp")["discharge_m3_s"]
                .mean()
            )
            for s in part_ids
        ]
    )
    sim_frac = 100.0 * sim_means / float(np.sum(sim_means))
    rc_frac = np.array([100.0 * float(prior_meta["steady_rivercircuits_4way_fractions"][s]) for s in part_ids])

    x_pos = np.arange(len(part_ids))
    w_bar = 0.27
    ax_bar.bar(x_pos - w_bar, obs_frac, width=w_bar, color="#24292f", label="USGS 15-min obs")
    ax_bar.bar(x_pos, rc_frac, width=w_bar, color="#6c8ebf", label="Steady rivercircuits prior")
    ax_bar.bar(x_pos + w_bar, sim_frac, width=w_bar, color="#1b7f5c", label="Unsteady hydro (Metal)")
    for xi, (fo, fr, fs) in enumerate(zip(obs_frac, rc_frac, sim_frac)):
        ax_bar.text(xi - w_bar, fo + 0.9, f"{fo:.1f}", ha="center", va="bottom", fontsize=6.0, color="#24292f")
        ax_bar.text(xi, fr + 0.9, f"{fr:.1f}", ha="center", va="bottom", fontsize=6.0, color="#3b5d8f")
        ax_bar.text(
            xi + w_bar,
            fs + 0.9,
            f"{fs:.1f}",
            ha="center",
            va="bottom",
            fontsize=6.0,
            color="#135c42",
            fontweight="bold",
        )
    ax_bar.set_xticks(x_pos)
    ax_bar.set_xticklabels(part_short)
    ax_bar.set_ylim(0.0, max(float(np.max(obs_frac)), float(np.max(sim_frac)), float(np.max(rc_frac))) + 12.5)
    ax_bar.set_ylabel("Share of 4-branch flow (%)")
    ax_bar.set_title("b   Blind 4-way distributary split", loc="left", fontweight="bold")
    ax_bar.legend(loc="upper left", frameon=False, fontsize=6.7)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)

    # Panels c..h (cols 1..2, rows 0..2): 5 blind holdout discharge hydrographs + 1 stage hydrograph
    right_panels = [
        (0, 1, "c", "USGS-11447830", "Sutter Slough (1st split)", "discharge"),
        (0, 2, "d", "USGS-11447850", "Steamboat Slough (2nd split, tidal)", "discharge"),
        (1, 1, "e", "USGS-11447890", "Sacramento R ab DCC (mainstem)", "discharge"),
        (1, 2, "f", "USGS-11447903", "Georgiana Slough (south split)", "discharge"),
        (2, 1, "g", "USGS-11447905", "Sacramento R bl Georgiana (tidal Q)", "discharge"),
        (2, 2, "h", "USGS-11447905", "Sacramento R bl Georgiana (NAVD88 WSE)", "stage"),
    ]

    grid_ns = pd.DatetimeIndex(pd.to_datetime(grid, utc=True)).as_unit("ns")
    legend_handles = []
    legend_labels = []
    for r_i, c_i, let, sid, title_short, kind in right_panels:
        ax = fig.add_subplot(gs[r_i, c_i])
        sub = df_ens[df_ens["gauge"] == sid].copy()
        sub["timestamp"] = pd.to_datetime(sub["timestamp"], utc=True).dt.as_unit("ns")
        val_col = "discharge_m3_s" if kind == "discharge" else "stage_m"
        piv = sub.pivot(index="timestamp", columns="run_id", values=val_col).reindex(grid_ns)
        v_min = piv.min(axis=1).to_numpy()
        v_max = piv.max(axis=1).to_numpy()
        v_base = piv[baseline_run].to_numpy()
        v_obs = obs_q[sid] if kind == "discharge" else obs_wse[sid]

        if kind == "discharge" and float(np.min(v_obs)) < 0.0:
            ax.axhline(0.0, color="#8c959f", lw=0.8, ls="--", zorder=1)

        p_band = ax.fill_between(grid, v_min, v_max, color="#1b7f5c", alpha=0.18)
        (p_obs,) = ax.plot(grid, v_obs, color="#24292f", lw=1.45, zorder=4)
        (p_sim,) = ax.plot(grid, v_base, color="#1b7f5c", lw=1.40, zorder=5)

        lo = min(float(np.min(v_min)), float(np.min(v_obs)))
        hi = max(float(np.max(v_max)), float(np.max(v_obs)))
        span = max(hi - lo, 0.5)
        ax.set_ylim(lo - 0.08 * span, hi + 0.25 * span)

        m = metrics_base[sid][kind]
        if kind == "discharge":
            stat_txt = (
                f"NSE = {m['nse']:.2f}, KGE = {m['kge']:.2f}, RMSE = {m['rmse']:.1f} m³/s ({m['pct_bias']:+.1f}%)"
            )
            ax.set_ylabel("Discharge (m³/s)")
        else:
            stat_txt = f"NSE = {m['nse']:.2f}, Wave RMSE = {m['anom_rmse']:.2f} m (bias {m['bias']:+.2f} m)"
            ax.set_ylabel("WSE (m NAVD88)")

        ax.text(
            0.025,
            0.95,
            stat_txt,
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=6.9,
            bbox={"boxstyle": "round,pad=0.20", "facecolor": "white", "edgecolor": "#d0d7de", "alpha": 0.92},
        )
        ax.set_title(f"{let}   {title_short} ({sid})", loc="left", fontweight="bold")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=4))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
        if r_i == 2:
            ax.set_xlabel("UTC Date (Jan–Feb 2025)")

        if let == "c":
            legend_handles = [p_obs, p_sim, p_band]
            legend_labels = [
                "USGS 15-min observed (withheld)",
                r"Zero-ADCP SWORD + rivercircuits + BASED prior ($1.25\times\,\kappa$)",
                r"Prior resistance spread ($0.85\text{–}1.55\times\,\kappa$)",
            ]

    fig.legend(
        legend_handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.53, 0.972),
        ncol=3,
        columnspacing=1.5,
        frameon=False,
        fontsize=8.0,
    )
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure_path, dpi=300)
    fig.savefig(figure_path.with_suffix(".pdf"))
    plt.close(fig)


def run_sacramento_benchmark(
    cache_dir: Path,
    out_dir: Path,
    *,
    backend: hydro.Backend = "auto",
    plot_path: Path | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    net, reaches_gdf, gauge_pts_gdf, grid, obs_q, obs_wse, prior_meta = build_sacramento_delta_case(cache_dir)
    t_build = time.perf_counter() - t0

    t1 = time.perf_counter()
    net.warm_start()
    t_warm = time.perf_counter() - t1

    duration = timedelta(days=16)
    diags = net.inspect(duration=duration)
    errors = [d for d in diags if d.severity == "error"]
    if errors:
        raise RuntimeError(f"Sacramento Delta network failed pre-flight inspection: {errors}")

    out_dir.mkdir(parents=True, exist_ok=True)
    net.save(out_dir / "bundle")

    # Identical prior resistance ensemble scales and 1.25x baseline used on Willamette (zero retuning!)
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
    df_ens.to_parquet(out_dir / "hydrographs.parquet", index=False)

    all_metrics: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    partition_by_run: dict[str, dict[str, float]] = {}
    part_ids = ("USGS-11447830", "USGS-11447850", "USGS-11447903", "USGS-11447905")
    obs_4sum = sum(float(np.mean(obs_q[s])) for s in part_ids)
    obs_fractions = {s: float(np.mean(obs_q[s])) / obs_4sum for s in part_ids}

    for run_id in run_ids:
        sub_r = df_ens[df_ens["run_id"] == run_id]
        run_metrics: dict[str, dict[str, dict[str, float]]] = {}
        for sid in HOLDOUT_IDS:
            sub = sub_r[sub_r["gauge"] == sid].sort_values("timestamp")
            sim_q = sub["discharge_m3_s"].to_numpy(dtype=np.float64)
            sim_h = sub["stage_m"].to_numpy(dtype=np.float64)
            run_metrics[sid] = {
                "discharge": compute_metrics(obs_q[sid], sim_q),
                "stage": compute_metrics(obs_wse[sid], sim_h),
            }
        # Also evaluate tidal outlet discharge at Rio Vista (`USGS-11455420`, forced only by stage!)
        sub_rv = sub_r[sub_r["gauge"] == "USGS-11455420"].sort_values("timestamp")
        run_metrics["USGS-11455420"] = {
            "discharge": compute_metrics(obs_q["USGS-11455420"], sub_rv["discharge_m3_s"].to_numpy(dtype=np.float64)),
            "stage": compute_metrics(obs_wse["USGS-11455420"], sub_rv["stage_m"].to_numpy(dtype=np.float64)),
        }
        all_metrics[run_id] = run_metrics

        sim_4sum = sum(run_metrics[s]["discharge"]["sim_mean"] for s in part_ids)
        partition_by_run[run_id] = {s: run_metrics[s]["discharge"]["sim_mean"] / sim_4sum for s in part_ids}

    fig_out = plot_path or (out_dir / "sacramento_delta_validation.png")
    render_distributary_figure(
        reaches_gdf=reaches_gdf,
        gauge_pts_gdf=gauge_pts_gdf,
        df_ens=df_ens,
        grid=grid,
        obs_q=obs_q,
        obs_wse=obs_wse,
        metrics_base=all_metrics[baseline_run],
        prior_meta=prior_meta,
        baseline_run=baseline_run,
        figure_path=fig_out,
    )

    case = net.to_case()
    rel_mass_residuals = [abs(r.volume_residual) / max(r.gross_boundary_volume, 1.0) for r in ens.results]
    summary: dict[str, Any] = {
        "window_utc": WINDOW_ISO,
        "raw_comids": len(reaches_gdf),
        "coalesced_reaches": prior_meta["coalesced_reaches"],
        "cells": int(len(case.cells)),
        "junctions": int(len(case.junctions)),
        "serial_links": prior_meta["serial_links"],
        "device": ens.device,
        "ensemble_members": len(scales),
        "steps": int(ens.steps),
        "build_seconds": t_build,
        "warm_start_seconds": t_warm,
        "solve_seconds": t_solve,
        "max_relative_mass_error": float(np.max(rel_mass_residuals)),
        "max_froude": float(df_ens["froude"].max()),
        "prior": prior_meta,
        "observed_4way_fractions": obs_fractions,
        "simulated_4way_fractions": partition_by_run,
        "baseline_run": baseline_run,
        "baseline_holdouts": all_metrics[baseline_run],
        "ensemble_metrics": all_metrics,
        "figure": str(fig_out),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "bench-results" / "sacramento_delta",
        help="Output directory for cached inputs, bundle, hydrographs, and plot",
    )
    parser.add_argument("--fetch", action="store_true", help="Download NHDPlus V2 WFS and USGS OGC 15-min inputs")
    parser.add_argument("--stage-priors", action="store_true", help="Extract SWORD v17c and BASED HUC-1802 priors")
    parser.add_argument(
        "--sword-db",
        type=Path,
        default=Path(
            os.environ.get(
                "RIVERCIRCUITS_SWORD_DB",
                str(Path.home() / "projects" / "SWORD" / "data" / "duckdb" / "sword_v17c.duckdb"),
            )
        ),
    )
    parser.add_argument(
        "--based-dir",
        type=Path,
        default=Path(os.environ.get("RIVERCIRCUITS_BASED_DIR", str(Path.home() / "projects" / "based_api"))),
    )
    parser.add_argument("--backend", choices=("auto", "cpu", "metal"), default="auto")
    parser.add_argument("--plot", type=Path, default=None, help="Optional custom output PNG path")
    parser.add_argument("--plot-only", action="store_true", help="Re-render figure from saved parquet and summary")
    args = parser.parse_args(argv)

    cache_dir = args.out_dir / "_cache"
    if args.fetch:
        fetch_inputs(cache_dir)
    if args.stage_priors:
        stage_sword_and_based_priors(cache_dir, args.sword_db, args.based_dir)

    if args.plot_only:
        _, reaches_gdf, gauge_pts_gdf, grid, obs_q, obs_wse, prior_meta = build_sacramento_delta_case(cache_dir)
        summary = json.loads((args.out_dir / "summary.json").read_text(encoding="utf-8"))
        df_ens = pd.read_parquet(args.out_dir / "hydrographs.parquet")
        fig_out = args.plot or (args.out_dir / "sacramento_delta_validation.png")
        baseline_run = str(summary["baseline_run"])
        render_distributary_figure(
            reaches_gdf=reaches_gdf,
            gauge_pts_gdf=gauge_pts_gdf,
            df_ens=df_ens,
            grid=grid,
            obs_q=obs_q,
            obs_wse=obs_wse,
            metrics_base=summary["ensemble_metrics"][baseline_run],
            prior_meta=prior_meta,
            baseline_run=baseline_run,
            figure_path=fig_out,
        )
    else:
        summary = run_sacramento_benchmark(cache_dir, args.out_dir, backend=args.backend, plot_path=args.plot)
    print(
        json.dumps(
            {
                "device": summary["device"],
                "raw_comids": summary["raw_comids"],
                "coalesced_reaches": summary["coalesced_reaches"],
                "cells": summary["cells"],
                "junctions": summary["junctions"],
                "steps": summary["steps"],
                "warm_start_seconds": round(summary["warm_start_seconds"], 3),
                "solve_seconds": round(summary["solve_seconds"], 2),
                "max_relative_mass_error": summary["max_relative_mass_error"],
                "prior": summary["prior"],
                "observed_4way_fractions": summary["observed_4way_fractions"],
                "simulated_4way_fractions_base": summary["simulated_4way_fractions"][summary["baseline_run"]],
                "baseline_holdouts": summary["baseline_holdouts"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
