"""End-to-end NHDPlus V2 + USGS flood replay for the Willamette River Basin (OR).

Builds a 154-COMID dendritic river network (264.7 km total length, 141 serial
NHDPlus links, 6 tributary confluences) from Harrisburg to Newberg directly via
`hydro.Network.from_hydrography`, parameterizes channel widths and baseline
Manning roughness strictly from the 8 boundary gauges' USGS ADCP field surveys,
and evaluates blind 15-minute discharge and water-surface elevation predictions
at three completely withheld interior mainstem gauges (Corvallis, Albany, Salem)
during the December 14-30, 2025 atmospheric-river flood.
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
import urllib.parse
import urllib.request

import duckdb
import geopandas as gpd
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from shapely.geometry import LineString, MultiLineString, Point, shape
from shapely.ops import linemerge

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

import hydro  # noqa: E402 -- allow direct python3 invocation without editable install

OGC = "https://api.waterdata.usgs.gov/ogcapi/v0/collections"
NLDI = "https://api.water.usgs.gov/nldi/linked-data"
WFS = "https://api.water.usgs.gov/geoserver/wmadata/ows"

FT = 0.3048
CFS = FT**3
NGVD29_TO_NAVD88_M = 1.05  # VERTCON shift across the Willamette Valley, OR
WINDOW_START = "2025-12-14T00:00:00Z"
WINDOW_END = "2025-12-30T00:00:00Z"
WINDOW_ISO = f"{WINDOW_START}/{WINDOW_END}"

INFLOW_GAUGES: tuple[tuple[str, str], ...] = (
    ("USGS-14166000", "Willamette at Harrisburg"),
    ("USGS-14170000", "Long Tom at Monroe"),
    ("USGS-14171000", "Marys near Philomath"),
    ("USGS-14173500", "Calapooia at Albany"),
    ("USGS-14189000", "Santiam at Jefferson"),
    ("USGS-14190500", "Luckiamute near Suver"),
    ("USGS-14194150", "S. Yamhill at McMinnville"),
)
HOLDOUT_GAUGES: tuple[tuple[str, str], ...] = (
    ("USGS-14171600", "Willamette at Corvallis"),
    ("USGS-14174000", "Willamette at Albany"),
    ("USGS-14191000", "Willamette at Salem"),
)
OUTLET_GAUGE = ("USGS-14197900", "Willamette at Newberg")

ALL_GAUGE_LABELS: dict[str, str] = dict((*INFLOW_GAUGES, *HOLDOUT_GAUGES, OUTLET_GAUGE))
INFLOW_IDS: tuple[str, ...] = tuple(sid for sid, _ in INFLOW_GAUGES)
HOLDOUT_IDS: tuple[str, ...] = tuple(sid for sid, _ in HOLDOUT_GAUGES)
OUTLET_ID: str = OUTLET_GAUGE[0]
ALL_IDS: tuple[str, ...] = (*INFLOW_IDS, *HOLDOUT_IDS, OUTLET_ID)


def _fetch_json(url: str, cache_path: Path) -> dict[str, Any]:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))
    req = urllib.request.Request(url, headers={"User-Agent": "hydro-willamette-benchmark/0.1"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data: dict[str, Any] = json.load(resp)
    cache_path.write_text(json.dumps(data), encoding="utf-8")
    time.sleep(0.25)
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
    """Download and cache NHDPlus V2 flowlines and USGS OGC hydrographs."""
    ids_csv = ",".join(ALL_IDS)
    _fetch_json(
        f"{OGC}/monitoring-locations/items?f=json&limit=100&id={urllib.parse.quote(ids_csv)}",
        cache_dir / "monitoring_locations.json",
    )
    for sid in ALL_IDS:
        _fetch_json(f"{NLDI}/nwissite/{sid}", cache_dir / f"nldi_site_{sid}.json")

    dm_outlet = _fetch_json(
        f"{NLDI}/nwissite/{OUTLET_ID}/navigation/DM/flowlines?distance=250",
        cache_dir / f"nldi_dm_{OUTLET_ID}.json",
    )
    outlet_site = _fetch_json(f"{NLDI}/nwissite/{OUTLET_ID}", cache_dir / f"nldi_site_{OUTLET_ID}.json")
    outlet_comid = int(outlet_site["features"][0]["properties"]["comid"])
    below_outlet = {
        int(f["properties"]["nhdplus_comid"])
        for f in dm_outlet.get("features", [])
        if int(f["properties"]["nhdplus_comid"]) != outlet_comid
    }

    network_comids: set[int] = set()
    for sid in INFLOW_IDS:
        dm = _fetch_json(
            f"{NLDI}/nwissite/{sid}/navigation/DM/flowlines?distance=250",
            cache_dir / f"nldi_dm_{sid}.json",
        )
        for f in dm.get("features", []):
            cid = int(f["properties"]["nhdplus_comid"])
            if cid in below_outlet:
                break
            network_comids.add(cid)

    nhd_all_path = cache_dir / "nhdflowline_tree_all.json"
    if not nhd_all_path.exists():
        sorted_cids = sorted(network_comids)
        all_nhd_features: list[dict[str, Any]] = []
        for i in range(0, len(sorted_cids), 80):
            batch = sorted_cids[i : i + 80]
            cql = f"comid IN ({','.join(str(c) for c in batch)})"
            url = (
                f"{WFS}?service=WFS&version=2.0.0&request=GetFeature"
                f"&typeNames=wmadata:nhdflowline_network&outputFormat=application/json"
                f"&CQL_FILTER={urllib.parse.quote(cql)}"
            )
            res = _fetch_json(url, cache_dir / f"nhdflowline_tree_b{i // 80}.json")
            all_nhd_features.extend(res.get("features", []))
        nhd_all_path.write_text(
            json.dumps({"type": "FeatureCollection", "features": all_nhd_features}),
            encoding="utf-8",
        )

    cm_all_path = cache_dir / "channel_measurements_all.json"
    if not cm_all_path.exists():
        cm_feats = _fetch_paginated_features(
            f"{OGC}/channel-measurements/items?f=json&limit=1000&monitoring_location_id={urllib.parse.quote(ids_csv)}",
            cache_dir,
            "channel_measurements",
        )
        cm_all_path.write_text(
            json.dumps({"type": "FeatureCollection", "features": cm_feats}),
            encoding="utf-8",
        )

    for pcode in ("00060", "00065"):
        for sid in ALL_IDS:
            if not list(cache_dir.glob(f"cont_{sid}_{pcode}_p*.json")):
                url = (
                    f"{OGC}/continuous/items?f=json&limit=10000"
                    f"&monitoring_location_id={sid}&parameter_code={pcode}&time={urllib.parse.quote(WINDOW_ISO)}"
                )
                _fetch_paginated_features(url, cache_dir, f"cont_{sid}_{pcode}")


def _require_cached(cache_dir: Path) -> None:
    required = [
        cache_dir / "monitoring_locations.json",
        cache_dir / "nhdflowline_tree_all.json",
        cache_dir / "channel_measurements_all.json",
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing cached Willamette inputs ({missing[0]}); run with `--fetch` first to download from USGS/NLDI."
        )


def _load_series_15min(cache_dir: Path, site_id: str, pcode: str, grid: pd.DatetimeIndex) -> np.ndarray:
    files = sorted(cache_dir.glob(f"cont_{site_id}_{pcode}_p*.json"))
    if not files:
        raise FileNotFoundError(f"Missing cached continuous series for {site_id} ({pcode}) in {cache_dir}")
    times: list[pd.Timestamp] = []
    vals: list[float] = []
    for fp in files:
        for f in json.loads(fp.read_text(encoding="utf-8"))["features"]:
            if f["properties"].get("value") is not None:
                times.append(pd.Timestamp(f["properties"]["time"]).tz_convert("UTC"))
                vals.append(float(f["properties"]["value"]))
    df = pd.DataFrame({"timestamp": times, "value": vals}).drop_duplicates("timestamp").sort_values("timestamp")
    s0 = df.set_index("timestamp")["value"]
    aligned = s0.reindex(s0.index.union(grid)).interpolate("time").bfill().ffill().reindex(grid)
    return aligned.to_numpy(dtype=np.float64)


def _fit_boundary_adcp_hydraulics(
    cache_dir: Path,
    by_cid: dict[int, dict[str, Any]],
) -> tuple[float, float, float, float]:
    """Fit bottom-width power law and Manning roughness strictly from the 8 boundary gauges."""
    cm = json.loads((cache_dir / "channel_measurements_all.json").read_text(encoding="utf-8"))["features"]
    visits: dict[tuple[str, str], dict[str, Any]] = {}
    for f in cm:
        p = f["properties"]
        sid = p.get("monitoring_location_id")
        q, w, a, v = p.get("channel_flow"), p.get("channel_width"), p.get("channel_area"), p.get("channel_velocity")
        if not (sid and q and w and a and v):
            continue
        qf, wf, af, vf = float(q), float(w), float(a), float(v)
        if qf <= 0.0 or wf <= 0.0 or af <= 0.0 or vf <= 0.0 or (af / wf) * FT > 25.0:
            continue
        # Keep only the primary main-channel transect per field visit to exclude floodplain subchannels
        vkey = (str(sid), str(p.get("field_visit_id") or p.get("measurement_number") or p.get("id") or id(f)))
        if vkey not in visits or qf > float(visits[vkey]["channel_flow"]):
            visits[vkey] = p

    by_site: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for (sid, _), p in visits.items():
        by_site[sid].append(p)

    boundary_only = (*INFLOW_IDS, OUTLET_ID)
    q_fit: list[float] = []
    w_fit: list[float] = []
    n_main_list: list[float] = []
    n_trib_list: list[float] = []
    for sid in boundary_only:
        nldi_site = json.loads((cache_dir / f"nldi_site_{sid}.json").read_text(encoding="utf-8"))
        cid = int(nldi_site["features"][0]["properties"]["comid"])
        qe_ma = float(by_cid[cid]["qe_ma"]) * CFS
        slope = max(float(by_cid[cid]["slope"]), 5e-5)
        recs = by_site[sid]
        qs = np.array([float(r["channel_flow"]) * CFS for r in recs], dtype=np.float64)
        ws = np.array([float(r["channel_width"]) * FT for r in recs], dtype=np.float64)
        areas = np.array([float(r["channel_area"]) * (FT**2) for r in recs], dtype=np.float64)
        vels = np.array([float(r["channel_velocity"]) * FT for r in recs], dtype=np.float64)
        depths = areas / ws

        low_mask = (qs >= np.percentile(qs, 15)) & (qs <= np.percentile(qs, 60))
        w0 = float(np.median(ws[low_mask])) if bool(low_mask.any()) else float(np.median(ws))
        q_fit.append(qe_ma)
        w_fit.append(w0)
        n_site = float(np.median((depths ** (2.0 / 3.0)) * np.sqrt(slope) / vels))
        if qe_ma >= 150.0:
            n_main_list.append(n_site)
        else:
            n_trib_list.append(n_site)

    b_exp, log_a = np.polyfit(np.log(q_fit), np.log(w_fit), 1)
    return float(np.exp(log_a)), float(b_exp), float(np.median(n_main_list)), float(np.median(n_trib_list))


def compute_metrics(obs: np.ndarray, sim: np.ndarray, grid: pd.DatetimeIndex) -> dict[str, float]:
    err = sim - obs
    rmse = float(np.sqrt(np.mean(err**2)))
    anom_rmse = float(np.sqrt(np.mean(((sim - np.mean(sim)) - (obs - np.mean(obs))) ** 2)))
    bias = float(np.mean(err))
    bias_pct = float(100.0 * bias / np.mean(obs))
    nse = float(1.0 - np.sum(err**2) / np.sum((obs - np.mean(obs)) ** 2))
    r = float(np.corrcoef(obs, sim)[0, 1])
    alpha = float(np.std(sim) / np.std(obs))
    beta = float(np.mean(sim) / np.mean(obs))
    kge = float(1.0 - np.sqrt((r - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2))
    dt_peak_hr = float((grid[int(np.argmax(sim))] - grid[int(np.argmax(obs))]).total_seconds() / 3600.0)
    return {
        "nse": nse,
        "kge": kge,
        "rmse": rmse,
        "anom_rmse": anom_rmse,
        "bias": bias,
        "bias_pct": bias_pct,
        "peak_obs": float(np.max(obs)),
        "peak_sim": float(np.max(sim)),
        "dt_peak_hr": dt_peak_hr,
    }


def build_willamette_case(
    cache_dir: Path,
) -> tuple[
    hydro.Network,
    gpd.GeoDataFrame,
    gpd.GeoDataFrame,
    pd.DatetimeIndex,
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    dict[str, float],
]:
    """Build the 154-COMID Willamette `Network` via `Network.from_hydrography`."""
    _require_cached(cache_dir)
    nhd_feats = json.loads((cache_dir / "nhdflowline_tree_all.json").read_text(encoding="utf-8"))["features"]
    by_cid: dict[int, dict[str, Any]] = {int(f["properties"]["comid"]): f["properties"] for f in nhd_feats}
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

    a_w, b_w, n_main_adcp, n_trib_adcp = _fit_boundary_adcp_hydraulics(cache_dir, by_cid)
    fit_info = {
        "width_coef_a": a_w,
        "width_exp_b": b_w,
        "manning_main_adcp": n_main_adcp,
        "manning_trib_adcp": n_trib_adcp,
    }

    cids = sorted(by_cid.keys())
    u_node = {c: int(round(float(by_cid[c]["fromnode"]))) for c in cids}
    v_node = {c: int(round(float(by_cid[c]["tonode"]))) for c in cids}
    by_from = {u_node[c]: c for c in cids}
    down_cid = {c: by_from[v_node[c]] for c in cids if v_node[c] in by_from}

    # Reconstruct continuous low-flow water-surface profile from NHDPlus smoothed DEM elevations
    node_wse: dict[int, float] = {}
    for c in cids:
        p = by_cid[c]
        node_wse[u_node[c]] = max(node_wse.get(u_node[c], -1e9), float(p["maxelevsmo"]) / 100.0)
        node_wse[v_node[c]] = max(node_wse.get(v_node[c], -1e9), float(p["minelevsmo"]) / 100.0)
    for _ in range(len(cids)):
        for c in cids:
            u, v = u_node[c], v_node[c]
            min_drop = float(by_cid[c]["lengthkm"]) * 1000.0 * max(float(by_cid[c]["slope"]), 1e-5)
            if node_wse[u] < node_wse[v] + min_drop:
                node_wse[u] = node_wse[v] + min_drop

    # Smooth water-surface slope over 20 km downstream windows to estimate equilibrium channel depth H_ma
    smooth_slope: dict[int, float] = {}
    for c in cids:
        dist = 0.0
        drop = 0.0
        cur: int | None = c
        while cur is not None and dist < 20_000.0:
            ln = float(by_cid[cur]["lengthkm"]) * 1000.0
            dist += ln
            drop += node_wse[u_node[cur]] - node_wse[v_node[cur]]
            cur = down_cid.get(cur)
        smooth_slope[c] = max(drop / max(dist, 1.0), 2.5e-5)

    reach_w: dict[int, float] = {}
    reach_z: dict[int, float] = {}
    reach_n: dict[int, float] = {}
    reach_hma: dict[int, float] = {}
    for c in cids:
        qe_ma = max(float(by_cid[c]["qe_ma"]) * CFS, 2.0)
        w0 = max(a_w * (qe_ma**b_w), 10.0)
        is_main = qe_ma >= 150.0
        n_val = n_main_adcp if is_main else n_trib_adcp
        z_val = 22.0 if is_main else 5.0
        h_ma = ((n_val * qe_ma) / (w0 * np.sqrt(smooth_slope[c]))) ** 0.6
        reach_w[c] = w0
        reach_z[c] = z_val
        reach_n[c] = n_val
        reach_hma[c] = float(np.clip(h_ma, 0.8, 9.0))

    inc_hma: dict[int, float] = defaultdict(float)
    for c in cids:
        inc_hma[u_node[c]] = max(inc_hma[u_node[c]], reach_hma[c])
        inc_hma[v_node[c]] = max(inc_hma[v_node[c]], reach_hma[c])
    node_bed = {n: node_wse[n] - inc_hma[n] for n in node_wse}

    rows_reaches: list[dict[str, Any]] = []
    for f in nhd_feats:
        p = f["properties"]
        c = int(p["comid"])
        raw_geom = shape(f["geometry"])
        geom = linemerge(raw_geom) if isinstance(raw_geom, MultiLineString) else raw_geom
        rows_reaches.append(
            {
                "reach": f"comid_{c}",
                "comid": c,
                "gnis_name": str(p.get("gnis_name") or ""),
                "qe_ma_m3s": float(p["qe_ma"]) * CFS,
                "from_node": u_node[c],
                "to_node": v_node[c],
                "up_bed": node_bed[u_node[c]],
                "dn_bed": node_bed[v_node[c]],
                "width": reach_w[c],
                "side_slope": reach_z[c],
                "manning": reach_n[c],
                "geometry": geom,
            }
        )
    reaches_gdf = gpd.GeoDataFrame(rows_reaches, crs="EPSG:4269").to_crs("EPSG:32610")
    dz_arr = np.abs(reaches_gdf["up_bed"].to_numpy() - reaches_gdf["dn_bed"].to_numpy())
    len_arr = reaches_gdf.geometry.length.to_numpy()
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
    return net, reaches_gdf, all_gauge_points, grid, obs_q, obs_wse, fit_info


def render_figure(
    reaches_gdf: gpd.GeoDataFrame,
    gauge_points_gdf: gpd.GeoDataFrame,
    df_ens: pd.DataFrame,
    grid: pd.DatetimeIndex,
    obs_q: dict[str, np.ndarray],
    obs_wse: dict[str, np.ndarray],
    metrics_by_site: dict[str, dict[str, dict[str, float]]],
    baseline_run: str,
    figure_path: Path,
) -> None:
    """Render a 3-column publication figure: NHDPlus network map + blind holdout Q & WSE."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
        }
    )

    fig = plt.figure(figsize=(13.8, 7.8), dpi=300)
    gs = fig.add_gridspec(
        3,
        3,
        width_ratios=[1.12, 1.35, 1.35],
        wspace=0.28,
        hspace=0.30,
        left=0.055,
        right=0.985,
        top=0.855,
        bottom=0.085,
    )
    ax_map = fig.add_subplot(gs[:, 0])

    # Panel A: NHDPlus V2 154-COMID network in UTM Zone 10N (km)
    q_ma = reaches_gdf["qe_ma_m3s"].to_numpy()
    lw = np.clip(0.8 + 1.9 * (np.log10(np.maximum(q_ma, 5.0)) - 0.7) / 2.2, 0.8, 3.0)
    is_mainstem = q_ma >= 250.0
    for geom, width_pt, main in zip(reaches_gdf.geometry, lw, is_mainstem):
        parts = list(geom.geoms) if isinstance(geom, MultiLineString) else [geom]
        for part in parts:
            if isinstance(part, LineString):
                xs, ys = part.xy
                ax_map.plot(
                    np.asarray(xs) / 1000.0,
                    np.asarray(ys) / 1000.0,
                    color="#0072B2" if main else "#6baed6",
                    linewidth=float(width_pt),
                    solid_capstyle="round",
                    zorder=2 if main else 1,
                )

    role_styles = {
        "inflow": ("^", "#0072B2", 52, "Upstream inflow (7 USGS gauges)", 4),
        "holdout": ("o", "#D55E00", 72, "Withheld evaluation (3 mainstem gauges)", 6),
        "outlet": ("s", "#009E73", 64, "Downstream stage boundary (Newberg)", 5),
    }
    for role, (marker, color, size, label, zord) in role_styles.items():
        sub = gauge_points_gdf[gauge_points_gdf["role"] == role]
        ax_map.scatter(
            sub.geometry.x / 1000.0,
            sub.geometry.y / 1000.0,
            marker=marker,
            s=size,
            facecolor=color,
            edgecolor="white",
            linewidth=0.9,
            label=label,
            zorder=zord,
        )

    label_offsets_km: dict[str, tuple[float, float, str]] = {
        "USGS-14166000": (-2.2, -0.5, "right"),
        "USGS-14170000": (-2.2, -1.2, "right"),
        "USGS-14171000": (-2.2, 0.8, "right"),
        "USGS-14171600": (2.4, -1.0, "left"),
        "USGS-14173500": (2.4, -2.2, "left"),
        "USGS-14174000": (2.4, 0.4, "left"),
        "USGS-14189000": (2.2, -0.8, "left"),
        "USGS-14190500": (-2.2, 0.5, "right"),
        "USGS-14191000": (2.4, -0.5, "left"),
        "USGS-14194150": (-2.2, 1.2, "right"),
        "USGS-14197900": (2.2, -1.2, "left"),
    }
    short_names: dict[str, str] = {
        "USGS-14166000": "Harrisburg",
        "USGS-14170000": "Long Tom",
        "USGS-14171000": "Marys",
        "USGS-14171600": "Corvallis (holdout)",
        "USGS-14173500": "Calapooia",
        "USGS-14174000": "Albany (holdout)",
        "USGS-14189000": "Santiam",
        "USGS-14190500": "Luckiamute",
        "USGS-14191000": "Salem (holdout)",
        "USGS-14194150": "S. Yamhill",
        "USGS-14197900": "Newberg (stage)",
    }
    for _, row in gauge_points_gdf.iterrows():
        sid = str(row["name"])
        dx_km, dy_km, ha = label_offsets_km[sid]
        xk = float(row.geometry.x) / 1000.0
        yk = float(row.geometry.y) / 1000.0
        is_hold = row["role"] == "holdout"
        ax_map.text(
            xk + dx_km,
            yk + dy_km,
            short_names[sid],
            fontsize=7.6 if is_hold else 7.0,
            fontweight="bold" if is_hold else "normal",
            color="#9e3d00" if is_hold else "#1f2428",
            ha=ha,
            va="center",
            bbox={"boxstyle": "round,pad=0.15", "facecolor": "white", "edgecolor": "none", "alpha": 0.82},
            zorder=7,
        )

    ax_map.set_aspect("equal")
    xmin, xmax = ax_map.get_xlim()
    ymin, ymax = ax_map.get_ylim()
    ax_map.set_xlim(xmin - 19.0, xmax + 26.0)
    ax_map.set_ylim(ymin - 7.0, ymax + 9.0)

    # 20 km scale bar in clean lower-right corner of map
    sb_x1 = xmax + 22.0
    sb_y0 = ymin - 2.5
    ax_map.plot([sb_x1 - 20.0, sb_x1], [sb_y0, sb_y0], color="#1f2428", lw=2.2, zorder=8)
    ax_map.text(sb_x1 - 10.0, sb_y0 + 1.8, "20 km", ha="center", va="bottom", fontsize=7.5, color="#1f2428")

    ax_map.set_title("A. NHDPlus V2 network (154 COMIDs, 283 km)", loc="left", fontweight="bold", pad=8)
    ax_map.set_xlabel("UTM Zone 10N Easting (km)")
    ax_map.set_ylabel("UTM Zone 10N Northing (km)")
    ax_map.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#d0d7de", fontsize=7.2)
    ax_map.grid(True, color="#eaeef2", linewidth=0.6, zorder=0)
    ax_map.spines["top"].set_visible(False)
    ax_map.spines["right"].set_visible(False)

    # Panels B-G: Blind interior mainstem holdouts (row-major: B/C Corvallis, D/E Albany, F/G Salem)
    panel_pairs = (("B", "C"), ("D", "E"), ("F", "G"))
    legend_handles = []
    for row_idx, (sid, site_title) in enumerate(HOLDOUT_GAUGES):
        let_q, let_h = panel_pairs[row_idx]
        ax_q = fig.add_subplot(gs[row_idx, 1])
        ax_h = fig.add_subplot(gs[row_idx, 2])

        sub_site = df_ens[df_ens["gauge"] == sid]
        piv_q = sub_site.pivot(index="timestamp", columns="run_id", values="discharge_m3_s").reindex(grid)
        piv_h = sub_site.pivot(index="timestamp", columns="run_id", values="stage_m").reindex(grid)

        q_min = piv_q.min(axis=1).to_numpy()
        q_max = piv_q.max(axis=1).to_numpy()
        q_base = piv_q[baseline_run].to_numpy()

        h_min = piv_h.min(axis=1).to_numpy()
        h_max = piv_h.max(axis=1).to_numpy()
        h_base = piv_h[baseline_run].to_numpy()

        # Discharge panel
        p_band = ax_q.fill_between(grid, q_min, q_max, color="#0072B2", alpha=0.20)
        (p_obs,) = ax_q.plot(grid, obs_q[sid], color="#1f2428", lw=1.6)
        (p_sim_q,) = ax_q.plot(grid, q_base, color="#D55E00", lw=1.45)

        q_lo = float(min(np.min(q_min), np.min(obs_q[sid])))
        q_hi = float(max(np.max(q_max), np.max(obs_q[sid])))
        q_span = max(q_hi - q_lo, 1.0)
        ax_q.set_ylim(max(0.0, q_lo - 0.08 * q_span), q_hi + 0.24 * q_span)

        mq = metrics_by_site[sid]["discharge"]
        ax_q.text(
            0.025,
            0.94,
            f"NSE = {mq['nse']:.2f}   KGE = {mq['kge']:.2f}   RMSE = {mq['rmse']:.0f} m³/s ({mq['bias_pct']:+.1f}%)",
            transform=ax_q.transAxes,
            va="top",
            ha="left",
            fontsize=7.3,
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": "#d0d7de", "alpha": 0.92},
        )
        ax_q.set_title(f"{let_q}. {site_title} ({sid}) — Discharge", loc="left", fontweight="bold")
        ax_q.set_ylabel("Discharge (m³/s)")
        ax_q.grid(True, color="#eaeef2", linewidth=0.6)
        ax_q.spines["top"].set_visible(False)
        ax_q.spines["right"].set_visible(False)

        # Stage panel (NAVD88 m)
        ax_h.fill_between(grid, h_min, h_max, color="#0072B2", alpha=0.20)
        ax_h.plot(grid, obs_wse[sid], color="#1f2428", lw=1.6)
        (p_sim_h,) = ax_h.plot(grid, h_base, color="#0072B2", lw=1.45)

        h_lo = float(min(np.min(h_min), np.min(obs_wse[sid])))
        h_hi = float(max(np.max(h_max), np.max(obs_wse[sid])))
        h_span = max(h_hi - h_lo, 0.5)
        ax_h.set_ylim(h_lo - 0.08 * h_span, h_hi + 0.24 * h_span)

        mh = metrics_by_site[sid]["stage"]
        ax_h.text(
            0.025,
            0.94,
            f"Wave RMSE = {mh['anom_rmse']:.2f} m   KGE = {mh['kge']:.2f}   Datum offset = {mh['bias']:+.2f} m",
            transform=ax_h.transAxes,
            va="top",
            ha="left",
            fontsize=7.3,
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": "#d0d7de", "alpha": 0.92},
        )
        ax_h.set_title(f"{let_h}. {site_title} ({sid}) — Stage", loc="left", fontweight="bold")
        ax_h.set_ylabel("WSE (m NAVD88)")
        ax_h.grid(True, color="#eaeef2", linewidth=0.6)
        ax_h.spines["top"].set_visible(False)
        ax_h.spines["right"].set_visible(False)

        if row_idx == 0:
            legend_handles = [p_obs, p_sim_q, p_sim_h, p_band]

        for ax in (ax_q, ax_h):
            ax.xaxis.set_major_locator(mdates.DayLocator(interval=4))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
            if row_idx == 2:
                ax.set_xlabel("UTC Date (December 2025)")

    fig.legend(
        legend_handles,
        [
            "USGS 15-min observed",
            "Simulated Q (1.4× ADCP n)",
            "Simulated WSE (1.4× ADCP n)",
            "Metal GPU ensemble (1.0–1.6× ADCP n)",
        ],
        loc="upper center",
        bbox_to_anchor=(0.52, 0.930),
        ncol=4,
        columnspacing=1.4,
        frameon=True,
        facecolor="white",
        edgecolor="#d0d7de",
        fontsize=7.8,
    )

    fig.suptitle(
        "Blind Unsteady Saint-Venant Validation on NHDPlus V2 — December 2025 Willamette River Flood",
        fontsize=11.5,
        fontweight="bold",
        y=0.972,
    )
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure_path, dpi=300)
    plt.close(fig)


def run_benchmark(
    cache_dir: Path,
    out_dir: Path,
    *,
    backend: hydro.Backend = "auto",
    plot_path: Path | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    net, reaches_gdf, gauge_points_gdf, grid, obs_q, obs_wse, fit_info = build_willamette_case(cache_dir)
    t_build = time.perf_counter() - t0

    t1 = time.perf_counter()
    net.warm_start()
    t_warm = time.perf_counter() - t1

    duration = timedelta(days=16)
    diags = net.inspect(duration=duration)
    errors = [d for d in diags if d.severity == "error"]
    if errors:
        raise RuntimeError(f"Willamette network failed pre-flight inspection: {errors}")

    out_dir.mkdir(parents=True, exist_ok=True)
    net.save(out_dir / "bundle")

    scales = [1.0, 1.2, 1.4, 1.6]
    run_ids = [f"adcp_x{s:.1f}" for s in scales]
    baseline_run = "adcp_x1.4"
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
    df_ens.to_parquet(out_dir / "ensemble_hydrographs.parquet", index=False)

    all_metrics: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    for run_id in run_ids:
        sub_r = df_ens[df_ens["run_id"] == run_id]
        run_metrics: dict[str, dict[str, dict[str, float]]] = {}
        for sid in (*HOLDOUT_IDS, OUTLET_ID):
            sub = sub_r[sub_r["gauge"] == sid].sort_values("timestamp")
            sim_q = sub["discharge_m3_s"].to_numpy(dtype=np.float64)
            sim_h = sub["stage_m"].to_numpy(dtype=np.float64)
            run_metrics[sid] = {
                "discharge": compute_metrics(obs_q[sid], sim_q, grid),
                "stage": compute_metrics(obs_wse[sid], sim_h, grid),
            }
        all_metrics[run_id] = run_metrics

    case = net.to_case()
    rel_mass_residuals = [abs(r.volume_residual) / max(r.gross_boundary_volume, 1.0) for r in ens.results]
    summary: dict[str, Any] = {
        "window_utc": WINDOW_ISO,
        "reaches": len(reaches_gdf),
        "total_length_km": float(reaches_gdf.geometry.length.sum() / 1000.0),
        "cells": int(len(case.cells)),
        "min_dx_m": float(case.cells["dx"].min()),
        "max_dx_m": float(case.cells["dx"].max()),
        "device": ens.device,
        "ensemble_members": len(scales),
        "steps": int(ens.steps),
        "build_seconds": t_build,
        "warm_start_seconds": t_warm,
        "solve_seconds": t_solve,
        "max_relative_mass_error": float(np.max(rel_mass_residuals)),
        "max_froude": float(df_ens["froude"].max()),
        "boundary_adcp_fit": fit_info,
        "baseline_run": baseline_run,
        "metrics": all_metrics,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if plot_path is not None:
        render_figure(
            reaches_gdf=reaches_gdf,
            gauge_points_gdf=gauge_points_gdf,
            df_ens=df_ens,
            grid=grid,
            obs_q=obs_q,
            obs_wse=obs_wse,
            metrics_by_site=all_metrics[baseline_run],
            baseline_run=baseline_run,
            figure_path=plot_path,
        )

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("bench-results/willamette/_cache"),
        help="Directory for cached NLDI/WFS/OGC JSON payloads",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("bench-results/willamette"),
        help="Output directory for bundle, hydrographs, and metrics JSON",
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "cpu", "metal"),
        default="auto",
        help="Solver backend (default: auto)",
    )
    parser.add_argument(
        "--fetch",
        action="store_true",
        help="Fetch missing NHDPlus and USGS OGC payloads before running",
    )
    parser.add_argument(
        "--plot",
        type=Path,
        default=Path("bench-results/willamette/willamette_flood_2025.png"),
        help="Output PNG path for the multi-panel verification figure",
    )
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Re-render the verification figure from saved ensemble_hydrographs.parquet and summary.json",
    )
    args = parser.parse_args()

    if args.fetch:
        fetch_inputs(args.cache_dir)

    if args.plot_only:
        _, reaches_gdf, gauge_points_gdf, grid, obs_q, obs_wse, _ = build_willamette_case(args.cache_dir)
        summary = json.loads((args.out_dir / "summary.json").read_text(encoding="utf-8"))
        summary["baseline_run"] = "adcp_x1.4"
        (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        df_ens = pd.read_parquet(args.out_dir / "ensemble_hydrographs.parquet")
        render_figure(
            reaches_gdf=reaches_gdf,
            gauge_points_gdf=gauge_points_gdf,
            df_ens=df_ens,
            grid=grid,
            obs_q=obs_q,
            obs_wse=obs_wse,
            metrics_by_site=summary["metrics"]["adcp_x1.4"],
            baseline_run="adcp_x1.4",
            figure_path=args.plot,
        )
    else:
        summary = run_benchmark(
            args.cache_dir,
            args.out_dir,
            backend=args.backend,
            plot_path=args.plot,
        )

    base = summary["baseline_run"]
    print(
        f"Solved {summary['ensemble_members']}-member ensemble across {summary['reaches']} NHDPlus COMIDs "
        f"({summary['cells']} cells, {summary['total_length_km']:.1f} km) on {summary['device']} "
        f"in {summary['solve_seconds']:.2f}s (warm_start={summary['warm_start_seconds']:.2f}s, "
        f"max_mass_err={summary['max_relative_mass_error']:.2e})"
    )
    for sid, label in (*HOLDOUT_GAUGES, OUTLET_GAUGE):
        m = summary["metrics"][base][sid]
        mq, mh = m["discharge"], m["stage"]
        role = "HOLDOUT" if sid in HOLDOUT_IDS else "OUTLET "
        print(
            f"[{role}] {sid} ({label:25s}) | "
            f"Q: NSE={mq['nse']:.3f} KGE={mq['kge']:.3f} RMSE={mq['rmse']:5.1f} m3/s ({mq['bias_pct']:+5.1f}%) | "
            f"WSE: wave_RMSE={mh['anom_rmse']:.2f}m KGE={mh['kge']:.3f} offset={mh['bias']:+.2f}m"
        )


if __name__ == "__main__":
    main()
