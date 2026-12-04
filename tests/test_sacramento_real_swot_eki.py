from __future__ import annotations

import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any, cast

import geopandas as gpd
import hydro
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import LineString, Polygon

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.sacramento_delta.real_swot_eki import (  # noqa: E402
    irregular_swot_swath_eki_update,
    match_comids_to_sword_reaches,
    screen_and_bin_real_swot_nodes,
)


def _mock_result(stage_arr: np.ndarray) -> hydro.Result:
    return cast(hydro.Result, SimpleNamespace(stage=stage_arr))


def test_irregular_swot_swath_eki_cancels_partial_swath_bias_and_xtrk_roll_tilt() -> None:
    rng = np.random.default_rng(123)
    n_j = 32
    u_ens = rng.standard_normal((2, n_j))
    grid = pd.date_range("2025-02-03T00:00:00Z", periods=5, freq="15min")
    bin_names = ["b0", "b1", "b2", "b3", "b4", "b5"]
    g_idx = {name: i for i, name in enumerate(bin_names)}
    # Nonlinear backwater curvature h_quad(x) orthogonal to linear cross-track ramp xtrk
    x_pos = np.array([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5], dtype=np.float64)
    curv_basis = x_pos**2 - np.mean(x_pos**2)
    xtrk_vals = np.array([42.0, 45.0, 48.0, 51.0, 54.0, 57.0], dtype=np.float64)

    # Ensemble forward state: u[0] shifts scene level; u[1] controls non-planar backwater curvature
    results: list[hydro.Result] = []
    for j in range(n_j):
        st = np.zeros((len(grid), len(bin_names)), dtype=np.float64)
        for ti in range(len(grid)):
            st[ti, :] = 1.5 + 0.25 * u_ens[0, j] + 0.08 * u_ens[1, j] * curv_basis
        results.append(_mock_result(st))

    true_curv = 1.40
    # Pass 1 observes subset [b0..b3]; Pass 2 observes subset [b1..b5]
    rows_clean = []
    for b_i in (0, 1, 2, 3):
        rows_clean.append(
            {
                "bin_id": bin_names[b_i],
                "cycle": 27,
                "pass": 580,
                "n_nodes": 8,
                "wse_egm08_m": 0.49 + 0.08 * true_curv * curv_basis[b_i],
                "wse_mad_m": 0.02,
                "xtrk_km": xtrk_vals[b_i],
                "t_utc": pd.Timestamp("2025-02-03T00:15:00Z"),
            }
        )
    for b_i in (1, 2, 3, 4, 5):
        rows_clean.append(
            {
                "bin_id": bin_names[b_i],
                "cycle": 28,
                "pass": 11,
                "n_nodes": 10,
                "wse_egm08_m": 0.49 + 0.08 * true_curv * curv_basis[b_i],
                "wse_mad_m": 0.02,
                "xtrk_km": -xtrk_vals[b_i],
                "t_utc": pd.Timestamp("2025-02-03T00:45:00Z"),
            }
        )
    agg_clean = pd.DataFrame(rows_clean)

    # Inject BOTH huge pass-wide datum offsets AND linear cross-track KaRIn roll slopes!
    agg_rolled = agg_clean.copy()
    m1 = agg_rolled["cycle"] == 27
    m2 = agg_rolled["cycle"] == 28
    agg_rolled.loc[m1, "wse_egm08_m"] += 1.85 + 0.045 * agg_rolled.loc[m1, "xtrk_km"]
    agg_rolled.loc[m2, "wse_egm08_m"] += -2.40 - 0.060 * agg_rolled.loc[m2, "xtrk_km"]

    u_clean, _ = irregular_swot_swath_eki_update(
        u_ens,
        agg_clean,
        results,
        grid,
        g_idx,
        sigma_planar_bias=200.0,
        sigma_planar_roll=200.0,
        sigma_structural_bin=0.015,
        target_orth_rmse=0.004,
        seed=17,
    )
    u_rolled, _ = irregular_swot_swath_eki_update(
        u_ens,
        agg_rolled,
        results,
        grid,
        g_idx,
        sigma_planar_bias=200.0,
        sigma_planar_roll=200.0,
        sigma_structural_bin=0.015,
        target_orth_rmse=0.004,
        seed=17,
    )

    assert np.isclose(np.mean(u_clean[1]), np.mean(u_rolled[1]), atol=1e-3)
    assert abs(np.mean(u_rolled[1]) - true_curv) < 0.18

    with pytest.raises(ValueError, match="must match len\\(results\\)"):
        irregular_swot_swath_eki_update(u_ens[:, :5], agg_clean, results, grid, g_idx)


def test_screen_and_bin_real_swot_nodes_enforces_topology_80m_width_and_polder_guard(tmp_path: Path) -> None:
    # Mainstem COMID 15048149 (SWORD 77443000173, width 120m) and adjacent acute chute COMID 15048383 (no SWORD match)
    line_main = LineString([(623000.0, 4235000.0), (627000.0, 4235000.0)])
    line_chute = LineString([(623000.0, 4235060.0), (627000.0, 4235400.0)])
    core_rgdf = gpd.GeoDataFrame(
        {"comid": [15048149, 15048383], "geometry": [line_main, line_chute]},
        crs="EPSG:32610",
    )
    sword_gdf = gpd.GeoDataFrame(
        {"reach_id": [77443000173], "geometry": [line_main]},
        crs="EPSG:32610",
    )
    assert match_comids_to_sword_reaches(core_rgdf, sword_gdf) == {15048149: 77443000173}

    poly_utm = Polygon(
        [
            (622900.0, 4234930.0),
            (627100.0, 4234930.0),
            (627100.0, 4235080.0),
            (622900.0, 4235080.0),
        ]
    )
    poly_4326 = gpd.GeoSeries([poly_utm], crs="EPSG:32610").to_crs("EPSG:4326").iloc[0]
    nhdarea_path = tmp_path / "nhdarea.json"
    nhdarea_path.write_text(
        json.dumps(
            {
                "type": "FeatureCollection",
                "features": [{"type": "Feature", "geometry": poly_4326.__geo_interface__}],
            }
        ),
        encoding="utf-8",
    )

    pts_utm = gpd.GeoSeries(
        [
            LineString([(623500.0, 4235050.0), (623501.0, 4235050.0)]).interpolate(
                0.0
            ),  # closer to chute, but reach_id=77443000173!
            LineString([(623800.0, 4235000.0), (623801.0, 4235000.0)]).interpolate(0.0),  # node 2 in channel
            LineString([(624100.0, 4235000.0), (624101.0, 4235000.0)]).interpolate(0.0),  # bloated width (polder!)
            LineString([(624400.0, 4235220.0), (624401.0, 4235220.0)]).interpolate(0.0),  # centroid outside levee!
        ],
        crs="EPSG:32610",
    ).to_crs("EPSG:4326")

    def _row(
        node_id: int,
        lon: float,
        lat: float,
        wse: float,
        width: float,
        p_width: float,
        fname: str,
        *,
        reach_id: str = "77443000173",
        xtrk_m: float = 48000.0,
    ) -> dict[str, Any]:
        return {
            "reach_id": reach_id,
            "node_id": str(node_id),
            "cycle": 28,
            "pass": 11,
            "crid": "PGD0" if "PGD0" in fname else "PID0",
            "filename": fname,
            "time": 791852538.0,
            "time_str": "2025-02-03T23:02:18Z",
            "lat": lat,
            "lon": lon,
            "wse": wse,
            "wse_u": 0.08,
            "width": width,
            "p_width": p_width,
            "area_total": 20000.0,
            "area_detct": 19000.0,
            "node_q_b": 0,
            "dark_frac": 0.05,
            "xtrk_dist": xtrk_m,
            "xovr_cal_q": 0,
            "n_good_pix": 85,
            "p_wse": 2.0,
            "p_dist_out": 40000.0,
            "ice_clim_f": 0,
            "ice_dyn_f": 0,
        }

    p0, p1, p2, p3 = pts_utm.tolist()
    df_nodes = pd.DataFrame(
        [
            # Node 101 duplicated across PGD0 (wse=2.10) and PID0 (wse=9.99); sits closer to chute 15048383
            # in Euclidean distance (10m vs 50m), MUST snap to mainstem 15048149 via reach_id=77443000173!
            _row(101, p0.x, p0.y, 2.10, 108.0, 100.0, "SWOT_Node_028_011_NA_PGD0.parquet"),
            _row(101, p0.x, p0.y, 9.99, 108.0, 100.0, "SWOT_Node_028_011_NA_PID0.parquet"),
            # Node 102 clean in-channel node (wse=2.20)
            _row(102, p1.x, p1.y, 2.20, 112.0, 100.0, "SWOT_Node_028_011_NA_PGD0.parquet"),
            # Node 103 winter-flooded polder width inflation (width=520m vs p_width=100m, wse=-1.80m) -> reject!
            _row(103, p2.x, p2.y, -1.80, 520.0, 100.0, "SWOT_Node_028_011_NA_PGD0.parquet"),
            # Node 104 water centroid pulled onto subsided island pond outside polygon -> reject!
            _row(104, p3.x, p3.y, -2.30, 105.0, 100.0, "SWOT_Node_028_011_NA_PGD0.parquet"),
            # Node 105 narrow <80m layover chute (p_width=52m) -> rejected at cookbook 80m floor!
            _row(105, p1.x, p1.y, 3.90, 55.0, 52.0, "SWOT_Node_028_011_NA_PGD0.parquet"),
            # Node 106 outer-swath >60 km roll curl (xtrk=61500m) -> rejected at 10-60 km band!
            _row(106, p1.x, p1.y, 1.50, 110.0, 100.0, "SWOT_Node_028_011_NA_PGD0.parquet", xtrk_m=61500.0),
        ]
    )
    parquet_path = tmp_path / "nodes.parquet"
    df_nodes.to_parquet(parquet_path, index=False)

    agg, swot_gauges, pts_snapped, pts_rejected, cascade = screen_and_bin_real_swot_nodes(
        nodes_parquet=parquet_path,
        nhdarea_json_path=nhdarea_path,
        core_rgdf=core_rgdf,
        sword_reaches_gdf=sword_gdf,
    )

    assert cascade["raw_event_rows"] == 7
    assert cascade["dedup_crid"] == 6
    assert cascade["cookbook_quality_and_80m_width"] == 4
    assert cascade["levee_polder_guard"] == 2
    assert len(pts_rejected) == 2
    assert len(pts_snapped) == 2
    assert set(pts_snapped["comid"].tolist()) == {15048149}
    assert len(agg) == 1
    assert len(swot_gauges) == 1
    assert np.isclose(float(agg["wse_egm08_m"].iloc[0]), 2.15)
