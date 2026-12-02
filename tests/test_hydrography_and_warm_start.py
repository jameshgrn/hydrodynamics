"""Tests for hydrography topology normalization (serial links, pointer graphs, 4+-way hubs)
and multi-loop / multi-outlet steady GVF `warm_start`."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import duckdb
import numpy as np
import pyarrow as pa
import pytest

import hydro


def _reach_stage_and_discharge(net: hydro.Network, reach: str) -> tuple[np.ndarray, np.ndarray]:
    idx = list(net._reaches).index(reach)
    cells = net._cells[idx]
    state = net._initial[idx]
    w = cells["width"]
    z = cells["side_slope"]
    a = state["area"]
    depth = 2.0 * a / (w + np.sqrt(w * w + 4.0 * z * a))
    return cells["bed"] + depth, state["discharge"].copy()


@pytest.mark.parametrize("scheme", ["first", "second"])
def test_serial_reaches_exact_single_reach_parity_and_dry_transcritical_seam(
    scheme: Literal["first", "second"],
) -> None:
    counts = (7, 11, 12)
    total = sum(counts)
    dx = np.concatenate(
        [
            np.full(counts[0], 40.0),
            np.full(counts[1], 25.0),
            np.full(counts[2], 35.0),
        ]
    )
    edges = np.concatenate(([0.0], np.cumsum(dx)))
    x = edges[:-1] + 0.5 * dx
    bed = 1.2 - 3.5e-4 * x + 0.15 * np.exp(-(((x - 420.0) / 90.0) ** 2))
    width = 14.0 + 2.5 * np.sin(x / 180.0)
    side_slope = 0.6 + 0.2 * np.cos(x / 150.0)
    manning = np.full(total, 0.029)
    init_stage = np.maximum(bed + 1.8, 2.6)

    mono = hydro.Network()
    mono.add_reach(
        "all",
        dx=dx,
        bed=bed,
        width=width,
        side_slope=side_slope,
        manning=manning,
        initial_stage=init_stage,
        initial_discharge=18.0,
    )
    mono.add_pulse_boundary("all", "left", "discharge", base=18.0, amplitude=22.0, start=30.0, duration=480.0)
    mono.add_pulse_boundary("all", "right", "stage", base=2.6)
    mono.add_lateral_pulse("all", base=6.0, start_m=float(edges[counts[0]]), end_m=float(edges[counts[0] + counts[1]]))
    mono.add_gauge("g0", "all", float(x[3]))
    mono.add_gauge("g1", "all", float(x[counts[0] + 5]))
    mono.add_gauge("g2", "all", float(x[counts[0] + counts[1] + 6]))

    chained = hydro.Network()
    s0, s1 = counts[0], counts[0] + counts[1]
    slices = (("r0", slice(0, s0)), ("r1", slice(s0, s1)), ("r2", slice(s1, total)))
    for r_name, sl in slices:
        chained.add_reach(
            r_name,
            dx=dx[sl],
            bed=bed[sl],
            width=width[sl],
            side_slope=side_slope[sl],
            manning=manning[sl],
            initial_stage=init_stage[sl],
            initial_discharge=18.0,
        )
    chained.add_link("r0", "r1")
    chained.add_link("r1", "r2")
    chained.add_pulse_boundary("r0", "left", "discharge", base=18.0, amplitude=22.0, start=30.0, duration=480.0)
    chained.add_pulse_boundary("r2", "right", "stage", base=2.6)
    chained.add_lateral_pulse("r1", base=6.0)
    chained.add_gauge("g0", "r0", float(x[3]))
    chained.add_gauge("g1", "r1", float(x[counts[0] + 5] - edges[s0]))
    chained.add_gauge("g2", "r2", float(x[counts[0] + counts[1] + 6] - edges[s1]))

    chained_case = chained.to_case()
    assert len(chained_case.ports) == 2
    assert len(chained_case.junctions) == 0
    assert chained_case.cells["cfl_dx"][s0 - 1] == 25.0
    assert chained_case.cells["cfl_dx"][s0] == 25.0
    assert chained_case.cells["cfl_dx"][s1 - 1] == 25.0
    assert chained_case.cells["cfl_dx"][s1] == 25.0

    res_mono = mono.solve(duration=900.0, sample_interval=150.0, backend="cpu", scheme=scheme, cpu_threads=1)
    res_chain = chained.solve(duration=900.0, sample_interval=150.0, backend="cpu", scheme=scheme, cpu_threads=1)

    np.testing.assert_allclose(res_chain.stage, res_mono.stage, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(res_chain.discharge, res_mono.discharge, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(res_chain.final_area, res_mono.final_area, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(res_chain.final_discharge, res_mono.final_discharge, atol=1e-12, rtol=1e-12)

    # Dry-bed dam break crossing a serial reach seam (wet left reach -> initially dry right reach).
    dam = hydro.Network()
    dam.add_reach("reservoir", dx=10.0, bed=0.0, width=5.0, initial_stage=2.5, cells=15)
    dam.add_reach("dry_floodway", dx=10.0, bed=0.0, width=5.0, initial_area=0.0, cells=25)
    dam.add_link("reservoir", "dry_floodway")
    dam.add_wall("reservoir", "left")
    dam.add_wall("dry_floodway", "right")
    dam.add_gauge("front", "dry_floodway", 65.0)

    assert dam.inspect() == ()
    dam_res = dam.solve(duration=25.0, sample_interval=5.0, backend="cpu", scheme=scheme, cpu_threads=1)
    assert float(dam_res.depth[-1, 0]) > 0.25
    assert dam_res.volume_residual < 1e-12


def test_serial_links_bundle_tables_diagnostics_and_ensemble_roundtrip(tmp_path: Path) -> None:
    net = hydro.Network()
    net.add_reach("up_a", dx=30.0, bed=0.6, width=10.0, side_slope=0.5, manning=0.03, initial_stage=2.5, cells=8)
    net.add_reach("up_b", dx=20.0, bed=0.5, width=10.0, side_slope=0.5, manning=0.03, initial_stage=2.5, cells=8)
    net.add_reach("trib", dx=25.0, bed=0.5, width=8.0, side_slope=0.5, manning=0.03, initial_stage=2.5, cells=8)
    net.add_reach("tail", dx=35.0, bed=0.2, width=18.0, side_slope=0.5, manning=0.028, initial_stage=2.5, cells=10)
    net.add_link("up_a", "up_b")
    net.add_junction("up_b", "right", "trib", "right", "tail", "left")
    net.add_pulse_boundary("up_a", "left", "discharge", base=12.0)
    net.add_pulse_boundary("trib", "left", "discharge", base=6.0)
    net.add_pulse_boundary("tail", "right", "stage", base=2.5)
    net.add_lateral_pulse("up_b", base=3.0, name="local_runoff")
    net.add_gauge("g_up_b", "up_b", 80.0)
    net.add_gauge("g_tail", "tail", 175.0)

    net.warm_start()
    assert net.inspect(duration=600.0) == ()

    tables = net.to_tables()
    assert "links" in tables
    from_tbl = hydro.Network.from_tables(**tables)
    bundle_dir = net.save(tmp_path / "serial_bundle")
    assert (bundle_dir / "links.parquet").is_file()
    from_bundle = hydro.Network.load(bundle_dir)

    ref = net.solve(duration=600.0, sample_interval=150.0, backend="cpu", scheme="second", cpu_threads=1)
    r_tbl = from_tbl.solve(duration=600.0, sample_interval=150.0, backend="cpu", scheme="second", cpu_threads=1)
    r_bnd = from_bundle.solve(duration=600.0, sample_interval=150.0, backend="cpu", scheme="second", cpu_threads=1)
    np.testing.assert_allclose(r_tbl.stage, ref.stage, atol=1e-12)
    np.testing.assert_allclose(r_bnd.stage, ref.stage, atol=1e-12)

    ens = hydro.sweep_ensemble(
        net,
        {"run_id": ["smooth_b", "rough_b"], "manning:up_b": [0.020, 0.055]},
        duration=600.0,
        sample_interval=150.0,
        backend="cpu",
        scheme="second",
    )
    assert float(ens.stage[1, -1, 0]) > float(ens.stage[0, -1, 0])

    # Steep bed drop right across a serial reach seam must emit steep_bed_step.
    stepped = hydro.Network()
    stepped.add_reach("hi", dx=25.0, bed=3.0, width=8.0, initial_stage=4.0, cells=4)
    stepped.add_reach("lo", dx=25.0, bed=0.5, width=8.0, initial_stage=4.0, cells=4)
    stepped.add_link("hi", "lo")
    stepped.add_wall("hi", "left")
    stepped.add_wall("lo", "right")
    diags = stepped.inspect()
    assert [d.code for d in diags] == ["steep_bed_step"]
    assert diags[0].reach == "hi"
    assert diags[0].cell_index == 3

    # Validation errors on add_link.
    err_net = hydro.Network()
    err_net.add_reach("a", dx=20.0, bed=0.0, width=5.0, initial_stage=1.0, cells=3)
    err_net.add_reach("b", dx=20.0, bed=0.0, width=5.0, initial_stage=1.0, cells=3)
    with pytest.raises(ValueError, match="unknown reach"):
        err_net.add_link("a", "missing")
    with pytest.raises(ValueError, match="itself"):
        err_net.add_link("a", "a")
    err_net.add_link("a", "b")
    with pytest.raises(ValueError, match="already assigned"):
        err_net.add_wall("a", "right")
    with pytest.raises(ValueError, match="already assigned"):
        err_net.add_wall("b", "left")


def test_pointer_topology_duckdb_and_sword_bifurcation_lists() -> None:
    con = duckdb.connect()
    cells_rel = con.sql(
        """
        WITH cfg AS (
            SELECT 'hw_1' AS reach, 0 AS ord, 0.8 AS bed, 12.0 AS width
            UNION ALL SELECT 'hw_2', 1, 0.6, 12.0
            UNION ALL SELECT 'trib', 2, 0.6, 10.0
            UNION ALL SELECT 'trunk', 3, 0.4, 22.0
            UNION ALL SELECT 'pass_w', 4, 0.1, 14.0
            UNION ALL SELECT 'pass_e', 5, 0.1, 10.0
        )
        SELECT
            c.reach,
            i AS cell_index,
            40.0 AS dx,
            c.bed,
            c.width,
            0.5 AS side_slope,
            0.028 AS manning,
            2.6 AS initial_stage,
            0.0 AS initial_discharge
        FROM cfg c
        CROSS JOIN generate_series(0, 9) AS t(i)
        ORDER BY c.ord, i
        """
    )
    # SQL edge-list pointer table: serial (hw_1 -> hw_2), confluence (hw_2 + trib -> trunk),
    # and bifurcation (trunk -> pass_w, trunk -> pass_e), plus NULL outlets.
    edges_rel = con.sql(
        """
        SELECT 'hw_1' AS reach, 'hw_2' AS to_reach
        UNION ALL SELECT 'hw_2', 'trunk'
        UNION ALL SELECT 'trib', 'trunk'
        UNION ALL SELECT 'trunk', 'pass_w'
        UNION ALL SELECT 'trunk', 'pass_e'
        UNION ALL SELECT 'pass_w', NULL
        UNION ALL SELECT 'pass_e', NULL
        """
    )
    bounds = {
        "reach": ["hw_1", "trib", "pass_w", "pass_e"],
        "end": ["left", "left", "right", "right"],
        "kind": ["discharge", "discharge", "stage", "stage"],
        "base": [24.0, 12.0, 2.5, 2.5],
    }
    gauges = {
        "gauge": ["g_trunk", "g_w", "g_e"],
        "reach": ["trunk", "pass_w", "pass_e"],
        "distance_m": [200.0, 200.0, 200.0],
    }

    net_sql = hydro.Network.from_tables(cells_rel, reaches=edges_rel, boundaries=bounds, gauges=gauges)
    assert net_sql._serial_links == [("hw_1", "hw_2")]
    assert len(net_sql._junctions) == 2

    # Same network specified with SWORD-style list<string> downstream reach pointers in PyArrow & Python dict.
    arrow_reaches = pa.table(
        {
            "reach": pa.array(["hw_1", "hw_2", "trib", "trunk", "pass_w", "pass_e"], type=pa.string()),
            "to_reach": pa.array(
                [["hw_2"], ["trunk"], ["trunk"], ["pass_w", "pass_e"], [], None],
                type=pa.list_(pa.string()),
            ),
        }
    )
    net_list = hydro.Network.from_tables(cells_rel, reaches=arrow_reaches, boundaries=bounds, gauges=gauges)

    net_sql.warm_start()
    net_list.warm_start()
    res_sql = net_sql.solve(duration=600.0, sample_interval=150.0, backend="cpu", scheme="second", cpu_threads=1)
    res_list = net_list.solve(duration=600.0, sample_interval=150.0, backend="cpu", scheme="second", cpu_threads=1)
    np.testing.assert_allclose(res_sql.stage, res_list.stage, atol=1e-12)
    np.testing.assert_allclose(res_sql.discharge, res_list.discharge, atol=1e-12)
    assert res_sql.volume_residual < 1e-11

    # Pointer validation errors.
    simple_cells = {
        "reach": ["a", "b"],
        "dx": [20.0, 20.0],
        "bed": [0.0, 0.0],
        "width": [5.0, 5.0],
        "initial_stage": [1.0, 1.0],
    }
    with pytest.raises(ValueError, match="not both"):
        hydro.Network.from_tables(
            simple_cells,
            reaches={"reach": ["a", "b"], "from_node": ["0", "1"], "to_node": ["1", "2"], "to_reach": ["b", None]},
        )
    with pytest.raises(ValueError, match="unknown to_reach"):
        hydro.Network.from_tables(
            simple_cells,
            reaches={"reach": ["a", "b"], "to_reach": ["ghost", None]},
        )
    with pytest.raises(ValueError, match="self-loop"):
        hydro.Network.from_tables(
            simple_cells,
            reaches={"reach": ["a", "b"], "to_reach": ["a", None]},
        )
    with pytest.raises(ValueError, match="duplicate directed"):
        hydro.Network.from_tables(
            simple_cells,
            reaches={"reach": ["a", "a", "b"], "to_reach": ["b", "b", None]},
        )


def test_degree_4_and_5_junction_autosplit_cfl_and_physics() -> None:
    # Degree-4 coastal trifurcation (Head of Passes style: 1 trunk -> 3 passes)
    # and degree-5 confluence+split hub (3 tributaries -> 2 distributaries).
    reaches_cfg = [
        ("in_1", 40.0, 0.8, 12.0),
        ("in_2", 35.0, 0.8, 10.0),
        ("in_3", 30.0, 0.8, 8.0),
        ("mid_a", 30.0, 0.5, 18.0),
        ("mid_b", 40.0, 0.5, 12.0),
        ("pass_1", 35.0, 0.1, 14.0),
        ("pass_2", 30.0, 0.1, 10.0),
        ("pass_3", 45.0, 0.1, 8.0),
    ]
    rows_r, rows_dx, rows_bed, rows_w, rows_stg = [], [], [], [], []
    for r_name, dx_val, bed_val, w_val in reaches_cfg:
        n_c = 12
        rows_r.extend([r_name] * n_c)
        rows_dx.extend([dx_val] * n_c)
        rows_bed.extend(np.linspace(bed_val + 0.08, bed_val, n_c).tolist())
        rows_w.extend([w_val] * n_c)
        rows_stg.extend([3.0] * n_c)

    cells = {
        "reach": rows_r,
        "dx": rows_dx,
        "bed": rows_bed,
        "width": rows_w,
        "side_slope": [0.5] * len(rows_r),
        "manning": [0.026] * len(rows_r),
        "initial_stage": rows_stg,
    }
    # Node 'hub5' has degree 5 (3 inflows + 2 outflows); node 'head4' has degree 4 (1 inflow + 3 outflows).
    reaches_tbl = {
        "reach": ["in_1", "in_2", "in_3", "mid_a", "mid_b", "pass_1", "pass_2", "pass_3"],
        "from_node": ["u1", "u2", "u3", "hub5", "hub5", "head4", "head4", "head4"],
        "to_node": ["hub5", "hub5", "hub5", "head4", "out_b", "p1", "p2", "p3"],
    }
    boundaries = {
        "reach": ["in_1", "in_2", "in_3", "mid_b", "pass_1", "pass_2", "pass_3"],
        "end": ["left", "left", "left", "right", "right", "right", "right"],
        "kind": ["discharge", "discharge", "discharge", "stage", "stage", "stage", "stage"],
        "base": [20.0, 15.0, 10.0, 2.80, 2.80, 2.80, 2.80],
    }
    gauges = {
        "gauge": ["g_mid_a", "g_mid_b", "g_p1", "g_p2", "g_p3"],
        "reach": ["mid_a", "mid_b", "pass_1", "pass_2", "pass_3"],
        "distance_m": [180.0, 200.0, 175.0, 150.0, 225.0],
    }

    net = hydro.Network.from_tables(cells, reaches=reaches_tbl, boundaries=boundaries, gauges=gauges)
    case = net.to_case()
    # Smallest user dx at hub5/head4 is 30.0 m; generated couplers must not reduce cfl_dx below 30.0 m.
    assert float(np.min(case.cells["cfl_dx"])) == pytest.approx(30.0)

    net.warm_start()
    diags = net.inspect(duration=1800.0)
    assert not [d for d in diags if d.severity == "error"]

    _, q_mid_b = _reach_stage_and_discharge(net, "mid_b")
    _, q_p1 = _reach_stage_and_discharge(net, "pass_1")
    _, q_p2 = _reach_stage_and_discharge(net, "pass_2")
    _, q_p3 = _reach_stage_and_discharge(net, "pass_3")
    total_out = float(q_mid_b[-1] + q_p1[-1] + q_p2[-1] + q_p3[-1])
    assert total_out == pytest.approx(45.0, rel=1e-9)
    assert float(q_p1[0]) > float(q_p2[0]) > float(q_p3[0]) > 0.0

    res = net.solve(duration=1800.0, sample_interval=300.0, backend="cpu", scheme="second")
    assert float(np.max(np.abs(res.stage[-1] - res.stage[0]))) < 0.02
    assert res.volume_residual < 1e-11

    # Raise pass_3 tailwater by 10 cm (2.90 m vs 2.75 m at pass_1) to drive tidal backflow (q_p3 < 0).
    tidal_bounds = dict(boundaries, base=[20.0, 15.0, 10.0, 2.85, 2.75, 2.80, 2.90])
    tidal_net = hydro.Network.from_tables(cells, reaches=reaches_tbl, boundaries=tidal_bounds, gauges=gauges)
    tidal_net.warm_start()
    _, tq_mid_b = _reach_stage_and_discharge(tidal_net, "mid_b")
    _, tq_p1 = _reach_stage_and_discharge(tidal_net, "pass_1")
    _, tq_p2 = _reach_stage_and_discharge(tidal_net, "pass_2")
    _, tq_p3 = _reach_stage_and_discharge(tidal_net, "pass_3")
    assert float(tq_p3[0]) < 0.0
    assert float(tq_p1[0]) > 0.0
    assert float(tq_mid_b[-1] + tq_p1[-1] + tq_p2[-1] + tq_p3[-1]) == pytest.approx(45.0, rel=1e-9)
    tidal_res = tidal_net.solve(duration=1800.0, sample_interval=300.0, backend="cpu", scheme="second")
    assert float(np.max(np.abs(tidal_res.stage[-1] - tidal_res.stage[0]))) < 0.025
    assert tidal_res.volume_residual < 1e-11


def test_warm_start_multi_outlet_delta_and_multi_loop_braided_network() -> None:
    # 1. Pure stage-driven channel (0 discharge BCs -> len(a_eq) == 0, nullity = 1).
    stage_only = hydro.Network()
    n_c = 25
    dx = 40.0
    x = (n_c - (np.arange(n_c) + 0.5)) * dx
    bed = 2e-4 * x
    stage_only.add_reach(
        "canal", dx=dx, bed=bed, width=20.0, side_slope=0.5, manning=0.025, initial_stage=2.5, cells=n_c
    )
    stage_only.add_pulse_boundary("canal", "left", "stage", base=2.2)
    stage_only.add_pulse_boundary("canal", "right", "stage", base=2.0)
    stage_only.add_reach_gauges("canal")

    stage_only.warm_start()
    _, q_canal = _reach_stage_and_discharge(stage_only, "canal")
    # Uniform normal depth h = 2.0 m on S0 = 2e-4: Q = A * R^(2/3) * sqrt(S0) / n
    a_n = 2.0 * (20.0 + 0.5 * 2.0)
    p_n = 20.0 + 2.0 * 2.0 * np.hypot(1.0, 0.5)
    q_expected = a_n * (a_n / p_n) ** (2.0 / 3.0) * np.sqrt(2e-4) / 0.025
    assert float(q_canal[0]) == pytest.approx(q_expected, rel=1e-3)
    res_canal = stage_only.solve(duration=1200.0, sample_interval=300.0, backend="cpu", scheme="second")
    assert float(np.max(np.abs(res_canal.stage[-1] - res_canal.stage[0]))) < 0.01

    # 2. Braided double-loop + 2 tidal stage outlets + serial headwater + lateral inflow (nullity = 3).
    # Graph:
    #   hw_a -> hw_b (serial link, +10 m3/s lateral inflow)
    #   hw_b splits into loop1_w & loop1_n -> rejoin into mid_trunk
    #   mid_trunk splits into loop2_w & loop2_n -> rejoin into delta_apex
    #   delta_apex splits into west_bay (stage 2.55 m) & east_bay (stage 2.70 m)
    braid = hydro.Network()
    specs = [
        ("hw_a", 0.90, 30.0, 0.026),
        ("hw_b", 0.80, 30.0, 0.026),
        ("loop1_w", 0.65, 24.0, 0.024),
        ("loop1_n", 0.65, 12.0, 0.034),
        ("mid_trunk", 0.50, 32.0, 0.026),
        ("loop2_w", 0.35, 22.0, 0.023),
        ("loop2_n", 0.35, 14.0, 0.032),
        ("delta_apex", 0.20, 34.0, 0.025),
        ("west_bay", 0.05, 22.0, 0.024),
        ("east_bay", 0.05, 16.0, 0.028),
    ]
    for r_name, bed_dn, w_val, n_val in specs:
        braid.add_reach(
            r_name,
            dx=40.0,
            bed=np.linspace(bed_dn + 0.08, bed_dn, 16),
            width=w_val,
            side_slope=0.5,
            manning=n_val,
            initial_stage=2.8,
            cells=16,
        )
    braid.add_link("hw_a", "hw_b")
    braid.add_lateral_pulse("hw_a", base=6.0, name="upper_runoff")
    braid.add_lateral_pulse("hw_b", base=4.0, name="trib_runoff")
    braid.add_junction("hw_b", "right", "loop1_w", "left", "loop1_n", "left")
    braid.add_junction("loop1_w", "right", "loop1_n", "right", "mid_trunk", "left")
    braid.add_junction("mid_trunk", "right", "loop2_w", "left", "loop2_n", "left")
    braid.add_junction("loop2_w", "right", "loop2_n", "right", "delta_apex", "left")
    braid.add_junction("delta_apex", "right", "west_bay", "left", "east_bay", "left")
    braid.add_pulse_boundary("hw_a", "left", "discharge", base=90.0)
    braid.add_pulse_boundary("west_bay", "right", "stage", base=2.55)
    braid.add_pulse_boundary("east_bay", "right", "stage", base=2.70)
    for r_name in ("loop1_w", "loop1_n", "loop2_w", "loop2_n", "west_bay", "east_bay"):
        braid.add_gauge(f"g_{r_name}", r_name, 320.0)

    braid.warm_start()
    assert braid.inspect(duration=1800.0) == ()

    _, q_l1w = _reach_stage_and_discharge(braid, "loop1_w")
    _, q_l1n = _reach_stage_and_discharge(braid, "loop1_n")
    _, q_l2w = _reach_stage_and_discharge(braid, "loop2_w")
    _, q_l2n = _reach_stage_and_discharge(braid, "loop2_n")
    _, q_wb = _reach_stage_and_discharge(braid, "west_bay")
    _, q_eb = _reach_stage_and_discharge(braid, "east_bay")

    assert float(q_l1w[0]) > float(q_l1n[0]) > 0.0
    assert float(q_l2w[0]) > float(q_l2n[0]) > 0.0
    assert float(q_wb[0]) > float(q_eb[0]) > 0.0
    assert float(q_l1w[0] + q_l1n[0]) == pytest.approx(100.0, rel=1e-9)
    assert float(q_l2w[0] + q_l2n[0]) == pytest.approx(100.0, rel=1e-9)
    assert float(q_wb[0] + q_eb[0]) == pytest.approx(100.0, rel=1e-9)

    res_braid = braid.solve(duration=1800.0, sample_interval=300.0, backend="cpu", scheme="second")
    assert float(np.max(np.abs(res_braid.stage[-1] - res_braid.stage[0]))) < 0.02
    assert res_braid.volume_residual < 1e-11
