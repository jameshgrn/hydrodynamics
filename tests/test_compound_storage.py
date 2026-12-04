"""Physics, kurtosis-attenuation, I/O, and edge/error tests for compound dead storage."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import pytest

import hydro


def _excess_kurtosis(x: np.ndarray) -> float:
    centered = x - np.mean(x)
    var = float(np.mean(centered * centered))
    return float(np.mean(centered**4) / (var * var) - 3.0)


@pytest.mark.parametrize("scheme", ["first", "second"])
def test_zero_storage_slope_matches_baseline_identically(scheme: Literal["first", "second"]) -> None:
    bed = np.linspace(4.0, 0.0, 40)
    net_base = hydro.Network()
    net_base.add_reach(
        "r",
        dx=100.0,
        bed=bed,
        width=18.0,
        side_slope=0.8,
        manning=0.03,
        initial_stage=bed + 2.0,
        initial_discharge=35.0,
    )
    net_base.add_pulse_boundary("r", "left", "discharge", base=35.0, amplitude=45.0, start=60.0, duration=900.0)
    net_base.add_pulse_boundary("r", "right", "stage", base=2.0)
    net_base.add_gauge("mid", "r", distance_m=2000.0)

    net_zero = hydro.Network()
    net_zero.add_reach(
        "r",
        dx=100.0,
        bed=bed,
        width=18.0,
        side_slope=0.8,
        manning=0.03,
        storage_depth=1.2,
        storage_slope=0.0,
        initial_stage=bed + 2.0,
        initial_discharge=35.0,
    )
    net_zero.add_pulse_boundary("r", "left", "discharge", base=35.0, amplitude=45.0, start=60.0, duration=900.0)
    net_zero.add_pulse_boundary("r", "right", "stage", base=2.0)
    net_zero.add_gauge("mid", "r", distance_m=2000.0)

    res_base = net_base.solve(duration=1800.0, sample_interval=60.0, backend="cpu", scheme=scheme)
    res_zero = net_zero.solve(duration=1800.0, sample_interval=60.0, backend="cpu", scheme=scheme)

    assert np.array_equal(res_zero.stage, res_base.stage)
    assert np.array_equal(res_zero.discharge, res_base.discharge)
    assert np.array_equal(res_zero.final_area, res_base.final_area)
    assert np.array_equal(res_zero.final_discharge, res_base.final_discharge)
    assert np.array_equal(res_zero.area, res_base.area)
    assert np.array_equal(res_zero.velocity, res_base.velocity)
    assert np.array_equal(res_zero.froude, res_base.froude)


@pytest.mark.parametrize("scheme", ["first", "second"])
def test_compound_lake_at_rest_and_wetting_drying(scheme: Literal["first", "second"]) -> None:
    count = 96
    i = np.arange(count, dtype=np.float64)
    x = (i - 48.0) / 14.0
    bed = 0.5 + 1.8 * np.exp(-x * x) + 0.15 * np.cos(0.63 * i)
    width = 10.0 + 2.0 * np.sin(0.17 * i)
    side_slope = 0.6 + 0.25 * np.cos(0.23 * i)
    storage_depth = 0.30 + 0.15 * np.sin(0.29 * i)
    storage_slope = np.where(i % 4 == 0, 0.0, 12.0 + 5.0 * np.cos(0.13 * i))
    water_level = 1.85
    initial_stage = np.maximum(water_level, bed)

    net = hydro.Network()
    net.add_reach(
        "lake",
        dx=30.0,
        bed=bed,
        width=width,
        side_slope=side_slope,
        manning=0.032,
        storage_depth=storage_depth,
        storage_slope=storage_slope,
        initial_stage=initial_stage,
        initial_discharge=0.0,
    )
    net.add_wall("lake", "left")
    net.add_wall("lake", "right")
    net.add_reach_gauges("lake")

    res = net.solve(duration=900.0, sample_interval=150.0, backend="cpu", scheme=scheme)
    wet_mask = bed < water_level - 1e-4
    assert res.volume_residual < 1e-12
    assert np.max(np.abs(res.stage[-1, wet_mask] - water_level)) < 1e-11
    assert np.max(np.abs(res.discharge)) < 1e-10


@pytest.mark.parametrize("scheme", ["first", "second"])
def test_compound_storage_attenuates_flood_peak_and_kurtosis(scheme: Literal["first", "second"]) -> None:
    count = 120
    dx = 250.0
    slope = 3.5e-4
    bed = slope * (count - (np.arange(count, dtype=np.float64) + 0.5)) * dx
    duration = 86400.0
    times = np.linspace(0.0, duration, 289)
    # Sharp leptokurtic storm hydrograph above baseflow
    tau = (times - 10800.0) / 2400.0
    q_in = 120.0 + 780.0 * np.exp(-0.5 * tau * tau) ** 2
    assert _excess_kurtosis(q_in) > 5.0

    def build_case(stor_slope: float) -> hydro.Network:
        net = hydro.Network()
        net.add_reach(
            "main",
            dx=dx,
            bed=bed,
            width=45.0,
            side_slope=1.5,
            manning=0.032,
            storage_depth=2.1,
            storage_slope=stor_slope,
            initial_stage=bed + 1.8,
        )
        net.add_series_boundary("main", "left", "discharge", times=times, values=q_in)
        net.add_pulse_boundary("main", "right", "stage", base=float(bed[-1] + 1.8))
        net.add_gauge("up", "main", distance_m=2000.0)
        net.add_gauge("out", "main", distance_m=28000.0)
        net.warm_start()
        return net

    net_ch = build_case(0.0)
    net_fp = build_case(45.0)

    res_ch = net_ch.solve(duration=duration, sample_interval=300.0, backend="cpu", scheme=scheme)
    res_fp = net_fp.solve(duration=duration, sample_interval=300.0, backend="cpu", scheme=scheme)

    assert res_ch.volume_residual < 1e-12
    assert res_fp.volume_residual < 1e-12

    q_out_ch = res_ch.discharge[:, 1]
    q_out_fp = res_fp.discharge[:, 1]
    assert float(np.max(q_out_fp)) < 0.85 * float(np.max(q_out_ch))
    assert int(np.argmax(q_out_fp)) > int(np.argmax(q_out_ch))
    assert _excess_kurtosis(q_out_fp) < _excess_kurtosis(q_out_ch) - 1.0

    # Derived properties distinguish total storage area from active conveyance area
    over_mask = res_fp.depth[:, 1] > 2.15
    assert np.any(over_mask)
    assert np.all(res_fp.area[over_mask, 1] > res_fp.conveyance_area[over_mask, 1])
    expected_u = res_fp.discharge[over_mask, 1] / res_fp.conveyance_area[over_mask, 1]
    np.testing.assert_allclose(res_fp.velocity[over_mask, 1], expected_u, rtol=1e-12)


@pytest.mark.metal
@pytest.mark.parametrize("scheme", ["first", "second"])
def test_compound_storage_metal_matches_cpu(scheme: Literal["first", "second"]) -> None:
    count = 80
    dx = 250.0
    slope = 3.5e-4
    bed = slope * (count - (np.arange(count, dtype=np.float64) + 0.5)) * dx
    net = hydro.Network()
    net.add_reach(
        "main",
        dx=dx,
        bed=bed,
        width=45.0,
        side_slope=1.5,
        manning=0.032,
        storage_depth=2.0,
        storage_slope=40.0,
        initial_stage=bed + 1.8,
    )
    net.add_pulse_boundary("main", "left", "discharge", base=120.0, amplitude=650.0, start=300.0, duration=7200.0)
    net.add_pulse_boundary("main", "right", "stage", base=float(bed[-1] + 1.8))
    net.add_gauge("out", "main", distance_m=18000.0)
    net.warm_start()

    try:
        res_gpu = net.solve(duration=21600.0, sample_interval=300.0, backend="metal", scheme=scheme)
    except RuntimeError as exc:
        if "no Metal device available" in str(exc):
            pytest.skip("no Metal device available")
        raise
    res_cpu = net.solve(duration=21600.0, sample_interval=300.0, backend="cpu", scheme=scheme)

    assert res_gpu.volume_residual < 2e-5
    assert np.max(np.abs(res_gpu.stage - res_cpu.stage)) < 0.015
    assert np.max(np.abs(res_gpu.discharge - res_cpu.discharge)) / float(np.max(res_cpu.discharge)) < 0.01


def test_warm_start_steady_equilibrium_and_round_trip(tmp_path: Path) -> None:
    reaches = {
        "reach": ["r1", "r2", "r3"],
        "from_node": ["n0", "n1", "n2"],
        "to_node": ["n1", "n2", "n3"],
        "length_m": [2400.0, 300.0, 2300.0],
        "width": [30.0, 30.0, 30.0],
        "side_slope": [1.0, 1.0, 1.0],
        "manning": [0.03, 0.03, 0.03],
        "storage_depth": [1.5, 1.5, 1.5],
        "storage_slope": [20.0, 40.0, 20.0],
        "slope": [4e-4, 4e-4, 4e-4],
    }
    boundaries = {
        "reach": ["r1", "r3"],
        "end": ["left", "right"],
        "kind": ["discharge", "stage"],
        "base": [180.0, 2.8],
    }
    gauges = {
        "name": ["g_mid"],
        "reach": ["r2"],
        "distance_m": [150.0],
    }

    net = hydro.Network.from_hydrography(
        reaches,
        max_dx=400.0,
        min_reach_length_m=600.0,
        outlet_bed=0.0,
        boundaries=boundaries,
        gauges=gauges,
    )
    # r2 (300 m) coalesces into shorter neighbor r3 (2300 m) -> length-weighted storage_slope = (300*40 + 2300*20)/2600
    expected_slope = (300.0 * 40.0 + 2300.0 * 20.0) / 2600.0
    np.testing.assert_allclose(net._cells[0]["storage_slope"], 20.0, rtol=1e-12)
    np.testing.assert_allclose(net._cells[1]["storage_slope"], expected_slope, rtol=1e-12)

    net.warm_start()
    diags = net.inspect(duration=7200.0)
    assert not [d for d in diags if d.severity == "error"]

    reaches_no_stor = dict(reaches, storage_slope=[0.0, 0.0, 0.0])
    net_no_stor = hydro.Network.from_hydrography(
        reaches_no_stor,
        max_dx=400.0,
        min_reach_length_m=600.0,
        outlet_bed=0.0,
        boundaries=boundaries,
        gauges=gauges,
    )
    net_no_stor.warm_start()

    # Steady GVF stage is identical with or without dead storage, while stored volume is larger
    res = net.solve(duration=7200.0, sample_interval=360.0, backend="cpu", scheme="second")
    res_no_stor = net_no_stor.solve(duration=7200.0, sample_interval=360.0, backend="cpu", scheme="second")
    assert res.volume_residual < 1e-12
    np.testing.assert_allclose(res.stage[0], res_no_stor.stage[0], atol=1e-12)
    assert float(np.sum(res.final_area)) > float(np.sum(res_no_stor.final_area)) * 1.25
    np.testing.assert_allclose(res.stage[-1], res_no_stor.stage[-1], atol=5e-3)
    np.testing.assert_allclose(res.discharge[-1], 180.0, rtol=0.01)

    # Bundle save/load round-trip preserves compound storage identically
    bundle_dir = tmp_path / "compound_bundle"
    net.save(bundle_dir)
    loaded = hydro.Network.load(bundle_dir)
    res_loaded = loaded.solve(duration=7200.0, sample_interval=360.0, backend="cpu", scheme="second")
    assert np.array_equal(res_loaded.stage, res.stage)
    assert np.array_equal(res_loaded.discharge, res.discharge)
    assert np.array_equal(res_loaded.final_area, res.final_area)

    # Ensemble width_scale preserves water depth in presence of overbank storage
    ens = hydro.sweep_ensemble(
        net,
        {"run_id": ["narrow", "wide"], "width_scale": [0.85, 1.15]},
        duration=600.0,
        sample_interval=120.0,
        backend="cpu",
        scheme="second",
    )
    np.testing.assert_allclose(ens.results[0].stage[0], res.stage[0], atol=1e-12)
    np.testing.assert_allclose(ens.results[1].stage[0], res.stage[0], atol=1e-12)


def test_legacy_cells_table_without_storage_columns_defaults_to_zero() -> None:
    cells = {
        "reach": ["r", "r"],
        "dx": [50.0, 50.0],
        "bed": [0.2, 0.0],
        "width": [10.0, 10.0],
        "initial_stage": [1.5, 1.5],
    }
    boundaries = {
        "reach": ["r", "r"],
        "end": ["left", "right"],
        "kind": ["wall", "wall"],
    }
    net = hydro.Network.from_tables(cells, boundaries=boundaries)
    assert np.all(net._cells[0]["storage_depth"] == 0.0)
    assert np.all(net._cells[0]["storage_slope"] == 0.0)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"storage_depth": -0.5}, "storage_depth"),
        ({"storage_slope": -1.0}, "storage_slope"),
        ({"storage_depth": float("nan")}, "storage_depth"),
        ({"storage_slope": float("inf")}, "storage_slope"),
    ],
)
def test_invalid_compound_storage_parameters_rejected(kwargs: dict[str, float], match: str) -> None:
    net = hydro.Network()
    with pytest.raises(ValueError, match=match):
        net.add_reach(
            "bad",
            dx=50.0,
            bed=0.0,
            width=10.0,
            initial_stage=1.0,
            cells=4,
            **kwargs,
        )
