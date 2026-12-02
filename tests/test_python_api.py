"""Unit, edge, error, and physics tests for the `hydro` Python API."""

from __future__ import annotations

import numpy as np
import pytest

import hydro


def _trapezoidal_stage(bed: np.ndarray, width: np.ndarray, side_slope: np.ndarray, area: np.ndarray) -> np.ndarray:
    return bed + 2.0 * area / (width + np.sqrt(width * width + 4.0 * side_slope * area))


def test_struct_dtypes_and_missing_library(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    sizes = (
        hydro.CELL_DTYPE.itemsize,
        hydro.STATE_DTYPE.itemsize,
        hydro.LINKS_DTYPE.itemsize,
        hydro.PORT_DTYPE.itemsize,
        hydro.JUNCTION_DTYPE.itemsize,
        hydro.BOUNDARY_DTYPE.itemsize,
        hydro.BOUNDARY_SAMPLE_DTYPE.itemsize,
        hydro.SAMPLE_DTYPE.itemsize,
    )
    assert sizes == (48, 16, 8, 8, 12, 48, 16, 16)

    missing_lib = tmp_path / "does_not_exist.dylib"
    monkeypatch.setenv("HYDRO_LIB", str(missing_lib))
    with pytest.raises(FileNotFoundError, match="cmake --build build"):
        hydro.sample_times(60.0, 30.0)


@pytest.mark.parametrize("scheme", ["first", "second"])
def test_lake_at_rest_nonprismatic(scheme: str) -> None:
    count = 193
    i = np.arange(count, dtype=np.float64)
    x = (i - 96.0) / 22.0
    bed = 0.60 + 1.65 * np.exp(-x * x) + 0.18 * np.cos(0.71 * i)
    width = 9.0 + 2.3 * np.sin(0.13 * i)
    side_slope = 0.7 + 0.3 * np.cos(0.21 * i)
    initial_stage = np.maximum(1.9, bed)

    net = hydro.Network()
    net.add_reach(
        "lake",
        dx=32.0,
        bed=bed,
        width=width,
        side_slope=side_slope,
        manning=0.033,
        initial_stage=initial_stage,
        initial_discharge=0.0,
    )
    net.add_wall("lake", "left")
    net.add_wall("lake", "right")
    net.add_reach_gauges("lake")

    case = net.to_case()
    assert len(case.gauges) == count

    result = net.solve(
        duration=1200.0,
        sample_interval=120.0,
        backend="cpu",
        scheme=scheme,  # type: ignore[arg-type]
    )
    final_stage = _trapezoidal_stage(bed, width, side_slope, result.final_area)
    stage_drift = float(np.max(np.abs(final_stage - initial_stage)))
    gauge_drift = float(np.max(np.abs(result.stage[-1] - initial_stage)))

    assert stage_drift < 1e-12
    assert gauge_drift < 1e-12
    assert float(np.max(np.abs(result.final_discharge))) < 1e-10
    assert result.volume_residual < 1e-12


def test_steady_uniform_manning_second_order() -> None:
    count = 100
    dx = 10.0
    width = 12.0
    side_slope = 0.5
    manning = 0.030
    slope = 5e-4
    normal_depth = 2.0

    a0 = normal_depth * (width + side_slope * normal_depth)
    perimeter = width + 2.0 * normal_depth * np.sqrt(1.0 + side_slope * side_slope)
    q0 = a0 * (a0 / perimeter) ** (2.0 / 3.0) * np.sqrt(slope) / manning

    i = np.arange(count, dtype=np.float64)
    bed = slope * (count - (i + 0.5)) * dx
    initial_stage = bed + normal_depth

    net = hydro.Network()
    net.add_reach(
        "channel",
        dx=dx,
        bed=bed,
        width=width,
        side_slope=side_slope,
        manning=manning,
        initial_stage=initial_stage,
        initial_discharge=q0,
    )
    net.add_pulse_boundary("channel", "left", "discharge", base=q0)
    net.add_pulse_boundary("channel", "right", "stage", base=normal_depth)
    net.add_gauge("mid", "channel", 0.5 * count * dx)

    result = net.solve(
        duration=600.0,
        sample_interval=120.0,
        backend="cpu",
        scheme="second",
        cpu_threads=1,
    )
    final_depth = (
        _trapezoidal_stage(
            bed,
            np.full(count, width),
            np.full(count, side_slope),
            result.final_area,
        )
        - bed
    )
    depth_drift = float(np.max(np.abs(final_depth - normal_depth)))

    assert depth_drift < 2e-4
    assert result.volume_residual < 1e-12


def test_discordant_junction_series_and_interpolated_gauges() -> None:
    net = hydro.Network()
    net.add_reach(
        "a",
        dx=40.0,
        bed=0.6,
        width=8.0,
        side_slope=0.5,
        manning=0.03,
        initial_stage=2.5,
        cells=24,
    )
    net.add_reach(
        "b",
        dx=25.0,
        bed=0.3,
        width=14.0,
        side_slope=0.5,
        manning=0.03,
        initial_stage=2.5,
        cells=36,
    )
    net.add_reach(
        "c",
        dx=50.0,
        bed=0.0,
        width=22.0,
        side_slope=0.5,
        manning=0.03,
        initial_stage=2.5,
        cells=30,
    )
    net.add_junction("a", "right", "b", "right", "c", "left")
    net.add_series_boundary(
        "a",
        "left",
        "discharge",
        times=[0.0, 300.0, 900.0, 1800.0],
        values=[0.0, 12.0, 12.0, 4.0],
    )
    net.add_wall("b", "left")
    net.add_pulse_boundary("c", "right", "stage", base=2.5)

    # Cell 9 center = 380.0 m, cell 10 center = 420.0 m; 400.0 m is their exact midpoint.
    net.add_gauge("a_c9", "a", 380.0)
    net.add_gauge("a_mid", "a", 400.0)
    net.add_gauge("a_c10", "a", 420.0)
    net.add_reach_gauges("b", distances_m=[0.0, 450.0, 900.0], prefix="b_")

    case = net.to_case()
    assert case.cells["cfl_dx"][23] == 25.0
    assert case.cells["cfl_dx"][59] == 25.0
    assert case.cells["cfl_dx"][60] == 25.0

    result = net.solve(
        duration=1800.0,
        sample_interval=180.0,
        backend="cpu",
        scheme="second",
    )
    assert result.gauge_names == ("a_c9", "a_mid", "a_c10", "b_0", "b_1", "b_2")
    assert result.stage.shape == (len(result.times), 6)
    assert result.discharge.shape == (len(result.times), 6)
    assert result.gross_boundary_volume > 0.0
    assert result.volume_residual < 1e-12

    np.testing.assert_allclose(result.stage[:, 1], 0.5 * (result.stage[:, 0] + result.stage[:, 2]), atol=1e-12)
    np.testing.assert_allclose(
        result.discharge[:, 1], 0.5 * (result.discharge[:, 0] + result.discharge[:, 2]), atol=1e-12
    )


def test_network_validation_errors() -> None:
    net = hydro.Network()
    with pytest.raises(ValueError, match="exactly one"):
        net.add_reach("bad1", dx=10.0, bed=0.0, width=5.0, initial_stage=1.0, initial_area=5.0, cells=4)
    with pytest.raises(ValueError, match="exactly one"):
        net.add_reach("bad2", dx=10.0, bed=0.0, width=5.0, cells=4)
    with pytest.raises(ValueError, match="width"):
        net.add_reach("bad3", dx=10.0, bed=0.0, width=-1.0, initial_stage=1.0, cells=4)
    with pytest.raises(ValueError, match="dx"):
        net.add_reach("bad4", dx=-10.0, bed=0.0, width=5.0, initial_stage=1.0, cells=4)
    with pytest.raises(ValueError, match="bed"):
        net.add_reach("bad5", dx=10.0, bed=2.0, width=5.0, initial_stage=1.0, cells=4)

    net.add_reach("r1", dx=10.0, bed=0.0, width=5.0, initial_stage=1.0, cells=4)
    net.add_reach("r2", dx=10.0, bed=0.0, width=5.0, initial_stage=1.0, cells=4)
    net.add_reach("r3", dx=10.0, bed=0.0, width=5.0, initial_stage=1.0, cells=4)
    with pytest.raises(ValueError, match="both left and right"):
        net.add_junction("r1", "left", "r2", "left", "r3", "left")
    with pytest.raises(ValueError, match="unassigned"):
        net.to_case()
    with pytest.raises(ValueError, match="strictly increasing"):
        net.add_series_boundary("r1", "left", "discharge", times=[0.0, 10.0, 10.0], values=[0.0, 1.0, 2.0])
    with pytest.raises(ValueError, match="distance"):
        net.add_gauge("bad_g", "r1", 99.0)


def test_runtime_port_errors() -> None:
    dry = hydro.Network()
    dry.add_reach("r", dx=50.0, bed=0.0, width=1.0, initial_area=[0.0, 2.0, 2.0, 2.0])
    dry.add_pulse_boundary("r", "left", "stage", base=2.0)
    dry.add_wall("r", "right")
    with pytest.raises(RuntimeError, match="boundary or junction flux"):
        dry.solve(duration=60.0, sample_interval=30.0, backend="cpu", scheme="first")

    supercritical = hydro.Network()
    supercritical.add_reach(
        "r",
        dx=50.0,
        bed=0.0,
        width=1.0,
        initial_area=1.0,
        initial_discharge=5.0,
        cells=4,
    )
    supercritical.add_pulse_boundary("r", "left", "stage", base=1.0)
    supercritical.add_wall("r", "right")
    with pytest.raises(RuntimeError, match="boundary or junction flux"):
        supercritical.solve(duration=60.0, sample_interval=30.0, backend="cpu", scheme="first")


@pytest.mark.metal
def test_metal_cpu_fp64_parity() -> None:
    net = hydro.Network()
    net.add_reach("main", dx=40.0, bed=0.5, width=10.0, side_slope=0.5, manning=0.03, initial_stage=2.5, cells=40)
    net.add_reach("trib", dx=25.0, bed=0.4, width=8.0, side_slope=0.5, manning=0.03, initial_stage=2.5, cells=40)
    net.add_reach("tail", dx=50.0, bed=0.0, width=16.0, side_slope=0.5, manning=0.03, initial_stage=2.5, cells=40)
    net.add_junction("main", "right", "trib", "right", "tail", "left")
    net.add_pulse_boundary("main", "left", "discharge", base=10.0, amplitude=15.0, start=60.0, duration=600.0)
    net.add_pulse_boundary("trib", "left", "discharge", base=5.0)
    net.add_pulse_boundary("tail", "right", "stage", base=2.5)
    net.add_gauge("main_mid", "main", 800.0)
    net.add_gauge("tail_mid", "tail", 1000.0)

    cpu_res = net.solve(duration=1800.0, sample_interval=180.0, backend="cpu", scheme="second")
    try:
        metal_res = net.solve(duration=1800.0, sample_interval=180.0, backend="metal", scheme="second")
    except RuntimeError as exc:
        if "no Metal device available" in str(exc):
            # pytest._with_exception confuses ty's overload/signature checker
            pytest.skip("no Metal device available")  # ty: ignore[invalid-argument-type, too-many-positional-arguments]
        raise

    assert metal_res.device
    assert metal_res.volume_residual < 1e-5
    assert float(np.max(np.abs(metal_res.stage - cpu_res.stage))) < 0.02
    assert float(np.max(np.abs(metal_res.final_area - cpu_res.final_area))) < 0.5

    bad = hydro.Network()
    bad.add_reach("r", dx=50.0, bed=0.0, width=1.0, initial_area=1.0, initial_discharge=5.0, cells=4)
    bad.add_pulse_boundary("r", "left", "stage", base=1.0)
    bad.add_wall("r", "right")
    with pytest.raises(RuntimeError, match=r"boundary 0.*supercritical.*Fr="):
        bad.solve(duration=60.0, sample_interval=30.0, backend="metal", scheme="second")


def test_agentic_end_to_end_workflow(tmp_path) -> None:
    stations = np.array([0.0, 4.0, 24.0, 28.0])
    elevations = np.array([5.0, 1.0, 1.0, 5.0])
    sec = hydro.fit_transect(stations, elevations, stage_range=(2.0, 4.5), manning=0.028)

    bed = np.linspace(2.0, 0.5, 20)
    net = hydro.Network()
    net.add_reach(
        "main",
        dx=100.0,
        bed=bed,
        width=sec.width_m,
        side_slope=sec.side_slope,
        manning=sec.manning,
        initial_stage=bed + 0.2,
    )
    net.add_series_boundary("main", "left", "discharge", times=[0.0, 600.0], values=[25.0, 35.0])
    net.add_pulse_boundary("main", "right", "stage", base=2.8)
    net.add_gauge("mid", "main", 1000.0)

    net.warm_start()
    diags = net.inspect(duration=600.0)
    assert not [d for d in diags if d.severity == "error"]

    bundle = net.save(tmp_path / "case_bundle")
    loaded = hydro.Network.load(bundle)
    ens = hydro.sweep_ensemble(
        loaded,
        {"run_id": ["low_n", "high_n"], "manning_scale": [0.85, 1.15]},
        duration=600.0,
        sample_interval=120.0,
        backend="cpu",
        scheme="second",
    )
    assert ens.stage.shape == (2, 6, 1)
    assert float(ens.stage[1, -1, 0]) > float(ens.stage[0, -1, 0])


def test_auto_backend_crossover_and_fallback(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    import hydro._core as core

    monkeypatch.setattr(core, "_METAL_DEVICE_UNAVAILABLE", False)
    fake_metallib = tmp_path / "dummy.metallib"
    fake_metallib.write_bytes(b"stub")

    assert hydro.resolve_backend("auto", cell_count=639, scheme="second", metallib=fake_metallib) == "cpu"
    assert hydro.resolve_backend("auto", cell_count=640, scheme="second", metallib=fake_metallib) == "metal"
    assert hydro.resolve_backend("auto", cell_count=1023, scheme="first", metallib=fake_metallib) == "cpu"
    assert hydro.resolve_backend("auto", cell_count=1024, scheme="first", metallib=fake_metallib) == "metal"
    assert hydro.resolve_backend("cpu", cell_count=5000, scheme="second", metallib=fake_metallib) == "cpu"
    assert hydro.resolve_backend("metal", cell_count=10, scheme="second", metallib=fake_metallib) == "metal"

    with pytest.raises(ValueError, match="unknown backend"):
        hydro.resolve_backend("cuda", cell_count=100)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="unknown scheme"):
        hydro.resolve_backend("auto", cell_count=100, scheme="third")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-negative"):
        hydro.resolve_backend("auto", cell_count=-1)

    small = hydro.Network()
    small.add_reach("r", dx=25.0, bed=0.0, width=10.0, manning=0.03, initial_stage=2.0, cells=40)
    small.add_pulse_boundary("r", "left", "discharge", base=15.0)
    small.add_pulse_boundary("r", "right", "stage", base=2.0)
    small.add_gauge("mid", "r", 500.0)

    small_res = small.solve(duration=120.0, sample_interval=60.0)
    assert small_res.device.startswith("CPU FP64")

    small_ens = hydro.sweep_ensemble(
        small,
        {"manning_scale": [0.9, 1.1]},
        duration=120.0,
        sample_interval=60.0,
    )
    assert small_ens.device.startswith("CPU FP64")

    large = hydro.Network()
    large.add_reach("r", dx=10.0, bed=0.0, width=10.0, manning=0.03, initial_stage=2.0, cells=700)
    large.add_pulse_boundary("r", "left", "discharge", base=15.0)
    large.add_pulse_boundary("r", "right", "stage", base=2.0)
    large.add_gauge("mid", "r", 3500.0)

    auto_large = large.solve(duration=60.0, sample_interval=30.0)
    cpu_large = large.solve(duration=60.0, sample_interval=30.0, backend="cpu")
    assert float(np.max(np.abs(auto_large.stage - cpu_large.stage))) < 1e-3

    # Verify Metal vs headless fallback matches actual device availability.
    try:
        large.solve(duration=60.0, sample_interval=30.0, backend="metal")
        has_metal = True
    except RuntimeError as exc:
        if "no Metal device available" in str(exc):
            has_metal = False
        else:
            raise

    if has_metal:
        assert not auto_large.device.startswith("CPU")
        scaled_ens = hydro.sweep_ensemble(
            small,
            {"manning_scale": np.linspace(0.9, 1.1, 20)},
            duration=60.0,
            sample_interval=30.0,
        )
        assert not scaled_ens.device.startswith("CPU")
    else:
        assert auto_large.device.startswith("CPU FP64")
        assert core._METAL_DEVICE_UNAVAILABLE is True
