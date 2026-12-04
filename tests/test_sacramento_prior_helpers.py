from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.sacramento_delta.sword_prior import (  # noqa: E402
    _apex_anchored_estuarine_depths,
    _extract_dead_end_shunt_components,
    _isotonic_increasing,
    compute_metrics,
)
import pytest  # noqa: E402


def test_apex_anchored_estuarine_depths_scales_monotonically_and_caps_estuary_flaring() -> None:
    w_apex = 178.1
    d_apex = 7.79
    widths = np.array([38.0, 52.0, 76.0, 178.1, 240.435, 650.0], dtype=np.float64)

    depths = _apex_anchored_estuarine_depths(widths, w_apex, d_apex)
    assert depths.shape == widths.shape
    # Apex width reproduces apex depth identically
    assert np.isclose(depths[3], d_apex)
    # Narrower distributary sloughs get shallower bankfull depths than the mainstem apex (monotonic)
    assert depths[0] < depths[1] < depths[2] < depths[3]
    assert 3.8 < depths[0] < 5.5
    # Flared lower-estuary widths above 1.35 * w_apex saturate cleanly at the cap depth
    expected_cap = d_apex * (1.35 ** (0.38 / 0.85))
    assert np.isclose(depths[4], expected_cap)
    assert np.isclose(depths[5], expected_cap)

    with pytest.raises(ValueError, match="positive apex width"):
        _apex_anchored_estuarine_depths(widths, 0.0, d_apex)
    with pytest.raises(ValueError, match="w90_arr > 0"):
        _apex_anchored_estuarine_depths(np.array([50.0, -5.0]), w_apex, d_apex)


def test_isotonic_increasing_removes_nonmonotone_hump_and_preserves_order() -> None:
    # Unsorted widths with an artificial mid-width XGBoost leaf hump (9.56 > 8.25)
    widths = np.array([178.1, 48.0, 83.7, 67.3, 121.9, 55.0], dtype=np.float64)
    raw_depths = np.array([8.25, 5.10, 9.56, 7.45, 8.06, 5.49], dtype=np.float64)

    iso = _isotonic_increasing(widths, raw_depths)
    assert iso.shape == raw_depths.shape

    # Ordered by width, fitted depths must be monotonically non-decreasing
    order = np.argsort(widths)
    sorted_iso = iso[order]
    assert np.all(np.diff(sorted_iso) >= -1e-12)

    # Exact L2 pool-adjacent-violators mean on the [83.7, 121.9, 178.1] violation block:
    expected_pool = (9.56 + 8.06 + 8.25) / 3.0
    assert np.isclose(iso[2], expected_pool)
    assert np.isclose(iso[4], expected_pool)
    assert np.isclose(iso[0], expected_pool)
    # Strictly increasing prefix [48.0 -> 5.10, 55.0 -> 5.49, 67.3 -> 7.45] is untouched
    assert np.isclose(iso[1], 5.10)
    assert np.isclose(iso[5], 5.49)
    assert np.isclose(iso[3], 7.45)


def test_isotonic_increasing_edges_single_and_all_decreasing() -> None:
    single = _isotonic_increasing(np.array([50.0]), np.array([4.2]))
    assert np.allclose(single, [4.2])

    # Strictly decreasing input pools to global mean everywhere
    xs = np.array([10.0, 20.0, 30.0, 40.0])
    ys = np.array([8.0, 6.0, 4.0, 2.0])
    pooled = _isotonic_increasing(xs, ys)
    assert np.allclose(pooled, 5.0)

    # Cascading backward violation: pooling (9.0, 2.0) -> 5.5 violates preceding 7.0 -> pools (7,9,2)/3 = 6.0
    casc_x = np.array([1.0, 2.0, 3.0, 4.0])
    casc_y = np.array([1.0, 7.0, 9.0, 2.0])
    assert np.allclose(_isotonic_increasing(casc_x, casc_y), [1.0, 6.0, 6.0, 6.0])


def test_compute_metrics_reversing_tidal_series() -> None:
    t = np.linspace(0.0, 4.0 * np.pi, 200)
    obs = -150.0 + 400.0 * np.sin(t)
    sim = obs.copy()
    m = compute_metrics(obs, sim)
    assert np.isclose(m["nse"], 1.0)
    assert np.isclose(m["kge"], 1.0)
    assert np.isclose(m["rmse"], 0.0)
    assert np.isclose(m["anom_rmse"], 0.0)
    assert m["obs_min"] < -500.0


def test_extract_dead_end_shunt_components_prunes_short_leaves_and_rejects_loops() -> None:
    core_nodes = {10, 20, 30}
    boundary_nodes = {99}
    candidates = [
        # Valid dead-end tree rooted at core node 10: trunk 10->101 (1500m), branch 101->102 (1200m),
        # plus cascading short stubs 101->103 (400m) -> 104 (300m) that must both be pruned (< 800m)
        (1, 10, 101, 1500.0),
        (2, 101, 102, 1200.0),
        (3, 101, 103, 400.0),
        (4, 103, 104, 300.0),
        # Unmodeled cross-weir bypass loop touching TWO core nodes (20 and 30) -> must be rejected
        (5, 20, 201, 3000.0),
        (6, 201, 30, 3000.0),
        # Component touching an external boundary port (99) -> must be rejected
        (7, 10, 301, 2500.0),
        (8, 301, 99, 2500.0),
        # Short dead-end stub (< 2000m total) -> must be rejected
        (9, 20, 401, 1200.0),
    ]

    comps = _extract_dead_end_shunt_components(
        candidates,
        core_nodes,
        boundary_nodes,
        min_leaf_m=800.0,
        min_component_m=2000.0,
    )
    assert comps == [(10, [1, 2])]
