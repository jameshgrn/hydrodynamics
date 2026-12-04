from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.sacramento_delta.sword_prior import _isotonic_increasing, compute_metrics  # noqa: E402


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
