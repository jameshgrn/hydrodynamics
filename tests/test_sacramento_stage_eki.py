from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.sacramento_delta.stage_eki import (  # noqa: E402
    decompose_macro_edges,
    orthogonal_swot_eki_update,
    subspace_eki_update,
)


def test_decompose_macro_edges_looped_network_and_pure_cycle() -> None:
    assert decompose_macro_edges(pd.DataFrame(columns=["comid", "from_node", "to_node"])) == []

    # Source 1 -> 2 -> split 3 -> upper branch (3->4->6) & lower branch (3->5->6) -> sink 7
    df = pd.DataFrame(
        [
            {"comid": 101, "from_node": 1, "to_node": 2},
            {"comid": 102, "from_node": 2, "to_node": 3},
            {"comid": 201, "from_node": 3, "to_node": 4},
            {"comid": 202, "from_node": 4, "to_node": 6},
            {"comid": 301, "from_node": 3, "to_node": 5},
            {"comid": 302, "from_node": 5, "to_node": 6},
            {"comid": 401, "from_node": 6, "to_node": 7},
        ]
    )
    chains = decompose_macro_edges(df)
    assert sorted(chains) == [[101, 102], [201, 202], [301, 302], [401]]

    # Pure isolated cycle (all vertices have in_deg == 1, out_deg == 1) must terminate cleanly
    cyc = pd.DataFrame(
        [
            {"comid": 10, "from_node": 1, "to_node": 2},
            {"comid": 20, "from_node": 2, "to_node": 3},
            {"comid": 30, "from_node": 3, "to_node": 1},
        ]
    )
    assert decompose_macro_edges(cyc) == [[10, 20, 30]]


def test_subspace_eki_update_matches_exact_kalman_posterior_mean() -> None:
    rng = np.random.default_rng(7)
    n_p, n_m, n_j = 6, 10, 32
    u_ens = rng.standard_normal((n_p, n_j))
    h_op = rng.standard_normal((n_m, n_p))
    g_ens = h_op @ u_ens
    y_obs = rng.standard_normal(n_m)
    sigma_vec = np.linspace(0.05, 0.25, n_m)
    alpha = 3.5

    u_post = subspace_eki_update(
        u_ens,
        g_ens,
        y_obs,
        sigma_vec,
        alpha=alpha,
        perturb_observations=False,
    )
    post_mean = np.mean(u_post, axis=1)

    # Exact analytical Gauss-Markov / Kalman formula using sample ensemble covariance C_uu
    u_mean = np.mean(u_ens, axis=1)
    u_centered = u_ens - u_mean[:, None]
    c_uu = (u_centered @ u_centered.T) / (n_j - 1.0)
    r_cov = alpha * np.diag(sigma_vec**2)
    kalman_gain = c_uu @ h_op.T @ np.linalg.inv(h_op @ c_uu @ h_op.T + r_cov)
    expected_mean = u_mean + kalman_gain @ (y_obs - h_op @ u_mean)

    assert np.allclose(post_mean, expected_mean, atol=1e-12)


def test_subspace_eki_update_validation_errors() -> None:
    u = np.zeros((3, 4))
    g = np.zeros((2, 4))
    y = np.zeros(2)
    s = np.ones(2)

    with pytest.raises(ValueError, match="alpha must be positive"):
        subspace_eki_update(u, g, y, s, alpha=0.0)
    with pytest.raises(ValueError, match="Ensemble size mismatch"):
        subspace_eki_update(u, np.zeros((2, 5)), y, s)
    with pytest.raises(ValueError, match="Observation shape mismatch"):
        subspace_eki_update(u, g, np.zeros(3), s)
    with pytest.raises(ValueError, match="at least 2 ensemble members"):
        subspace_eki_update(np.zeros((3, 1)), np.zeros((2, 1)), y, s)


def test_orthogonal_swot_eki_cancels_pass_roll_bias_and_respects_discrepancy_stop() -> None:
    rng = np.random.default_rng(99)
    n_g, n_p, n_j = 4, 3, 24
    # Parameter 0 shifts common-mode stage; parameter 1 controls spatial slope across gauges
    u_ens = rng.standard_normal((2, n_j))
    gauge_pos = np.linspace(-1.5, 1.5, n_g)[:, None, None]
    pass_t = np.ones((1, n_p, 1))
    sim_passes = (0.20 * u_ens[0][None, None, :] + 0.15 * gauge_pos * u_ens[1][None, None, :]) * pass_t

    true_slope = 1.4
    obs_clean = (0.15 * true_slope * np.linspace(-1.5, 1.5, n_g))[:, None] * np.ones((1, n_p))
    # Inject huge pass-wide roll biases (+0.8 m, -1.2 m, +0.5 m) constant across gauges per pass
    obs_rolled = obs_clean + np.array([[0.8, -1.2, 0.5]])

    u_clean = orthogonal_swot_eki_update(
        u_ens, sim_passes, obs_clean, sigma_common=100.0, sigma_diff=0.03, target_diff_rmse=0.005, seed=11
    )
    u_rolled = orthogonal_swot_eki_update(
        u_ens, sim_passes, obs_rolled, sigma_common=100.0, sigma_diff=0.03, target_diff_rmse=0.005, seed=11
    )
    # Inferred spatial slope parameter (u[1]) must be invariant to pass-wide roll offsets when sigma_common is large
    assert np.isclose(np.mean(u_clean[1]), np.mean(u_rolled[1]), atol=1e-3)
    assert abs(np.mean(u_rolled[1]) - true_slope) < 0.15

    # Early exit when discrepancy target is already satisfied
    obs_already_fit = np.mean(sim_passes, axis=2)
    u_noop = orthogonal_swot_eki_update(u_ens, sim_passes, obs_already_fit, target_diff_rmse=0.05)
    assert np.array_equal(u_noop, u_ens)
