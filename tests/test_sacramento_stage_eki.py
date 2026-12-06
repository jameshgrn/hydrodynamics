from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.sacramento_delta.stage_eki import orthogonal_swot_eki_update  # noqa: E402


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

    with pytest.raises(ValueError, match="Expected obs_stage_passes shape"):
        orthogonal_swot_eki_update(u_ens, sim_passes, np.zeros((n_g, n_p + 1)))
