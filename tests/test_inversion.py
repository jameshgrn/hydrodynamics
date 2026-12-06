from __future__ import annotations

import duckdb
import hydro
import numpy as np
import pandas as pd
import pyarrow as pa
import pytest


def test_decompose_macro_edges_polymorphic_tables_loops_and_cycles() -> None:
    assert hydro.decompose_macro_edges({"reach": [], "from_node": [], "to_node": []}) == []
    assert hydro.decompose_macro_edges(pd.DataFrame(columns=["comid", "from_node", "to_node"]), reach_col="comid") == []

    # Source 1 -> 2 -> split 3 -> upper branch (3->4->6) & lower branch (3->5->6) -> sink 7
    rows_dict = {
        "comid": [101, 102, 201, 202, 301, 302, 401],
        "from_node": [1, 2, 3, 4, 3, 5, 6],
        "to_node": [2, 3, 4, 6, 5, 6, 7],
    }
    expected = [[101, 102], [201, 202], [301, 302], [401]]
    assert sorted(hydro.decompose_macro_edges(rows_dict, reach_col="comid")) == expected
    assert sorted(hydro.decompose_macro_edges(pd.DataFrame(rows_dict), reach_col="comid")) == expected
    assert sorted(hydro.decompose_macro_edges(pa.table(rows_dict), reach_col="comid")) == expected

    con = duckdb.connect()
    rel = con.sql(
        "SELECT * FROM (VALUES ('r1','a','b'), ('r2','b','c'), ('r3','c','d1'), ('r4','c','d2')) "
        "AS t(reach, from_node, to_node)"
    )
    assert sorted(hydro.decompose_macro_edges(rel)) == [["r1", "r2"], ["r3"], ["r4"]]
    con.close()

    # Isolated pure cycle (every vertex has in_deg == 1 and out_deg == 1) terminates cleanly
    cyc = pd.DataFrame(
        [
            {"reach": 10, "from_node": 1, "to_node": 2},
            {"reach": 20, "from_node": 2, "to_node": 3},
            {"reach": 30, "from_node": 3, "to_node": 1},
        ]
    )
    assert hydro.decompose_macro_edges(cyc) == [[10, 20, 30]]


def test_decompose_macro_edges_validation_errors() -> None:
    with pytest.raises(ValueError, match="missing column 'reach'"):
        hydro.decompose_macro_edges({"comid": [1], "from_node": [1], "to_node": [2]})

    with pytest.raises(ValueError, match="duplicate"):
        hydro.decompose_macro_edges({"reach": ["a", "a"], "from_node": [1, 2], "to_node": [2, 3]})

    with pytest.raises(ValueError, match="missing reach or node value"):
        hydro.decompose_macro_edges({"reach": ["a", None], "from_node": [1, 2], "to_node": [2, 3]})


def test_project_swath_observations_cancels_datum_bias_and_xtrk_roll() -> None:
    rng = np.random.default_rng(42)
    n_obs, n_ens = 6, 12
    x_pos = np.linspace(-2.5, 2.5, n_obs)
    curv = x_pos**2 - np.mean(x_pos**2)
    xtrk_m = np.linspace(15_000.0, 55_000.0, n_obs)

    g_pass = 1.2 + 0.3 * rng.standard_normal((1, n_ens)) + np.outer(curv, 0.1 * rng.standard_normal(n_ens))
    y_clean = 1.2 + 0.15 * curv
    # Add +2.35 m geoid/pass bias and -4.2 cm / km cross-track roll ramp
    y_rolled = y_clean + 2.35 - 0.000042 * xtrk_m

    gp_c, yp_c, sp_c, orth_s = hydro.project_swath_observations(
        g_pass, y_clean, 0.04, xtrk_m=xtrk_m, sigma_bias=0.16, sigma_roll_per_10km=0.14
    )
    gp_r, yp_r, sp_r, orth_s2 = hydro.project_swath_observations(
        g_pass, y_rolled, 0.04, xtrk_m=xtrk_m, sigma_bias=0.16, sigma_roll_per_10km=0.14
    )
    assert orth_s == slice(2, 2 + n_obs)
    assert orth_s2 == orth_s
    assert np.allclose(yp_c[orth_s], yp_r[orth_s], atol=1e-12)
    assert np.allclose(gp_c[orth_s], gp_r[orth_s], atol=1e-12)
    assert np.allclose(sp_c[:2], [0.16 * np.sqrt(n_obs), 0.14 * np.sqrt(n_obs)])
    assert np.allclose(sp_r[orth_s], 0.04)

    # Without xtrk_m (or with <4 observations / zero xtrk spread), falls back to 1D bias-only basis
    gp_1d, yp_1d, sp_1d, orth_1d = hydro.project_swath_observations(g_pass, y_clean + 3.0, 0.05)
    assert orth_1d == slice(1, 1 + n_obs)
    assert np.isclose(yp_1d[0], np.sqrt(n_obs) * np.mean(y_clean + 3.0))
    assert np.allclose(yp_1d[orth_1d], y_clean - np.mean(y_clean), atol=1e-12)
    assert np.isclose(sp_1d[0], 0.16 * np.sqrt(n_obs))

    # Collinear xtrk_m (<= 10 m spread) falls back cleanly to 1D basis without singular QR
    _, _, _, orth_flat = hydro.project_swath_observations(g_pass, y_clean, 0.05, xtrk_m=np.full(n_obs, 30_000.0))
    assert orth_flat == slice(1, 1 + n_obs)

    # Supports n_ensemble == 1 for posterior-mean diagnostics
    gp_single, _, _, _ = hydro.project_swath_observations(g_pass[:, :1], y_clean, 0.05, xtrk_m=xtrk_m)
    assert gp_single.shape == (2 + n_obs, 1)


def test_project_swath_observations_validation_errors() -> None:
    g = np.zeros((4, 3))
    y = np.zeros(4)
    with pytest.raises(ValueError, match="at least 2 observations"):
        hydro.project_swath_observations(np.zeros((1, 3)), np.zeros(1), 0.05)
    with pytest.raises(ValueError, match="y_pass shape"):
        hydro.project_swath_observations(g, np.zeros(5), 0.05)
    with pytest.raises(ValueError, match="positive sigma"):
        hydro.project_swath_observations(g, y, -0.01)
    with pytest.raises(ValueError, match="xtrk_m shape"):
        hydro.project_swath_observations(g, y, 0.05, xtrk_m=np.zeros(3))


def test_morozov_inflation_solves_discrepancy_target_and_early_stops() -> None:
    rng = np.random.default_rng(19)
    n_p, n_m, n_j = 5, 8, 28
    u_ens = rng.standard_normal((n_p, n_j))
    h_op = rng.standard_normal((n_m, n_p))
    g_ens = h_op @ u_ens
    y_obs = h_op @ np.full(n_p, 1.5)
    sigma = np.linspace(0.04, 0.10, n_m)

    # Already below discrepancy target -> returns None
    curr_rmse = float(np.sqrt(np.mean((y_obs - np.mean(g_ens, axis=1)) ** 2)))
    assert hydro.morozov_inflation(g_ens, y_obs, sigma, curr_rmse + 0.01) is None

    # Intermediate target_rmse on a subset mask -> deterministic EKI posterior mean hits target_rmse
    eval_mask = slice(2, n_m)
    curr_sub_rmse = float(np.sqrt(np.mean((y_obs[eval_mask] - np.mean(g_ens[eval_mask], axis=1)) ** 2)))
    target_rmse = 0.45 * curr_sub_rmse
    alpha = hydro.morozov_inflation(g_ens, y_obs, sigma, target_rmse, eval_mask=eval_mask)
    assert alpha is not None and alpha > 1.0

    u_post = hydro.eki_update(u_ens, g_ens, y_obs, sigma, alpha=alpha, rng=None)
    g_post_mean = h_op @ np.mean(u_post, axis=1)
    achieved_rmse = float(np.sqrt(np.mean((y_obs[eval_mask] - g_post_mean[eval_mask]) ** 2)))
    assert np.isclose(achieved_rmse, target_rmse, rtol=1e-4, atol=1e-5)

    # Boolean mask gives identical inflation factor to equivalent slice
    bool_mask = np.zeros(n_m, dtype=bool)
    bool_mask[eval_mask] = True
    alpha_bool = hydro.morozov_inflation(g_ens, y_obs, sigma, target_rmse, eval_mask=bool_mask)
    assert alpha_bool is not None and np.isclose(alpha_bool, alpha, rtol=1e-12)

    # Unreachable tiny target -> clamps at uninflated alpha = 1.0
    assert hydro.morozov_inflation(g_ens, y_obs, 10.0, 1e-6) == 1.0

    # Zero-anomaly ensemble -> returns 1.0 cleanly
    assert hydro.morozov_inflation(np.zeros((4, 6)), np.ones(4), 0.1, 0.05) == 1.0


def test_eki_update_matches_exact_kalman_mean_truncates_svd_and_clips_steps() -> None:
    rng = np.random.default_rng(7)
    n_p, n_m, n_j = 6, 10, 32
    u_ens = rng.standard_normal((n_p, n_j))
    u_orig = u_ens.copy()
    h_op = rng.standard_normal((n_m, n_p))
    g_ens = h_op @ u_ens
    y_obs = rng.standard_normal(n_m)
    sigma_vec = np.linspace(0.05, 0.25, n_m)
    alpha = 3.5

    u_post = hydro.eki_update(u_ens, g_ens, y_obs, sigma_vec, alpha=alpha, rng=None)
    # Input array is never mutated
    assert np.array_equal(u_ens, u_orig)

    # Matches analytical Gauss-Markov / Kalman posterior mean to machine precision
    u_mean = np.mean(u_ens, axis=1)
    u_centered = u_ens - u_mean[:, None]
    c_uu = (u_centered @ u_centered.T) / (n_j - 1.0)
    r_cov = alpha * np.diag(sigma_vec**2)
    kalman_gain = c_uu @ h_op.T @ np.linalg.inv(h_op @ c_uu @ h_op.T + r_cov)
    expected_mean = u_mean + kalman_gain @ (y_obs - h_op @ u_mean)
    assert np.allclose(np.mean(u_post, axis=1), expected_mean, atol=1e-12)

    # max_step clips elementwise parameter increments
    u_clipped = hydro.eki_update(u_ens, g_ens, y_obs * 50.0, sigma_vec, alpha=1.0, max_step=0.25, rng=11)
    assert float(np.max(np.abs(u_clipped - u_ens))) <= 0.25 + 1e-12

    # svd_tol filters tiny singular modes cleanly and integer seed matches Generator(seed)
    u_seed_int = hydro.eki_update(u_ens, g_ens, y_obs, 0.1, alpha=2.0, svd_tol=0.05, rng=123)
    u_seed_gen = hydro.eki_update(u_ens, g_ens, y_obs, 0.1, alpha=2.0, svd_tol=0.05, rng=np.random.default_rng(123))
    assert np.allclose(u_seed_int, u_seed_gen)

    # Zero-sensitivity forward predictions return an unmutated copy
    u_zero = hydro.eki_update(u_ens, np.ones((n_m, n_j)), y_obs, sigma_vec, rng=None)
    assert np.array_equal(u_zero, u_ens) and u_zero is not u_ens


def test_eki_update_and_morozov_validation_errors() -> None:
    u = np.zeros((3, 4))
    g = np.zeros((2, 4))
    y = np.zeros(2)
    s = np.ones(2)

    with pytest.raises(ValueError, match="positive finite inflation factor alpha"):
        hydro.eki_update(u, g, y, s, alpha=0.0)
    with pytest.raises(ValueError, match="svd_tol"):
        hydro.eki_update(u, g, y, s, svd_tol=1.0)
    with pytest.raises(ValueError, match="max_step"):
        hydro.eki_update(u, g, y, s, max_step=0.0)
    with pytest.raises(ValueError, match="ensemble size mismatch"):
        hydro.eki_update(u, np.zeros((2, 5)), y, s)
    with pytest.raises(ValueError, match="observation shape mismatch"):
        hydro.eki_update(u, g, np.zeros(3), s)
    with pytest.raises(ValueError, match="at least 2 ensemble members"):
        hydro.eki_update(np.zeros((3, 1)), np.zeros((2, 1)), y, s)
    with pytest.raises(TypeError, match="rng must be"):
        hydro.eki_update(u, g, y, s, rng=False)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="selects 0 observations"):
        hydro.morozov_inflation(g, y, s, 0.05, eval_mask=np.array([False, False]))
    with pytest.raises(ValueError, match="boolean eval_mask length"):
        hydro.morozov_inflation(g, y, s, 0.05, eval_mask=np.array([True]))
