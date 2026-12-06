"""Ensemble Kalman inversion, Morozov regularization, and SWOT swath projection primitives."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from typing import Any

import numpy as np

from ._tabular import _extract_columns, _is_missing


def _sort_key(value: Any) -> tuple[str, Any]:
    return (type(value).__qualname__, value)


def _coerce_sigma(sigma: Any, n_obs: int, caller: str) -> np.ndarray:
    sig_raw = np.asarray(sigma, dtype=np.float64)
    if sig_raw.ndim == 0:
        sig_arr = np.full(n_obs, float(sig_raw), dtype=np.float64)
    elif sig_raw.shape == (n_obs,):
        sig_arr = sig_raw.astype(np.float64, copy=True)
    else:
        raise ValueError(
            f"{caller} requires scalar or ({n_obs},) sigma, got shape {sig_raw.shape}; "
            f"pass a positive float or 1D standard-deviation vector matching y_obs"
        )
    if not np.isfinite(sig_arr).all() or (sig_arr <= 0.0).any():
        raise ValueError(f"{caller} requires finite positive sigma values")
    return sig_arr


def decompose_macro_edges(
    reaches: Any,
    *,
    reach_col: str = "reach",
    from_col: str = "from_node",
    to_col: str = "to_node",
) -> list[list[Any]]:
    """Collapse maximal degree-2 directed chains between bifurcations, confluences, and ports.

    Accepts dicts, Pandas/GeoPandas/Polars DataFrames, PyArrow tables, or DuckDB relations.
    Returns ordered lists of reach identifiers (upstream to downstream along each chain),
    handling looped networks and isolated pure cycles deterministically.
    """
    cols = _extract_columns(reaches, "reaches")
    for required in (reach_col, from_col, to_col):
        if required not in cols:
            raise ValueError(
                f"decompose_macro_edges missing column {required!r} in reaches; "
                f"available columns: {sorted(cols.keys())}"
            )

    reach_vals = cols[reach_col].tolist()
    from_vals = cols[from_col].tolist()
    to_vals = cols[to_col].tolist()
    if len(reach_vals) == 0:
        return []

    seen_reaches: set[Any] = set()
    deg: dict[Any, int] = defaultdict(int)
    out_edges: dict[Any, list[tuple[Any, Any]]] = defaultdict(list)
    in_edges: dict[Any, list[tuple[Any, Any]]] = defaultdict(list)
    rows: list[tuple[Any, Any, Any]] = []

    for idx, (rid, u, v) in enumerate(zip(reach_vals, from_vals, to_vals)):
        if _is_missing(rid) or _is_missing(u) or _is_missing(v):
            raise ValueError(
                f"decompose_macro_edges encountered missing reach or node value at row {idx}: "
                f"({reach_col}={rid!r}, {from_col}={u!r}, {to_col}={v!r})"
            )
        if rid in seen_reaches:
            raise ValueError(f"decompose_macro_edges requires unique reach IDs, got duplicate {rid!r}")
        seen_reaches.add(rid)
        deg[u] += 1
        deg[v] += 1
        out_edges[u].append((v, rid))
        in_edges[v].append((u, rid))
        rows.append((rid, u, v))

    for u_key in out_edges:
        out_edges[u_key].sort(key=lambda item: _sort_key(item[1]))

    visited: set[Any] = set()
    chains: list[list[Any]] = []
    junction_nodes = sorted(
        (n for n, d in deg.items() if d != 2 or len(in_edges[n]) != 1 or len(out_edges[n]) != 1),
        key=_sort_key,
    )
    for start_n in junction_nodes:
        for nxt_n, first_rid in out_edges.get(start_n, ()):
            if first_rid in visited:
                continue
            chain = [first_rid]
            visited.add(first_rid)
            cur = nxt_n
            while deg[cur] == 2 and len(in_edges[cur]) == 1 and len(out_edges[cur]) == 1:
                nxt2, rid2 = out_edges[cur][0]
                if rid2 in visited:
                    break
                chain.append(rid2)
                visited.add(rid2)
                cur = nxt2
            chains.append(chain)

    for rid0, _, to_n in sorted(rows, key=lambda item: _sort_key(item[0])):
        if rid0 in visited:
            continue
        chain = [rid0]
        visited.add(rid0)
        cur = to_n
        while len(out_edges[cur]) == 1:
            nxt2, rid2 = out_edges[cur][0]
            if rid2 in visited:
                break
            chain.append(rid2)
            visited.add(rid2)
            cur = nxt2
        chains.append(chain)

    return chains


def project_swath_observations(
    g_pass: Any,
    y_pass: Any,
    sigma_orth: Any,
    *,
    xtrk_m: Any = None,
    sigma_bias: float = 0.16,
    sigma_roll_per_10km: float = 0.14,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, slice]:
    """Decompose a single SWOT overpass into nuisance planar modes and roll-free spatial WSE.

    When `xtrk_m` is omitted (or has fewer than 4 points or <= 10 m spread), projects onto a
    1D pass-mean bias mode plus its orthogonal zero-sum differential complement. When `xtrk_m`
    (cross-track distance in meters) is provided with >= 4 observations and > 10 m spread,
    projects onto an orthonormal 2D `(bias, xtrk_roll)` plane plus its roll-free complement.

    Returns `(g_proj, y_proj, sigma_proj, orth_slice)`, where `orth_slice` indexes the
    roll-free, geoid-offset-invariant spatial observations in the stacked output arrays.
    """
    g_arr = np.asarray(g_pass, dtype=np.float64)
    if g_arr.ndim != 2:
        raise ValueError(
            f"project_swath_observations requires 2D g_pass of shape (n_obs, n_ensemble), got {g_arr.shape}"
        )
    n_obs, n_ens = g_arr.shape
    if n_obs < 2:
        raise ValueError(f"project_swath_observations requires at least 2 observations per pass, got {n_obs}")
    if n_ens < 1:
        raise ValueError(f"project_swath_observations requires n_ensemble >= 1, got {n_ens}")

    y_arr = np.asarray(y_pass, dtype=np.float64)
    if y_arr.shape != (n_obs,):
        raise ValueError(
            f"project_swath_observations y_pass shape {y_arr.shape} does not match g_pass row count ({n_obs},)"
        )
    if not (np.isfinite(g_arr).all() and np.isfinite(y_arr).all()):
        raise ValueError("project_swath_observations requires finite g_pass and y_pass values")

    sig_orth_arr = _coerce_sigma(sigma_orth, n_obs, "project_swath_observations")
    if not np.isfinite(sigma_bias) or sigma_bias <= 0.0:
        raise ValueError(f"project_swath_observations requires positive finite sigma_bias, got {sigma_bias}")

    if xtrk_m is not None:
        if not np.isfinite(sigma_roll_per_10km) or sigma_roll_per_10km <= 0.0:
            raise ValueError(
                f"project_swath_observations requires positive finite sigma_roll_per_10km, got {sigma_roll_per_10km}"
            )
        xtrk_arr = np.asarray(xtrk_m, dtype=np.float64)
        if xtrk_arr.shape != (n_obs,):
            raise ValueError(f"project_swath_observations xtrk_m shape {xtrk_arr.shape} does not match ({n_obs},)")
        if not np.isfinite(xtrk_arr).all():
            raise ValueError("project_swath_observations requires finite xtrk_m values")
        xt_10km = (xtrk_arr - float(np.mean(xtrk_arr))) / 10_000.0
        if n_obs >= 4 and float(np.std(xt_10km)) > 1e-3:
            b_mat = np.column_stack([np.ones(n_obs, dtype=np.float64), xt_10km])
        else:
            b_mat = np.ones((n_obs, 1), dtype=np.float64)
    else:
        b_mat = np.ones((n_obs, 1), dtype=np.float64)

    q_pl, r_pl = np.linalg.qr(b_mat)
    signs = np.where(np.diag(r_pl) < 0.0, -1.0, 1.0)
    q_pl = q_pl * signs[None, :]
    d_pl = q_pl.shape[1]

    y_pl = q_pl.T @ y_arr
    g_pl = q_pl.T @ g_arr
    scale_m = float(np.sqrt(n_obs))
    sig_pl = (
        np.array([sigma_bias * scale_m, sigma_roll_per_10km * scale_m], dtype=np.float64)
        if d_pl == 2
        else np.array([sigma_bias * scale_m], dtype=np.float64)
    )

    y_orth = y_arr - q_pl @ y_pl
    g_orth = g_arr - q_pl @ g_pl

    g_proj = np.vstack([g_pl, g_orth])
    y_proj = np.concatenate([y_pl, y_orth])
    sig_proj = np.concatenate([sig_pl, sig_orth_arr])
    return g_proj, y_proj, sig_proj, slice(d_pl, d_pl + n_obs)


def morozov_inflation(
    g_ens: Any,
    y_obs: Any,
    sigma: Any,
    target_rmse: float,
    *,
    eval_mask: slice | np.ndarray | Sequence[int] | Sequence[bool] | None = None,
) -> float | None:
    """Compute Morozov discrepancy-principle inflation `alpha >= 1`, or `None` if converged.

    Returns `None` when the current ensemble-mean RMSE on `eval_mask` (all rows when `None`)
    is already `<= target_rmse`. Otherwise solves for `alpha >= 1.0` so the linearized
    subspace-Kalman posterior-mean RMSE on `eval_mask` matches `target_rmse`.
    """
    g_arr = np.asarray(g_ens, dtype=np.float64)
    if g_arr.ndim != 2:
        raise ValueError(f"morozov_inflation requires 2D g_ens (n_obs, n_ensemble), got shape {g_arr.shape}")
    n_obs, n_ens = g_arr.shape
    if n_obs < 1:
        raise ValueError("morozov_inflation requires at least 1 observation")
    if n_ens < 2:
        raise ValueError(f"morozov_inflation requires at least 2 ensemble members, got {n_ens}")

    y_arr = np.asarray(y_obs, dtype=np.float64)
    if y_arr.shape != (n_obs,):
        raise ValueError(f"morozov_inflation y_obs shape {y_arr.shape} does not match ({n_obs},)")
    if not (np.isfinite(g_arr).all() and np.isfinite(y_arr).all()):
        raise ValueError("morozov_inflation requires finite g_ens and y_obs values")
    if not np.isfinite(target_rmse) or target_rmse <= 0.0:
        raise ValueError(f"morozov_inflation requires positive finite target_rmse, got {target_rmse}")

    sig_arr = _coerce_sigma(sigma, n_obs, "morozov_inflation")

    sel: slice | np.ndarray
    if eval_mask is None:
        sel = slice(None)
    elif isinstance(eval_mask, slice):
        sel = eval_mask
    else:
        sel = np.asarray(eval_mask)
        if sel.ndim != 1:
            raise ValueError(f"morozov_inflation eval_mask must be a slice or 1D mask/index array, got {sel.shape}")
        if sel.dtype == np.bool_ and sel.shape != (n_obs,):
            raise ValueError(
                f"morozov_inflation boolean eval_mask length {sel.shape[0]} does not match n_obs ({n_obs})"
            )

    y_eval = y_arr[sel]
    if y_eval.size == 0:
        raise ValueError("morozov_inflation eval_mask selects 0 observations")

    g_mean = np.mean(g_arr, axis=1)
    resid_eval_0 = y_eval - g_mean[sel]
    curr_rmse = float(np.sqrt(np.mean(resid_eval_0**2)))
    if curr_rmse <= target_rmse:
        return None

    g_anom = (g_arr - g_mean[:, None]) / np.sqrt(n_ens - 1.0)
    u_svd, s_svd, vt_svd = np.linalg.svd(g_anom / sig_arr[:, None], full_matrices=False)
    if s_svd.size == 0 or s_svd[0] == 0.0:
        return 1.0

    ut_r = u_svd.T @ ((y_arr - g_mean) / sig_arr)
    g_eval_vt = g_anom[sel, :] @ vt_svd.T

    def _pred_rmse(alpha_val: float) -> float:
        gain = s_svd / (alpha_val + s_svd**2)
        delta_eval = g_eval_vt @ (gain * ut_r)
        return float(np.sqrt(np.mean((resid_eval_0 - delta_eval) ** 2)))

    if _pred_rmse(1.0) >= target_rmse:
        return 1.0

    lo_a, hi_a = 1.0, 1e5
    for _ in range(50):
        mid_a = 0.5 * (lo_a + hi_a)
        if _pred_rmse(mid_a) < target_rmse:
            lo_a = mid_a
        else:
            hi_a = mid_a
    return 0.5 * (lo_a + hi_a)


def eki_update(
    u_ens: Any,
    g_ens: Any,
    y_obs: Any,
    sigma: Any,
    *,
    alpha: float = 1.0,
    svd_tol: float = 0.0,
    max_step: float | None = None,
    rng: np.random.Generator | int | None = 0,
) -> np.ndarray:
    """Perform an ensemble-subspace Kalman / ES-MDA parameter update.

    Returns a new `(n_params, n_ensemble)` float64 array without mutating `u_ens`.
    Pass `rng=None` for deterministic unperturbed observations, an integer seed, or an
    existing `np.random.Generator` for stochastic ES-MDA observation perturbations.
    """
    if not np.isfinite(alpha) or alpha <= 0.0:
        raise ValueError(f"eki_update requires positive finite inflation factor alpha, got {alpha}")
    if not np.isfinite(svd_tol) or svd_tol < 0.0 or svd_tol >= 1.0:
        raise ValueError(f"eki_update requires svd_tol in [0.0, 1.0), got {svd_tol}")
    if max_step is not None and (not np.isfinite(max_step) or max_step <= 0.0):
        raise ValueError(f"eki_update requires positive finite max_step when set, got {max_step}")

    u_arr = np.asarray(u_ens, dtype=np.float64)
    g_arr = np.asarray(g_ens, dtype=np.float64)
    if u_arr.ndim != 2 or g_arr.ndim != 2:
        raise ValueError(f"eki_update requires 2D u_ens and g_ens, got shapes {u_arr.shape} and {g_arr.shape}")
    n_params, n_ens = u_arr.shape
    n_obs, n_ens_g = g_arr.shape
    if n_params < 1 or n_obs < 1:
        raise ValueError(f"eki_update requires non-empty u_ens and g_ens, got {u_arr.shape} and {g_arr.shape}")
    if n_ens != n_ens_g:
        raise ValueError(f"eki_update ensemble size mismatch: u_ens has {n_ens} members, g_ens has {n_ens_g}")
    if n_ens < 2:
        raise ValueError(f"eki_update requires at least 2 ensemble members, got {n_ens}")

    y_arr = np.asarray(y_obs, dtype=np.float64)
    if y_arr.shape != (n_obs,):
        raise ValueError(f"eki_update observation shape mismatch: expected ({n_obs},), got {y_arr.shape}")
    if not (np.isfinite(u_arr).all() and np.isfinite(g_arr).all() and np.isfinite(y_arr).all()):
        raise ValueError("eki_update requires finite u_ens, g_ens, and y_obs values")

    sig_arr = _coerce_sigma(sigma, n_obs, "eki_update")

    gen: np.random.Generator | None
    if rng is None:
        gen = None
    elif isinstance(rng, np.random.Generator):
        gen = rng
    elif isinstance(rng, (int, np.integer)) and not isinstance(rng, bool):
        gen = np.random.default_rng(int(rng))
    else:
        raise TypeError(
            f"eki_update rng must be an int seed, np.random.Generator, or None (for unperturbed updates), "
            f"got {type(rng).__name__}"
        )

    u_mean = np.mean(u_arr, axis=1, keepdims=True)
    g_mean = np.mean(g_arr, axis=1, keepdims=True)
    u_anom = (u_arr - u_mean) / np.sqrt(n_ens - 1.0)
    g_anom = (g_arr - g_mean) / np.sqrt(n_ens - 1.0)

    scale = np.sqrt(alpha) * sig_arr[:, None]
    if gen is None:
        r_tilde = (y_arr[:, None] - g_arr) / scale
    else:
        noise = scale * gen.standard_normal((n_obs, n_ens))
        r_tilde = (y_arr[:, None] + noise - g_arr) / scale
    g_tilde = g_anom / scale

    u_svd, sing, vt_svd = np.linalg.svd(g_tilde, full_matrices=False)
    if sing.size == 0 or sing[0] == 0.0:
        return u_arr.copy()

    keep = sing > (svd_tol * sing[0])
    u_k = u_svd[:, keep]
    s_k = sing[keep]
    v_k = vt_svd[keep, :].T
    weights = (s_k / (1.0 + s_k**2))[:, None] * (u_k.T @ r_tilde)
    delta_u = u_anom @ (v_k @ weights)
    if max_step is not None:
        delta_u = np.clip(delta_u, -float(max_step), float(max_step))
    return u_arr + delta_u
