"""Fit an unpenalized haplotype contrast model by REML in each environment."""

import numpy as np
from scipy.linalg import eigh, qr, solve_triangular


LOG_DELTA_BOUNDS = (-10.0, 15.0)
LOG_DELTA_TOL = 1e-6
BLOCK_SIZE = 2048


def prepare_model(x, kinship):
    """Precompute an orthonormal basis for contrasts orthogonal to all fixed effects."""
    x = np.asarray(x, dtype=float)
    kinship = np.asarray(kinship, dtype=float)
    n, p = x.shape
    if p >= n or kinship.shape != (n, n):
        raise ValueError("Invalid dimensions for the design or kinship matrix")
    if not np.isfinite(x).all() or not np.isfinite(kinship).all():
        raise ValueError("Nonfinite entry in the design or kinship matrix")
    if not np.allclose(kinship, kinship.T, atol=1e-8, rtol=1e-10):
        raise ValueError("Kinship matrix must be symmetric")
    singular = np.linalg.svd(x, compute_uv=False)
    if singular[-1] <= np.finfo(float).eps * max(x.shape) * singular[0]:
        raise ValueError("Rank-deficient design (intercept, PCs and haplotype indicators)")
    kinship = (kinship + kinship.T) / 2
    min_eigenvalue = float(eigh(
        kinship, subset_by_index=[0, 0], eigvals_only=True, check_finite=False
    )[0])
    if min_eigenvalue < -1e-6:
        raise ValueError("Kinship matrix has a negative eigenvalue below tolerance")

    q, r_full = qr(x, mode="full", check_finite=False)
    q1, q2, r = q[:, :p], q[:, p:], r_full[:p]
    projected = q2.T @ kinship @ q2
    eigenvalues, vectors = eigh((projected + projected.T) / 2, check_finite=False)
    if eigenvalues[0] < -1e-6:
        raise ValueError("Projected kinship matrix has a negative eigenvalue below tolerance")
    eigenvalues = np.maximum(eigenvalues, 0)
    if np.ptp(eigenvalues) <= 1e-12 * max(1.0, eigenvalues[-1]):
        raise ValueError("Variance components are unidentifiable in the residual subspace")
    basis = q2 @ vectors
    cross = q1.T @ kinship @ basis
    d = solve_triangular(r, cross, check_finite=False)
    r_inverse = solve_triangular(r, np.eye(p), check_finite=False)
    c0 = r_inverse @ (q1.T @ kinship @ q1) @ r_inverse.T
    c1 = r_inverse @ r_inverse.T
    grid = np.linspace(*LOG_DELTA_BOUNDS, 51)
    grid_variance = eigenvalues[:, None] + np.exp(grid)[None, :]
    return {
        "n": n, "p": p, "residual_df": n - p,
        "q1_t": q1.T, "r": r, "basis": basis,
        "eigenvalues": eigenvalues, "d": d,
        "c0_diag": np.diag(c0), "c1_diag": np.diag(c1),
        "grid": grid, "grid_weights": 1 / grid_variance,
        "grid_logdet": np.log(grid_variance).sum(axis=0),
        "condition_number": float(singular[0] / singular[-1]),
        "kinship_min_eigenvalue": min_eigenvalue,
    }


def _profile(model, normalized_squares, log_delta):
    variance = model["eigenvalues"][:, None] + np.exp(log_delta)[None, :]
    quadratic = (normalized_squares / variance).sum(axis=0)
    return np.log(variance).sum(axis=0) + model["residual_df"] * np.log(quadratic)


def _optimize_delta(model, normalized_squares):
    """Refine every grid minimum by batched golden-section search."""
    grid = model["grid"]
    values = model["grid_logdet"][:, None] + model["residual_df"] * np.log(
        model["grid_weights"].T @ normalized_squares
    )
    low = np.zeros(values.shape, dtype=bool)
    low[0] = values[0] <= values[1]
    low[-1] = values[-1] <= values[-2]
    low[1:-1] = (values[1:-1] <= values[:-2]) & (values[1:-1] <= values[2:])
    grid_index, environment = np.nonzero(low)
    squares = normalized_squares[:, environment]
    a = grid[np.maximum(grid_index - 1, 0)].copy()
    b = grid[np.minimum(grid_index + 1, len(grid) - 1)].copy()
    ratio = (np.sqrt(5.0) - 1) / 2
    c, d = b - ratio * (b - a), a + ratio * (b - a)
    fc, fd = _profile(model, squares, c), _profile(model, squares, d)
    for _ in range(64):
        if np.all(b - a <= LOG_DELTA_TOL):
            break
        left = fc <= fd
        next_a, next_b = np.where(left, a, c), np.where(left, d, b)
        kept_x, kept_f = np.where(left, c, d), np.where(left, fc, fd)
        new_x = np.where(
            left, next_b - ratio * (next_b - next_a),
            next_a + ratio * (next_b - next_a),
        )
        new_f = _profile(model, squares, new_x)
        c, d = np.where(left, new_x, kept_x), np.where(left, kept_x, new_x)
        fc, fd = np.where(left, new_f, kept_f), np.where(left, kept_f, new_f)
        a, b = next_a, next_b
    if not np.all(b - a <= LOG_DELTA_TOL):
        raise RuntimeError("REML search failed to reach the specified tolerance")
    use_c = fc <= fd
    optimum = np.where(use_c, c, d)
    objective = np.where(use_c, fc, fd)
    # Retain exact grid endpoints so a boundary solution is identifiable.
    grid_objective = values[grid_index, environment]
    use_grid = grid_objective <= objective
    optimum = np.where(use_grid, grid[grid_index], optimum)
    objective = np.minimum(objective, grid_objective)
    order = np.lexsort((objective, environment))
    first = np.r_[True, np.diff(environment[order]) != 0]
    best = order[first]
    if not np.array_equal(environment[best], np.arange(normalized_squares.shape[1])):
        raise RuntimeError("REML search missed an environment")
    return optimum[best], objective[best]


def fit_environments(model, phenotype):
    """Return GLS coefficients, SEs, variance ratios, variances and diagnostics."""
    phenotype = np.asarray(phenotype, dtype=float)
    if phenotype.ndim != 2 or phenotype.shape[0] != model["n"]:
        raise ValueError("Expected a genotype-by-environment matrix aligned to the fixed design")
    if not np.isfinite(phenotype).all():
        raise ValueError("All phenotypes must be finite")
    n_environment = phenotype.shape[1]
    beta = np.empty((model["p"], n_environment))
    standard_error = np.full_like(beta, np.nan)
    delta = np.full(n_environment, np.nan)
    sigma_g2 = np.full(n_environment, np.nan)
    sigma_e2 = np.full(n_environment, np.nan)
    diagnostics = {
        "objective": np.full(n_environment, np.nan),
        "converged": np.zeros(n_environment, dtype=bool),
        "boundary": np.zeros(n_environment, dtype=bool),
        "zero_residual": np.zeros(n_environment, dtype=bool),
        "status": np.full(n_environment, "ok", dtype="U24"),
        "log_delta_lower_bound": LOG_DELTA_BOUNDS[0],
        "log_delta_upper_bound": LOG_DELTA_BOUNDS[1],
        "log_delta_tolerance": LOG_DELTA_TOL,
        "design_condition_number": model["condition_number"],
        "kinship_min_eigenvalue": model["kinship_min_eigenvalue"],
        "residual_df": model["residual_df"],
    }
    for start in range(0, n_environment, BLOCK_SIZE):
        stop = min(start + BLOCK_SIZE, n_environment)
        y = phenotype[:, start:stop]
        z = model["basis"].T @ y
        squares = z * z
        residual_ss = squares.sum(axis=0)
        numerical_zero = (64 * np.finfo(float).eps) ** 2 * np.square(y).sum(axis=0)
        zero = residual_ss <= numerical_zero
        ordinary_beta = solve_triangular(model["r"], model["q1_t"] @ y, check_finite=False)
        beta[:, start:stop] = ordinary_beta
        zero_index = start + np.flatnonzero(zero)
        diagnostics["zero_residual"][zero_index] = True
        diagnostics["status"][zero_index] = "zero_residual"
        good = np.flatnonzero(~zero)
        if not len(good):
            continue
        normalized = squares[:, good] / residual_ss[good]
        log_delta, objective = _optimize_delta(model, normalized)
        variance_ratio = np.exp(log_delta)
        weights = 1 / (model["eigenvalues"][:, None] + variance_ratio[None, :])
        index = start + good
        beta[:, index] = ordinary_beta[:, good] - model["d"] @ (z[:, good] * weights)
        genetic_variance = (squares[:, good] * weights).sum(axis=0) / model["residual_df"]
        subtraction = np.square(model["d"]) @ weights
        covariance_diagonal = (
            model["c0_diag"][:, None]
            + model["c1_diag"][:, None] * variance_ratio[None, :] - subtraction
        )
        tolerance = 1e-8 * (
            1 + np.abs(model["c0_diag"][:, None])
            + model["c1_diag"][:, None] * variance_ratio[None, :] + subtraction
        )
        if np.any(covariance_diagonal < -tolerance):
            raise ArithmeticError("Negative fixed-effect variance beyond rounding tolerance")
        standard_error[:, index] = np.sqrt(
            np.maximum(covariance_diagonal, 0) * genetic_variance[None, :]
        )
        delta[index] = variance_ratio
        sigma_g2[index] = genetic_variance
        sigma_e2[index] = genetic_variance * variance_ratio
        diagnostics["objective"][index] = objective + model["residual_df"] * np.log(residual_ss[good])
        diagnostics["converged"][index] = True
        lower = log_delta <= LOG_DELTA_BOUNDS[0] + 10 * LOG_DELTA_TOL
        upper = log_delta >= LOG_DELTA_BOUNDS[1] - 10 * LOG_DELTA_TOL
        diagnostics["boundary"][index] = lower | upper
        diagnostics["status"][index[lower]] = "delta_lower_bound"
        diagnostics["status"][index[upper]] = "delta_upper_bound"
    return beta, standard_error, delta, sigma_g2, sigma_e2, diagnostics
