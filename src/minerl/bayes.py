"""Bayesian grade updating using known spatial correlation (Kriging / Gaussian Process).

The scenario generator creates true grades as:
    log(true_grade) = log(est_grade) - 0.5*σ² + σ * z
where z ~ N(0, Σ) with separable covariance:
    Σ[(f,s), (f',s')] = face_corr * I[f=f'] + (1-face_corr) * ρ^|s-s'| * I[f=f']

When a segment (f,s) is revealed, we observe:
    y = log(true_grade/est_grade) = -0.5*σ² + σ * z[f,s]
    => z[f,s] = (y + 0.5*σ²) / σ

Posterior over unrevealed z' given observations z_obs:
    z' | z_obs ~ N( Σ_{z',z_obs} Σ_{z_obs,z_obs}^{-1} z_obs,
                    Σ_{z',z'} - Σ_{z',z_obs} Σ_{z_obs,z_obs}^{-1} Σ_{z_obs,z'} )

This is exact since everything is Gaussian.
"""
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from dataclasses import dataclass
from typing import Optional

from .config import MineParams


@dataclass
class GradePosterior:
    """Posterior distribution over log-grade errors z for unrevealed segments."""
    mean: np.ndarray      # (K, N) posterior mean of z
    std: np.ndarray       # (K, N) posterior std of z
    # Full covariance not stored (too large); use predict() for cross-covariances if needed


def _build_covariance(K: int, N: int, face_corr: float, ar_rho: float) -> np.ndarray:
    """Build the (K*N, K*N) covariance matrix for z.

    Structure: Σ = face_corr * J_face + (1-face_corr) * (Σ_AR ⊗ I_face)
    where J_face has 1s within each face block, 0s across faces
    and Σ_AR is the AR(1) covariance along segments.

    This is more efficient than full (K*N)^2 since it's separable.
    """
    # AR(1) covariance for N segments
    ar_cov = np.zeros((N, N))
    for i in range(N):
        for j in range(N):
            ar_cov[i, j] = ar_rho ** abs(i - j)

    # Full covariance: K faces x N segments
    # Using Kronecker structure: cov = (1-face_corr) * (ar_cov ⊗ I_K) + face_corr * (J_N ⊗ J_K)
    # But simpler: within-face covariance is face_corr + (1-face_corr)*ar_cov
    # across-face covariance is face_corr (if same segment index? No, fully shared face factor)

    # Actually from scenario.py:
    # z = sqrt(face_corr) * ef[:, None] + sqrt(1-face_corr) * es
    # ef ~ N(0, I_K), es ~ N(0, ar_cov ⊗ I_K) after AR transform
    # So Cov(z) = face_corr * (J_N ⊗ I_K) + (1-face_corr) * (ar_cov ⊗ I_K)
    # where J_N is N x N all-ones (since ef is shared across all segments in a face)

    # Wait: ef is (K,) -> ef[:, None] is (K, N), so each face has ONE common factor
    # shared across ALL its N segments. So within-face covariance has face_corr everywhere.
    # es has AR(1) correlation along segments, independent across faces.

    # So: Cov(z[(f,s)], z[(f',s')]) = face_corr * I[f=f'] + (1-face_corr) * ar_rho^|s-s'| * I[f=f']
    # = I[f=f'] * [face_corr + (1-face_corr) * ar_rho^|s-s'|]

    # This is block-diagonal with K blocks of size N x N!
    # Each block = face_corr * J_N + (1-face_corr) * ar_cov
    # where J_N is N x N all-ones.

    J_N = np.ones((N, N))
    block = face_corr * J_N + (1 - face_corr) * ar_cov

    # Build block-diagonal matrix
    cov = np.zeros((K * N, K * N))
    for f in range(K):
        cov[f * N:(f + 1) * N, f * N:(f + 1) * N] = block

    return cov


def _build_covariance_efficient(K: int, N: int, face_corr: float, ar_rho: float):
    """Return a function to compute cov @ v efficiently without materializing full matrix."""
    # Since cov is block-diagonal with identical blocks:
    # block = face_corr * J_N + (1-face_corr) * ar_cov
    ar_cov = np.zeros((N, N))
    for i in range(N):
        for j in range(N):
            ar_cov[i, j] = ar_rho ** abs(i - j)
    block = face_corr * np.ones((N, N)) + (1 - face_corr) * ar_cov

    # Cholesky of block for efficient solves
    try:
        L_block = np.linalg.cholesky(block + 1e-9 * np.eye(N))
    except np.linalg.LinAlgError:
        L_block = np.linalg.cholesky(block + 1e-6 * np.eye(N))

    def cov_times_v(v: np.ndarray) -> np.ndarray:
        """Compute cov @ v where v is (K*N,)."""
        v = v.reshape(K, N)
        # Each face independently: block @ v[f]
        result = np.zeros_like(v)
        for f in range(K):
            result[f] = block @ v[f]
        return result.ravel()

    def cov_inv_times_v(v: np.ndarray) -> np.ndarray:
        """Compute cov^{-1} @ v using Cholesky of block."""
        v = v.reshape(K, N)
        result = np.zeros_like(v)
        for f in range(K):
            y = np.linalg.solve(L_block, v[f])
            result[f] = np.linalg.solve(L_block.T, y)
        return result.ravel()

    return cov_times_v, cov_inv_times_v, block, L_block


def condition_on_observations(
    K: int,
    N: int,
    face_corr: float,
    ar_rho: float,
    obs_indices: list[tuple[int, int]],  # list of (f, s) pairs
    obs_values: np.ndarray,              # z values at observed indices
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute posterior mean and std of z for ALL segments given observations.

    Returns:
        post_mean: (K, N) posterior mean of z
        post_std:  (K, N) posterior std of z
    """
    if not obs_indices:
        # No observations: prior mean 0, std 1 (since Var(z) = 1 by construction)
        return np.zeros((K, N)), np.ones((K, N))

    # Build covariance for observed indices only
    M = len(obs_indices)
    cov_obs = np.zeros((M, M))
    for i, (f1, s1) in enumerate(obs_indices):
        for j, (f2, s2) in enumerate(obs_indices):
            if f1 == f2:
                cov_obs[i, j] = face_corr + (1 - face_corr) * (ar_rho ** abs(s1 - s2))
            else:
                cov_obs[i, j] = 0.0

    # Add small nugget for numerical stability
    cov_obs += 1e-9 * np.eye(M)

    # Cross-covariance between all segments and observed
    # For each face f, segment s: cov with obs_i
    post_mean = np.zeros((K, N))
    post_var = np.ones((K, N))  # prior variance is 1

    # Solve cov_obs^{-1} @ obs_values once
    # Use Cholesky
    try:
        L = np.linalg.cholesky(cov_obs)
    except np.linalg.LinAlgError:
        L = np.linalg.cholesky(cov_obs + 1e-6 * np.eye(M))
    alpha = cho_solve((L, True), obs_values)

    # For each segment, compute cov(segment, obs) @ alpha
    for f in range(K):
        for s in range(N):
            # Covariance between (f,s) and each obs
            cov_vec = np.zeros(M)
            for i, (f_obs, s_obs) in enumerate(obs_indices):
                if f == f_obs:
                    cov_vec[i] = face_corr + (1 - face_corr) * (ar_rho ** abs(s - s_obs))
            post_mean[f, s] = cov_vec @ alpha
            # Variance: 1 - cov(segment, obs) @ cov_obs^{-1} @ cov(obs, segment)
            post_var[f, s] = max(0.0, 1.0 - cov_vec @ cho_solve((L, True), cov_vec))

    post_std = np.sqrt(post_var)
    return post_mean, post_std


def posterior_belief(
    sim,
    f: int,
    s: int,
    prior_mean: np.ndarray = None,  # (K, N) prior mean of log-grade (default from est_grade)
) -> tuple[float, float]:
    """
    Get posterior mean and std of TRUE GRADE at (f, s).

    Returns:
        mean_grade, std_grade
    """
    p = sim.p
    K, N = p.K, p.N
    sigma = sim.scen.sigma

    # Get observations from rev_log
    obs_indices = []
    obs_values = []
    for f_obs in range(K):
        for s_obs, log_ratio in sim.rev_log[f_obs].items():
            # log_ratio = log(true_grade / est_grade) = -0.5*σ² + σ * z
            # So z = (log_ratio + 0.5*σ²) / σ
            z_val = (log_ratio + 0.5 * sigma * sigma) / sigma
            obs_indices.append((f_obs, s_obs))
            obs_values.append(z_val)

    if not obs_indices:
        # No data: return estimate with prior uncertainty
        est = sim.mine.est_grade[f, s]
        # Prior: log(true) ~ N(log(est) - 0.5σ², σ²)
        # So true ~ lognormal with median est * exp(-0.5σ²), mean est
        mean_grade = est
        std_grade = est * np.sqrt(np.exp(sigma * sigma) - 1)
        return float(mean_grade), float(std_grade)

    # Compute posterior over z
    post_z_mean, post_z_std = condition_on_observations(
        K, N, p.face_corr, p.grade_ar_rho, obs_indices, np.array(obs_values)
    )

    z_mean = post_z_mean[f, s]
    z_std = post_z_std[f, s]

    # True grade = est_grade * exp(-0.5σ² + σ * z)
    est = sim.mine.est_grade[f, s]

    # Mean of lognormal: E[exp(μ + σ Z)] = exp(μ + 0.5 σ²)
    # Here μ = log(est) - 0.5σ² + σ * z_mean
    # So mean_grade = exp(log(est) - 0.5σ² + σ*z_mean + 0.5*σ²*z_std²)
    mean_grade = est * np.exp(-0.5 * sigma * sigma + sigma * z_mean + 0.5 * sigma * sigma * z_std * z_std)

    # Std of lognormal: sqrt(exp(2μ + var_log)(exp(var_log) - 1))
    # var_log = sigma^2 * z_std^2
    var_log = sigma * sigma * z_std * z_std
    mean_log = np.log(est) - 0.5 * sigma * sigma + sigma * z_mean
    var_grade = np.exp(2 * mean_log + var_log) * (np.exp(var_log) - 1)
    std_grade = np.sqrt(max(0.0, var_grade))

    return float(mean_grade), float(std_grade)


def compute_posterior_all(sim) -> tuple[np.ndarray, np.ndarray]:
    """Compute posterior mean and std of true grade for ALL segments.

    Returns:
        mean_grade: (K, N) posterior mean grades
        std_grade:  (K, N) posterior std grades
    """
    p = sim.p
    K, N = p.K, p.N
    sigma = sim.scen.sigma

    # Get observations
    obs_indices = []
    obs_values = []
    for f_obs in range(K):
        for s_obs, log_ratio in sim.rev_log[f_obs].items():
            z_val = (log_ratio + 0.5 * sigma * sigma) / sigma
            obs_indices.append((f_obs, s_obs))
            obs_values.append(z_val)

    if not obs_indices:
        mean_grade = sim.mine.est_grade.copy()
        std_grade = sim.mine.est_grade * np.sqrt(np.exp(sigma * sigma) - 1)
        return mean_grade, std_grade

    # Compute posterior over z
    post_z_mean, post_z_std = condition_on_observations(
        K, N, p.face_corr, p.grade_ar_rho, obs_indices, np.array(obs_values)
    )

    est = sim.mine.est_grade

    # Mean: exp(log(est) - 0.5σ² + σ*z_mean + 0.5*σ²*z_std²)
    mean_grade = est * np.exp(-0.5 * sigma * sigma + sigma * post_z_mean + 0.5 * sigma * sigma * post_z_std * post_z_std)

    # Variance: exp(2*mean_log + var_log) * (exp(var_log) - 1)
    var_log = sigma * sigma * post_z_std * post_z_std
    mean_log = np.log(est) - 0.5 * sigma * sigma + sigma * post_z_mean
    var_grade = np.exp(2 * mean_log + var_log) * (np.exp(var_log) - 1)
    std_grade = np.sqrt(np.maximum(0.0, var_grade))

    return mean_grade, std_grade


def predict_grade_if_revealed(
    sim,
    f: int,
    s: int,
    hypothetical_true_grade: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Predict posterior mean/std of ALL segments IF segment (f,s) were revealed
    with the given true_grade. Used for VOI calculation.

    Returns:
        mean_grade, std_grade for all (K, N) under this hypothetical
    """
    p = sim.p
    K, N = p.K, p.N
    sigma = sim.scen.sigma

    # Current observations
    obs_indices = []
    obs_values = []
    for f_obs in range(K):
        for s_obs, log_ratio in sim.rev_log[f_obs].items():
            z_val = (log_ratio + 0.5 * sigma * sigma) / sigma
            obs_indices.append((f_obs, s_obs))
            obs_values.append(z_val)

    # Add hypothetical observation
    hyp_log_ratio = np.log(max(hypothetical_true_grade, 1e-6) / sim.mine.est_grade[f, s])
    hyp_z = (hyp_log_ratio + 0.5 * sigma * sigma) / sigma
    obs_indices.append((f, s))
    obs_values.append(hyp_z)

    # Compute posterior
    post_z_mean, post_z_std = condition_on_observations(
        K, N, p.face_corr, p.grade_ar_rho, obs_indices, np.array(obs_values)
    )

    est = sim.mine.est_grade

    # Mean: exp(log(est) - 0.5σ² + σ*z_mean + 0.5*σ²*z_std²)
    mean_grade = est * np.exp(-0.5 * sigma * sigma + sigma * post_z_mean + 0.5 * sigma * sigma * post_z_std * post_z_std)

    # Variance: exp(2*mean_log + var_log) * (exp(var_log) - 1)
    var_log = sigma * sigma * post_z_std * post_z_std
    mean_log = np.log(est) - 0.5 * sigma * sigma + sigma * post_z_mean
    var_grade = np.exp(2 * mean_log + var_log) * (np.exp(var_log) - 1)
    std_grade = np.sqrt(np.maximum(0.0, var_grade))

    return mean_grade, std_grade