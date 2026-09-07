"""One random future for the mine: true grades, prices, rain, fleet breakdowns, rain forecasts.

Everything is seeded. Synthetic generators are the default; real price and rain series
(from scripts/fetch_*.py) can be passed in and are sampled as windows.
"""
from dataclasses import dataclass
import numpy as np

from .config import MineParams
from .mine import Mine


@dataclass
class Scenario:
    true_grade: np.ndarray   # (K, N) hidden until the segment is dug
    price: np.ndarray        # (T,) price index per shift
    rain_factor: np.ndarray  # (T,) haulage multiplier caused by rain, true
    rain_fcst: np.ndarray    # (T, T) forecast of rain_factor[t] made at shift tau (row tau)
    avail: np.ndarray        # (T,) fleet availability multiplier, true
    sigma: float             # grade uncertainty used to generate true_grade
    true_hardness: np.ndarray = None  # (K, N) hidden ore hardness, mean 1 (slows the plant)
    plant: np.ndarray = None          # (3,) hidden g_mid, g_scale, util_pen (v3 only)
    fb_noise_draws: np.ndarray = None # (T,) standard normals for the measured-recovery noise (v3 only)


def rain_to_factor(r_mm, p: MineParams):
    frac = np.clip((np.asarray(r_mm) - p.rain_r0) / (p.rain_r1 - p.rain_r0), 0.0, 1.0)
    return 1.0 - (1.0 - p.rain_min_factor) * frac


def make_scenario(mine: Mine, p: MineParams, seed: int, grade_sigma=None,
                  price_series=None, rain_series=None, plant_override=None) -> Scenario:
    rng = np.random.default_rng(seed)
    sig = p.grade_sigma if grade_sigma is None else grade_sigma
    T, K, N = p.T, p.K, p.N

    # true grades: mean-preserving lognormal error, partly shared inside a face
    ef = rng.standard_normal(K)
    es = rng.standard_normal((K, N))
    if p.grade_ar_rho > 0:
        u = es.copy()
        for j in range(1, N):
            u[:, j] = p.grade_ar_rho * u[:, j - 1] + np.sqrt(1 - p.grade_ar_rho ** 2) * es[:, j]
        es = u
    z = np.sqrt(p.face_corr) * ef[:, None] + np.sqrt(1 - p.face_corr) * es
    true_grade = mine.est_grade * np.exp(sig * z - 0.5 * sig ** 2)

    # price index
    if price_series is not None:
        ps = np.asarray(price_series, dtype=float)
        start = rng.integers(0, len(ps) - T + 1)
        price = ps[start:start + T] / ps[start]
    else:
        lp = np.zeros(T)
        for t in range(1, T):
            lp[t] = lp[t - 1] - p.price_kappa * lp[t - 1] + p.price_sigma * rng.standard_normal()
        price = np.exp(lp)

    # rain, one value per day, two shifts per day
    days = T // 2 + 1
    if rain_series is not None:
        rs = np.asarray(rain_series, dtype=float)
        start = rng.integers(0, len(rs) - days + 1)
        rain_day = rs[start:start + days]
    else:
        rain_day = np.zeros(days)
        wet = False
        for d in range(days):
            wet = rng.random() < (p.rain_wet_given_wet if wet else p.rain_wet_given_dry)
            rain_day[d] = rng.exponential(p.rain_mean_mm) if wet else 0.0
    rain_factor = rain_to_factor(rain_day[np.arange(T) // 2], p)

    # forecasts made at shift tau about shift t (exact now, noisy up to 6 shifts, climate after)
    fc = np.zeros((T, T))
    for tau in range(T):
        for t in range(tau, T):
            lead = t - tau
            if lead == 0:
                fc[tau, t] = rain_factor[t]
            elif lead <= 6:
                fc[tau, t] = np.clip(rain_factor[t] + rng.normal(0, 0.04 * lead), p.rain_min_factor, 1.0)
            else:
                fc[tau, t] = p.rain_clim_factor

    # fleet breakdowns: two-state Markov chain
    avail = np.ones(T)
    up = True
    for t in range(T):
        if up and rng.random() < p.p_down:
            up = False
        elif (not up) and rng.random() < p.p_up:
            up = True
        avail[t] = 1.0 if up else p.avail_down

    if p.hardness_sigma > 0:
        hf = rng.standard_normal(K)
        hs = rng.standard_normal((K, N))
        hz = np.sqrt(p.face_corr) * hf[:, None] + np.sqrt(1 - p.face_corr) * hs
        hardness = np.exp(p.hardness_sigma * hz - 0.5 * p.hardness_sigma ** 2)
    else:
        hardness = np.ones((K, N))
    plant = fb = None
    if p.plant_unknown:
        plant = np.array([rng.uniform(0.9, 1.6), rng.uniform(0.15, 0.35), rng.uniform(0.0, 1.5)])
        fb = rng.standard_normal(T)
        if plant_override is not None:
            plant = np.asarray(plant_override, dtype=float)
    return Scenario(true_grade, price, rain_factor, fc, avail, sig, hardness, plant, fb)
