"""Pit geometry: faces made of ordered segments (top of the pit first).

Each face is a stack of segments that must be dug in order, one segment per shift at most.
This is a deliberate face-level simplification of block-precedence models.
"""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd

from .config import MineParams

BLOCK_COLS = ["id", "x", "y", "z", "rock", "grade", "tonn", "cmine", "v_waste", "v_proc", "flag"]


@dataclass
class Mine:
    est_grade: np.ndarray   # (K, N) estimated grade of each segment
    tonn: np.ndarray        # (K, N) tonnes in each segment
    is_ore: np.ndarray      # (K, N) bool, routed to the pile if True (decided on the estimate)
    c_mine: np.ndarray      # (K, N) mining cost per tonne
    name: str = "mine"


def _finish(est, tonn, cmine, p: MineParams, name) -> Mine:
    return Mine(est_grade=est, tonn=tonn, is_ore=est >= p.cutoff, c_mine=cmine, name=name)


def read_blocks(path) -> pd.DataFrame:
    return pd.read_csv(path, sep=r"\s+", header=None, names=BLOCK_COLS)


def load_minelib_mine(blocks_path, p: MineParams = MineParams(), n_strip: int = 2) -> Mine:
    """Build faces from a MineLib .blocks file.

    Faces are the four quadrants of the pit plan. Inside a face, blocks are ordered from the
    top bench down and merged into segments of about 24,000 t. Newman1 hides its ore deep in
    the pit, so each face's working window starts n_strip segments above its first ore segment
    (the overburden above the window is assumed already stripped). Column meanings follow the
    values inferred from Newman1 (grade, tonnage, mining cost per tonne); check MineLib's help
    page before using other instances.
    """
    df = read_blocks(blocks_path)
    cx, cy = df.x.median(), df.y.median()
    df["face"] = (df.x > cx).astype(int) * 2 + (df.y > cy).astype(int)
    est = np.zeros((p.K, p.N)); tonn = np.zeros((p.K, p.N)); cm = np.zeros((p.K, p.N))
    target = 24_000.0
    for f in range(p.K):
        g = df[df.face == f].sort_values(["z", "x", "y"], ascending=[False, True, True])
        segs, acc_t, acc_m, acc_c = [], 0.0, 0.0, 0.0
        for row in g.itertuples():
            acc_t += row.tonn; acc_m += row.tonn * row.grade; acc_c += row.tonn * row.cmine
            if acc_t >= target:
                segs.append((acc_m / acc_t, acc_t, acc_c / acc_t))
                acc_t = acc_m = acc_c = 0.0
        if len(segs) < p.N:
            raise ValueError(f"face {f} has only {len(segs)} segments; need {p.N}")
        grades = np.array([s[0] for s in segs])
        ore_idx = np.flatnonzero(grades >= p.cutoff)
        first_ore = int(ore_idx[0]) if len(ore_idx) else 0
        s0 = int(np.clip(first_ore - n_strip, 0, len(segs) - p.N))
        for j in range(p.N):
            est[f, j], tonn[f, j], cm[f, j] = segs[s0 + j]
    return _finish(est, tonn, cm, p, Path(blocks_path).stem)


def synthetic_mine(seed: int = 0, p: MineParams = MineParams()) -> Mine:
    """Offline stand-in with the same shape: waste cap on top, richer ore deeper down."""
    rng = np.random.default_rng(seed)
    est = np.zeros((p.K, p.N)); tonn = rng.uniform(21_000, 27_000, (p.K, p.N))
    for f in range(p.K):
        strip = rng.integers(1, 4)
        base = rng.uniform(1.2, 1.9)
        for s in range(p.N):
            if s < strip:
                est[f, s] = rng.uniform(0.1, 0.8)
            else:
                est[f, s] = max(0.2, base * np.exp(rng.normal(0, 0.25)))
                if rng.random() < 0.15:
                    est[f, s] = rng.uniform(0.3, 0.9)   # pockets of waste inside ore
    cm = np.full((p.K, p.N), 1.05)
    return _finish(est, tonn, cm, p, f"synthetic{seed}")
