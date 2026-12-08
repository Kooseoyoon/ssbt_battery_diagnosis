"""analysis_ranking_value: 곡선 정의 점검 (작은 합성 재고)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import analysis_ranking_value as A  # noqa: E402


def synthetic(n=24, cols=200, seed=0):
    g = np.random.default_rng(seed)
    rates = g.uniform(0.002, 0.006, n)
    C = 2.0 - rates[:, None] * 5 * np.arange(cols)[None]
    T = (C < 1.44).argmax(1) * 5 + 1.0
    return C, T


def test_perfect_ranking_is_true_sort_and_noise_lowers_rho():
    C, T = synthetic()
    rows = pd.DataFrame(A.curve(C, T, 4, draws=20, sigmas=(0.0, 0.5, np.inf)))
    exact = rows[rows.sigma == 0].iloc[0]
    assert exact.rho == 1.0
    assert exact.V == A.sorted_value(C, T, 4, np.full(len(T), 10))
    assert rows[rows.sigma == 0.5].rho.mean() > rows[np.isinf(rows.sigma)].rho.mean()
    assert rows[rows.sigma == 0.5].V.mean() < exact.V


def test_binned_columns():
    C, T = synthetic()
    df = pd.DataFrame(A.curve(C, T, 4, draws=10, sigmas=(0.0, 0.3, 1.0)))
    df["gain"] = df.V / df.V.max() - 1
    b = A.binned(df)
    assert {"mean", "p05", "p95", "n"} <= set(b.columns)
