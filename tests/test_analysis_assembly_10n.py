"""analysis_assembly_10n: 작은 합성 재고에서 비교가 돌고 정의가 맞는지."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import analysis_assembly_10n as A  # noqa: E402
from common.search import SearchConfig  # noqa: E402

CFG = SearchConfig(n_random_starts=2, max_sweeps=10, sa_enabled=False)


def synthetic(n_cells=12, n_samples=20, n_cols=150, seed=0):
    g = np.random.default_rng(seed)
    rates = np.linspace(0.002, 0.006, n_cells) * (1 + 0.1 * g.standard_normal(n_cells))
    C = 2.0 - rates[:, None] * 5 * np.arange(n_cols)[None]
    T = (C < 1.44).argmax(1) * 5 + 1.0
    noisy = rates[:, None] * (1 + 0.3 * g.standard_normal((n_cells, n_samples)))
    Q = (2.0 - np.abs(noisy)[:, :, None] * 5 * np.arange(n_cols)[None, None]).astype(np.float32)
    Q[:, :, :2] = C[:, None, :2]
    te = np.where((Q < 1.44).any(2), (Q < 1.44).argmax(2) * 5 + 1.0, np.nan)
    return C, T, Q, te


def test_compare_once_orders_and_oracle_dominates():
    C, T, Q, te = synthetic()
    V, life, secs = A.compare_once(C, T, Q, te, 4, CFG, seed=1)
    for m in ("current", "point_teol", "mean_curve", "ev", "true_sort"):
        assert V["oracle"] >= V[m] - 1e-9
    assert V["oracle_n0"] >= V["oracle"] - 1e-9
    assert all(np.isfinite(v) and v > 0 for v in life.values())


def test_subsets_reproducible():
    a, b = A.subsets(86, 3), A.subsets(86, 3)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    assert all(len(x) == 64 and len(set(x)) == 64 for x in a)


def test_metrics_and_report(capsys):
    C, T, Q, te = synthetic()
    rows = []
    for pack in (2, 4):
        V, life, _ = A.compare_once(C, T, Q, te, pack, CFG, seed=pack)
        r = {"pack_size": pack, "rep": 0, "subset": -1}
        r.update({f"V_{k}": v for k, v in V.items()})
        r.update({f"life_{k}": v for k, v in life.items()})
        rows.append(r)
    df = A.add_metrics(pd.DataFrame(rows))
    assert np.allclose(df["gain_current"], 0)
    assert (df["R_oracle"] <= df["R_ev"] + 1e-9).all()
    A.report(df)
    assert "현행" in capsys.readouterr().out
