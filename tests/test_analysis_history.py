"""analysis_history (Stage 5-2): 이력 인코딩·오류 주입·fold 안전성·정책 진단량 점검."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import analysis_history as H  # noqa: E402


def test_onehot_unknown_column():
    prot = np.array([1, 2, 2, 3])
    known = np.array([True, False, True, True])
    M = H.history_onehot(prot, known=known)
    assert M.shape == (4, 4)                       # 프로토콜 3열 + '모름' 1열
    assert M[1].tolist() == [0, 0, 0, 1]
    assert M[0].tolist() == [1, 0, 0, 0]


def test_corrupt_changes_exact_count_to_other_protocol():
    prot = np.repeat(np.arange(1, 9), 10)
    g = np.random.default_rng(0)
    bad = H.corrupt(prot, 0.3, g, np.unique(prot))
    assert (bad != prot).sum() == 24
    assert set(np.unique(bad)) <= set(np.unique(prot))


def test_protocol_spread_ignores_test_fold():
    prot = np.array([1, 1, 1, 1, 2, 2, 2, 2])
    y = np.array([0.0, 0.0, 0.0, 9.0, 1.0, 2.0, 1.0, 2.0])
    folds = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    s = H.protocol_spread(prot, y, folds)
    # 셀 3(값 9, fold 1)의 편차는 fold 0의 같은 프로토콜 셀(0, 0)로만 계산 → 0
    assert s[3] == 0.0
    # 셀 0(fold 0)은 fold 1의 같은 프로토콜 셀(0, 9)로 계산 → 4.5
    assert s[0] == 4.5


def test_ridge_oof2_uses_fit_inputs_for_training():
    g = np.random.default_rng(1)
    X = g.normal(size=(40, 2))
    y = X[:, 0] * 2.0
    folds = np.arange(40) % 4
    same = H.ridge_oof2(X, X, y, folds)
    Xbad = X.copy()
    Xbad[:, 0] = 0.0                               # 새 셀 입력만 망가뜨림
    bad = H.ridge_oof2(X, Xbad, y, folds)
    assert np.corrcoef(same, y)[0, 1] > 0.99
    assert np.corrcoef(bad, y)[0, 1] < 0.5


def test_policy_diag_counts():
    g = np.random.default_rng(2)
    N = 32
    rates = g.uniform(0.002, 0.006, N)
    C = 2.4 - rates[:, None] * 5 * np.arange(390)[None]
    T = (C < 1.44).argmax(1) * 5 + 1.0
    lt = np.log(T)
    preds = {k: lt + g.normal(0, 0.1, N) for k in ("cap", "x10", "cap_history", "x10_history")}
    spread = g.uniform(0, 1, N)
    known = np.zeros(N, bool)
    known[:16] = True
    base = {k: H.sorted_value(C, C[:, 1], k, np.full(N, H.N_INTAKE)) for k in H.PACKS}
    out = H.policy_eval(C, T, preds, spread, known, (0.25, 0.5), base)
    assert out["Z_no_diag"]["diag_cells"] == 0
    assert out["A_all_diag"]["diag_cells"] == N
    assert out["B_history_first"]["diag_cells"] == 16
    assert out["C_adaptive_25"]["diag_cells"] == 16 + 4
    assert out["C_adaptive_50"]["diag_cells"] == 16 + 8
    assert out["A_all_diag"]["extra_cell_cycles"] == N * (H.N_DIAG - H.N_INTAKE)
