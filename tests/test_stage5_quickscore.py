"""stage5_quickscore 예비 채점 테스트 (작은 합성 데이터)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage5_adaptive_diagnosis as S5  # noqa: E402
import stage5_quickscore as QS  # noqa: E402
from test_stage5 import CFG, _real_api  # noqa: E402


def _truth(n_cells=12, n_cols=120):
    rates = np.linspace(0.002, 0.006, n_cells)
    C = 2.0 - rates[:, None] * 5 * np.arange(n_cols)[None]
    below = C < 1.44
    T = below.argmax(1) * 5 + 1.0
    return C, T


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    d = tmp_path_factory.mktemp("s5")
    N = 12
    for m in ("dff", "uniform", "random"):
        S5.save_run(S5.run(m, 4, 0, CFG, _real_api(N), N, workers=1), d)
    return QS.find_runs(d), d


def test_find_runs_skips_partial(runs, tmp_path):
    found, d = runs
    assert {m for m, *_ in found} == {"dff", "uniform", "random"}
    (d / "dff_n4_r0_partial.npz").write_bytes(b"")
    assert all("partial" not in str(p) for *_, p in QS.find_runs(d))


def test_score_identities_and_stop_rule(runs):
    found, _ = runs
    C, T = _truth()
    rows, base = QS.score(found, C, T, CFG, workers=1)
    assert len(rows) == 3 * 7
    for r in rows:
        assert r["R"] == pytest.approx(r["R_diag"] + r["R_assign"], abs=1e-12)
        assert r["R_assign"] >= -1e-12            # 평가 배정이 V_O(n) 시작점
        assert r["V_On"] <= r["V_O"] + 1e-9 or r["R_diag"] < 0
    first = [r for r in rows if r["point"] == 0]
    assert all(r["R_nocost"] == pytest.approx(r["R"]) for r in first)
    assert 4 in base and base[4]["R_cur"] >= -1e-9
    stops = QS.stop_rule(rows)
    assert len(stops) == 3 and stops["stop_point"].between(1, 6).all()
    QS.print_report(rows, base, stops)


def test_cache_reused(runs):
    found, _ = runs
    C, T = _truth()
    cache = {}
    QS.score(found, C, T, CFG, workers=1, cache=cache)
    n = len(cache)
    QS.score(found, C, T, CFG, workers=1, cache=cache)
    assert len(cache) == n
