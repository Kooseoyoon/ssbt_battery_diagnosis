"""Stage 5 루프 규칙 테스트 (Stage 5 전달 문서 9절). 실행: python -m pytest tests/test_stage5.py -q

가짜 샘플·가짜 배정 함수로 루프 규칙을 보고, 마지막 두 테스트만 실제 Stage 4 함수를
작은 합성 샘플에 연결해 함수 호출 방식이 맞는지 본다. Drive 데이터는 필요 없다.
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import stage5_adaptive_diagnosis as S5  # noqa: E402
from common import search  # noqa: E402

CFG = search.SearchConfig(n_random_starts=1, max_sweeps=5, sa_enabled=False)


# ------------------------------------------------------------- 가짜 입력

def fake_api(n_cells, n_samples=6, n_cols=60):
    """진단량이 늘수록 샘플 퍼짐이 줄어드는 가짜 예측. 배정은 예측 수명 순 정렬."""
    base = np.linspace(0.004, 0.012, n_cells)
    calls = {"expected": [], "per_sample": [], "load": []}

    def load(r, n_vec):
        calls["load"].append(np.asarray(n_vec).copy())
        Q = np.empty((n_cells, n_samples, n_cols), np.float32)
        for i in range(n_cells):
            g = np.random.default_rng([r, i, int(n_vec[i])])
            rate = base[i] * (1 + g.normal(0, 0.3 * 10 / n_vec[i], n_samples))
            Q[i] = 2.0 - np.abs(rate)[:, None] * 5 * np.arange(n_cols)[None]
        t = np.argmax(Q < 1.44, axis=2) * 5 + 1.0
        return SimpleNamespace(Q=Q, t_eol=t)

    def expected(Q, n_vec, pack_size, cfg, rng, extra_starts=(), t_eol=None, scorer=None):
        calls["expected"].append(dict(n_vec=np.asarray(n_vec).copy(), extra=extra_starts, cfg=cfg))
        lab = search.sorted_start(np.median(t_eol, axis=1), pack_size, Q.shape[0])
        return SimpleNamespace(labels=lab, value=float(t_eol.mean()), censored_pack_frac=0.0,
                               search=SimpleNamespace(starts=[]))

    def per_sample(Q, n_vec, pack_size, A_star, cfg, rng, t_eol=None, workers=1, scorer=None,
                   n_scenarios=None):
        calls["per_sample"].append(1)
        labs = np.stack([search.sorted_start(t_eol[:, s], pack_size, Q.shape[0])
                         for s in range(Q.shape[1])])
        vb = np.full(Q.shape[1], 100.0)
        vs = vb * (1 - 0.01 * (np.arange(Q.shape[1]) % 3))
        return SimpleNamespace(labels=labs, v_best=vb, v_star=vs, relative_regret=(vb - vs) / vb,
                               info={"astar_best_frac": 0.5})

    api = S5.Stage4API(load=load, expected=expected, per_sample=per_sample, scorer=None,
                       assignment_key=search.assignment_key)
    return api, calls


# ------------------------------------------------------------- DFF 식

def test_dff_three_cases_and_example():
    # 4직렬, 셀 0의 A* 동료 {1,2,3}. 시나리오1 {1,2,4}, 시나리오2 셀0 미사용, 시나리오3 그대로
    a_star = np.array([0, 0, 0, 0, 1, 1, 1, 1, -1])
    s1 = np.array([0, 0, 0, 1, 0, 1, 1, 1, -1])
    s2 = np.array([-1, 0, 0, 0, 1, 1, 1, 1, 0])
    s3 = a_star.copy()
    d = S5.dff_scores(a_star, np.stack([s1, s2, s3]), 4)
    assert d[0] == pytest.approx((1 / 3 + 1 + 0) / 3)        # 0.44
    # 셀 8: A*에서 미사용, s2에서만 사용 → (0 + 1 + 0)/3
    assert d[8] == pytest.approx(1 / 3)


def test_dff_zero_when_same_partition_relabelled():
    a = np.array([0, 0, 1, 1, 2, 2, -1])
    relab = np.array([2, 2, 0, 0, 1, 1, -1])
    assert np.allclose(S5.dff_scores(a, np.stack([a, relab]), 2), 0.0)


# ------------------------------------------------------------- 선택 규칙

def test_order_by_tiebreaks():
    cand = np.array([0, 1, 2, 3])
    primary = np.array([0.5, 0.5, 0.9, 0.5])
    sd = np.array([1.0, 3.0, 0.0, 3.0])
    assert S5.order_by(cand, primary, sd).tolist() == [2, 1, 3, 0]
    assert S5.order_by(cand, primary).tolist() == [2, 0, 1, 3]


def test_roundrobin_continues_after_last():
    cand = np.array([0, 1, 2, 4, 5, 7])
    assert S5.roundrobin_pick(cand, 3, -1).tolist() == [0, 1, 2]
    assert S5.roundrobin_pick(cand, 3, 2).tolist() == [4, 5, 7]
    assert S5.roundrobin_pick(cand, 3, 7).tolist() == [0, 1, 2]
    assert S5.roundrobin_pick(cand, 2, 5).tolist() == [7, 0]


def test_k_and_stage_ends():
    assert S5.k_of(86) == 9 and S5.k_of(64) == 6
    assert S5.stage_ends() == [15, 20, 25, 30, 35, 40]


# ------------------------------------------------------------- 루프 전체

@pytest.mark.parametrize("method", S5.ADAPTIVE)
def test_loop_budgets_rounds_and_points(method):
    N = 23                                    # k = 2, 단계당 11×2 + 1×1 = 12라운드
    api, calls = fake_api(N)
    res = S5.run(method, 4, 0, CFG, api, N)
    rows = res.rows
    assert res.complete and len(rows) == 6 * 12
    budgets = [r["total_budget"] for r in rows]
    # 단계 경계: 선택 전 총 진단량이 10N, 15N, …, 35N인 라운드가 정확히 하나씩
    for b in (10, 15, 20, 25, 30, 35):
        assert budgets.count(b * N) == 1
    # 단계 마지막 라운드만 1개
    sel = [r["n_selected"] for r in rows]
    assert sel == ([2] * 11 + [1]) * 6
    # 공통 지점 7개, 각 지점의 n_vec 합 = 10N … 40N
    assert res.arrays["point_n_vec"].sum(axis=1).tolist() == [b * N for b in (10, 15, 20, 25, 30, 35, 40)]
    assert res.arrays["point_assign"].shape == (7, N)
    # 셀별 상한과 최종 배분
    assert res.arrays["n_vec"].max() <= 40
    assert np.all(res.arrays["allocation"] == 40)
    # 한 라운드에 같은 셀 중복 없음, 후보만 선택
    for r_, nv in zip(rows, res.arrays["n_vec"]):
        ids = [int(x) for x in r_["selected"].split(";")]
        assert len(set(ids)) == len(ids)
        assert np.all(nv[ids] < 40)


def test_dff_records_regret_and_dff():
    N = 23
    api, calls = fake_api(N)
    res = S5.run("dff", 4, 0, CFG, api, N)
    assert len(calls["per_sample"]) == len(res.rows)
    assert res.arrays["dff"].shape == (len(res.rows), N)
    assert res.arrays["rs"].shape == (len(res.rows), 6)
    r0 = res.rows[0]
    assert r0["rs_q90"] == pytest.approx(np.quantile([0, .01, .02, 0, .01, .02], 0.9))
    assert 0 <= r0["max_dff_candidates"] <= 1


def test_non_dff_methods_skip_per_sample():
    N = 23
    for method in ("uncertainty", "random", "roundrobin"):
        api, calls = fake_api(N)
        S5.run(method, 4, 0, CFG, api, N)
        assert calls["per_sample"] == []


def test_warm_start_uses_previous_astar_and_points_use_full_cfg():
    N = 23
    api, calls = fake_api(N)
    S5.run("uncertainty", 4, 0, CFG, api, N, warm_random_starts=0)
    ex = calls["expected"]
    # 첫 호출 = 10N 지점(전체 설정, 직전 A* 없음), 둘째 = 라운드 0(전체 설정)
    assert ex[0]["extra"] == () and ex[0]["cfg"].n_random_starts == 1
    # 라운드 1부터는 직전 A*를 넣고 무작위 시작점 0개
    later = [c for c in ex[2:] if c["cfg"].n_random_starts == 0]
    assert later and all(c["extra"][0][0] == "prev_astar" for c in later)
    # 지점 배정 호출(7번)은 모두 전체 설정
    n_point = sum(1 for c in ex if c["cfg"].n_random_starts == 1)
    assert n_point == 7 + 1                       # 지점 7 + 라운드 0


def test_reproducible_and_random_differs_by_rep():
    N = 23
    a = S5.run("random", 4, 0, CFG, fake_api(N)[0], N)
    b = S5.run("random", 4, 0, CFG, fake_api(N)[0], N)
    c = S5.run("random", 4, 1, CFG, fake_api(N)[0], N)
    assert [r["selected"] for r in a.rows] == [r["selected"] for r in b.rows]
    assert [r["selected"] for r in a.rows] != [r["selected"] for r in c.rows]


def test_uniform_points_only():
    N = 23
    api, calls = fake_api(N)
    res = S5.run("uniform", 4, 0, CFG, api, N)
    assert len(res.rows) == 7
    assert [int(v.mean()) for v in res.arrays["point_n_vec"]] == [10, 15, 20, 25, 30, 35, 40]
    assert calls["per_sample"] == []


def test_max_rounds_marks_partial(tmp_path):
    N = 23
    res = S5.run("dff", 4, 0, CFG, fake_api(N)[0], N, max_rounds=3)
    assert not res.complete and len(res.rows) == 3
    path = S5.save_run(res, tmp_path)
    assert path.name.endswith("_partial.npz")


def test_save_and_collect(tmp_path):
    N = 23
    for m in ("random", "uniform"):
        S5.save_run(S5.run(m, 4, 0, CFG, fake_api(N)[0], N), tmp_path)
    df = S5.collect(tmp_path)
    assert set(df["method"]) == {"random", "uniform"}
    d = np.load(tmp_path / "random_n4_r0.npz")
    assert {"point_n_vec", "point_assign", "n_vec", "assign", "meta"} <= set(d.files)


def test_rejects_sa_config():
    N = 23
    with pytest.raises(ValueError):
        S5.run("dff", 4, 0, search.SearchConfig(sa_enabled=True), fake_api(N)[0], N)


# ------------------------------------------------------------- 실제 Stage 4 연결

def _real_api(n_cells=12, n_samples=4, n_cols=120):
    import stage4_pack_assembly as S4
    rates = np.linspace(0.002, 0.006, n_cells)

    def load(r, n_vec):
        Q = np.empty((n_cells, n_samples, n_cols), np.float32)
        for i in range(n_cells):
            g = np.random.default_rng([r, i, int(n_vec[i])])
            rate = rates[i] * (1 + g.normal(0, 2.0 / n_vec[i], n_samples))
            Q[i] = 2.0 - np.abs(rate)[:, None] * 5 * np.arange(n_cols)[None]
        Q = np.minimum.accumulate(Q, axis=2)
        below = Q < 1.44
        t = np.where(below.any(2), below.argmax(2) * 5 + 1.0, np.nan)
        return SimpleNamespace(Q=Q, t_eol=t)

    return S5.Stage4API(load=load, expected=S4.assemble_expected, per_sample=S4.assemble_per_sample,
                        scorer=S4.SampleScorer, assignment_key=search.assignment_key)


def test_real_stage4_dff_smoke():
    N = 12                                    # k = 1, 단계당 12라운드
    res = S5.run("dff", 4, 0, CFG, _real_api(N), N, max_rounds=4, workers=1)
    assert len(res.rows) == 4
    rs = res.arrays["rs"]
    assert np.all(rs >= -1e-12)               # A*가 시작점이라 r_s ≥ 0
    assert np.all((res.arrays["dff"] >= 0) & (res.arrays["dff"] <= 1))
    from common.pack import check_labels
    for lab in res.arrays["assign"]:
        check_labels(lab, 4, n_cells=N)


def test_real_stage4_uniform_full():
    N = 12
    res = S5.run("uniform", 4, 0, CFG, _real_api(N), N)
    assert res.complete and res.arrays["point_assign"].shape == (7, N)


def test_real_stage4_local_dff_and_diagnose(tmp_path, capsys):
    N = 12
    res = S5.run("dff", 4, 0, CFG, _real_api(N), N, max_rounds=3, workers=1, dff_mode="local")
    a = res.arrays
    assert a["per_sample_astar_assign"].shape == (3, 4, N)
    assert np.allclose(a["dff"], a["dff_local"])
    assert np.all((a["dff_global"] >= 0) & (a["dff_global"] <= 1))
    assert a["dff_tier"].shape == (3, N) and np.all((a["dff_tier"] >= 0) & (a["dff_tier"] <= 1))
    path = S5.save_run(res, tmp_path)
    S5.diagnose(path, load=_real_api(N).load)
    out = capsys.readouterr().out
    assert "global" in out and "local" in out and "tier" in out


def test_local_mode_requires_astar_labels():
    N = 23
    with pytest.raises(RuntimeError):
        S5.run("dff", 4, 0, CFG, fake_api(N)[0], N, dff_mode="local", max_rounds=1)


def test_tier_scores():
    # 4셀, 2직렬, 팩 2개. 시나리오 수명: 셀0>셀1>셀2>셀3
    life = np.array([[400.], [300.], [200.], [100.]])
    a = np.array([0, 0, 1, 1])                      # 좋은 팩 {0,1}, 나쁜 팩 {2,3}
    same_tier = np.array([0, 0, 1, 1])
    swap = np.array([0, 1, 0, 1])                   # {0,2} 등급0, {1,3} 등급1
    assert np.allclose(S5.tier_scores(a, same_tier[None], life, 2), 0)
    # 셀1: 등급0→1, 셀2: 등급1→0 → |1|/2 = 0.5
    assert np.allclose(S5.tier_scores(a, swap[None], life, 2), [0, .5, .5, 0])
    relab = np.array([1, 1, 0, 0])                  # 팩 번호만 바뀜
    assert np.allclose(S5.tier_scores(a, relab[None], life, 2), 0)


def test_tier_mode_selects_by_tier():
    N = 12
    res = S5.run("dff", 4, 0, CFG, _real_api(N), N, max_rounds=2, workers=1, dff_mode="tier")
    assert np.allclose(res.arrays["dff"], res.arrays["dff_tier"])


def test_pilot_warm_runs_and_reference_gap_zero():
    N = 12
    rows = S5.pilot_warm([4], 0, CFG, _real_api(N), N, budgets=(10,), starts=(0, 1))
    assert len(rows) == 2
    ref = [r for r in rows if r["random_starts"] == 1][0]
    assert ref["ev_gap_vs_ref_pct"] == 0 and ref["same_astar_as_ref"]
