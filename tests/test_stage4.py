"""stage4_pack_assembly.py 테스트. 실행: python -m pytest tests/test_stage4.py -q

작업 명세 5절의 표를 그대로 덮는다. Stage 3의 실제 posterior_samples_r*.npz는
용량이 커서 저장소에 없으므로, 명세 5절 마지막 줄대로 작은 가짜 C_full을 만들고
거기에 샘플마다 다른 만큼의 잡음을 더해 샘플을 만든다(비증가는 누적 최솟값으로).
잡음 0으로 두면 '샘플 = 정답' 상황이 되어 Oracle과 직접 비교할 수 있다.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import pack as P                                        # noqa: E402
from common import search as SR                                     # noqa: E402
import stage4_pack_assembly as S4                                   # noqa: E402

THR = S4.EOL_THRESHOLD
CFG = SR.SearchConfig(n_random_starts=6, max_sweeps=30, sa_enabled=False)


# -------------------------------------------------- 가짜 C_full과 가짜 샘플

def make_c_full(n_cells=12, T=40, seed=0):
    """단조 감소 곡선으로 만든 가짜 참 곡선. 시작 용량과 기울기를 둘 다 흩뿌린다.

    시작 용량을 전부 같게 두면 안 된다. 그러면 팩의 최소 곡선이 언제나 '기울기가
    가장 큰 셀' 하나가 되어 팩 가치 = 그 셀의 단독 가치가 되고, upper_bound가 딱
    맞는 자명한 문제가 되어 탐색을 전혀 시험하지 못한다. 실제 셀은 용량이 비슷해도
    곡선이 서로 교차한다(1차 사용 이력이 달라서).
    """
    rng = np.random.default_rng(seed)
    c0 = 2.4 * (1 + 0.04 * rng.standard_normal(n_cells))            # 시작 용량 ±4%
    K = rng.uniform(12, 34, n_cells)                                # thr에 닿는 열
    return (c0[:, None] - ((c0 - THR) / K)[:, None] * np.arange(T)).astype(np.float32)


def make_samples(C, n_s=6, noise=0.05, seed=0, n_flat=0):
    """C에 샘플마다 다른 잡음을 더해 (N, S, T) 샘플을 만든다. 비증가로 정리한다.

    noise=0이면 모든 시나리오가 C와 같아져 '샘플 = 정답'이 된다.
    n_flat개 셀은 아예 평평하게 둬서 검열 사례를 만든다.
    """
    rng = np.random.default_rng(seed)
    Q = np.repeat(C[:, None, :], n_s, axis=1).astype(np.float32)
    if noise:
        Q += (noise * rng.standard_normal(Q.shape)).astype(np.float32)
        Q = np.minimum.accumulate(Q, axis=2)            # 예측 구간 비증가
    if n_flat:
        Q[:n_flat] = 2.0
    return Q


def teol_of(Q, cycles=None):
    """샘플에서 t_eol (N, S)를 낸다. 미도달은 NaN (명세 2절과 같은 규칙)."""
    cycles = np.arange(Q.shape[2]) * 5 + 1 if cycles is None else cycles
    below = Q < THR
    return np.where(below.any(axis=2), np.asarray(cycles)[below.argmax(axis=2)], np.nan)


@pytest.fixture
def C():
    return make_c_full()


@pytest.fixture
def Q(C):
    return make_samples(C)


@pytest.fixture
def n_vec():
    return np.zeros(12, dtype=int)


# ------------------------------------------------------------ 1절 채점기 규칙

def test_pack_value_by_hand():
    """V = 5 * (thr 미만이 되기 전까지의 m_k 합)."""
    q = np.array([[[2.4, 2.0, 1.6, 1.2, 0.8]]], dtype=np.float32)   # 1셀, 1시나리오, 5열
    sc = S4.SampleScorer(q, 0, THR)
    assert sc.pack([0]) == pytest.approx(5 * (2.4 + 2.0 + 1.6), rel=1e-6)
    assert sc.eol([0]) == 3


def test_matches_stage1_pack_value(Q, n_vec):
    """시나리오 하나만 쓰면 Stage 1 pack.pack_value와 같은 값이어야 한다."""
    sc = S4.SampleScorer(Q, n_vec, THR)
    Cs = np.asarray(Q[:, 0, :], dtype=float)
    for cells in ([0], [3, 7], [1, 4, 9, 11]):
        assert sc.for_scenario(0).pack(cells) == pytest.approx(
            P.pack_value(Cs, cells, n_vec, THR), rel=1e-5)


def test_index_rule_shifts_start(Q):
    """진단량 n_i는 팩 생애 시작 열을 j0 = n_i/5로 밀어야 한다."""
    sc0 = S4.SampleScorer(Q, 0, THR)
    sc10 = S4.SampleScorer(Q, 10, THR)
    assert sc10.width == sc0.width - 2
    assert sc10.eol([5])[0] == sc0.eol([5])[0] - 2


def test_pack_dies_with_its_weakest_cell(Q, n_vec):
    """팩 수명 K = 팩 안에서 가장 먼저 죽는 셀의 수명."""
    sc = S4.SampleScorer(Q, n_vec, THR)
    cells = [2, 6, 10]
    assert np.array_equal(sc.eol(cells), sc.death[cells].min(axis=0))


def test_mean_of_per_sample_is_pack(Q, n_vec):
    """pack()은 per_sample()의 평균이다."""
    sc = S4.SampleScorer(Q, n_vec, THR)
    assert sc.pack([0, 5, 8]) == pytest.approx(sc.per_sample([0, 5, 8]).mean(), rel=1e-9)


def test_for_scenario_matches_one_column(Q, n_vec):
    """for_scenario(s)는 per_sample()의 s번째 값과 같아야 한다."""
    sc = S4.SampleScorer(Q, n_vec, THR)
    full = sc.per_sample([1, 6, 9])
    for s in range(Q.shape[1]):
        assert sc.for_scenario(s).pack([1, 6, 9]) == pytest.approx(full[s], rel=1e-6)


def test_scalar_n_vec_allowed(Q):
    """n_vec에 스칼라를 줘도 모든 셀에 같은 진단량으로 퍼져야 한다."""
    a = S4.SampleScorer(Q, 5, THR)
    b = S4.SampleScorer(Q, np.full(12, 5), THR)
    assert a.pack([0, 1, 2]) == pytest.approx(b.pack([0, 1, 2]), rel=1e-9)


def test_median_teol_treats_nan_as_infinite():
    """명세 3-1 ①: 미도달(NaN)은 무한대로 보고 중앙값을 낸다."""
    t = np.array([[100.0, 200.0, np.nan], [50.0, np.nan, np.nan]])
    m = S4.median_teol(t)
    assert m[0] == 200.0                                # [100, 200, inf]의 중앙값
    assert m[1] == np.inf                               # [50, inf, inf]의 중앙값


# --------------------------------------------------------------- 검열 규칙

def test_censored_pack_sums_whole_window():
    """끝까지 thr에 안 내려가면 관측창 전체를 더하고, 검열로 센다."""
    q = np.full((1, 1, 10), 2.0, dtype=np.float32)
    sc = S4.SampleScorer(q, 0, THR)
    assert sc.pack([0]) == pytest.approx(5 * 2.0 * 10, rel=1e-6)
    assert sc.censored_packs == 1
    assert sc.eol([0])[0] == sc.width


def test_censoring_needs_every_cell_in_the_pack(C, n_vec):
    """팩은 가장 먼저 죽는 셀 때문에 은퇴하므로, 셀 전부가 미도달일 때만 검열된다."""
    sc3 = S4.SampleScorer(make_samples(C, n_flat=3), n_vec, THR)
    sc3.pack([0, 1, 2, 5])                              # 미도달 3개 + 죽는 셀 1개
    assert sc3.censored_packs == 0
    sc4 = S4.SampleScorer(make_samples(C, n_flat=4), n_vec, THR)
    sc4.pack([0, 1, 2, 3])                              # 전부 미도달
    assert sc4.censored_packs == sc4.n_samples


# --------------------------------------------- 빠른 경로(numba)와 numpy 경로

@pytest.mark.skipif(not S4._HAVE_NUMBA, reason="numba 없음")
@pytest.mark.parametrize("cells", ([0], [2, 5], [1, 4, 7, 10], [0, 1, 2, 3, 4, 5]))
def test_fast_path_matches_numpy_path(Q, n_vec, cells):
    """명세 5절 '빠른 구현 = 참조 구현': 값과 검열 집계가 같아야 한다."""
    slow = S4.SampleScorer(Q, n_vec, THR, fast=False)
    fast = S4.SampleScorer(Q, n_vec, THR, fast=True)
    assert np.allclose(slow.per_sample(cells), fast.per_sample(cells), rtol=1e-6)
    assert slow.censored_packs == fast.censored_packs


@pytest.mark.skipif(not S4._HAVE_NUMBA, reason="numba 없음")
def test_fast_path_matches_on_censored_data(C, n_vec):
    """미도달 궤적이 섞여 있어도 두 경로가 같아야 한다."""
    Qf = make_samples(C, n_flat=4)
    slow = S4.SampleScorer(Qf, n_vec, THR, fast=False)
    fast = S4.SampleScorer(Qf, n_vec, THR, fast=True)
    for cells in ([0, 1, 2, 3], [0, 5], [8, 9, 10, 11]):
        assert np.allclose(slow.per_sample(cells), fast.per_sample(cells), rtol=1e-6)
    assert slow.censored_packs == fast.censored_packs


@pytest.mark.skipif(not S4._HAVE_NUMBA, reason="numba 없음")
def test_fast_and_reference_reach_the_same_assignment(C):
    """명세 5절: 작은 문제(12셀, 샘플 5개)에서 E[V]와 최종 배정이 같아야 한다."""
    Qs, nv = make_samples(C, n_s=5, seed=3), np.zeros(12, int)
    t = teol_of(Qs)
    a = S4.assemble_expected(Qs, nv, 4, CFG, np.random.default_rng(0), t_eol=t,
                             scorer=S4.SampleScorer(Qs, nv, THR, fast=True))
    b = S4.assemble_expected(Qs, nv, 4, CFG, np.random.default_rng(0), t_eol=t,
                             scorer=S4.SampleScorer(Qs, nv, THR, fast=False))
    assert a.value == pytest.approx(b.value, rel=1e-9)
    assert np.array_equal(a.labels, b.labels)


def test_numpy_path_available_without_numba(Q, n_vec):
    """numba가 없는 환경에서도 fast=False 경로로 그대로 돌아간다."""
    assert S4.SampleScorer(Q, n_vec, THR, fast=False).pack([1, 3, 5]) > 0


# ------------------------------------- 2절 assemble_expected (명세 3-1, 5절)

def test_assignment_constraints(Q, n_vec):
    """명세 5절 '배정 제약': 팩마다 정확히 n셀, 팩 수 P, 미사용 N - P·n, 중복 없음."""
    for pack_size, n_unused in ((4, 0), (5, 2), (8, 4)):
        r = S4.assemble_expected(Q, n_vec, pack_size, CFG, np.random.default_rng(0),
                                 t_eol=teol_of(Q))
        P.check_labels(r.labels, pack_size, n_cells=12)
        assert (r.labels == P.UNUSED).sum() == n_unused
        assert r.pack_values.size == 12 // pack_size
        packed = r.labels[r.labels != P.UNUSED]
        assert packed.size == len(set(np.flatnonzero(r.labels != P.UNUSED).tolist()))


def test_value_matches_its_own_labels(Q, n_vec):
    """반환된 ev는 반환된 assign을 다시 채점한 값과 같아야 한다."""
    r = S4.assemble_expected(Q, n_vec, 5, CFG, np.random.default_rng(1), t_eol=teol_of(Q))
    assert r.value == pytest.approx(S4.SampleScorer(Q, n_vec, THR).labels(r.labels), rel=1e-9)


def test_never_worse_than_any_start(Q, n_vec):
    """명세 5절 '시작점보다 나빠지지 않음': 모든 시작점의 E[V] 이상."""
    sc = S4.SampleScorer(Q, n_vec, THR)
    extra = SR.random_start(12, 4, np.random.default_rng(99))
    r = S4.assemble_expected(Q, n_vec, 4, CFG, np.random.default_rng(3),
                             extra_starts=(extra,), t_eol=teol_of(Q))
    assert r.value >= sc.labels(extra) - 1e-9                       # extra_starts보다도
    assert r.value >= sc.labels(SR.sorted_start(S4.median_teol(teol_of(Q)), 4, 12)) - 1e-9
    for row in r.info:                                              # 시작점별 도착값 전부
        assert r.value >= row["value"] - 1e-9


def test_under_upper_bound(Q, n_vec):
    """기대가치는 pack.upper_bound와 같은 꼴의 상한을 넘을 수 없다."""
    r = S4.assemble_expected(Q, n_vec, 4, CFG, np.random.default_rng(2), t_eol=teol_of(Q))
    assert r.value <= S4.SampleScorer(Q, n_vec, THR).upper_bound(np.arange(12), 4) + 1e-6


def test_reproducible_with_same_rng(Q, n_vec):
    """명세 5절 '재현성': 같은 rng면 같은 결과."""
    t = teol_of(Q)
    a = S4.assemble_expected(Q, n_vec, 4, CFG, np.random.default_rng(7), t_eol=t)
    b = S4.assemble_expected(Q, n_vec, 4, CFG, np.random.default_rng(7), t_eol=t)
    assert np.array_equal(a.labels, b.labels)
    assert a.value == pytest.approx(b.value, rel=1e-12)


def test_extra_start_order_does_not_matter(Q, n_vec):
    """명세 5절 '시작점 순서를 바꿔도 같은 결과'. 이름을 주면 자리와 무관하다."""
    t = teol_of(Q)
    x = ("warm", SR.random_start(12, 4, np.random.default_rng(1)))
    y = ("prev", SR.random_start(12, 4, np.random.default_rng(2)))
    a = S4.assemble_expected(Q, n_vec, 4, CFG, np.random.default_rng(0),
                             extra_starts=(x, y), t_eol=t)
    b = S4.assemble_expected(Q, n_vec, 4, CFG, np.random.default_rng(0),
                             extra_starts=(y, x), t_eol=t)
    assert a.value == pytest.approx(b.value, rel=1e-12)


def test_does_not_fix_its_own_seed(Q, n_vec):
    """명세 6절 '하지 말 것': 함수 안에서 시드를 고정하지 않는다."""
    t = teol_of(Q)
    a = S4.assemble_expected(Q, n_vec, 5, CFG, np.random.default_rng(11), t_eol=t)
    b = S4.assemble_expected(Q, n_vec, 5, CFG, np.random.default_rng(12), t_eol=t)
    assert a.search.seed != b.search.seed


def test_unused_cells_change_nothing(C, n_vec):
    """명세 5절 '미사용 셀': 미사용 셀 곡선을 바꿔도 V가 변하지 않는다."""
    Qs = make_samples(C)
    labels = SR.sorted_start(S4.median_teol(teol_of(Qs)), 5, 12)    # 2팩 + 2미사용
    idle = P.unused_cells(labels)
    assert idle.size == 2
    before = S4.SampleScorer(Qs, n_vec, THR).labels(labels)
    Q2 = Qs.copy()
    Q2[idle] = 0.01
    assert S4.SampleScorer(Q2, n_vec, THR).labels(labels) == pytest.approx(before, rel=1e-9)


def test_rejects_bad_extra_start(Q, n_vec):
    with pytest.raises(ValueError, match="extra_starts"):
        S4.assemble_expected(Q, n_vec, 4, CFG, np.random.default_rng(0),
                             extra_starts=(np.zeros(5, int),), t_eol=teol_of(Q))


# ------------------------------- 샘플 = 정답 (명세 5절 1행, 10행 '40N 종단')

@pytest.mark.parametrize("budget,pack_size", [(0, 4), (40, 4)])
def test_samples_equal_truth_matches_oracle(budget, pack_size):
    """샘플을 모두 C_full로 채우면 E[V(A*)] = 같은 n_vec의 Oracle V.

    budget=40은 명세 5절 마지막 행 '40N 종단'이다. 탐색 무작위성이 있으므로
    배정까지 같을 것은 요구하지 않고, 두 값이 서로의 배정을 채점한 값과
    맞물리는지, 그리고 값 차이가 탐색 오차 범위인지 본다.
    """
    Cs = make_c_full(T=60, seed=1)
    nv = np.full(12, budget, dtype=int)
    Qs = make_samples(Cs, n_s=5, noise=0)               # 모든 시나리오 = 참 곡선
    t = teol_of(Qs)

    exp = S4.assemble_expected(Qs, nv, pack_size, CFG, np.random.default_rng(0), t_eol=t)
    orc = S4.assemble_oracle(Cs.astype(float), nv, pack_size, CFG, np.random.default_rng(0))

    # 시나리오가 전부 참 곡선이면 E[V(A)] = V(A). 이게 '샘플 = 정답'의 알맹이다
    truth = P.labels_value(Cs.astype(float), exp.labels, nv, THR)
    assert exp.value == pytest.approx(truth, rel=1e-5)
    # 두 탐색이 같은 최적값에 닿았는지 (탐색 무작위성 범위)
    assert exp.value == pytest.approx(orc.value, rel=0.02)


# --------------------------- 3절 assemble_per_sample (명세 3-2, r_s >= 0)

def test_per_sample_shapes_and_regret(Q, n_vec):
    """명세 5절 'r_s >= 0': A*가 시작점이므로 모든 s에서 V_s(A^(s)) >= V_s(A*)."""
    t = teol_of(Q)
    exp = S4.assemble_expected(Q, n_vec, 4, CFG, np.random.default_rng(0), t_eol=t)
    ps = S4.assemble_per_sample(Q, n_vec, 4, exp.labels, CFG, np.random.default_rng(0), t_eol=t)

    assert ps.labels.shape == (6, 12)
    assert ps.v_best.shape == ps.v_star.shape == (6,)
    assert np.all(ps.regret >= -1e-9)                               # r_s >= 0
    assert ps.mean_value >= exp.value - 1e-6                        # 완전정보 상한
    for s in range(6):
        P.check_labels(ps.labels[s], 4, n_cells=12)


def test_per_sample_values_are_per_scenario(Q, n_vec):
    """v_best[s]와 v_star[s]는 s번째 시나리오로 채점한 값이어야 한다."""
    t = teol_of(Q)
    exp = S4.assemble_expected(Q, n_vec, 4, CFG, np.random.default_rng(0), t_eol=t)
    ps = S4.assemble_per_sample(Q, n_vec, 4, exp.labels, CFG, np.random.default_rng(0), t_eol=t)
    sc = S4.SampleScorer(Q, n_vec, THR)
    for s in range(6):
        one = sc.for_scenario(s)
        assert ps.v_best[s] == pytest.approx(one.labels(ps.labels[s]), rel=1e-5)
        assert ps.v_star[s] == pytest.approx(one.labels(exp.labels), rel=1e-5)


def test_per_sample_does_not_substitute_a_star(Q, n_vec):
    """명세 6절 '하지 말 것': A^(s)를 A*로 바꿔치기하지 않는다.

    개선을 찾은 시나리오에서는 A^(s)가 A*와 달라야 한다(바꿔치기하면 r_s가 0이 된다).
    """
    t = teol_of(Q)
    exp = S4.assemble_expected(Q, n_vec, 4, CFG, np.random.default_rng(0), t_eol=t)
    ps = S4.assemble_per_sample(Q, n_vec, 4, exp.labels, CFG, np.random.default_rng(0), t_eol=t)
    improved = ps.regret > 1e-9
    for s in np.flatnonzero(improved):
        assert not np.array_equal(ps.labels[s], exp.labels)


def test_per_sample_reports_a_star_share(Q, n_vec):
    """명세 3-2: 'A* 시작점이 최고였고 개선을 못 찾은 비율'을 info에 담는다."""
    t = teol_of(Q)
    exp = S4.assemble_expected(Q, n_vec, 4, CFG, np.random.default_rng(0), t_eol=t)
    ps = S4.assemble_per_sample(Q, n_vec, 4, exp.labels, CFG, np.random.default_rng(0), t_eol=t)
    assert 0.0 <= ps.info["astar_unimproved_frac"] <= ps.info["astar_best_frac"] <= 1.0
    assert ps.info["n_random_starts"] == 2                          # 명세 3-2는 무작위 2개


def test_per_sample_independent_of_worker_count(Q, n_vec):
    """코어 수를 바꿔도 결과가 같아야 한다(씨앗을 시나리오별로 미리 뽑으므로)."""
    t = teol_of(Q)
    exp = S4.assemble_expected(Q, n_vec, 4, CFG, np.random.default_rng(0), t_eol=t)
    a = S4.assemble_per_sample(Q, n_vec, 4, exp.labels, CFG, np.random.default_rng(3),
                               t_eol=t, workers=1)
    b = S4.assemble_per_sample(Q, n_vec, 4, exp.labels, CFG, np.random.default_rng(3),
                               t_eol=t, workers=2)
    assert np.array_equal(a.labels, b.labels)
    assert np.allclose(a.v_best, b.v_best) and np.allclose(a.v_star, b.v_star)


def test_per_sample_checks_a_star_length(Q, n_vec):
    with pytest.raises(ValueError, match="A_star"):
        S4.assemble_per_sample(Q, n_vec, 4, np.zeros(5, int), CFG, np.random.default_rng(0))


# --------------------------- 4절 assemble_oracle (명세 3-3, R_assign >= 0)

def test_oracle_matches_stage1_scoring(C, n_vec):
    """Oracle은 Stage 1 채점(pack.labels_value)과 같은 값이어야 한다."""
    Cf = C.astype(float)
    orc = S4.assemble_oracle(Cf, n_vec, 4, CFG, np.random.default_rng(0))
    assert orc.value == pytest.approx(P.labels_value(Cf, orc.labels, n_vec, THR), rel=1e-9)
    assert orc.value <= orc.upper_bound + 1e-6
    P.check_labels(orc.labels, 4, n_cells=12)


def test_fixture_is_not_a_trivial_problem(C, n_vec):
    """가짜 데이터가 자명해지지 않았는지 지키는 테스트.

    시작 용량을 흩뿌리지 않으면 상한이 딱 맞아떨어져서 어떤 배정이든 최적이 되고,
    위 테스트들이 통과하면서도 탐색을 전혀 시험하지 못한다. 상한이 느슨한지 본다.
    """
    orc = S4.assemble_oracle(C.astype(float), n_vec, 4, CFG, np.random.default_rng(0))
    assert orc.value < orc.upper_bound * (1 - 1e-6)


def test_r_assign_non_negative(C, n_vec):
    """명세 5절 'R_assign >= 0': 평가 배정을 extra_starts에 넣으면 V_O(n) >= 그 값."""
    Cf = C.astype(float)
    Qs = make_samples(C, seed=5)
    exp = S4.assemble_expected(Qs, n_vec, 4, CFG, np.random.default_rng(0), t_eol=teol_of(Qs))
    v_method = P.labels_value(Cf, exp.labels, n_vec, THR)
    orc = S4.assemble_oracle(Cf, n_vec, 4, CFG, np.random.default_rng(0),
                             extra_starts=(exp.labels,))
    assert orc.value >= v_method - 1e-9

    # 무작위 배정을 넣어도 마찬가지여야 한다
    rand = SR.random_start(12, 4, np.random.default_rng(42))
    orc2 = S4.assemble_oracle(Cf, n_vec, 4, CFG, np.random.default_rng(0),
                              extra_starts=(rand,))
    assert orc2.value >= P.labels_value(Cf, rand, n_vec, THR) - 1e-9


def test_oracle_keeps_candidate_assignments(C, n_vec):
    """명세 3-3: 나온 후보 배정을 모두 돌려준다(Stage 7이 나중에 모아 쓴다)."""
    orc = S4.assemble_oracle(C.astype(float), n_vec, 4, CFG, np.random.default_rng(0))
    assert orc.candidates.shape == (len(orc.search.starts), 12)
    assert orc.candidate_values.max() == pytest.approx(orc.value, rel=1e-12)


def test_result_between_oracle_and_random(C, n_vec):
    """명세 6절 점검: 결과가 Oracle과 무작위 배정 사이에 있는지(오류 탐지용)."""
    Cf = C.astype(float)
    Qs = make_samples(C, seed=7)
    exp = S4.assemble_expected(Qs, n_vec, 4, CFG, np.random.default_rng(0), t_eol=teol_of(Qs))
    v_method = P.labels_value(Cf, exp.labels, n_vec, THR)
    orc = S4.assemble_oracle(Cf, n_vec, 4, CFG, np.random.default_rng(0),
                             extra_starts=(exp.labels,))
    rng = np.random.default_rng(0)
    v_rand = np.mean([P.labels_value(Cf, SR.random_start(12, 4, rng), n_vec, THR)
                      for _ in range(30)])
    assert v_rand <= v_method <= orc.value + 1e-9


# ----------------------- 증분 평가 = 전체 채점 (명세 5절, search.py와의 조합)

def test_incremental_delta_matches_full_rescore(Q, n_vec):
    """교환 후보 1,000개에서 증분 평가와 전체 채점이 일치해야 한다.

    search.py의 _State는 교환이 건드린 팩만 다시 채점한다. 그 증분값이 배정 전체를
    처음부터 다시 채점한 값과 맞는지, 내 목적함수와 조합한 상태에서 확인한다.
    """
    sc = S4.SampleScorer(Q, n_vec, THR)
    labels = SR.sorted_start(S4.median_teol(teol_of(Q)), 4, 12)
    st = SR._State(labels, sc.objective_for(), 4)
    rng = np.random.default_rng(0)
    checked = 0
    for _ in range(1000):
        a, b = (int(x) for x in rng.integers(0, 12, 2))
        d = st.delta(a, b)
        if d is None:
            continue
        swapped = st.labels.copy()
        swapped[a], swapped[b] = swapped[b], swapped[a]
        assert st.total + d[0] == pytest.approx(sc.labels(swapped), rel=1e-9)
        checked += 1
    assert checked > 500


# ---------------------------------------------------------- 5절 저장

def test_save_result_writes_everything(Q, n_vec, tmp_path):
    r = S4.assemble_expected(Q, n_vec, 4, CFG, np.random.default_rng(0), t_eol=teol_of(Q))
    S4.save_result(tmp_path, "expected", r.labels, r.value, r.search,
                   {"censored_pack_frac": r.censored_pack_frac})
    for f in ("expected_assignment.npy", "expected_value.npy",
              "expected_search_log.csv", "expected_meta.json"):
        assert (tmp_path / f).exists()
    assert np.array_equal(np.load(tmp_path / "expected_assignment.npy"), r.labels)
    assert float(np.load(tmp_path / "expected_value.npy")) == pytest.approx(r.value)


def test_save_result_handles_per_sample_shape(Q, n_vec, tmp_path):
    t = teol_of(Q)
    exp = S4.assemble_expected(Q, n_vec, 4, CFG, np.random.default_rng(0), t_eol=t)
    ps = S4.assemble_per_sample(Q, n_vec, 4, exp.labels, CFG, np.random.default_rng(0), t_eol=t)
    S4.save_result(tmp_path, "per_sample", ps.labels, ps.v_best, None, ps.info)
    assert np.load(tmp_path / "per_sample_assignment.npy").shape == (6, 12)


# ---------------------------------------------------------- 입력 검사

def test_rejects_wrong_shape():
    with pytest.raises(ValueError, match="3차원|shape"):
        S4.SampleScorer(np.zeros((5, 10)), 0, THR)


def test_rejects_budget_longer_than_data(Q):
    with pytest.raises(ValueError, match="열을 다 써"):
        S4.SampleScorer(Q, 200, THR)


def test_rejects_empty_pack(Q, n_vec):
    with pytest.raises(ValueError, match="하나 이상"):
        S4.SampleScorer(Q, n_vec, THR).per_sample([])
