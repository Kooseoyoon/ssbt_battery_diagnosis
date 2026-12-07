"""Stage 4 — 팩 조립 최적화 (작업 명세 11/18)

하는 일: 예측 샘플을 보고 재고 86셀을 팩으로 나누는 함수 세 개. Stage 1에서 만든
search.py는 '진짜 미래 곡선 하나'를 목적함수로 썼는데, Stage 4는 같은 탐색에
'가능한 미래 200개의 평균'을 넣는다.

    assemble_expected     샘플 200개 평균 팩 성능이 가장 큰 배정 A*
    assemble_per_sample   샘플 s마다 그 미래에서 가장 좋은 배정 A^(s)
    assemble_oracle       진짜 미래(C_full)로 찾은 기준선

팩 규칙(m_k = 팩 안의 최소 용량, K = m_k < thr가 처음 성립하는 k, V = 5·Σ_{k<K} m_k),
인덱스 규칙(j0_i = n_i/5), 미사용 셀(-1) 처리, 탐색 설정은 모두 Stage 1 것을 그대로
쓴다. 이 파일에서 새로 만드는 것은 '시나리오 평균'을 내는 채점기와, 그것을 기존
탐색에 꽂아 주는 함수 세 개다.

이 파일의 구성
    1절  SampleScorer          시나리오 묶음에서 팩 가치를 재는 채점기
    2절  assemble_expected     기대가치 최대 배정 A*      <- 실제 조립 결정
    3절  assemble_per_sample   시나리오별 최적 배정 A^(s) <- DFF, 추정 regret
    4절  assemble_oracle       참 곡선 기준선             <- regret 계산
    5절  save_result           산출물 저장
    6절  main                  CLI (--timing 으로 명세 4절 실측표)

명세에서 지킨 것 중 놓치기 쉬운 것들
    - 결정 14: 함수는 rng를 인자로 받고, 안에서 시드를 고정하지 않는다
    - 3-2: A*를 A^(s) 탐색의 시작점으로 넣는다. 그래야 r_s = V_s(A^(s)) - V_s(A*) >= 0
    - 3-3: extra_starts에 평가 방법의 배정을 넣는다. 그래야 R_assign >= 0
    - 동점 교환은 채택하지 않는다(search.py의 tol이 처리)
    - C_full은 Oracle과 채점에만 쓰고 expected/per_sample에는 넣지 않는다

검열 처리 규칙
    명세 2절은 샘플에 NaN이 없다고 했지만, 390열 안에서 thr 아래로 안 내려가는
    궤적은 있다(t_eol NaN). 그때는 해당 팩 구성원의 공통 가용 구간까지만 합산한다.
    이는 관측창 내 가치이며, 검열된 팩의 전체 잔여 수명 가치나 순위를 보장하지 않는다.
    최종 배정의 censored_pack_frac과 탐색 중 후보의 검열 비율을 따로 기록한다.
    다른 팩이나 미사용 셀의 진단량은 해당 팩의 가용 구간에 영향을 주지 않는다.
"""
from __future__ import annotations

import argparse
import hashlib
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from common import search as S
from common.pack import (CYCLES_PER_MEASUREMENT, PackScorer, future_measurement_idx,
                         packs_from_labels)

EOL_THRESHOLD = 1.44        # Ah. 공칭 2.4Ah의 60%, 명세 2절과 같은 값

__all__ = ["EOL_THRESHOLD", "SampleScorer", "ExpectedResult", "PerSampleResult",
           "OracleResult", "assemble_expected", "assemble_per_sample",
           "assemble_oracle", "save_result", "median_teol"]

# numba가 있으면 안쪽 루프를 그쪽으로 넘긴다. 없어도 numpy 경로로 똑같이 돌아간다
# (requirements.txt에 numba를 넣으면 빠른 경로가 켜진다).
try:
    from numba import njit
    _HAVE_NUMBA = True
except ImportError:                                     # pragma: no cover
    _HAVE_NUMBA = False


if _HAVE_NUMBA:
    # cache=True: 컴파일 결과를 디스크에 남긴다. assemble_per_sample이 프로세스를
    # 여러 개 띄우는데, 캐시가 없으면 워커마다 처음 호출에서 다시 컴파일한다.
    # 모듈이 파일이 아닌 환경(노트북 셀에 붙여넣기)에서는 numba가 경고만 내고
    # 캐시 없이 돌아가므로 그냥 둬도 안전하다.
    @njit(cache=True, nogil=True)
    def _per_sample_kernel(A, cells, death, lengths, out):
        """팩 하나의 시나리오별 가치를 채운다. numpy 경로와 같은 답 (명세 4절 권장 3).

        시나리오마다 K = 팩 안에서 가장 작은 death, 그 다음 k < K 구간만 더한다.
        thr 미만을 만나면 바로 멈추는 루프라, numpy판이 (n, S, w) 배열을 매번 새로
        만드는 고정비를 피한다. 시나리오가 1개일 때 특히 빠르다.
        """
        n, n_s, cens = cells.shape[0], A.shape[1], 0
        for s in range(n_s):
            K = death[cells[0], s]
            end = lengths[cells[0]]
            for t in range(1, n):
                d = death[cells[t], s]
                if d < K:
                    K = d
                if lengths[cells[t]] < end:
                    end = lengths[cells[t]]
            if K == end:
                cens += 1
            acc = 0.0
            for k in range(K):
                m = A[cells[0], s, k]
                for t in range(1, n):
                    v = A[cells[t], s, k]
                    if v < m:
                        m = v
                acc += m
            out[s] = CYCLES_PER_MEASUREMENT * acc
        return cens


# =============================================================== 1절 채점기

def _n_vector(n_vec, n_cells):
    """진단량 소수점을 암묵적으로 버리지 않고 셀별 정수 배열로 정규화한다."""
    try:
        values = np.broadcast_to(np.atleast_1d(np.asarray(n_vec)), (n_cells,))
    except ValueError as exc:
        raise ValueError(f"n_vec must be scalar or shape ({n_cells},)") from exc
    starts = np.array([future_measurement_idx(v) for v in values], dtype=int)
    return starts * CYCLES_PER_MEASUREMENT, starts


def _q_digest(Q):
    q = np.ascontiguousarray(Q, dtype=np.float32)
    if q.ndim != 3 or any(size == 0 for size in q.shape):
        raise ValueError(f"Q must have non-empty shape (N, S, T), got {q.shape}")
    if not np.isfinite(q).all():
        raise ValueError("Q contains NaN/Inf; repair samples instead of treating them as retirement")
    digest = hashlib.blake2b(digest_size=16)
    digest.update(str(q.shape).encode("ascii"))
    digest.update(memoryview(q).cast("B"))
    return q, digest.digest()


def _stage4_config(cfg):
    """Stage 1 기본값을 보존하면서 Stage 4에서는 SA 사용을 금지한다."""
    if cfg is None:
        cfg = replace(S.SearchConfig(), sa_enabled=False)
    if cfg.sa_enabled:
        raise ValueError("Stage 4 requires sa_enabled=False; pass the agreed search.yaml config")
    if int(cfg.n_random_starts) != cfg.n_random_starts or cfg.n_random_starts < 0:
        raise ValueError("n_random_starts must be a non-negative integer")
    if int(cfg.max_sweeps) != cfg.max_sweeps or cfg.max_sweeps < 1:
        raise ValueError("max_sweeps must be a positive integer")
    if not np.isfinite(cfg.tol) or cfg.tol < 0:
        raise ValueError("tol must be finite and non-negative")
    return cfg


def _get_scorer(Q, n_vec, thr, scorer):
    if scorer is None:
        return SampleScorer(Q, n_vec, thr)
    scorer.validate_inputs(Q, n_vec, thr)
    return scorer


class SampleScorer:
    """예측 시나리오 묶음에서 팩 가치를 재는 채점기. PackScorer의 시나리오 버전.

    들어오는 것
        Q      (N, S, T) 셀 i, 시나리오 s의 용량 궤적. 열 j = 사이클 1 + 5j
        n_vec  셀별 누적 진단량. 셀 i의 팩 생애는 열 j0_i = n_i/5에서 시작
        thr    팩 은퇴 기준 용량
        fast   numba 커널 사용 여부. 기본은 numba가 있으면 켜짐

    행마다 j0_i를 적용하고 최장 잔여 길이까지 저장한다. 짧은 행은 +inf로 패딩하되
    lengths에 실제 길이를 보존하여 팩 구성원만으로 평가 기간을 정한다.

    그 위에 창을 한 번 더 줄인다. 팩 수명 K는 '팩에서 가장 먼저 죽는 셀'이 정한다
    (최소값이 thr 미만 <-> 셀 하나라도 thr 미만). 그래서 셀별 사망 열을 미리 구해
    두면 K를 비교 없이 바로 얻고, 채점 창을 390열이 아니라 K의 최대치까지만 쓴다.
    """

    __slots__ = ("A", "death", "thr", "width", "n_cells", "n_samples",
                 "lengths", "n_vec", "_input_digest", "fast", "_calls", "_censored")

    def __init__(self, Q, n_vec, thr=EOL_THRESHOLD, fast=None):
        Q, digest = _q_digest(Q)
        if not np.isfinite(thr):
            raise ValueError("thr must be finite")
        n_cells = Q.shape[0]

        # 셀마다 팩 생애 시작 열 j0 = n_i/5 만큼 왼쪽으로 당긴다 (n_vec는 스칼라도 됨)
        nv, starts = _n_vector(n_vec, n_cells)
        lengths = Q.shape[2] - starts
        if (lengths < 1).any():
            raise ValueError("진단이 Q의 열을 다 써 버렸다. n_vec를 확인")
        width = int(lengths.max())
        A = np.full((n_cells, Q.shape[1], width), np.inf, dtype=np.float32)
        for i, s0 in enumerate(starts):
            A[i, :, :lengths[i]] = Q[i, :, s0:]

        # death[i,s] = 첫 thr 미만 열. 미도달이면 그 셀의 가용 길이 lengths[i].
        below = A < float(thr)
        self.death = np.where(below.any(axis=2), below.argmax(axis=2), lengths[:, None]).astype(np.int32)

        self.A, self.thr, self.width = np.ascontiguousarray(A), float(thr), width
        self.n_cells, self.n_samples = n_cells, Q.shape[1]
        self.lengths, self.n_vec = lengths.copy(), nv.copy()
        self._input_digest = digest
        self.fast = _HAVE_NUMBA if fast is None else bool(fast)
        if self.fast and not _HAVE_NUMBA:
            raise ValueError("fast=True requires numba; use fast=False or install numba")
        self._calls = 0
        self._censored = 0

    def validate_inputs(self, Q, n_vec, thr):
        """다음 라운드에서 낡은 채점기를 재사용하면 조용히 계산하지 않고 중단한다."""
        nv, _ = _n_vector(n_vec, self.n_cells)
        if not np.array_equal(nv, self.n_vec) or float(thr) != self.thr:
            raise ValueError("scorer does not match n_vec/thr; rebuild it for the current round")
        _, digest = _q_digest(Q)
        if self._input_digest is None or digest != self._input_digest:
            raise ValueError("scorer does not match Q; rebuild it for the current samples")

    def censored_fraction(self, labels):
        """탐색 이력과 무관한 최종 배정의 (팩, 시나리오) 검열 비율."""
        packs = packs_from_labels(labels)
        if not packs:
            return 0.0
        return float(np.mean([self.death[p].min(axis=0) == self.lengths[p].min()
                              for p in packs]))

    # --- 조회용

    @property
    def calls(self) -> int:
        """팩 채점을 몇 번 했는지."""
        return self._calls

    @property
    def censored_packs(self) -> int:
        """채점한 (팩, 시나리오) 중 끝까지 thr에 못 내려간 횟수."""
        return self._censored

    def reset_counters(self) -> None:
        """채점 횟수와 검열 횟수를 0으로. 채점기를 여러 호출에 재사용할 때 쓴다."""
        self._calls = self._censored = 0

    # --- 핵심

    def per_sample(self, cells) -> np.ndarray:
        """팩 하나의 시나리오별 가치 (S,). 평균을 내기 전 값."""
        cells = np.asarray(cells, dtype=np.int64).ravel()
        if cells.size == 0:
            raise ValueError("팩에는 셀이 하나 이상 있어야 한다")
        self._calls += 1

        if self.fast:                                  # numba 경로 (답은 아래 numpy판과 같다)
            out = np.empty(self.n_samples, dtype=np.float64)
            self._censored += int(_per_sample_kernel(
                self.A, cells, self.death, self.lengths, out))
            return out

        K = self.death[cells].min(axis=0)              # (S,) 시나리오별 팩 수명
        self._censored += int((K == self.lengths[cells].min()).sum())
        w = int(K.max())
        if w == 0:                                     # 모든 시나리오에서 첫 열부터 미만
            return np.zeros(self.n_samples, dtype=np.float64)

        m = self.A[cells, :, :w].min(axis=0)           # (S, w) 열 방향 최소 = m_k
        acc = np.cumsum(m, axis=1, dtype=np.float64)   # 누적합에서 K-1 칸을 꺼내면 Σ_{k<K} m_k
        idx = np.clip(K - 1, 0, w - 1)
        tot = np.where(K > 0, acc[np.arange(self.n_samples), idx], 0.0)
        return CYCLES_PER_MEASUREMENT * tot

    def pack(self, cells) -> float:
        """팩 하나의 기대 가치. search.py에 넘기는 목적함수가 이것이다."""
        return float(self.per_sample(cells).mean())

    def eol(self, cells) -> np.ndarray:
        """팩 하나의 시나리오별 수명 K (S,). 측정점 개수 단위."""
        cells = np.asarray(cells, dtype=int).ravel()
        return self.death[cells].min(axis=0).copy()

    def single(self, i) -> float:
        """셀 하나만으로 만든 팩의 기대 가치."""
        return self.pack([i])

    def labels(self, labels) -> float:
        """배정(label 배열) 전체의 기대 가치."""
        return float(sum(self.pack(p) for p in packs_from_labels(labels)))

    def labels_per_sample(self, labels) -> np.ndarray:
        """배정 전체의 시나리오별 가치 (S,). V_s(A)를 한 번에 얻는다."""
        packs = packs_from_labels(labels)
        return np.sum([self.per_sample(p) for p in packs], axis=0)

    def objective_for(self, cells=None, max_cache=300_000):
        """search.py가 쓸 목적함수를 만든다.

        탐색은 label 배열의 '위치'를 넘기므로, 재고가 Q의 부분집합일 때는 그 위치를
        다시 행 번호로 바꿔 줘야 한다. 같은 팩 구성은 한 번만 채점한다(교환 탐색은
        같은 팩을 계속 다시 묻는다).
        """
        rows = None if cells is None else np.asarray(cells, dtype=int).ravel()
        memo = {}

        def objective(pos):
            pos = np.asarray(pos, dtype=int)
            key = tuple(sorted((pos if rows is None else rows[pos]).tolist()))
            v = memo.get(key)
            if v is None:
                if len(memo) >= max_cache:
                    memo.clear()
                v = memo[key] = self.pack(list(key))
            return v

        objective.cache = memo
        return objective

    def for_scenario(self, s) -> "SampleScorer":
        """시나리오 하나만 떼어낸 채점기. assemble_per_sample이 쓴다."""
        return _scorer_from_arrays(np.ascontiguousarray(self.A[:, s:s + 1, :]),
                                   np.ascontiguousarray(self.death[:, s:s + 1]),
                                   self.thr, self.width, self.fast, self.lengths, self.n_vec)

    def upper_bound(self, cells, pack_size) -> float:
        """pack.upper_bound와 같은 상한. 셀 단독 가치를 정렬해 묶음별 최솟값을 더한다."""
        cells = np.asarray(cells, dtype=int).ravel()
        n_packs = cells.size // pack_size
        if n_packs == 0:
            return 0.0
        v = np.sort([self.single(i) for i in cells])[::-1]
        return float(v[:n_packs * pack_size].reshape(n_packs, pack_size)[:, -1].sum())


def _scorer_from_arrays(A, death, thr, width, fast, lengths=None, n_vec=None) -> SampleScorer:
    """이미 정렬된 배열로 채점기를 조립한다. __init__을 다시 돌리지 않으려고."""
    sc = SampleScorer.__new__(SampleScorer)
    sc.A, sc.death, sc.thr, sc.width = A, death, thr, width
    sc.n_cells, sc.n_samples = A.shape[0], A.shape[1]
    sc.lengths = (np.full(sc.n_cells, width, dtype=int) if lengths is None
                  else np.asarray(lengths, dtype=int).copy())
    sc.n_vec = (np.zeros(sc.n_cells, dtype=int) if n_vec is None
                else np.asarray(n_vec, dtype=int).copy())
    sc._input_digest = None   # 내부 시나리오 뷰: 다른 assemble 호출의 캐시로 재사용 금지
    sc.fast = fast
    sc._calls = sc._censored = 0
    return sc


# ----------------------------------------------------------- 시작점 보조

def median_teol(t_eol) -> np.ndarray:
    """셀별 예측 수명 중앙값. 명세 3-1 ①의 정렬 점수.

    t_eol: (N, S). 범위 안에서 thr에 못 내려간 궤적은 NaN으로 들어오는데, 명세대로
    무한대로 보고 중앙값을 낸다('오래 산다'는 뜻이므로 내림차순에서 맨 위).
    """
    t = np.asarray(t_eol, dtype=float)
    return np.median(np.where(np.isnan(t), np.inf, t), axis=1)


def _teol_from_scorer(sc, n_vec) -> np.ndarray:
    """t_eol을 안 받았을 때 채점기의 사망 열에서 되만든다. 사이클 = 1 + 5(j0 + k)."""
    nv = np.broadcast_to(np.atleast_1d(np.asarray(n_vec)), (sc.n_cells,))
    j0 = np.array([future_measurement_idx(nv[i]) for i in range(sc.n_cells)])[:, None]
    out = (1 + CYCLES_PER_MEASUREMENT * (j0 + sc.death)).astype(float)
    out[sc.death == sc.lengths[:, None]] = np.inf
    return out


def _named_extras(extra_starts, n_cells, prefix="extra"):
    """extra_starts를 (이름, labels) 목록으로. 이름은 난수 스트림을 고르는 키다.

    원소는 labels 배열이거나 (이름, labels) 쌍이다. 이름을 직접 주면 목록에서의
    자리를 바꿔도 같은 난수 스트림을 받는다. 이름이 없으면 정규화한 배정의
    내용에서 이름을 만들어 순서가 난수에 영향을 주지 않게 한다.

    이 시작점들을 맨 앞에 둔다. 교환 탐색은 시작점의 값보다 나빠지지 않고 best_of는
    최고 점수의 동점은 셀 구성의 정규 순서로 고른다. 시작점 이상인 목적값이 보장된다
    (명세 3-3의 R_assign >= 0, 5절 '시작점보다 나빠지지 않음').
    """
    out = []
    for j, item in enumerate(extra_starts or ()):
        if isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str):
            name, labels = item
        else:
            name, labels = None, item
        labels = np.asarray(labels, dtype=int)
        if labels.shape != (n_cells,):
            raise ValueError(f"extra_starts[{j}] 길이 {labels.shape}가 셀 수 {n_cells}와 다르다")
        labels = S.canonical_labels(labels)
        if name is None:
            token = hashlib.blake2b(labels.astype("<i8").tobytes(), digest_size=8).hexdigest()
            name = f"{prefix}_{token}"
            if any(existing == name for existing, _ in out):
                continue
        out.append((name, labels.copy()))
    return out


# ====================================================== 2절 기대가치 최대 배정

@dataclass
class ExpectedResult:
    """assemble_expected의 결과. 명세 3-1의 (assign, ev, info)."""
    labels: np.ndarray                  # assign (N,) 셀별 팩 번호, 미사용은 -1
    value: float                        # ev = E[V(A*)]
    search: S.SearchResult = None        # info: 시작점별 E[V], 반복 수, 시간
    censored_pack_frac: float = 0.0
    pack_values: np.ndarray = None      # (P,) 팩별 기대 가치
    seconds: float = 0.0
    pack_calls: int = 0
    search_censored_eval_frac: float = 0.0

    @property
    def info(self) -> list:
        """시작점별 로그. search_log.csv로 그대로 나간다."""
        return self.search.log_rows()


def assemble_expected(Q, n_vec, pack_size, cfg=None, rng=None, extra_starts=(),
                      thr=EOL_THRESHOLD, t_eol=None, scorer=None) -> ExpectedResult:
    """E[V(A)] = (1/S) Σ_s V(A; Q[:, s, :], n_vec)를 최대화하는 배정 A*. 명세 3-1.

    Q            (N, S, T) 예측 샘플. 진짜 미래(C_full)를 넣지 말 것(명세 6절)
    n_vec        (N,) 셀별 누적 진단량
    pack_size    직렬 셀 수 n. P = floor(N/n)팩, 나머지 N - P·n은 미사용
    cfg          탐색 설정. 본 실행은 합의한 search.yaml을 전달한다. 생략 시 SA를 끈
                 기본 설정을 쓰며, SA가 켜진 설정은 오류로 거부한다.
    rng          결정 14 — 난수는 호출자가 준다. 이 안에서 시드를 고정하지 않는다
    extra_starts 추가 시작점 목록. Stage 5가 직전 라운드의 A*를 넣는 자리
    t_eol        (N, S) 정렬 시작점용 예측 수명. 생략하면 Q에서 되만든다
    scorer       이미 만들어 둔 SampleScorer 재사용
    """
    t0 = time.perf_counter()
    cfg = _stage4_config(cfg)
    rng = rng if rng is not None else np.random.default_rng()
    # 시작점 수와 무관한 base seed. warm/sorted의 탐색 경로를 고정한다.
    base_seed = int(rng.integers(0, 2**31 - 1))
    sc = _get_scorer(Q, n_vec, thr, scorer)
    sc.reset_counters()                                 # 재사용된 채점기의 묶은 수치가 섞이지 않게
    n_cells = sc.n_cells

    # 시작점: ① extra_starts ② 예측 수명 중앙값 정렬 ③ 무작위 (명세 3-1)
    # 이름이 난수 스트림을 고르는 키라서 서로 달라야 한다
    lifetimes = np.asarray(t_eol if t_eol is not None else _teol_from_scorer(sc, n_vec))
    if lifetimes.shape != (sc.n_cells, sc.n_samples):
        raise ValueError(f"t_eol must have shape {(sc.n_cells, sc.n_samples)}")
    scores = median_teol(lifetimes)
    starts = _named_extras(extra_starts, n_cells)
    starts.append(("sorted_teol", S.sorted_start(scores, pack_size, n_cells)))
    for j in range(cfg.n_random_starts):
        initial_rng = S.start_stream(base_seed, f"initial_random{j:02d}", 0)
        starts.append((f"random{j:02d}", S.random_start(n_cells, pack_size, initial_rng)))

    # 탐색은 Stage 1 코드 그대로. 목적함수만 시나리오 평균으로 바꿔 넣는다
    res = S.best_of(starts, sc.objective_for(), pack_size, cfg, seed=base_seed)

    packs = packs_from_labels(res.labels)
    search_censored = sc.censored_packs / max(sc.calls * sc.n_samples, 1)
    final_censored = sc.censored_fraction(res.labels)
    final_values = np.array([sc.pack(p) for p in packs], dtype=float)
    return ExpectedResult(
        labels=res.labels.copy(),
        value=float(res.value),
        search=res,
        censored_pack_frac=final_censored,
        search_censored_eval_frac=search_censored,
        pack_values=final_values,
        seconds=time.perf_counter() - t0,
        pack_calls=sc.calls,
    )


# ==================================================== 3절 시나리오별 최적 배정

@dataclass
class PerSampleResult:
    """assemble_per_sample의 결과. 명세 3-2의 (assigns, v_best, v_star, info)."""
    labels: np.ndarray                  # assigns (S, N)
    v_best: np.ndarray                  # (S,) V_s(A^(s))
    v_star: np.ndarray                  # (S,) V_s(A*)
    info: dict = None
    seconds: float = 0.0
    astar_labels: np.ndarray = None     # (S, N) A*에서 출발한 교환 탐색의 도착 배정 (Stage 5 국소 DFF용)

    @property
    def regret(self) -> np.ndarray:
        """절대 손실(Ah·cycle). 상대 5% 중단 기준에는 relative_regret을 사용한다."""
        return self.v_best - self.v_star

    @property
    def relative_regret(self) -> np.ndarray:
        """(V_best - V_star) / V_best. 둘 다 0이면 손실 0으로 정의한다."""
        return np.divide(self.regret, self.v_best, out=np.zeros_like(self.v_best),
                         where=self.v_best != 0)

    @property
    def mean_value(self) -> float:
        """시나리오별로 탐색에서 찾은 최선의 가치 평균. 전역 최적 상한은 아니다."""
        return float(self.v_best.mean())


def _one_scenario(args):
    """시나리오 하나를 혼자 푸는 작업 단위. 프로세스로 흩뿌리려고 모듈 최상단에 둔다.

    시작점은 명세 3-2대로 ① 그 시나리오의 수명 순 정렬 ② A* ③ 무작위 n_random개.
    A*를 시작점에 넣는 것이 r_s >= 0을 만드는 장치라 빼면 안 된다.
    """
    A_s, death_s, lengths, thr, width, fast, teol_s, a_star, pack_size, cfg, seed, n_random = args
    sc = _scorer_from_arrays(A_s, death_s, thr, width, fast, lengths)
    n_cells = sc.n_cells

    starts = [("astar", np.asarray(a_star, dtype=int).copy()),
              ("sorted_s", S.sorted_start(teol_s, pack_size, n_cells))]
    for j in range(n_random):
        initial_rng = S.start_stream(seed, f"initial_random{j:02d}", 0)
        starts.append((f"random{j:02d}", S.random_start(n_cells, pack_size, initial_rng)))

    res = S.best_of(starts, sc.objective_for(), pack_size, cfg, seed=seed)
    astar_result = next(r for r in res.starts if r.kind == "astar")
    # 동점으로 공동 최고인 경우도 포함. 최종 동점 배정 선택 규칙과 분리한다.
    astar_won = astar_result.value == res.value
    unimproved = astar_won and (astar_result.accepted_pack + astar_result.accepted_unused) == 0
    return (res.labels.astype(np.int16), float(res.value),
            float(sc.labels(a_star)), astar_won, unimproved,
            sum(r.hit_max_sweeps for r in res.starts), len(res.starts),
            astar_result.labels.astype(np.int16))


def assemble_per_sample(Q, n_vec, pack_size, A_star, cfg=None, rng=None,
                        thr=EOL_THRESHOLD, t_eol=None, workers=1, n_random=2,
                        scorer=None, n_scenarios=None) -> PerSampleResult:
    """시나리오 s마다 그 미래에서 가장 좋은 배정 A^(s)를 따로 찾는다. 명세 3-2.

    A_star  assemble_expected이 낸 A*. 시작점으로 들어가고, V_s(A*)도 같이 낸다.
            A^(s)를 A*로 바꿔치기하지 않는다(명세 6절 '하지 말 것') — 탐색 결과 그대로.
    workers 시나리오끼리 독립이라 코어 수만큼 그대로 갈라진다
    n_random 시나리오별 무작위 시작점 수. 명세 3-2는 2개
    """
    t0 = time.perf_counter()
    cfg = _stage4_config(cfg)
    rng = rng if rng is not None else np.random.default_rng()
    sc = _get_scorer(Q, n_vec, thr, scorer)
    A_star = np.asarray(A_star, dtype=int)
    if A_star.shape != (sc.n_cells,):
        raise ValueError(f"A_star 길이 {A_star.shape}가 셀 수 {sc.n_cells}와 다르다")

    n_s = sc.n_samples if n_scenarios is None else int(n_scenarios)
    if n_s < 1 or n_s > sc.n_samples or (n_scenarios is not None and n_s != n_scenarios):
        raise ValueError(f"n_scenarios must be an integer in 1..{sc.n_samples}")
    if int(n_random) != n_random or n_random < 0:
        raise ValueError("n_random must be a non-negative integer")
    n_random = int(n_random)
    workers = 1 if workers in (0, None) else workers
    if int(workers) != workers or workers < 1:
        raise ValueError("workers must be a positive integer (or 0 for serial)")
    workers = int(workers)
    teol = np.asarray(t_eol if t_eol is not None else _teol_from_scorer(sc, n_vec), dtype=float)
    if teol.shape != (sc.n_cells, sc.n_samples):
        raise ValueError(f"t_eol must have shape {(sc.n_cells, sc.n_samples)}")
    teol = np.where(np.isnan(teol), np.inf, teol)

    # 시나리오별 씨앗을 한 번에 뽑아 둔다. 코어 수를 바꿔도 결과가 같다
    seeds = rng.integers(0, 2**31 - 1, size=n_s)
    jobs = [(np.ascontiguousarray(sc.A[:, s:s + 1, :]),
             np.ascontiguousarray(sc.death[:, s:s + 1]),
             sc.lengths, sc.thr, sc.width, sc.fast, teol[:, s], A_star, pack_size, cfg,
             int(seeds[s]), n_random)
            for s in range(n_s)]

    if workers and workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            out = list(ex.map(_one_scenario, jobs, chunksize=max(1, n_s // (workers * 4))))
    else:
        out = [_one_scenario(j) for j in jobs]

    return PerSampleResult(
        labels=np.stack([o[0] for o in out]),
        v_best=np.array([o[1] for o in out], dtype=float),
        v_star=np.array([o[2] for o in out], dtype=float),
        info={"astar_best_frac": float(np.mean([o[3] for o in out])),
              "astar_unimproved_frac": float(np.mean([o[4] for o in out])),
              "n_random_starts": n_random, "workers": workers,
              "hit_max_sweeps_total": int(sum(o[5] for o in out)),
              "n_starts_total": int(sum(o[6] for o in out)),
              "scenario_seeds": seeds.astype(int).tolist()},
        seconds=time.perf_counter() - t0,
        astar_labels=np.stack([o[7] for o in out]),
    )


# ============================================================= 4절 Oracle 배정

@dataclass
class OracleResult:
    """assemble_oracle의 결과. 명세 3-3의 (assign, v) + 후보 배정."""
    labels: np.ndarray
    value: float
    search: S.SearchResult = None
    candidates: np.ndarray = None       # (시작점 수, N) 시작점별 도착 배정
    candidate_values: np.ndarray = None
    upper_bound: float = 0.0
    seconds: float = 0.0


def assemble_oracle(C_true, n_vec, pack_size, cfg=None, rng=None, extra_starts=(),
                    thr=EOL_THRESHOLD, scores=None) -> OracleResult:
    """참 곡선 C_full로 조립한다 = Stage 1 Oracle. 명세 3-3.

    새로 만드는 게 없고 Stage 1 함수(PackScorer + best_of)를 감싸기만 한다.

    n_vec        0이면 V_O, 평가 방법의 n_vec이면 V_O(n)
    extra_starts 평가 방법의 배정을 넣는 자리. 넣으면 V_O(n) >= V_method가 보장되어
                 R_assign >= 0이 된다(명세 3-3)
    scores       정렬 시작점 점수. 명세는 진짜 T_eol을 쓰라고 하므로 가능하면
                 T_eol.npy를 넘길 것. 생략하면 셀 단독 가치로 대신한다(순서는 거의 같다)

    후보 배정(시작점별 도착 지점)도 같이 돌려준다. Stage 7이 모든 실행이 끝난 뒤
    같은 조건 키로 모아 기준선을 갱신할 때 쓴다.
    """
    t0 = time.perf_counter()
    cfg = _stage4_config(cfg)
    rng = rng if rng is not None else np.random.default_rng()
    base_seed = int(rng.integers(0, 2**31 - 1))
    sc = PackScorer(C_true, n_vec, thr)
    n_cells = sc.n_cells

    if scores is None:
        scores = np.array([sc.single(i) for i in range(n_cells)], dtype=float)

    starts = _named_extras(extra_starts, n_cells)
    starts.append(("sorted_teol", S.sorted_start(scores, pack_size, n_cells)))
    for j in range(cfg.n_random_starts):
        initial_rng = S.start_stream(base_seed, f"initial_random{j:02d}", 0)
        starts.append((f"random{j:02d}", S.random_start(n_cells, pack_size, initial_rng)))

    res = S.best_of(starts, sc.objective_for(np.arange(n_cells)), pack_size, cfg,
                    seed=base_seed)
    return OracleResult(
        labels=res.labels.copy(),
        value=float(res.value),
        search=res,
        candidates=np.stack([r.labels for r in res.starts]).astype(np.int16),
        candidate_values=np.array([r.value for r in res.starts], dtype=float),
        upper_bound=sc.upper_bound(np.arange(n_cells), pack_size),
        seconds=time.perf_counter() - t0,
    )


# ================================================================== 5절 저장

def save_result(out_dir, name, labels, value, search=None, extra=None):
    """배정과 값을 한 폴더에 쓴다.

    {name}_assignment.npy   배정 (N,) 또는 (S, N)
    {name}_value.npy        가치 (스칼라 또는 (S,))
    {name}_search_log.csv   시작점별 로그 (search가 있을 때만)
    {name}_meta.json        설정과 부가 수치
    """
    import json
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / f"{name}_assignment.npy", np.asarray(labels))
    np.save(out / f"{name}_value.npy", np.asarray(value))
    if search is not None:
        import pandas as pd
        pd.DataFrame(search.log_rows()).to_csv(out / f"{name}_search_log.csv", index=False)
    meta = {"name": name, "value": float(np.mean(value))}
    if search is not None:
        meta |= {"best_kind": search.best_kind, "seed": search.seed, "seconds": search.seconds}
    meta |= dict(extra or {})
    (out / f"{name}_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False),
                                           encoding="utf-8")
    return out


# =================================================================== 6절 CLI

def _load(repeat, budget=None, tag="main", n_vec=None):
    """Stage 3 샘플을 읽는다. budget을 주면 모든 셀에 같은 진단량을 준다."""
    from common.samples import load_samples
    from config import PROCESSED_DIR
    if n_vec is None:
        n = int(np.load(PROCESSED_DIR / "C_full.npz")["C_full"].shape[0])
        n_vec = np.full(n, budget, dtype=int)
    return load_samples(r=repeat, n_vec=np.asarray(n_vec, dtype=int), tag=tag)


def _timing(args):
    """명세 4절 실측표. 86셀, 8직렬, n_vec 전부 10, 반복 0."""
    cfg = _stage4_config(S.SearchConfig.from_yaml(args.config) if args.config else None)
    sm = _load(args.repeat, args.budget, tag=args.tag)
    sc = SampleScorer(sm.Q, sm.n_vec, args.thr)
    rows = []

    print("[timing] assemble_expected 시작", flush=True)
    r = assemble_expected(sm.Q, sm.n_vec, args.pack_size, cfg,
                          np.random.default_rng(args.seed), t_eol=sm.t_eol, scorer=sc)
    n_starts = len(r.search.starts)
    rows.append(("assemble_expected 시작점 1개 (평균)",
                 float(np.mean([s.seconds for s in r.search.starts]))))
    rows.append((f"assemble_expected 전체 ({n_starts} 시작점)", r.seconds))

    for w in dict.fromkeys((1, args.workers)):
        print(f"[timing] assemble_per_sample {args.n_scenarios}시나리오, workers={w} 시작", flush=True)
        ps = assemble_per_sample(sm.Q, sm.n_vec, args.pack_size, r.labels, cfg,
                                 np.random.default_rng(args.seed), args.thr,
                                 t_eol=sm.t_eol, workers=w, scorer=sc,
                                 n_scenarios=args.n_scenarios)
        rows.append((f"assemble_per_sample {args.n_scenarios}시나리오, {w}코어", ps.seconds))

    # 따뜻한 시작: 직전 A*를 extra_starts로, 9개 셀의 진단량만 +5 (명세 4절 권장 4)
    warm_n = np.asarray(sm.n_vec).copy()
    can_extend = np.flatnonzero(warm_n + 5 <= max(sm.budgets))
    if not can_extend.size:
        raise ValueError("timing warm test needs at least one cell below the maximum diagnostic budget")
    changed = np.random.default_rng(args.seed).choice(can_extend, min(9, len(can_extend)), replace=False)
    warm_n[changed] += 5
    sm2 = _load(args.repeat, tag=args.tag, n_vec=warm_n)
    print(f"[timing] warm start ({len(changed)}셀 +5) 시작", flush=True)
    rw = assemble_expected(sm2.Q, warm_n, args.pack_size, cfg,
                           np.random.default_rng(args.seed + 1), extra_starts=(r.labels,),
                           t_eol=sm2.t_eol)
    rows.append((f"직전 A*에서 시작한 assemble_expected ({len(changed)}셀만 +5)", rw.seconds))
    rw0 = assemble_expected(sm2.Q, warm_n, args.pack_size, replace(cfg, n_random_starts=0),
                            np.random.default_rng(args.seed + 1), extra_starts=(r.labels,),
                            t_eol=sm2.t_eol)
    rows.append(("  같은 조건, 무작위 시작점 0개", rw0.seconds))

    print(f"\n셀 {sc.n_cells}, {args.pack_size}직렬, 시나리오 {sc.n_samples}, "
          f"n_vec 전부 {args.budget}, 반복 {args.repeat}, thr {args.thr}")
    print(f"{'항목':<48}{'초':>10}")
    for k, v in rows:
        print(f"{k:<48}{v:>10.2f}")
    print(f"\n팩 채점 {r.pack_calls:,}회, 검열 {r.censored_pack_frac:.4%}, "
          f"반복 상한 도달 {sum(s.hit_max_sweeps for s in r.search.starts)}/{n_starts}")
    print(f"따뜻한 시작 V={rw.value:,.0f} / 무작위 0개 V={rw0.value:,.0f}")
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description="Stage 4 팩 조립 최적화")
    p.add_argument("--repeat", type=int, default=0, help="Stage 3 반복 번호 r")
    p.add_argument("--budget", type=int, default=10, help="모든 셀의 누적 진단량 (5의 배수)")
    p.add_argument("--pack-size", type=int, default=8, help="직렬 셀 수")
    p.add_argument("--thr", type=float, default=EOL_THRESHOLD)
    p.add_argument("--tag", default="main")
    p.add_argument("--config", default=None, help="configs/search.yaml")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=0, help="0이면 코어 수")
    p.add_argument("--n-scenarios", type=int, default=200, help="per_sample에서 쓸 시나리오 수")
    p.add_argument("--out", default=None, help="산출물 폴더")
    p.add_argument("--per-sample", action="store_true")
    p.add_argument("--oracle", action="store_true")
    p.add_argument("--timing", action="store_true", help="명세 4절 실측표만 낸다")
    args = p.parse_args(argv)

    if not args.workers:
        import os
        args.workers = os.cpu_count() or 1
    if args.timing:
        return _timing(args)

    cfg = _stage4_config(S.SearchConfig.from_yaml(args.config) if args.config else None)
    # 결정 14: 반복 r이 탐색 시작점 난수를 정한다. SeedSequence(r, spawn_key=(용도 1 = 탐색, 팩 크기, 라운드 0))
    # --seed는 같은 r 안에서 따로 다시 돌려 볼 때만 바꾼다(기본 0 = 본 실험)
    rng = np.random.default_rng(np.random.SeedSequence(
        [args.repeat, args.seed], spawn_key=(1, args.pack_size, 0)))
    sm = _load(args.repeat, args.budget, tag=args.tag)
    out = args.out or f"results/stage4/{args.tag}/r{args.repeat}_n{args.budget}_p{args.pack_size}"
    meta = {"config": cfg.to_dict(), "thr": args.thr, "pack_size": args.pack_size,
            "repeat": args.repeat, "tag": args.tag, "input_seed": args.seed,
            "cell_ids": np.asarray(sm.cell_ids).astype(int).tolist(),
            "n_vec": np.asarray(sm.n_vec).astype(int).tolist(),
            "n_samples": int(sm.Q.shape[1]), "numba_enabled": _HAVE_NUMBA,
            "value_units": "Ah*cycle", "patch_version": "2026-12-02-review-v1",
            "sample_digest": _q_digest(sm.Q)[1].hex()}

    r = assemble_expected(sm.Q, sm.n_vec, args.pack_size, cfg, rng, t_eol=sm.t_eol, thr=args.thr)
    save_result(out, "expected", r.labels, r.value, r.search,
                meta | {"censored_pack_frac": r.censored_pack_frac,
                        "search_censored_eval_frac": r.search_censored_eval_frac,
                        "pack_calls": r.pack_calls})
    print(f"expected  E[V] = {r.value:,.0f}  ({r.seconds:.1f}s, 최고 시작점 {r.search.best_kind})")

    if args.per_sample:
        ps = assemble_per_sample(sm.Q, sm.n_vec, args.pack_size, r.labels, cfg, rng,
                                 args.thr, t_eol=sm.t_eol, workers=args.workers,
                                 n_scenarios=args.n_scenarios)
        save_result(out, "per_sample", ps.labels, ps.v_best, None, meta | ps.info)
        np.save(Path(out) / "per_sample_v_star.npy", ps.v_star)
        np.save(Path(out) / "per_sample_relative_regret.npy", ps.relative_regret)
        rr = ps.relative_regret
        print(f"per_sample  E[best_found V_s] = {ps.mean_value:,.0f}  "
              f"r_s(상대) 평균 {rr.mean():.2%}, 90% 분위수 {np.quantile(rr, 0.9):.2%} "
              f"(S2 기준 < 5%), 최소 {rr.min():.2%}  "
              f"절대 손실 평균 {ps.regret.mean():,.1f} Ah·cycle  "
              f"A* 최고 비율 {ps.info['astar_best_frac']:.1%}  ({ps.seconds:.1f}s)")

    if args.oracle:
        from config import PROCESSED_DIR
        # 키 이름은 Stage 0이 쓴 그대로: C_full, cell_ids, cycles (stage1_g1.load_curves와 같다)
        C_true = np.load(PROCESSED_DIR / "C_full.npz")["C_full"].astype(float)
        T_eol = np.load(PROCESSED_DIR / "T_eol.npy")
        orc = assemble_oracle(C_true, sm.n_vec, args.pack_size, cfg, rng,
                              extra_starts=(r.labels,), thr=args.thr, scores=T_eol)
        save_result(out, "oracle", orc.labels, orc.value, orc.search,
                    meta | {"upper_bound": orc.upper_bound})
        np.save(Path(out) / "oracle_candidates.npy", orc.candidates)
        np.save(Path(out) / "oracle_candidate_values.npy", orc.candidate_values)
        print(f"oracle    V_O(n) = {orc.value:,.0f}  (상한 {orc.upper_bound:,.0f}, "
              f"{orc.seconds:.1f}s)")

    print(f"저장: {out}")
    return r


if __name__ == "__main__":
    main()
