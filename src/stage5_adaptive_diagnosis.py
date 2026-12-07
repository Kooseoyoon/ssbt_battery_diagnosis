"""Stage 5 — 적응형 진단 루프 (Stage 5 전달 문서 12/3, 결정 7·12·14·31·38)

하는 일
    모든 셀을 10사이클 진단한 상태에서 시작해, 라운드마다 k = round(0.1·N)개 셀을 골라
    5사이클씩 더 진단한다. 총 진단량이 40N이 될 때까지(셀별 상한 40) 돈다.
    방법마다 '어느 셀을 고르나'만 다르다.

        dff          DFF_j 큰 순 (제안)            동점: 예측 수명 SD 큰 순 → 셀 순서
        uncertainty  예측 수명 SD 큰 순            동점: 셀 순서
        random       난수(용도 2)로 비복원 추출
        roundrobin   셀 순서대로 돌아가며, 직전 라운드가 끝난 다음 셀부터
        uniform      루프 아님. 단계마다 모든 셀 +5, 7지점에서만 A*

입력은 Stage 3 예측 샘플(load_samples)과 Stage 4 함수뿐이다. 진짜 미래(C_full)는
이 파일 어디에서도 읽지 않는다(채점은 Stage 6·7).

난수 (결정 14 + 12/3 전달 문서 6절)
    SeedSequence(r, spawn_key=(용도, pack_size, 번호))
        용도 1 = 라운드 A* 탐색          번호 = 라운드
        용도 2 = Random 방법의 셀 선택   번호 = 라운드
        용도 3 = A^(s) 탐색 (DFF만)      번호 = 라운드
        용도 4 = 공통 지점 A* 탐색        번호 = 지점 0..6

공통 지점 배정 (Stage 7 주 결과의 입력)
    총 진단량 10N, 15N, …, 40N 7곳에서, 모든 방법이 같은 탐색 설정(search.yaml 그대로,
    무작위 시작점 포함)으로 A*를 한 번 더 구해 point_assign에 저장한다. 라운드 A*는 warm
    start 설정(무작위 시작점 수 조정)을 쓸 수 있지만, 채점되는 지점 배정은 방법 사이에
    탐색 노력이 같게 하려는 것이다. 직전 라운드 A*를 시작점으로 함께 넣는다.

기록은 선택 '전' 상태다(n_vec, A*, 점수 모두 그 라운드에서 고르기 직전).

사용 예
    python src/stage5_adaptive_diagnosis.py --method dff --pack-size 8 --reps 0 \
        --config configs/search.yaml --warm-random-starts 2 --workers 20
    python src/stage5_adaptive_diagnosis.py --method dff --pack-size 8 --reps 0 --max-rounds 3   # 점검
    python src/stage5_adaptive_diagnosis.py --collect      # 실행별 csv → diagnosis_log.csv
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

METHODS = ("dff", "uncertainty", "random", "roundrobin", "uniform")
ADAPTIVE = ("dff", "uncertainty", "random", "roundrobin")
STEP, N0, NMAX = 5, 10, 40
USE_SEARCH, USE_RANDOM, USE_PER_SAMPLE, USE_POINT = 1, 2, 3, 4
# DFF 기준 배정: global = 시나리오별 최고 배정 A^(s) (원 정의), local = 같은 탐색에서 A*에서
# 출발한 교환 탐색의 도착 배정 (12/4 점검: global이 8직렬에서 포화, 상위 9개 반분 겹침 2/9).
# 어느 쪽을 쓰든 r_s는 A^(s)로 계산한다. 두 DFF를 모두 기록한다.
DFF_MODES = ("global", "local", "tier")   # tier = 등급 이동(A^(s) 기준), 12/4 후보
TEOL_NAN = 1951.0          # 범위(1946) 안 미도달 예측 수명은 1951로 보고 SD를 낸다(전달 문서 5절)


# ================================================================ 난수

def rng_for(r, use, pack_size, idx):
    return np.random.default_rng(np.random.SeedSequence(int(r), spawn_key=(int(use), int(pack_size), int(idx))))


def k_of(n_cells, frac=0.1):
    """라운드당 선택 수. round(0.1·N). 86셀이면 9."""
    return max(1, int(round(frac * n_cells)))


def stage_ends(n0=N0, nmax=NMAX, step=STEP):
    """단계 끝의 셀당 평균 진단량: 15, 20, …, 40."""
    return list(range(n0 + step, nmax + step, step))


# ================================================================ 점수

def teol_sd(t_eol):
    """셀별 예측 수명 SD (N,). NaN(범위 안 미도달)은 TEOL_NAN으로."""
    t = np.asarray(t_eol, dtype=float)
    return np.where(np.isnan(t), TEOL_NAN, t).std(axis=1)


def _comembership(labels):
    """(.., N) 라벨 → (.., N, N) '같은 팩이면 True', 대각과 미사용은 False."""
    L = np.asarray(labels)
    same = L[..., :, None] == L[..., None, :]
    used = L >= 0
    same &= used[..., :, None] & used[..., None, :]
    n = L.shape[-1]
    same[..., np.arange(n), np.arange(n)] = False
    return same


def dff_scores(a_star, a_s, pack_size):
    """DFF_j = (1/S) Σ_s d_j^(s) (전달 문서 4절).

    a_star (N,), a_s (S, N). 둘 다 팩에 있으면 1 − |동료 교집합|/(n−1),
    한쪽만 미사용이면 1, 둘 다 미사용이면 0. 팩 번호가 아니라 구성으로 비교한다.
    """
    a_star = np.asarray(a_star)
    a_s = np.atleast_2d(np.asarray(a_s))
    m_star = _comembership(a_star)                       # (N, N)
    m_s = _comembership(a_s)                             # (S, N, N)
    overlap = (m_s & m_star[None]).sum(axis=2)           # (S, N)
    in_star = a_star >= 0
    in_s = a_s >= 0
    both = in_star[None] & in_s
    one = in_star[None] ^ in_s
    denom = max(pack_size - 1, 1)
    d = np.where(both, 1.0 - overlap / denom, np.where(one, 1.0, 0.0))
    return d.mean(axis=0)


def pack_tiers(labels, life, n_packs):
    """셀별 팩 등급 (N,). 팩을 '가장 약한 구성원의 수명' 내림차순으로 0..P-1, 미사용은 P."""
    labels = np.asarray(labels)
    tiers = np.full(labels.shape[0], n_packs, dtype=int)
    weakest = np.array([life[labels == p].min() for p in range(n_packs)])
    rank = np.empty(n_packs, dtype=int)
    rank[np.argsort(-weakest, kind="stable")] = np.arange(n_packs)
    used = labels >= 0
    tiers[used] = rank[labels[used]]
    return tiers


def tier_scores(a_star, a_s, t_eol, pack_size):
    """등급 이동 DFF (12/4 점검용 후보): 시나리오 s에서 A*와 A^(s)의 팩 등급 차이 평균.

    d_j^(s) = |등급_s(A^(s), j) − 등급_s(A*, j)| / P. 두 배정 모두 같은 시나리오 s의 예측 수명
    (NaN은 TEOL_NAN)으로 팩 순서를 매긴다. 미사용은 맨 아래 등급 P. 동료가 바뀌어도 비슷한
    등급의 팩으로 옮기면 작게, 좋은 팩↔나쁜 팩으로 옮기면 크게 잡힌다.
    """
    a_star = np.asarray(a_star)
    a_s = np.atleast_2d(np.asarray(a_s))
    life = np.where(np.isnan(t_eol), TEOL_NAN, np.asarray(t_eol, dtype=float))   # (N, S)
    P = a_star.shape[0] // pack_size
    out = np.zeros(a_star.shape[0])
    for s in range(a_s.shape[0]):
        out += np.abs(pack_tiers(a_s[s], life[:, s], P) - pack_tiers(a_star, life[:, s], P))
    return out / (a_s.shape[0] * P)


def order_by(cand, primary, secondary=None):
    """cand를 primary 큰 순 → secondary 큰 순 → 셀 순서(인덱스 작은 순)로 정렬."""
    cand = np.asarray(cand, dtype=int)
    keys = [cand]
    if secondary is not None:
        keys.append(-np.asarray(secondary, dtype=float)[cand])
    keys.append(-np.asarray(primary, dtype=float)[cand])
    return cand[np.lexsort(keys)]


def roundrobin_pick(cand, m, last):
    """셀 순서로 돌아가며 m개. last = 직전 라운드에서 마지막으로 고른 셀(없으면 -1)."""
    cand = np.sort(np.asarray(cand, dtype=int))
    start = int(np.searchsorted(cand, last, side="right"))
    rolled = np.concatenate([cand[start:], cand[:start]])
    return rolled[:m]


# ================================================================ Stage 4 연결

@dataclass
class Stage4API:
    """Stage 4 함수와 샘플 로더 묶음. 테스트에서는 가짜로 바꿔 끼운다."""
    load: object = None
    expected: object = None
    per_sample: object = None
    scorer: object = None
    assignment_key: object = None

    @classmethod
    def real(cls, tag="main"):
        import stage4_pack_assembly as S4
        from common.samples import load_samples
        from common.search import assignment_key
        return cls(load=lambda r, n_vec: load_samples(r, n_vec, tag=tag),
                   expected=S4.assemble_expected, per_sample=S4.assemble_per_sample,
                   scorer=S4.SampleScorer, assignment_key=assignment_key)


def _hit_max(res):
    search = getattr(res, "search", None)
    starts = getattr(search, "starts", None) or []
    return int(sum(bool(getattr(s, "hit_max_sweeps", False)) for s in starts))


def _key(api, labels):
    return api.assignment_key(labels) if api.assignment_key else tuple(np.asarray(labels).tolist())


# ================================================================ 루프

@dataclass
class RunResult:
    method: str
    pack_size: int
    rep: int
    rows: list = field(default_factory=list)            # 라운드별 기록(csv)
    arrays: dict = field(default_factory=dict)          # npz로 저장할 배열
    meta: dict = field(default_factory=dict)
    complete: bool = True


def _point_assign(api, S, n_vec, pack_size, cfg, r, idx, prev, scorer):
    extra = (("prev_astar", prev),) if prev is not None else ()
    ex = api.expected(S.Q, n_vec, pack_size, cfg, rng_for(r, USE_POINT, pack_size, idx),
                      extra_starts=extra, t_eol=S.t_eol, scorer=scorer)
    return ex


def run(method, pack_size, r, cfg, api, n_cells, *, k=None, warm_random_starts=None,
        workers=1, max_rounds=None, n_scen=None, dff_mode="global"):
    """실행 하나 = (방법, 팩 크기, 반복 r). RunResult를 돌려준다(저장은 save_run)."""
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    if dff_mode not in DFF_MODES:
        raise ValueError(f"dff_mode must be one of {DFF_MODES}")
    if getattr(cfg, "sa_enabled", False):
        raise ValueError("SA가 켜진 설정은 쓰지 않는다(search.yaml)")
    N = int(n_cells)
    k = k_of(N) if k is None else int(k)
    res = RunResult(method, pack_size, r)
    res.meta = {"k": k, "n_cells": N, "warm_random_starts": warm_random_starts, "dff_mode": dff_mode,
                "n_random_starts_point": int(getattr(cfg, "n_random_starts", 0)),
                "rng_uses": {"search": USE_SEARCH, "random": USE_RANDOM,
                             "per_sample": USE_PER_SAMPLE, "point": USE_POINT}}
    if method == "uniform":
        return _run_uniform(res, pack_size, r, cfg, api, N, max_rounds)

    cfg_warm = cfg if warm_random_starts is None else replace(cfg, n_random_starts=int(warm_random_starts))
    point_budgets = [N0] + stage_ends()
    n_vec = np.full(N, N0, dtype=int)
    A_prev, prev_key, last_rr = None, None, -1
    hist = {"n_vec": [], "assign": [], "score": [], "dff": [], "dff_global": [], "dff_local": [], "dff_tier": [],
            "v_best": [], "v_star": [], "rs": [], "per_sample_assign": [], "per_sample_astar_assign": []}
    point_n, point_A, point_ev, point_cens = [], [], [], []
    rnd = 0

    def record_point(S, sc):
        idx = len(point_n)
        ex = _point_assign(api, S, n_vec, pack_size, cfg, r, idx, A_prev, sc)
        point_n.append(n_vec.copy()); point_A.append(np.asarray(ex.labels).copy())
        point_ev.append(float(ex.value)); point_cens.append(float(getattr(ex, "censored_pack_frac", np.nan)))

    for stage_end in stage_ends():
        picked = 0
        while picked < N:
            if max_rounds is not None and rnd >= max_rounds:
                res.complete = False
                break
            t0 = time.perf_counter()
            S = api.load(r, n_vec)
            sc = api.scorer(S.Q, n_vec) if api.scorer else None
            if len(point_n) < len(point_budgets) and int(n_vec.sum()) == point_budgets[len(point_n)] * N:
                record_point(S, sc)                      # 선택 전 상태로 지점 배정
            extra = (("prev_astar", A_prev),) if A_prev is not None else ()
            this_cfg = cfg if A_prev is None else cfg_warm
            ex = api.expected(S.Q, n_vec, pack_size, this_cfg, rng_for(r, USE_SEARCH, pack_size, rnd),
                              extra_starts=extra, t_eol=S.t_eol, scorer=sc)
            A_star = np.asarray(ex.labels).copy()
            t_exp = time.perf_counter() - t0

            cand = np.flatnonzero(n_vec < NMAX)
            m = min(k, N - picked, len(cand))
            sd = teol_sd(S.t_eol)
            score = np.full(N, np.nan)
            row_extra = {}
            t1 = time.perf_counter()
            if method == "dff":
                ps = api.per_sample(S.Q, n_vec, pack_size, A_star, cfg,
                                    rng_for(r, USE_PER_SAMPLE, pack_size, rnd), t_eol=S.t_eol,
                                    workers=workers, scorer=sc, n_scenarios=n_scen)
                d_glob = dff_scores(A_star, ps.labels, pack_size)
                a_loc = getattr(ps, "astar_labels", None)
                d_loc = dff_scores(A_star, a_loc, pack_size) if a_loc is not None else np.full(N, np.nan)
                d_tier = tier_scores(A_star, ps.labels, S.t_eol, pack_size)
                d = {"global": d_glob, "local": d_loc, "tier": d_tier}[dff_mode]
                if np.isnan(d).any():
                    raise RuntimeError("국소 DFF에 필요한 astar_labels가 없다. Stage 4를 최신으로")
                rs = np.asarray(ps.relative_regret, dtype=float)
                score[cand] = d[cand]
                chosen = order_by(cand, d, sd)[:m]
                info = getattr(ps, "info", {}) or {}
                row_extra = {"max_dff_candidates": float(d[cand].max()) if cand.size else np.nan,
                             "rs_q90": float(np.quantile(rs, 0.9)), "rs_q95": float(np.quantile(rs, 0.95)),
                             "rs_mean": float(rs.mean()),
                             "astar_best_frac": info.get("astar_best_frac", np.nan),
                             "astar_unimproved_frac": info.get("astar_unimproved_frac", np.nan),
                             "per_sample_hit_max_sweeps": info.get("hit_max_sweeps_total", np.nan)}
                hist["dff"].append(d); hist["dff_global"].append(d_glob); hist["dff_local"].append(d_loc)
                hist["dff_tier"].append(d_tier)
                if a_loc is not None:
                    hist["per_sample_astar_assign"].append(np.asarray(a_loc, dtype=np.int16))
                hist["v_best"].append(np.asarray(ps.v_best, float))
                hist["v_star"].append(np.asarray(ps.v_star, float)); hist["rs"].append(rs)
                hist["per_sample_assign"].append(np.asarray(ps.labels, dtype=np.int16))
            elif method == "uncertainty":
                score[cand] = sd[cand]
                chosen = order_by(cand, sd)[:m]
            elif method == "random":
                chosen = np.sort(rng_for(r, USE_RANDOM, pack_size, rnd).choice(cand, m, replace=False))
            else:                                        # roundrobin
                chosen = roundrobin_pick(cand, m, last_rr)
                last_rr = int(chosen[-1]) if m else last_rr
            t_ps = time.perf_counter() - t1

            key = _key(api, A_star)
            res.rows.append({
                "method": method, "pack_size": pack_size, "rep": r, "round": rnd,
                "total_budget": int(n_vec.sum()), "is_common_point": int(n_vec.sum()) % N == 0
                and int(n_vec.sum()) // N in point_budgets,
                "n_candidates": int(cand.size), "n_selected": int(m),
                "selected": ";".join(str(int(c)) for c in chosen),
                "ev_Astar": float(ex.value),
                "censored_pack_frac": float(getattr(ex, "censored_pack_frac", np.nan)),
                "hit_max_sweeps": _hit_max(ex),
                "assign_changed": (prev_key is not None) and (key != prev_key),
                "time_expected_s": t_exp, "time_per_sample_s": t_ps, "time_s": time.perf_counter() - t0,
                **row_extra})
            hist["n_vec"].append(n_vec.copy()); hist["assign"].append(A_star); hist["score"].append(score)

            if len(np.unique(chosen)) != len(chosen) or np.any(n_vec[chosen] >= NMAX):
                raise RuntimeError("선택 규칙 위반: 중복 또는 상한 초과")
            n_vec[chosen] += STEP
            picked += m
            A_prev, prev_key, rnd = A_star, key, rnd + 1
        if not res.complete:
            break

    if res.complete:                                     # 40N 지점
        S = api.load(r, n_vec)
        sc = api.scorer(S.Q, n_vec) if api.scorer else None
        record_point(S, sc)
        assert len(point_n) == len(point_budgets)

    res.arrays = {k_: np.asarray(v) for k_, v in hist.items() if len(v)}
    res.arrays.update(point_n_vec=np.asarray(point_n), point_assign=np.asarray(point_A),
                      point_ev=np.asarray(point_ev), point_censored_frac=np.asarray(point_cens),
                      allocation=n_vec.copy())
    return res


def _run_uniform(res, pack_size, r, cfg, api, N, max_rounds):
    """단계마다 모든 셀 +5, 7지점에서만 A* (결정 12)."""
    point_n, point_A, point_ev, point_cens, prev = [], [], [], [], None
    for idx, b in enumerate([N0] + stage_ends()):
        if max_rounds is not None and idx >= max_rounds:
            res.complete = False
            break
        t0 = time.perf_counter()
        n_vec = np.full(N, b, dtype=int)
        S = api.load(r, n_vec)
        sc = api.scorer(S.Q, n_vec) if api.scorer else None
        ex = _point_assign(api, S, n_vec, pack_size, cfg, r, idx, prev, sc)
        prev = np.asarray(ex.labels).copy()
        point_n.append(n_vec); point_A.append(prev); point_ev.append(float(ex.value))
        point_cens.append(float(getattr(ex, "censored_pack_frac", np.nan)))
        res.rows.append({"method": "uniform", "pack_size": pack_size, "rep": r, "round": idx,
                         "total_budget": int(n_vec.sum()), "is_common_point": True,
                         "n_candidates": N, "n_selected": N if b < NMAX else 0, "selected": "all",
                         "ev_Astar": float(ex.value), "censored_pack_frac": point_cens[-1],
                         "hit_max_sweeps": _hit_max(ex), "assign_changed": np.nan,
                         "time_expected_s": time.perf_counter() - t0, "time_per_sample_s": 0.0,
                         "time_s": time.perf_counter() - t0})
    res.arrays = {"point_n_vec": np.asarray(point_n), "point_assign": np.asarray(point_A),
                  "point_ev": np.asarray(point_ev), "point_censored_frac": np.asarray(point_cens),
                  "allocation": np.asarray(point_n[-1]) if point_n else np.full(N, N0)}
    return res


# ================================================================ 저장

def run_name(method, pack_size, rep, partial=False):
    return f"{method}_n{pack_size}_r{rep}" + ("_partial" if partial else "")


def _git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:                                    # pragma: no cover
        return None


def save_run(res, out_dir, extra_meta=None):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    name = run_name(res.method, res.pack_size, res.rep, partial=not res.complete)
    meta = dict(res.meta, method=res.method, pack_size=res.pack_size, rep=res.rep,
                complete=res.complete, commit=_git_commit(),
                saved_at=time.strftime("%Y-%m-%d %H:%M:%S"), **(extra_meta or {}))
    np.savez_compressed(out / f"{name}.npz", meta=json.dumps(meta, ensure_ascii=False, default=str),
                        **res.arrays)
    import pandas as pd
    pd.DataFrame(res.rows).to_csv(out / f"{name}_log.csv", index=False)
    return out / f"{name}.npz"


def collect(out_dir):
    """실행별 *_log.csv(완료된 것만)를 diagnosis_log.csv 하나로."""
    import pandas as pd
    out = Path(out_dir)
    files = sorted(p for p in out.glob("*_log.csv") if "_partial" not in p.name)
    if not files:
        raise FileNotFoundError(f"{out}에 실행 기록이 없다")
    df = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
    df.to_csv(out / "diagnosis_log.csv", index=False)
    return df


# ================================================================ 점검

def split_half(score_fn, a_s, k, cand=None):
    """시나리오를 짝·홀로 나눠 점수를 따로 낸 뒤 (순위 일치, 상위 k 겹침). score_fn(idx) → (N,)."""
    from scipy.stats import spearmanr
    S = a_s.shape[0]
    h1, h2 = score_fn(np.arange(0, S, 2)), score_fn(np.arange(1, S, 2))
    if cand is not None:
        h1, h2 = h1[cand], h2[cand]
    top = len(set(np.argsort(-h1, kind="stable")[:k]) & set(np.argsort(-h2, kind="stable")[:k]))
    return float(spearmanr(h1, h2)[0]), top


def diagnose(npz_path, load=None):
    """DFF 후보(global·local·tier)의 분포와 반분 신뢰도. tier는 예측 수명이 필요해 load로 샘플을 다시 읽는다.

    load(r, n_vec) → .t_eol (N, S). 생략하면 common.samples.load_samples(메타의 tag).
    """
    d = np.load(npz_path)
    meta = json.loads(str(d["meta"]))
    pack, k, rep = int(meta["pack_size"]), int(meta["k"]), int(meta["rep"])
    if load is None:
        from common.samples import load_samples
        tag = meta.get("tag", "main")
        load = lambda r, nv: load_samples(r, nv, tag=tag)    # noqa: E731
    keys = [("global", "per_sample_assign")]
    if "per_sample_astar_assign" in d.files:
        keys.append(("local", "per_sample_astar_assign"))
    print(f"{Path(npz_path).name}  팩 {pack}  k {k}  (후보 중 상위 k를 무작위로 두 번 뽑으면 겹침 기대값 ≈ k²/후보 수)")
    for r in range(len(d["assign"])):
        A, nv = d["assign"][r], d["n_vec"][r]
        cand = np.flatnonzero(nv < NMAX)
        T = load(rep, nv).t_eol
        variants = [(name, (lambda As_: (lambda idx: dff_scores(A, As_[idx], pack)))(d[key][r]))
                    for name, key in keys]
        As_g = d["per_sample_assign"][r]
        variants.append(("tier", lambda idx: tier_scores(A, As_g[idx], T[:, idx], pack)))
        for name, fn in variants:
            full = fn(np.arange(As_g.shape[0]))[cand]
            q = np.quantile(full, [0, .25, .5, .75, 1])
            rho, top = split_half(fn, As_g, k, cand)
            g = np.sort(full)[::-1]
            print(f"  라운드 {r} {name:6s} 분위 {np.round(q, 3)}  "
                  f"{k}위-{k + 1}위 {g[k - 1] - g[k]:.4f}  반분 ρ {rho:.3f}  상위{k} 겹침 {top}/{k}  "
                  f"(기대 {k * k / len(cand):.1f})")


# ================================================================ warm start 파일럿

def pilot_warm(pack_sizes, r, cfg, api, n_cells, *, budgets=(10, 20, 30), starts=(0, 2, 20), k=None):
    """라운드 2부터 쓸 무작위 시작점 수 고르기 (전달 문서 8절).

    조건마다: 모든 셀 n = b에서 A*(전체 설정)를 구하고, 예측 수명 SD 상위 k셀만 +5 한 다음
    상태에서 직전 A*를 시작점으로 넣고 무작위 시작점 수만 바꿔 A*를 다시 구한다. 난수는 시작점
    이름별로 고정이라 시작점을 늘리면 기존 경로는 그대로 남는다(Stage 4 리뷰 수정). 기준은 가장
    많은 시작점의 결과.
    """
    N = int(n_cells)
    k = k_of(N) if k is None else int(k)
    ref_n = max(starts)
    rows = []
    for pack in pack_sizes:
        for b in budgets:
            n0 = np.full(N, b, dtype=int)
            S0 = api.load(r, n0)
            sc0 = api.scorer(S0.Q, n0) if api.scorer else None
            base = api.expected(S0.Q, n0, pack, cfg, rng_for(r, USE_SEARCH, pack, 1000 + b),
                                t_eol=S0.t_eol, scorer=sc0)
            n1 = n0.copy()
            n1[order_by(np.arange(N), teol_sd(S0.t_eol))[:k]] += STEP
            S1 = api.load(r, n1)
            sc1 = api.scorer(S1.Q, n1) if api.scorer else None
            out = {}
            for R in starts:
                t0 = time.perf_counter()
                ex = api.expected(S1.Q, n1, pack, replace(cfg, n_random_starts=int(R)),
                                  rng_for(r, USE_SEARCH, pack, 2000 + b),
                                  extra_starts=(("prev_astar", np.asarray(base.labels)),),
                                  t_eol=S1.t_eol, scorer=sc1)
                out[R] = (ex, time.perf_counter() - t0)
            ref = out[ref_n][0]
            for R in starts:
                ex, dt = out[R]
                rows.append({"pack_size": pack, "budget": b, "random_starts": R, "ev": float(ex.value),
                             "ev_gap_vs_ref_pct": 100 * (float(ref.value) - float(ex.value)) / float(ref.value),
                             "same_astar_as_ref": _key(api, ex.labels) == _key(api, ref.labels),
                             "same_astar_as_prev": _key(api, ex.labels) == _key(api, base.labels),
                             "seconds": dt, "hit_max_sweeps": _hit_max(ex)})
            print(f"[pilot] {pack}직렬 n={b}: " + ", ".join(
                f"R={x['random_starts']} gap {x['ev_gap_vs_ref_pct']:.3f}% {x['seconds']:.1f}s"
                for x in rows[-len(starts):]), flush=True)
    return rows


# ================================================================ CLI

def main(argv=None):
    p = argparse.ArgumentParser(description="Stage 5 적응형 진단 루프")
    p.add_argument("--method", choices=METHODS, nargs="+", default=["dff"])
    p.add_argument("--pack-size", type=int, nargs="+", default=[8])
    p.add_argument("--reps", type=int, nargs="+", default=[0])
    p.add_argument("--config", default="configs/search.yaml")
    p.add_argument("--warm-random-starts", type=int, default=None,
                   help="라운드 2부터 A* 탐색의 무작위 시작점 수. 생략하면 search.yaml 그대로")
    p.add_argument("--workers", type=int, default=0, help="A^(s) 병렬 코어 수. 0이면 전부")
    p.add_argument("--tag", default="main", help="Stage 3 샘플 태그")
    p.add_argument("--out", default=None, help="기본 results/stage5/{tag}")
    p.add_argument("--max-rounds", type=int, default=None, help="점검용. 지정하면 _partial로 저장")
    p.add_argument("--overwrite", action="store_true", help="이미 끝난 실행도 다시")
    p.add_argument("--dff-mode", choices=DFF_MODES, default="global")
    p.add_argument("--diagnose", default=None, help="npz 경로: DFF 반분 신뢰도 점검만 출력")
    p.add_argument("--collect", action="store_true")
    p.add_argument("--pilot-warm", action="store_true", help="warm start 무작위 시작점 수 파일럿")
    a = p.parse_args(argv)

    if a.diagnose:
        diagnose(a.diagnose)
        return
    from config import PROCESSED_DIR, RESULTS_DIR
    out = Path(a.out) if a.out else RESULTS_DIR / "stage5" / a.tag
    if a.pilot_warm:
        import pandas as pd
        from common.search import SearchConfig
        rows = pilot_warm(a.pack_size, a.reps[0], SearchConfig.from_yaml(a.config), Stage4API.real(a.tag),
                          int(np.load(PROCESSED_DIR / "C_full.npz")["C_full"].shape[0]))
        out.mkdir(parents=True, exist_ok=True)
        df = pd.DataFrame(rows)
        df.to_csv(out / "pilot_warm.csv", index=False)
        print(df.groupby("random_starts")[["ev_gap_vs_ref_pct", "seconds"]].agg(["mean", "max"]).round(3))
        print(f"저장: {out / 'pilot_warm.csv'}")
        return
    if a.collect:
        df = collect(out)
        print(f"diagnosis_log.csv: {len(df)}줄, 실행 {df.groupby(['method', 'pack_size', 'rep']).ngroups}개")
        return
    import os
    from common.search import SearchConfig
    cfg = SearchConfig.from_yaml(a.config)
    workers = a.workers or os.cpu_count() or 1
    api = Stage4API.real(a.tag)
    n_cells = int(np.load(PROCESSED_DIR / "C_full.npz")["C_full"].shape[0])
    try:
        import stage4_pack_assembly as S4
        numba = bool(S4._HAVE_NUMBA)
    except Exception:                                    # pragma: no cover
        numba = None
    for method in a.method:
        for pack in a.pack_size:
            for rep in a.reps:
                done = out / f"{run_name(method, pack, rep)}.npz"
                if done.exists() and not a.overwrite and a.max_rounds is None:
                    print(f"[skip] {done.name} 이미 있음")
                    continue
                t0 = time.perf_counter()
                print(f"[run] {method} n{pack} r{rep} 시작", flush=True)
                res = run(method, pack, rep, cfg, api, n_cells, warm_random_starts=a.warm_random_starts,
                          workers=workers, max_rounds=a.max_rounds, dff_mode=a.dff_mode)
                path = save_run(res, out, {"config": cfg.to_dict(), "tag": a.tag, "numba": numba,
                                           "workers": workers})
                print(f"[done] {path.name}  라운드 {len(res.rows)}  {time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
