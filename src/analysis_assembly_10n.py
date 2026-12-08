"""10사이클 진단 시점의 재조립 방법 비교 (탐색적 분석 A·B·E, 12/8)

모든 셀을 10사이클만 진단한 같은 상태에서, '무엇으로 팩을 묶느냐'만 바꿔 진짜 미래(C_full)로
채점한다. 진단 비용 가정(결정 4)과 무관한 비교다(모든 방법의 진단량이 같음).

방법 (A)
  current      사이클 6 용량 내림차순 → 상위 P·n개를 차례로 묶음 (현행 관행, 결정 11)
  point_teol   예측 수명 중앙값 순 정렬 → 차례로 묶음 (점예측 + 정렬)
  mean_curve   예측 평균 궤적 하나를 진짜처럼 보고 팩 탐색 (점예측 + 팩 최적화)
  ev           예측 샘플 200개에 대한 기대 팩 성능 E[V] 최대화 (확률 예측 + 팩 최적화, 우리 방법)
  true_sort    진짜 수명 순 정렬 (정렬 방식의 상한 참고, 진짜 미래 사용)
  oracle       진짜 미래로 탐색, n_i = 10 (V_O(10)). 모든 방법의 배정을 시작점에 추가

재고 (B)
  --subsets 0     86셀 전체, 반복 r마다 (GP 샘플이 반복마다 다름)
  --subsets K     64셀 부분집합 K개 × 반복 0 (결정 18과 같은 재고 크기, 시드 고정)

실무 단위 (E): 팩 평균 수명(사이클) = 팩별 K × 5, 재고 전체 누적 용량 V(Ah·사이클)

사용
  python src/analysis_assembly_10n.py --reps $(seq 0 19) --workers 6
  python src/analysis_assembly_10n.py --subsets 200 --workers 6
결과: results/analysis_10n/{full|subsets}.csv, 화면 요약
"""
from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

EOL = 1.44
N0 = 10
METHODS = ("current", "point_teol", "mean_curve", "ev", "true_sort", "oracle")
SUBSET_SIZE, SUBSET_SEED = 64, 20261208

_G = {}


def _init(C, T, cfg_dict, tag):
    from common.search import SearchConfig
    _G.update(C=C, T=T, cfg=SearchConfig(**cfg_dict), tag=tag)


def _pack_life_cycles(C, labels, n_vec):
    """팩별 수명(사이클) 평균. 팩 K(측정점 수) × 5."""
    from common.pack import PackScorer, packs_from_labels
    sc = PackScorer(C, n_vec, EOL)
    return float(np.mean([5 * sc.eol(p) for p in packs_from_labels(labels)]))


def compare_once(C, T, Q, t_eol, pack, cfg, seed, *, with_oracle=True):
    """한 재고(C, Q는 이미 그 재고의 행만)에서 방법별 배정과 진짜 V."""
    import stage4_pack_assembly as S4
    from common.pack import PackScorer
    from common.search import sorted_start
    N = C.shape[0]
    n_vec = np.full(N, N0)
    scorer_true = PackScorer(C, n_vec, EOL)
    rng = lambda k: np.random.default_rng([seed, k])          # noqa: E731
    labels, secs = {}, {}

    t0 = time.perf_counter()
    labels["current"] = sorted_start(C[:, 1], pack, N)
    med = np.median(np.where(np.isnan(t_eol), np.inf, t_eol), axis=1)
    labels["point_teol"] = sorted_start(med, pack, N)
    labels["true_sort"] = sorted_start(T, pack, N)
    secs["sort"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    mean_q = Q.mean(axis=1).astype(float)
    try:
        labels["mean_curve"] = S4.assemble_oracle(mean_q, n_vec, pack, cfg, rng(1), scores=med).labels
    except ValueError:                                    # 평균 궤적이 범위 안에서 1.44 미만이 안 될 때
        labels["mean_curve"] = None
    secs["mean_curve"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    labels["ev"] = S4.assemble_expected(Q, n_vec, pack, cfg, rng(2), t_eol=t_eol).labels
    secs["ev"] = time.perf_counter() - t0

    V = {m: (scorer_true.labels(a) if a is not None else np.nan) for m, a in labels.items()}
    if with_oracle:
        t0 = time.perf_counter()
        extras = tuple((m, a) for m, a in labels.items() if a is not None)
        vo10 = S4.assemble_oracle(C, n_vec, pack, cfg, rng(3), extra_starts=extras, scores=T).value
        vo0 = S4.assemble_oracle(C, 0, pack, cfg, rng(4), extra_starts=extras, scores=T).value
        V["oracle"] = max(vo10, max(v for v in V.values() if np.isfinite(v)))
        V["oracle_n0"] = max(vo0, V["oracle"])
        secs["oracle"] = time.perf_counter() - t0
    life = {m: (_pack_life_cycles(C, a, n_vec) if a is not None else np.nan) for m, a in labels.items()}
    return V, life, secs


def _job(args):
    kind, pack, rep, idx = args
    from common.samples import load_samples
    C, T, cfg = _G["C"], _G["T"], _G["cfg"]
    S = load_samples(rep, np.full(C.shape[0], N0), tag=_G["tag"])
    if idx is not None:
        idx = np.asarray(idx)
        C, T, Q, te = C[idx], T[idx], S.Q[idx], S.t_eol[idx]
    else:
        Q, te = S.Q, S.t_eol
    seed = 7000 + 100 * pack + rep if kind[0] == "full" else 9_000_000 + 100 * kind[1] + pack
    V, life, secs = compare_once(C, T, Q, te, pack, cfg, seed)
    row = {"inventory": kind[0], "subset": kind[1], "pack_size": pack, "rep": rep, "n_cells": len(C)}
    for m, v in V.items():
        row[f"V_{m}"] = v
    for m, v in life.items():
        row[f"life_{m}"] = v
    row.update({f"sec_{k}": v for k, v in secs.items()})
    return row


def subsets(n_total, k, size=SUBSET_SIZE, seed=SUBSET_SEED):
    g = np.random.default_rng(seed)
    return [np.sort(g.choice(n_total, size, replace=False)) for _ in range(k)]


def add_metrics(df):
    """현행 대비 V 증가율(%)과 Oracle(n=0) 대비 regret(%)."""
    for m in ("current", "point_teol", "mean_curve", "ev", "true_sort", "oracle"):
        df[f"gain_{m}"] = 100 * (df[f"V_{m}"] / df["V_current"] - 1)
        df[f"R_{m}"] = 100 * (1 - df[f"V_{m}"] / df["V_oracle_n0"])
    df["closure_ev"] = 100 * (df["V_ev"] - df["V_current"]) / (df["V_oracle"] - df["V_current"])
    return df


def report(df):
    import pandas as pd
    pd.set_option("display.width", 200)
    ms = ["current", "point_teol", "mean_curve", "ev", "true_sort", "oracle"]
    print("\n== 현행(Current-only) 대비 재고 누적 용량 증가율 (%) 평균 [하위 5%]")
    rows = []
    for k, g in df.groupby("pack_size"):
        r = {"pack_size": k, "n": len(g)}
        for m in ms[1:]:
            r[m] = f"{g[f'gain_{m}'].mean():.1f} [{g[f'gain_{m}'].quantile(.05):.1f}]"
        rows.append(r)
    print(pd.DataFrame(rows).set_index("pack_size").to_string())
    print("\n== Oracle(n=0) 대비 총 regret R (%) 평균")
    print(df.groupby("pack_size")[[f"R_{m}" for m in ms]].mean().round(1).to_string())
    print("\n== ev가 이긴 비율 (%)  vs current / point_teol / mean_curve")
    w = df.groupby("pack_size").apply(lambda g: pd.Series({
        "vs_current": 100 * (g.V_ev > g.V_current).mean(),
        "vs_point_teol": 100 * (g.V_ev > g.V_point_teol).mean(),
        "vs_mean_curve": 100 * (g.V_ev > g.V_mean_curve).mean()}))
    print(w.round(0).to_string())
    print("\n== 팩 평균 수명 (사이클)")
    print(df.groupby("pack_size")[[f"life_{m}" for m in ms[:-1]]].mean().round(1).to_string())
    print("\n== 격차 축소율 (ev, %) 평균:", df.groupby("pack_size")["closure_ev"].mean().round(1).to_dict())


def main(argv=None):
    p = argparse.ArgumentParser(description="10사이클 시점 재조립 방법 비교 (탐색적)")
    p.add_argument("--reps", type=int, nargs="+", default=[0])
    p.add_argument("--pack-size", type=int, nargs="+", default=[4, 8, 12, 16])
    p.add_argument("--subsets", type=int, default=0, help="0이면 86셀 전체. K면 64셀 부분집합 K개(반복 0)")
    p.add_argument("--config", default="configs/search.yaml")
    p.add_argument("--tag", default="main")
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args(argv)

    import pandas as pd
    from common.search import SearchConfig
    from config import PROCESSED_DIR, RESULTS_DIR
    C = np.load(PROCESSED_DIR / "C_full.npz")["C_full"].astype(float)
    T = np.load(PROCESSED_DIR / "T_eol.npy").astype(float)
    cfg = SearchConfig.from_yaml(a.config)
    out = RESULTS_DIR / "analysis_10n"
    out.mkdir(parents=True, exist_ok=True)
    name = "full" if a.subsets == 0 else f"subsets{a.subsets}"
    path = out / f"{name}.csv"
    done = pd.read_csv(path) if path.exists() else None

    if a.subsets == 0:
        jobs = [(("full", -1), k, r, None) for k in a.pack_size for r in a.reps]
    else:
        jobs = [(("subset", i), k, 0, idx) for i, idx in enumerate(subsets(C.shape[0], a.subsets))
                for k in a.pack_size]
    if done is not None:
        have = set(zip(done["subset"], done["pack_size"], done["rep"]))
        jobs = [j for j in jobs if (j[0][1], j[1], j[2]) not in have]
    print(f"작업 {len(jobs)}개 (이미 끝난 것 제외), 워커 {a.workers}", flush=True)

    rows = [] if done is None else done.to_dict("records")
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_init,
                             initargs=(C, T, cfg.to_dict(), a.tag)) as ex:
        for i, row in enumerate(ex.map(_job, jobs), 1):
            rows.append(row)
            if i % 10 == 0 or i == len(jobs):
                pd.DataFrame(rows).to_csv(path, index=False)          # 중간 저장(끊겨도 이어서)
                print(f"  {i}/{len(jobs)}  {time.perf_counter() - t0:.0f}s", flush=True)
    df = add_metrics(pd.DataFrame(rows))
    df.to_csv(path, index=False)
    report(df)
    print(f"\n저장: {path}")


if __name__ == "__main__":
    main()
