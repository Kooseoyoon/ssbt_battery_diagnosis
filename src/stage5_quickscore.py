"""Stage 5 결과 예비 채점과 방향 탐색 (탐색적 분석, 12/7)

Stage 7 전에 Stage 5 기록의 공통 지점 배정(point_assign)을 진짜 미래(C_full)로 채점해
주장 방향을 고르는 데 필요한 네 가지를 낸다. 기준선 갱신(결정 29) 전이라 확정값이 아니다.

  1. 팩 크기별 양상           R = R_diag + R_assign (7지점, 방법 5개)
  2. 모델 E[V]가 실제를 따라가나  point_ev(모델 기대 팩 성능) vs 실제 V, 경제적 중단 규칙(S1형) 모의
  3. 같은 진단량의 R_assign      진단 비용을 뺀 정보 효과. R_nocost = 진단 수명 소모가 없다고 본 총 regret
  4. Current-only 대비 격차 축소율 (V_method − V_cur) / (V_O − V_cur)

정의
  V_O        모든 셀 n_i = 0, 탐색 기준선(같은 팩 크기의 모든 지점 배정을 시작점에 추가)
  V_O(n)     그 지점 n_vec를 유지한 탐색 기준선(평가 배정을 시작점에 넣어 R_assign ≥ 0)
  V_cur      Current-only(사이클 6 용량 내림차순 → 상위 P·n개를 차례로 묶음), n_i = 10
  R_nocost   (V_O − V(A, n_i = 10 고정)) / V_O : 추가 진단이 수명을 쓰지 않았다면(비파괴 진단 가정)
  S1형 규칙   지점 i(≥ 1)에서 모델 E[V]가 직전 지점보다 오르지 않으면 i에서 멈춤(진짜 미래 미사용)

사용
  python src/stage5_quickscore.py --reps 0                 # 반복 0만, 워커 4
  python src/stage5_quickscore.py --reps $(seq 0 19) --workers 16   # 본 실행 끝난 뒤 전체
결과: results/stage5/{tag}/quickscore/points.csv, summary.csv, stop_rule.csv, 화면 요약
Oracle 결과는 oracle_cache.json에 쌓아 다시 돌릴 때 재사용한다.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

EOL = 1.44
POINT_BUDGETS = (10, 15, 20, 25, 30, 35, 40)
NAME_RE = re.compile(r"^(?P<method>[a-z]+)_n(?P<pack>\d+)_r(?P<rep>\d+)\.npz$")


# ================================================================ 입력

def find_runs(run_dir, reps=None, packs=None, methods=None):
    """완료된 실행 npz 목록 [(method, pack, rep, path)]. _partial은 제외."""
    out = []
    for p in sorted(Path(run_dir).glob("*.npz")):
        m = NAME_RE.match(p.name)
        if not m:
            continue
        method, pack, rep = m["method"], int(m["pack"]), int(m["rep"])
        if (reps is not None and rep not in reps) or (packs is not None and pack not in packs) \
                or (methods is not None and method not in methods):
            continue
        out.append((method, pack, rep, p))
    return out


def _nkey(pack, n_vec):
    return f"{pack}:" + hashlib.sha1(np.asarray(n_vec, dtype=np.int64).tobytes()).hexdigest()[:16]


# ================================================================ Oracle (병렬, 캐시)

_G = {}


def _init(C, T, cfg_dict):
    from common.search import SearchConfig
    _G.update(C=C, T=T, cfg=SearchConfig(**cfg_dict))


def _oracle_job(args):
    key, pack, n_vec, extras, seed = args
    import stage4_pack_assembly as S4
    res = S4.assemble_oracle(_G["C"], n_vec, pack, _G["cfg"], np.random.default_rng(seed),
                             extra_starts=extras, scores=_G["T"])
    return key, float(res.value)


def oracle_values(jobs, C, T, cfg, workers, cache):
    """jobs: [(key, pack, n_vec, extras, seed)]. cache에 없는 것만 계산."""
    todo = [j for j in jobs if j[0] not in cache]
    if not todo:
        return cache
    t0 = time.perf_counter()
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init,
                                 initargs=(C, T, cfg.to_dict())) as ex:
            for i, (k, v) in enumerate(ex.map(_oracle_job, todo), 1):
                cache[k] = v
                if i % 10 == 0 or i == len(todo):
                    print(f"  Oracle {i}/{len(todo)}  {time.perf_counter() - t0:.0f}s", flush=True)
    else:
        _init(C, T, cfg.to_dict())
        for i, j in enumerate(todo, 1):
            k, v = _oracle_job(j)
            cache[k] = v
            if i % 10 == 0 or i == len(todo):
                print(f"  Oracle {i}/{len(todo)}  {time.perf_counter() - t0:.0f}s", flush=True)
    return cache


# ================================================================ 채점

def score(runs, C, T, cfg, *, workers=4, cache=None, seed=0):
    """공통 지점별 채점 행 목록과 팩 크기별 기준값 dict를 돌려준다."""
    from common.pack import PackScorer
    from common.search import sorted_start
    cache = {} if cache is None else cache
    N = C.shape[0]
    data = {(m, k, r): np.load(p) for m, k, r, p in runs}
    packs = sorted({k for _, k, _ in data})

    # 1) 팩 크기별 V_O(0)와 V_O(10): 그 팩 크기의 모든 지점 배정을 시작점으로(중복은 이름이 같아 제거)
    jobs = []
    for k in packs:
        extras, seen = [], set()
        for (m, kk, r), z in data.items():
            if kk != k:
                continue
            for a in z["point_assign"]:
                h = hashlib.sha1(np.asarray(a, np.int64).tobytes()).hexdigest()[:12]
                if h not in seen:
                    seen.add(h)
                    extras.append((f"pt_{h}", np.asarray(a, dtype=int)))
        jobs.append((f"VO0:{k}:{len(extras)}", k, np.zeros(N, int), tuple(extras), seed))
        jobs.append((f"VO10:{k}:{len(extras)}", k, np.full(N, 10), tuple(extras), seed + 1))
    oracle_values(jobs, C, T, cfg, workers, cache)
    base = {}
    for k in packs:
        vo0 = max(v for key, v in cache.items() if key.startswith(f"VO0:{k}:"))
        vo10 = max(v for key, v in cache.items() if key.startswith(f"VO10:{k}:"))
        cur = sorted_start(C[:, 1], k, N)
        v_cur = PackScorer(C, 10, EOL).labels(cur)
        base[k] = {"V_O": vo0, "V_O10": vo10, "V_cur": v_cur, "R_cur": (vo0 - v_cur) / vo0}

    # 2) 지점별 V_O(n): 평가 배정을 시작점으로. 같은 (팩, n_vec, 배정)은 한 번만
    jobs = []
    for (m, k, r), z in data.items():
        for i, (nv, a) in enumerate(zip(z["point_n_vec"], z["point_assign"])):
            h = hashlib.sha1(np.asarray(a, np.int64).tobytes()).hexdigest()[:12]
            jobs.append((f"VOn:{_nkey(k, nv)}:{h}", k, np.asarray(nv, int),
                         (("method", np.asarray(a, int)),), seed + 2))
    oracle_values(jobs, C, T, cfg, workers, cache)

    rows = []
    scorers = {}
    for (m, k, r), z in data.items():
        b = base[k]
        evs = z["point_ev"] if "point_ev" in z.files else np.full(len(z["point_assign"]), np.nan)
        for i, (nv, a) in enumerate(zip(z["point_n_vec"], z["point_assign"])):
            nv = np.asarray(nv, int)
            key_n = _nkey(k, nv)
            if key_n not in scorers:
                scorers[key_n] = PackScorer(C, nv, EOL)
            v = scorers[key_n].labels(a)
            h = hashlib.sha1(np.asarray(a, np.int64).tobytes()).hexdigest()[:12]
            von = max(cache[f"VOn:{key_n}:{h}"], v)
            v_nc = PackScorer(C, 10, EOL).labels(a) if i else v
            vo = b["V_O"]
            rows.append({
                "method": m, "pack_size": k, "rep": r, "point": i,
                "budget": int(nv.sum()) // N if nv.sum() % N == 0 else nv.sum() / N,
                "V": v, "V_O": vo, "V_On": von,
                "R": (vo - v) / vo, "R_diag": (vo - von) / vo, "R_assign": (von - v) / vo,
                "R_nocost": (vo - v_nc) / vo,
                "closure": (v - b["V_cur"]) / (vo - b["V_cur"]),
                "R_cur": b["R_cur"], "ev_model": float(evs[i]),
                "gini_extra": _gini(nv - 10),
            })
    return rows, base


def _gini(x):
    x = np.sort(np.asarray(x, float))
    if x.sum() == 0:
        return 0.0
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1) @ x / (n * x.sum()))


# ================================================================ 요약

def stop_rule(rows):
    """S1형: 지점 i(≥ 1)에서 모델 E[V]가 직전보다 오르지 않으면 i에서 멈춤. 실행마다 한 줄."""
    import pandas as pd
    df = pd.DataFrame(rows).sort_values(["method", "pack_size", "rep", "point"])
    out = []
    for (m, k, r), g in df.groupby(["method", "pack_size", "rep"]):
        ev, R = g["ev_model"].to_numpy(), g["R"].to_numpy()
        stop = len(ev) - 1
        for i in range(1, len(ev)):
            if not ev[i] > ev[i - 1]:
                stop = i
                break
        best = int(np.argmin(R))
        out.append({"method": m, "pack_size": k, "rep": r,
                    "stop_point": stop, "stop_budget": POINT_BUDGETS[stop], "R_at_stop": R[stop],
                    "R_10N": R[0], "R_40N": R[-1], "best_point_true": best,
                    "best_budget_true": POINT_BUDGETS[best], "R_best_true": R[best],
                    "ev_true_spearman": _spearman(ev, -R)})
    return pd.DataFrame(out)


def _spearman(a, b):
    from scipy.stats import spearmanr
    if np.isnan(a).any() or np.std(a) == 0 or np.std(b) == 0:
        return np.nan
    return float(spearmanr(a, b)[0])


def summarize(rows):
    import pandas as pd
    df = pd.DataFrame(rows)
    cols = ["R", "R_diag", "R_assign", "R_nocost", "closure"]
    s = df.groupby(["pack_size", "method", "point"])[cols].agg(["mean", "std", "count"])
    s.columns = [f"{a}_{b}" for a, b in s.columns]
    return s.reset_index()


def print_report(rows, base, stops):
    import pandas as pd
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print("\n== 팩 크기별 기준값")
    for k, b in sorted(base.items()):
        print(f"  {k:2d}직렬  V_O {b['V_O']:,.0f}  V_O(10) {b['V_O10']:,.0f}  "
              f"Current-only R {100 * b['R_cur']:.1f}%")
    for metric, title in (("R", "1. 총 regret R (%)"), ("R_assign", "3. 배정 손실 R_assign (%)"),
                          ("R_nocost", "3'. 진단 비용 없을 때 R_nocost (%)"),
                          ("closure", "4. Current-only 대비 격차 축소율 (%)")):
        print(f"\n== {title}  평균 (반복 수 = 괄호), 열 = 10N…40N")
        t = df.pivot_table(index=["pack_size", "method"], columns="point", values=metric, aggfunc="mean")
        n = df.groupby(["pack_size", "method"])["rep"].nunique()
        t = (100 * t).round(1)
        t.columns = [f"{b}N" for b in POINT_BUDGETS[:t.shape[1]]]
        t["reps"] = n
        print(t.to_string())
    print("\n== R_diag (%) 평균: 진단에 쓴 수명의 손실")
    t = df.pivot_table(index=["pack_size", "method"], columns="point", values="R_diag", aggfunc="mean")
    t.columns = [f"{b}N" for b in POINT_BUDGETS[:t.shape[1]]]
    print((100 * t).round(1).to_string())
    print("\n== 2. 모델 E[V] vs 실제: S1형 중단 규칙 (진짜 미래 미사용)")
    g = stops.groupby(["pack_size", "method"]).agg(
        stop_budget=("stop_budget", "mean"), R_at_stop=("R_at_stop", "mean"),
        R_10N=("R_10N", "mean"), R_40N=("R_40N", "mean"),
        best_budget_true=("best_budget_true", "mean"), ev_true_rho=("ev_true_spearman", "mean"))
    for c in ("R_at_stop", "R_10N", "R_40N"):
        g[c] = (100 * g[c]).round(1)
    print(g.round(2).to_string())


# ================================================================ CLI

def main(argv=None):
    p = argparse.ArgumentParser(description="Stage 5 예비 채점 (탐색적)")
    p.add_argument("--reps", type=int, nargs="+", default=[0])
    p.add_argument("--pack-size", type=int, nargs="+", default=None)
    p.add_argument("--methods", nargs="+", default=None)
    p.add_argument("--tag", default="main")
    p.add_argument("--config", default="configs/search.yaml")
    p.add_argument("--workers", type=int, default=4, help="Oracle 병렬 수. 본 실행 중이면 작게")
    a = p.parse_args(argv)

    from common.search import SearchConfig
    from config import PROCESSED_DIR, RESULTS_DIR
    run_dir = RESULTS_DIR / "stage5" / a.tag
    out = run_dir / "quickscore"
    out.mkdir(parents=True, exist_ok=True)
    runs = find_runs(run_dir, set(a.reps), set(a.pack_size) if a.pack_size else None,
                     set(a.methods) if a.methods else None)
    if not runs:
        raise SystemExit(f"{run_dir}에 조건에 맞는 완료 실행이 없다")
    have = {}
    for m, k, r, _ in runs:
        have.setdefault((k, r), set()).add(m)
    print(f"실행 {len(runs)}개: " + ", ".join(f"{k}직렬 r{r}({len(ms)}방법)" for (k, r), ms in sorted(have.items())))

    C = np.load(PROCESSED_DIR / "C_full.npz")["C_full"].astype(float)
    T = np.load(PROCESSED_DIR / "T_eol.npy")
    cfg = SearchConfig.from_yaml(a.config)
    cache_path = out / "oracle_cache.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    try:
        rows, base = score(runs, C, T, cfg, workers=a.workers, cache=cache)
    finally:
        cache_path.write_text(json.dumps(cache))
    import pandas as pd
    pd.DataFrame(rows).to_csv(out / "points.csv", index=False)
    summarize(rows).to_csv(out / "summary.csv", index=False)
    stops = stop_rule(rows)
    stops.to_csv(out / "stop_rule.csv", index=False)
    print_report(rows, base, stops)
    print(f"\n저장: {out}/points.csv, summary.csv, stop_rule.csv")


if __name__ == "__main__":
    main()
