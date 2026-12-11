"""Deep Sorting 비교 (결정 13, 탐색적 분석, 12/8)

Deep Sorting(Wang et al. 2025, github wshuquan/Deep_sorting_of_reused_batteries)의 저자 코드를
고치지 않고 저자 환경(Python 3.8, numpy 1.21.5, scikit-learn 1.0.2)에서 돌린 군집 결과를
`data/processed/ds_groups.json`(battery_id 기준)으로 받아, 우리 팩 채점기로 평가한다.
저자가 저장한 지표(second_refinement 평균 수명 333.73, 군집 크기 17·11·17·10·7·5·15·4)와 완전히
일치하는 것을 확인했다.

Deep Sorting은 크기가 제각각인 군집 8개를 낸다(팩 크기 고정 아님). 고정 n직렬 팩으로 바꾸는 규칙:
  군집마다 사이클 6 용량 내림차순 → n개씩 묶음 → 남는 셀은 모두 모아 용량 순으로 n개씩 묶고,
  P = ⌊N/n⌋개를 채운 뒤 남는 셀은 미사용(결정 38).
즉 '누가 같은 팩에 들어가나'를 군집이 정하고, 군집 안 순서만 현행(용량)으로 정한다.
채점은 다른 방법과 같이 모든 셀 n_i = 10(Deep Sorting 자체는 충전 1회만 필요).

저자 시드(78825) 결과와 함께 KMeans 시드 0~49의 분포를 보고한다. 군집 수·시드가 같은 데이터에서
정해졌을 수 있어서다.

사용: python src/analysis_deep_sorting.py
"""
from __future__ import annotations

import json

import numpy as np

EOL = 1.44


def ds_labels(groups, cap, row_of, n):
    from common.pack import UNUSED
    N = len(cap)
    lab = np.full(N, UNUSED)
    p, pool = 0, []
    for g in groups:
        rows = sorted((row_of[b] for b in g), key=lambda i: -cap[i])
        k = len(rows) // n
        for j in range(k):
            lab[rows[j * n:(j + 1) * n]] = p
            p += 1
        pool += rows[k * n:]
    pool = sorted(pool, key=lambda i: -cap[i])
    while len(pool) >= n and p < N // n:
        lab[pool[:n]] = p
        pool = pool[n:]
        p += 1
    if p != N // n:
        raise ValueError("팩 수가 맞지 않는다")
    return lab


def main():
    import pandas as pd
    from common.pack import PackScorer
    from common.search import sorted_start
    from config import PROCESSED_DIR, RESULTS_DIR
    d = np.load(PROCESSED_DIR / "C_full.npz")
    C, ids = d["C_full"].astype(float), d["cell_ids"].astype(int)
    T = np.load(PROCESSED_DIR / "T_eol.npy").astype(float)
    js = json.loads((PROCESSED_DIR / "ds_groups.json").read_text(encoding="utf-8"))
    row_of = {int(b): i for i, b in enumerate(ids)}
    cap, n10 = C[:, 1], np.full(len(C), 10)
    rows = []
    for n in (4, 8, 12, 16):
        sc = PackScorer(C, n10, EOL)
        vcur = sc.labels(sorted_start(cap, n, len(C)))
        r = {"pack_size": n, "V_current": vcur,
             "gain_true_sort": 100 * (sc.labels(sorted_start(T, n, len(C))) / vcur - 1)}
        for step, groups in js["author"].items():
            r[f"gain_ds_{step}"] = 100 * (sc.labels(ds_labels(groups, cap, row_of, n)) / vcur - 1)
        seeds = {s: 100 * (sc.labels(ds_labels(g, cap, row_of, n)) / vcur - 1)
                 for s, g in js["seeds_second_refinement"].items() if s != str(js["author_seed"])}
        v = np.array(list(seeds.values()))
        r.update(ds_seed_mean=v.mean(), ds_seed_median=np.median(v), ds_seed_p05=np.percentile(v, 5),
                 ds_seed_p95=np.percentile(v, 95),
                 author_seed_pct=100 * (v < r["gain_ds_second"]).mean())
        rows.append(r)
    df = pd.DataFrame(rows)
    out = RESULTS_DIR / "analysis_10n"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "deep_sorting.csv", index=False)
    pd.set_option("display.width", 200)
    print("현행(사이클 6 용량 순) 대비 재고 누적 용량 증가율 (%), 모든 셀 n = 10으로 채점")
    print(df.drop(columns="V_current").round(1).to_string(index=False))
    print(f"\n저장: {out / 'deep_sorting.csv'}")


if __name__ == "__main__":
    main()
