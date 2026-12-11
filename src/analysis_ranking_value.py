"""순위 정확도 → 팩 성능 곡선 (탐색적 분석 C, 12/8)

10N 비교에서 '진짜 수명 순 정렬'이 Oracle의 1%p 이내였다 → 재조립 팩 성능은 수명 순위 정확도가
거의 결정한다. 이 관계를 곡선으로 정량화하고, 실제 진단 방법을 그 위에 점으로 찍는다.

1) 곡선: 진짜 수명의 정규 점수 z에 잡음 σ·ε를 더한 가상 예측으로 정렬 배정(sorted_start).
   σ마다 draws개 → (Spearman ρ, 현행 대비 재고 누적 용량 증가율 %, Oracle(n=0) 대비 regret %)
   모든 셀 n_i = 10(진단 비용 동일)으로 채점. ρ 구간(0.05)별 평균·5·95% 분위수
2) 점:
   current       사이클 6 용량으로 정렬 (현행)
   gp n          Stage 3 예측 수명 중앙값으로 정렬, 진단량 n = 10…40 (반복별)
                 net = 그 n으로 채점(진단 수명 비용 포함), free = n_i = 10으로 채점(비용 없음 가정)
   extra         --extra 이름=점수파일.npy (셀별 점수, 클수록 오래 삶; 예: Deep Sorting 군집 순위)

사용
  python src/analysis_ranking_value.py --reps $(seq 0 9)
결과: results/analysis_ranking/curve.csv, points.csv, ranking_value.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

EOL = 1.44
BUDGETS = (10, 15, 20, 25, 30, 35, 40)
SIGMAS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.25, 1.5, 2.0, 3.0, 5.0, np.inf)
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#666666"


def normal_scores(x):
    from scipy.stats import norm, rankdata
    return norm.ppf((rankdata(x) - 0.5) / len(x))


def spearman(a, b):
    from scipy.stats import spearmanr
    return float(spearmanr(a, b)[0])


def sorted_value(C, scores, pack, n_vec, thr=EOL):
    from common.pack import PackScorer
    from common.search import sorted_start
    lab = sorted_start(np.asarray(scores, float), pack, C.shape[0])
    return PackScorer(C, n_vec, thr).labels(lab)


def ridge_oof(X, y, folds):
    """fold 밖 예측(리지, 결측은 학습 fold 중앙값, 표준화·리지 강도도 학습 fold 안에서)."""
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    p = np.zeros(len(y))
    for k in np.unique(folds):
        tr, te = folds != k, folds == k
        m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          RidgeCV(alphas=np.logspace(-3, 4, 30))).fit(X[tr], y[tr])
        p[te] = m.predict(X[te])
    return p


def curve(C, T, pack, draws=200, seed=0, sigmas=SIGMAS, thr=EOL):
    """(sigma, rho, V) 행 목록. 모든 셀 n = 10."""
    g = np.random.default_rng([seed, pack])
    z = normal_scores(T)
    n10 = np.full(C.shape[0], 10)
    rows = []
    for s in sigmas:
        for _ in range(draws if s > 0 else 1):
            sc = g.standard_normal(len(T)) if np.isinf(s) else z + s * g.standard_normal(len(T))
            rows.append({"pack_size": pack, "sigma": s, "rho": spearman(sc, T),
                         "V": sorted_value(C, sc, pack, n10, thr)})
    return rows


def binned(df, width=0.05):
    import pandas as pd
    d = df.copy()
    d["bin"] = (np.floor(np.minimum(d["rho"], 1 - 1e-9) / width) * width + width / 2).round(3)
    g = d.groupby(["pack_size", "bin"])["gain"]
    return pd.DataFrame({"mean": g.mean(), "p05": g.quantile(.05), "p95": g.quantile(.95),
                         "n": g.size()}).reset_index()


def gp_points(C, T, packs, reps, load):
    """GP 예측 수명 중앙값 정렬: 진단량별 ρ와 V(net, free)."""
    rows = []
    N = C.shape[0]
    n10 = np.full(N, 10)
    for r in reps:
        for b in BUDGETS:
            nv = np.full(N, b)
            S = load(r, nv)
            med = np.median(np.where(np.isnan(S.t_eol), np.inf, S.t_eol), axis=1)
            rho = spearman(np.where(np.isinf(med), 1e9, med), T)
            for k in packs:
                rows.append({"point": f"gp{b}", "budget": b, "rep": r, "pack_size": k, "rho": rho,
                             "V_net": sorted_value(C, med, k, nv), "V_free": sorted_value(C, med, k, n10)})
    return rows


def plot(curve_b, pts, base, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    packs = sorted(base)
    fig, axes = plt.subplots(1, len(packs), figsize=(4.2 * len(packs), 4.2), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, k in zip(axes, packs):
        c = curve_b[curve_b.pack_size == k]
        ax.fill_between(c["bin"], c["p05"], c["p95"], color=BLUE, alpha=0.15, lw=0)
        ax.plot(c["bin"], c["mean"], color=BLUE, lw=2, label="정렬 배정 (가상 예측)")
        p = pts[pts.pack_size == k]
        cur = p[p.point == "current"].iloc[0]
        ax.plot(cur.rho, cur.gain_net, "s", color=GRAY, ms=8, label="현행 (용량 순)")
        gp = p[p.point.str.startswith("gp")].groupby("budget")[["rho", "gain_net", "gain_free"]].mean()
        ax.plot(gp.rho, gp.gain_free, "o", mfc="white", mec=ORANGE, mew=1.5, ms=8,
                label="GP 예측 (진단 비용 없음)")
        ax.plot(gp.rho, gp.gain_net, "o", color=ORANGE, ms=8, label="GP 예측 (진단 비용 포함)")
        for b, row in gp.iterrows():
            if b in (10, 25, 40):
                ax.annotate(f"{b}", (row.rho, row.gain_net), textcoords="offset points", xytext=(6, -10),
                            fontsize=8, color="#191919")
        for _, row in p[p.point == "ridge"].iterrows():
            ax.plot(row.rho, row.gain_net, "D", color="#191919", ms=7, label="선형 회귀 (같은 특징, 10사이클)")
        for _, row in p[p.point.str.startswith("deep_sorting")].iterrows():
            ls = "--" if row.point.endswith("author") else ":"
            lab = "Deep Sorting (저자 시드)" if row.point.endswith("author") else "Deep Sorting (시드 50개 평균)"
            ax.axhline(row.gain_net, color="#191919", ls=ls, lw=1, label=lab)
        for _, row in p[p.point.str.startswith("extra:")].iterrows():
            ax.plot(row.rho, row.gain_net, "D", color="#191919", ms=6)
            ax.annotate(row.point[6:], (row.rho, row.gain_net), textcoords="offset points", xytext=(6, 4),
                        fontsize=8)
        ax.axhline(0, color=GRAY, lw=0.8)
        ax.set_xlim(0, 1.03)
        ax.set_title(f"{k}직렬")
        ax.set_xlabel("수명 순위 정확도 (Spearman ρ)")
        ax.grid(alpha=0.25, lw=0.5)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("현행 대비 재고 누적 용량 증가 (%)")
    axes[0].legend(fontsize=7.5, loc="upper left", frameon=False)
    fig.suptitle("수명 순위 정확도가 재조립 팩 성능을 결정한다 (Deep Sorting 86셀, EOL 60%)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    return path


def plot_lfp(curve_b, cur_pts, path):
    """LFP(UConn) 곡선: 현행 점만 (GP 예측은 LFP에 없음)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    packs = sorted(curve_b.pack_size.unique())
    fig, axes = plt.subplots(1, len(packs), figsize=(4.2 * len(packs), 4.2), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, k in zip(axes, packs):
        c = curve_b[curve_b.pack_size == k]
        ax.fill_between(c["bin"], c["p05"], c["p95"], color=BLUE, alpha=0.15, lw=0)
        ax.plot(c["bin"], c["mean"], color=BLUE, lw=2, label="정렬 배정 (가상 예측)")
        r = cur_pts[cur_pts.pack_size == k].iloc[0]
        ax.plot(r.rho, 0, "s", color=GRAY, ms=8, label="현행 (용량 순)")
        ax.axhline(0, color=GRAY, lw=0.8)
        ax.set_xlim(-0.5, 1.03)
        ax.set_title(f"{k}직렬 (팩 {int(r.n_packs)}개)")
        ax.set_xlabel("수명 순위 정확도 (Spearman ρ)")
        ax.grid(alpha=0.25, lw=0.5)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("현행 대비 재고 누적 용량 증가 (%)")
    axes[0].legend(fontsize=8, loc="upper left", frameon=False)
    fig.suptitle("LFP에서도 같은 관계 (UConn 24셀, 2차 수명 0.5C, EOL 0.72Ah)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    return path


def _korean_font():
    import matplotlib
    from matplotlib import font_manager
    names = [f.name for f in font_manager.fontManager.ttflist]
    for want in ("NanumGothic", "Noto Sans CJK KR", "Noto Sans KR", "Malgun Gothic", "AppleGothic", "CJK"):
        hit = next((n for n in names if want in n), None)
        if hit:
            matplotlib.rcParams["font.family"] = hit
            return hit
    print("한글 글꼴이 없어 그림의 한글이 깨질 수 있음: sudo apt install fonts-nanum 또는 conda install -c conda-forge font-ttf-nanum")
    return None
    matplotlib.rcParams["axes.unicode_minus"] = False


def main(argv=None):
    p = argparse.ArgumentParser(description="순위 정확도 → 팩 성능 곡선 (탐색적)")
    p.add_argument("--reps", type=int, nargs="+", default=[0])
    p.add_argument("--pack-size", type=int, nargs="+", default=[4, 8, 12, 16])
    p.add_argument("--draws", type=int, default=200)
    p.add_argument("--tag", default="main")
    p.add_argument("--extra", nargs="*", default=[], help="이름=셀별점수.npy (클수록 오래 삶)")
    p.add_argument("--no-gp", action="store_true", help="GP 점 생략(예측 샘플 없이 점검할 때)")
    p.add_argument("--lfp-packs", type=int, nargs="*", default=[4, 8], help="LFP 곡선 팩 크기(빈 값이면 생략)")
    a = p.parse_args(argv)

    import pandas as pd
    import json
    import stage4_pack_assembly as S4
    from common.samples import load_samples
    from common.search import SearchConfig
    from config import PROCESSED_DIR, RESULTS_DIR
    C = np.load(PROCESSED_DIR / "C_full.npz")["C_full"].astype(float)
    T = np.load(PROCESSED_DIR / "T_eol.npy").astype(float)
    out = RESULTS_DIR / "analysis_ranking"
    out.mkdir(parents=True, exist_ok=True)
    N = C.shape[0]
    n10 = np.full(N, 10)
    cfg = SearchConfig.from_yaml("configs/search.yaml")

    base = {}
    for k in a.pack_size:
        vo = S4.assemble_oracle(C, 0, k, cfg, np.random.default_rng([1, k]), scores=T).value
        base[k] = {"V_cur": sorted_value(C, C[:, 1], k, n10), "V_O": vo}
        print(f"{k}직렬: V_O {vo:,.0f}  현행 {base[k]['V_cur']:,.0f}", flush=True)

    rows = []
    for k in a.pack_size:
        rows += curve(C, T, k, a.draws)
        print(f"곡선 {k}직렬 완료", flush=True)
    cdf = pd.DataFrame(rows)
    cdf["gain"] = 100 * (cdf["V"] / cdf.pack_size.map(lambda k: base[k]["V_cur"]) - 1)
    cdf["R"] = 100 * (1 - cdf["V"] / cdf.pack_size.map(lambda k: base[k]["V_O"]))
    cdf.to_csv(out / "curve.csv", index=False)
    cb = binned(cdf)

    prow = []
    for k in a.pack_size:
        prow.append({"point": "current", "budget": 10, "rep": -1, "pack_size": k,
                     "rho": spearman(C[:, 1], T), "V_net": base[k]["V_cur"], "V_free": base[k]["V_cur"]})
        for spec in a.extra:
            name, f = spec.split("=", 1)
            sc = np.load(f).astype(float)
            prow.append({"point": f"extra:{name}", "budget": 10, "rep": -1, "pack_size": k, "rho": spearman(sc, T),
                         "V_net": sorted_value(C, sc, k, n10), "V_free": sorted_value(C, sc, k, n10)})
    # 선형 회귀(Stage 2 S7b, 10사이클, folds.csv fold 밖 예측): GP와 같은 입력·같은 fold
    fz = np.load(PROCESSED_DIR / "features_v2.npz", allow_pickle=True)
    ids = np.load(PROCESSED_DIR / "C_full.npz")["cell_ids"].astype(int)
    names = list(fz["feature_names"])
    s7b = json.loads((RESULTS_DIR / "stage2_final_features.json").read_text(encoding="utf-8"))["main"]["features"]
    Xr = fz["X"][:, 0, [names.index(f) for f in s7b]]
    folds = pd.read_csv(PROCESSED_DIR / "folds.csv").set_index("cell_id").loc[ids, "fold"].to_numpy()
    rp = ridge_oof(Xr, np.log(T), folds)
    for k in a.pack_size:
        v = sorted_value(C, rp, k, n10)
        prow.append({"point": "ridge", "budget": 10, "rep": -1, "pack_size": k, "rho": spearman(rp, T),
                     "V_net": v, "V_free": v})
    # Deep Sorting(결정 13): 저자 시드와 시드 50개 평균. 순위가 아니라 군집이라 ρ 없음
    dsf = PROCESSED_DIR / "ds_groups.json"
    if dsf.exists():
        from analysis_deep_sorting import ds_labels
        from common.pack import PackScorer
        js = json.loads(dsf.read_text(encoding="utf-8"))
        row_of = {int(b): i for i, b in enumerate(ids)}
        for k in a.pack_size:
            sc_t = PackScorer(C, n10, EOL)
            va = sc_t.labels(ds_labels(js["seeds_second_refinement"][str(js["author_seed"])], C[:, 1], row_of, k))
            vs = np.mean([sc_t.labels(ds_labels(g, C[:, 1], row_of, k))
                          for sd, g in js["seeds_second_refinement"].items() if sd != str(js["author_seed"])])
            prow.append({"point": "deep_sorting_author", "budget": 1, "rep": -1, "pack_size": k, "rho": np.nan,
                         "V_net": va, "V_free": va})
            prow.append({"point": "deep_sorting_seedmean", "budget": 1, "rep": -1, "pack_size": k, "rho": np.nan,
                         "V_net": vs, "V_free": vs})
    if not a.no_gp:
        prow += gp_points(C, T, a.pack_size, a.reps, lambda r, nv: load_samples(r, nv, tag=a.tag))
    pdf = pd.DataFrame(prow)
    for col in ("net", "free"):
        pdf[f"gain_{col}"] = 100 * (pdf[f"V_{col}"] / pdf.pack_size.map(lambda k: base[k]["V_cur"]) - 1)
        pdf[f"R_{col}"] = 100 * (1 - pdf[f"V_{col}"] / pdf.pack_size.map(lambda k: base[k]["V_O"]))
    pdf.to_csv(out / "points.csv", index=False)

    pd.set_option("display.width", 200)
    print("\n== 곡선: ρ 구간별 현행 대비 증가율(%) 평균 (팩 크기별)")
    piv = cb.pivot(index="bin", columns="pack_size", values="mean").round(1)
    print(piv[piv.index >= 0.3].to_string())
    print("\n== 점: 평균 ρ, 현행 대비 증가율(%) net / free")
    s = pdf.groupby(["pack_size", "point"])[["rho", "gain_net", "gain_free", "R_net"]].mean().round(3)
    print(s.to_string())
    slope = []
    for k in a.pack_size:
        c = cdf[(cdf.pack_size == k) & (cdf.rho.between(0.5, 0.95))]
        b = np.polyfit(c.rho, c.gain, 1)[0]
        slope.append(f"{k}직렬 {b / 10:.1f}%p")
    print("\n== ρ 0.5~0.95 구간 기울기: ρ 0.1 증가당 현행 대비 증가율 " + ", ".join(slope))
    _korean_font()
    print(f"\n그림: {plot(cb, pdf, base, out / 'ranking_value.png')}")

    # LFP(UConn) 곡선: 같은 정의, EOL은 파일의 eol_Ah
    uf = PROCESSED_DIR / "uconn" / "C_uconn.npz"
    if a.lfp_packs and uf.exists():
        u = np.load(uf, allow_pickle=True)
        CL, TL = u["C_full"].astype(float), np.load(PROCESSED_DIR / "uconn" / "T_eol_uconn.npy").astype(float)
        thr = float(u["eol_Ah"])
        nL = np.full(len(CL), 10)
        lrows, cur = [], []
        for k in a.lfp_packs:
            vcur = sorted_value(CL, CL[:, 1], k, nL, thr)
            r = pd.DataFrame(curve(CL, TL, k, max(a.draws, 300), thr=thr))
            r["gain"] = 100 * (r["V"] / vcur - 1)
            lrows.append(r)
            cur.append({"pack_size": k, "rho": spearman(CL[:, 1], TL), "n_packs": len(CL) // k})
        ldf = pd.concat(lrows)
        ldf.to_csv(out / "curve_lfp.csv", index=False)
        lb = binned(ldf, width=0.1)
        print("\n== LFP 곡선 (ρ 0.1 구간별 현행 대비 %)")
        print(lb.pivot(index="bin", columns="pack_size", values="mean").round(1).to_string())
        print(f"LFP 현행 ρ = {cur[0]['rho']:.2f}")
        print(f"그림: {plot_lfp(lb, pd.DataFrame(cur), out / 'ranking_value_lfp.png')}")
    print(f"저장: {out}/curve.csv, points.csv")


if __name__ == "__main__":
    main()
