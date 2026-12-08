"""발표용 그림 3장 (analysis_ranking_value.py 결과를 읽어 그림만 다시 그림, 계산 없음)

  (a) fig_ranking_curve.png   순위 정확도 → 팩 성능 곡선 + 현행 / 선형 회귀 / GP 10사이클 / Deep Sorting
  (b) fig_diagnosis_budget.png 진단량별 GP 정렬 성능: 진단 비용 포함 vs 비용 없음
  (c) fig_lfp_4s.png           LFP(UConn) 4직렬 곡선 + 현행
  (d) fig_breakeven.png        추가 진단 손익분기: 본전에 필요한 ρ 개선 vs 실제 ρ 개선 (5사이클당)
                               + breakeven.csv

입력: results/analysis_ranking/{curve.csv, points.csv, curve_lfp.csv}
  python src/plot_ranking_presentation.py
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analysis_ranking_value import BLUE, ORANGE, GRAY, binned, _korean_font  # noqa: E402

INK = "#191919"


def _style(ax):
    ax.grid(alpha=0.25, lw=0.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.axhline(0, color=GRAY, lw=0.8, zorder=1)


def fig_curve(cb, pts, path):
    import matplotlib.pyplot as plt
    packs = sorted(cb.pack_size.unique())
    fig, axes = plt.subplots(1, len(packs), figsize=(3.9 * len(packs), 4.3), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, k in zip(axes, packs):
        c = cb[cb.pack_size == k]
        ax.fill_between(c["bin"], c["p05"], c["p95"], color=BLUE, alpha=0.15, lw=0)
        ax.plot(c["bin"], c["mean"], color=BLUE, lw=2, label="수명 순 정렬 (정확도별)")
        p = pts[pts.pack_size == k]
        ds = p[p.point == "deep_sorting_seedmean"]
        if len(ds):
            y = ds.gain_net.iloc[0]
            ax.axhline(y, color=INK, ls=":", lw=1.2, label="Deep Sorting (시드 50개 평균)")
        cur = p[p.point == "current"].iloc[0]
        ax.plot(cur.rho, 0, "s", color=GRAY, ms=9, zorder=5, label="현행 (용량 순)")
        rg = p[p.point == "ridge"]
        if len(rg):
            r = rg.iloc[0]
            ax.plot(r.rho, r.gain_net, "D", color=INK, ms=8, zorder=5, label="선형 회귀 (같은 특징)")
        gp = p[p.point == "gp10"]
        if len(gp):
            g = gp[["rho", "gain_net"]].mean()
            ax.plot(g.rho, g.gain_net, "o", color=ORANGE, ms=11, mec="white", mew=1.5, zorder=6,
                    label="GP 예측 (본 연구)")
            ax.annotate(f"+{g.gain_net:.1f}%", (g.rho, g.gain_net), textcoords="offset points",
                        xytext=(-12, 9), ha="right", fontsize=10, color=INK, fontweight="bold")
        ax.set_xlim(0.2, 1.02)
        ax.set_title(f"{k}직렬", fontsize=12)
        ax.set_xlabel("수명 순위 정확도 (Spearman ρ)")
        _style(ax)
    axes[0].set_ylabel("현행 대비 재고 누적 용량 증가 (%)")
    axes[0].legend(fontsize=8, loc="upper left", frameon=False)
    fig.suptitle("재조립 팩 성능은 수명 순위 정확도의 볼록 함수", fontsize=13)
    fig.text(0.995, 0.005, "86셀 전체 재고, 모든 셀 10사이클 진단. 띠: 가상 예측 5~95%. GP는 반복 10회 평균",
             ha="right", va="bottom", fontsize=7.5, color=GRAY)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=220)
    plt.close(fig)
    return path


def fig_budget(pts, path):
    import matplotlib.pyplot as plt
    gp = pts[pts.point.str.startswith("gp")].groupby(["pack_size", "budget"])[["rho", "gain_net", "gain_free"]].mean()
    packs = sorted(gp.index.get_level_values(0).unique())
    fig, axes = plt.subplots(1, len(packs), figsize=(3.9 * len(packs), 4.3), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, k in zip(axes, packs):
        g = gp.loc[k]
        b = g.index.to_numpy()
        ax.plot(b, g.gain_free, "--o", color=ORANGE, mfc="white", mew=1.5, ms=7, lw=1.5,
                label="진단 비용 없다고 가정")
        ax.plot(b, g.gain_net, "-o", color=ORANGE, ms=7, lw=2, label="진단 비용 포함 (실제)")
        best = g.gain_net.idxmax()
        ax.annotate(f"최대 +{g.gain_net[best]:.1f}%\n({best}사이클)", (best, g.gain_net[best]),
                    textcoords="offset points", xytext=(10, 8), ha="left", fontsize=8.5, color=INK)
        ax.set_xticks(b)
        ax.set_xticklabels([f"{x}\nρ {g.rho[x]:.2f}" for x in b], fontsize=8)
        ax.set_title(f"{k}직렬", fontsize=12)
        ax.set_xlabel("셀당 진단 사이클 (GP 예측 정확도)")
        _style(ax)
    axes[0].set_ylabel("현행 대비 재고 누적 용량 증가 (%)")
    axes[0].legend(fontsize=8, loc="lower left", frameon=False)
    fig.suptitle("진단을 늘리면 예측은 조금 좋아지지만, 진단에 쓴 수명이 더 크다", fontsize=13)
    fig.text(0.995, 0.005, "86셀 전체 재고, GP 예측 수명 중앙값 정렬, 반복 10회 평균. 진단 비용: 진단 사이클만큼 2차 수명 감소",
             ha="right", va="bottom", fontsize=7.5, color=GRAY)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=220)
    plt.close(fig)
    return path


def fig_lfp(lb, cur_rho, n_packs, pack, path):
    import matplotlib.pyplot as plt
    c = lb[lb.pack_size == pack]
    fig, ax = plt.subplots(figsize=(5.6, 4.3))
    ax.fill_between(c["bin"], c["p05"], c["p95"], color=BLUE, alpha=0.15, lw=0)
    ax.plot(c["bin"], c["mean"], color=BLUE, lw=2, label="수명 순 정렬 (정확도별)")
    ax.plot(cur_rho, 0, "s", color=GRAY, ms=9, zorder=5, label="현행 (용량 순)")
    ax.annotate(f"현행 ρ {cur_rho:.2f}".replace("-", "−") + f"\n(용량 순위가 수명과 반대)", (cur_rho, 0), textcoords="offset points",
                xytext=(8, -32), fontsize=8.5, color=INK)
    for x in (0.55, 0.75, 0.95):
        hit = c.iloc[(c["bin"] - x).abs().argmin()]
        ax.annotate(f"+{hit['mean']:.0f}%", (hit["bin"], hit["mean"]), textcoords="offset points",
                    xytext=(-4, 6), ha="right", fontsize=9, color=INK)
    ax.set_xlim(-0.5, 1.02)
    ax.set_xlabel("수명 순위 정확도 (Spearman ρ)")
    ax.set_ylabel("현행 대비 재고 누적 용량 증가 (%)")
    ax.set_title(f"LFP에서도 같은 관계 ({pack}직렬, 팩 {n_packs}개)", fontsize=12)
    ax.legend(fontsize=8, loc="upper left", frameon=False)
    _style(ax)
    fig.text(0.995, 0.005, "UConn LFP 24셀, 2차 수명 0.5C, EOL 0.72Ah. 띠: 가상 예측 5~95%",
             ha="right", va="bottom", fontsize=7.5, color=GRAY)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=220)
    plt.close(fig)
    return path


def breakeven(curve, pts, lo=0.6, hi=0.8):
    """추가 진단 5사이클의 손익분기.
    기울기: 곡선 ρ lo~hi 구간 선형 적합(ρ 1당 현행 대비 %p)
    비용: 진단 비용 없음 가정과 포함의 차(gain_free - gain_net)를 진단량에 선형 적합 → 5사이클당 %p
    필요 Δρ = 비용 / 기울기. 실제 Δρ = GP 예측 ρ를 진단량에 선형 적합 → 5사이클당"""
    import pandas as pd
    gp = pts[pts.point.str.startswith("gp")].groupby(["pack_size", "budget"])[["rho", "gain_net", "gain_free"]].mean()
    rows = []
    for k in sorted(gp.index.get_level_values(0).unique()):
        c = curve[(curve.pack_size == k) & curve.rho.between(lo, hi)]
        slope = np.polyfit(c.rho, c.gain, 1)[0]
        g = gp.loc[k]
        b = g.index.to_numpy(float)
        cost5 = np.polyfit(b, g.gain_free - g.gain_net, 1)[0] * 5
        drho5 = np.polyfit(b, g.rho, 1)[0] * 5
        rows.append({"pack_size": k, "slope_per_0.1rho": slope / 10, "cost_per_5cyc": cost5,
                     "need_drho_per_5cyc": cost5 / slope, "actual_drho_per_5cyc": drho5,
                     "ratio_need_over_actual": (cost5 / slope) / drho5 if drho5 > 0 else np.inf})
    return pd.DataFrame(rows)


def fig_breakeven(be, path):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 4.3))
    x = np.arange(len(be))
    w = 0.36
    b1 = ax.bar(x - w / 2 - 0.01, be.need_drho_per_5cyc, w, color=GRAY, label="본전에 필요한 ρ 개선")
    b2 = ax.bar(x + w / 2 + 0.01, be.actual_drho_per_5cyc, w, color=ORANGE, label="실제 ρ 개선 (GP)")
    for bars in (b1, b2):
        for r in bars:
            ax.annotate(f"+{r.get_height():.3f}", (r.get_x() + r.get_width() / 2, r.get_height()),
                        textcoords="offset points", xytext=(0, 3), ha="center", fontsize=8.5, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{k}직렬" for k in be.pack_size])
    ax.set_ylabel("진단 5사이클 추가당 순위 정확도 개선 (Δρ)")
    ax.set_title(f"추가 진단의 손익분기: 필요한 개선의 약 1/{be.ratio_need_over_actual.median():.0f}만 얻는다", fontsize=12)
    ax.legend(fontsize=8.5, frameon=False, loc="upper right")
    ax.grid(axis="y", alpha=0.25, lw=0.5)
    ax.spines[["top", "right"]].set_visible(False)
    fig.text(0.995, 0.005, "필요 Δρ = 진단 비용(5사이클당 %p) ÷ 곡선 기울기(ρ 0.6~0.8). 실제 Δρ = GP ρ의 10~40사이클 선형 추세",
             ha="right", va="bottom", fontsize=7, color=GRAY)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=220)
    plt.close(fig)
    return path


def main(argv=None):
    p = argparse.ArgumentParser(description="발표용 순위-성능 그림")
    p.add_argument("--lfp-pack", type=int, default=4)
    a = p.parse_args(argv)
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams["axes.unicode_minus"] = False
    import pandas as pd
    from config import PROCESSED_DIR, RESULTS_DIR
    d = RESULTS_DIR / "analysis_ranking"
    _korean_font()
    matplotlib.rcParams["axes.unicode_minus"] = False
    raw = pd.read_csv(d / "curve.csv")
    cb = binned(raw)
    pts = pd.read_csv(d / "points.csv")
    print(fig_curve(cb, pts, d / "fig_ranking_curve.png"))
    if pts.point.str.startswith("gp").any():
        print(fig_budget(pts, d / "fig_diagnosis_budget.png"))
        be = breakeven(raw, pts)
        be.to_csv(d / "breakeven.csv", index=False)
        pd.set_option("display.width", 200)
        print("\n== 추가 진단 손익분기 (5사이클당)")
        print(be.round(3).to_string(index=False))
        print(fig_breakeven(be, d / "fig_breakeven.png"))
    else:
        print("GP 점이 없어 진단량 그림 생략 (--no-gp로 돌린 결과)")
    lf = d / "curve_lfp.csv"
    if lf.exists():
        u = np.load(PROCESSED_DIR / "uconn" / "C_uconn.npz", allow_pickle=True)
        CL = u["C_full"].astype(float)
        TL = np.load(PROCESSED_DIR / "uconn" / "T_eol_uconn.npy").astype(float)
        from analysis_ranking_value import spearman
        rho = spearman(CL[:, 1], TL)
        lb = binned(pd.read_csv(lf), width=0.1)
        print(fig_lfp(lb, rho, len(CL) // a.lfp_pack, a.lfp_pack, d / "fig_lfp_4s.png"))


if __name__ == "__main__":
    main()
