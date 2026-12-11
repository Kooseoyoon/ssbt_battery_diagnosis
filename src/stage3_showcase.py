"""Stage 3 공유용 그림 1장: 왼쪽 = 예측 예시(셀 3개, 10사이클만 보고 미래 예측), 오른쪽 = 진단량별 오차 비교.

실행 (repo 루트에서, stage3_eval.py를 돌린 뒤):
    python src/stage3_showcase.py            # → results/stage3/main/eval/stage3_showcase.png
옵션: --n 10 (예시에 쓸 진단량), --tag main
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import PROCESSED_DIR, RESULTS_DIR  # noqa: E402

EOL = 1.44
NAMES = {"M1_ridge": "Ridge (life only)", "M2_gp_eol": "GP-EOL + mean shape", "M3_gp_full": "Full GP (ours)"}
COLORS = {"M1_ridge": "C0", "M2_gp_eol": "C1", "M3_gp_full": "C2"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="main")
    ap.add_argument("--n", type=int, default=10)
    a = ap.parse_args()
    base = RESULTS_DIR / "stage3" / a.tag
    c = np.load(PROCESSED_DIR / "C_full.npz")
    C, cyc = c["C_full"].astype(float), c["cycles"].astype(float)
    t_eol = np.load(PROCESSED_DIR / "T_eol.npy").astype(float)
    d = np.load(base / f"posterior_samples_r0.npz")
    b = [int(x) for x in d["budgets"]].index(a.n)
    Q = d["Q"][:, b].astype(float)                       # (셀, S, 열)
    M = pd.read_csv(base / "eval" / "metrics.csv")

    # 예시 셀: 실제 수명 하위 10%·중앙·상위 10%에 가장 가까운 셀 (사전에 정한 규칙, 골라 보기 없음)
    picks = [int(np.argmin(np.abs(t_eol - np.quantile(t_eol, q)))) for q in (0.1, 0.5, 0.9)]

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(13, 4.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.6, 1])
    ax = fig.add_subplot(gs[0])
    obs_end = cyc[a.n // 5 - 1]
    xmax = min(cyc[-1], 1.15 * t_eol[picks].max())
    for k, i in enumerate(picks):
        col = f"C{k + 3}"
        lo, med, hi = np.percentile(Q[i], [5, 50, 95], axis=0)
        ax.fill_between(cyc, lo, hi, color=col, alpha=0.18, lw=0)
        ax.plot(cyc, med, color=col, ls="--", lw=1.2)
        ax.plot(cyc, C[i], color=col, lw=1.6, label=f"cell {int(c['cell_ids'][i])} (true EOL {int(t_eol[i])})")
    ax.set_ylim(1.1, np.nanmax(C[picks]) + 0.05)          # 시험 끝(SOH 약 50%) 아래는 볼 필요 없음
    ax.axvspan(0, obs_end, color="gray", alpha=0.3)
    ax.annotate(f"observed: first {a.n} cycles", xy=(obs_end, ax.get_ylim()[1] - 0.03),
                xytext=(obs_end + 0.05 * (cyc[-1]), ax.get_ylim()[1] - 0.03), va="top", fontsize=8,
                arrowprops=dict(arrowstyle="->", lw=0.7))
    ax.axhline(EOL, color="k", lw=0.8, ls=":")
    ax.text(xmax, EOL, "EOL 1.44 Ah ", ha="right", va="bottom", fontsize=8)
    ax.set_xlim(0, xmax)
    ax.set_xlabel("cycle")
    ax.set_ylabel("discharge capacity (Ah)")
    ax.set_title(f"Prediction from {a.n} cycles: solid = true, dashed = median, band = 90% of 200 samples",
                 fontsize=10)
    ax.legend(fontsize=8, loc="lower left")

    ax2 = fig.add_subplot(gs[1])
    for name, g in M.groupby("model"):
        g = g.sort_values("budget")
        ax2.plot(g.budget, g.hidden_rmse_Ah, marker="o", color=COLORS.get(name), label=NAMES.get(name, name),
                 lw=2.2 if name == "M3_gp_full" else 1.2)
    m3 = M[M.model == "M3_gp_full"]
    ax2.set_xlabel("diagnostic cycles observed per cell")
    ax2.set_ylabel("future-capacity RMSE (Ah), 86 cells")
    ax2.set_title(f"Error vs budget  |  Full GP 90% band coverage "
                  f"{m3.hidden_picp90.min():.2f}-{m3.hidden_picp90.max():.2f}", fontsize=10)
    ax2.legend(fontsize=8)
    fig.tight_layout()
    out = base / "eval" / "stage3_showcase.png"
    fig.savefig(out, dpi=160)
    print(f"저장: {out}  (예시 셀 index {picks})")


if __name__ == "__main__":
    main()
