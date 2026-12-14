"""Stage 5-2 — 1차 사용 이력(배터리 여권)의 가치와 이력 기반 진단 정책 (탐색적)

Deep Sorting 86셀은 1차 사용에서 16종 충방전 프로토콜(meta.csv protocol_id)로 열화됐다.
이 이력을 넣은 수명 순위 예측으로 정렬 배정했을 때 재고 누적 용량이 어떻게 되는지 본다.

모델: 리지(log T_eol), folds.csv fold 밖 예측. 결측 대체·표준화·강도 선택은 학습 fold 안에서.
      이력은 원핫(목표값을 쓰지 않으므로 누설 없음).
      GP 10사이클 + 이력: Stage 3 예측 수명 중앙값(fold 밖)과 이력 원핫을 리지로 결합(--gp-reps, 샘플 파일 필요)
채점: 정렬 배정(sorted_start) + PackScorer.
  5-2a·5-2b: 기존 분석과 같게 모든 셀 n = 10으로 채점, 현행(사이클 6 용량 순, n = 10) 대비 %
             net = 그 모델이 쓴 진단량으로 채점(진단 비용 반영), free = n = 10(비용 없음 가정)
  5-2c:      셀별 실제 진단량으로 채점. 추가 진단 없는 셀 n = 5(입고 용량 측정 = 사이클 6까지),
             진단한 셀 n = 10. 기준은 현행 n = 5(현행도 입고 측정만 함) → 기존 수치보다 보수적

  5-2a  models.csv       모델별 ρ, 86셀 전체 현행 대비 %
        subsets.csv      64셀 부분집합(analysis_assembly_10n과 같은 시드): 평균·하위 5%·현행을 이긴 비율
        lfp.csv          LFP(UConn 24셀): 시험 단위(같은 1차 조건) 원핫, 1차 방전 전류, leave-one-out
  5-2b  sensitivity.csv  error_all  이력 DB 자체가 틀림(학습·예측 모두 틀린 이력)
                         error_new  학습 셀 이력은 맞고, 새로 들어온 셀의 이력만 틀림
                         coverage   일부 셀만 이력 있음, 없는 셀은 입고 용량만으로 예측(진단 없음)
  5-2c  policies.csv     이력 보유율 p 재고에서 진단 정책 비교
                         A 전수 진단: 모든 셀 10사이클 (이력 있는 셀은 10사이클 + 이력 모델)
                         B 이력 우선: 이력 있는 셀 진단 없음, 없는 셀만 10사이클
                         C 적응형: B + 이력 있는 셀 중 같은 프로토콜 안 수명 편차가 큰 셀 f만 10사이클
                         Z 진단 없음: 이력 있는 셀은 이력 + 입고 용량, 없는 셀은 입고 용량만

    python src/analysis_history.py                     # 기본: 무작위 반복 30회
    python src/analysis_history.py --draws 10          # 빠른 점검
    python src/analysis_history.py --gp-reps 0 1 2 3 4 # GP 10사이클 + 이력 결합 추가(서버)
출력: results/analysis_history/
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analysis_ranking_value import ridge_oof, sorted_value, spearman  # noqa: E402

PACKS = (4, 8, 12, 16)
ERR_RATES = (0.0, 0.1, 0.2, 0.3, 0.5)
COVERAGES = (1.0, 0.75, 0.5, 0.25, 0.0)
N_INTAKE, N_DIAG = 5, 10
ADAPT_FRACS = (0.25, 0.5)


def history_onehot(prot, levels=None, known=None):
    """프로토콜 원핫. known이 False인 셀은 모든 열 0 + '이력 모름' 열 1."""
    levels = np.unique(prot) if levels is None else levels
    H = (prot[:, None] == levels[None]).astype(float)
    if known is not None:
        H[~known] = 0.0
        H = np.column_stack([H, (~known).astype(float)])
    return H


def corrupt(prot, rate, g, levels):
    """rate 비율의 셀을 골라 프로토콜을 다른 프로토콜 중 하나로 무작위로 바꾼다."""
    p = prot.copy()
    k = int(round(rate * len(p)))
    for i in g.choice(len(p), k, replace=False):
        p[i] = g.choice(levels[levels != p[i]])
    return p


def ridge_oof2(X_fit, X_pred, y, folds):
    """학습 fold는 X_fit으로 학습, 시험 fold는 X_pred로 예측(새로 들어온 셀의 입력만 다를 때)."""
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    p = np.zeros(len(y))
    for k in np.unique(folds):
        tr, te = folds != k, folds == k
        m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          RidgeCV(alphas=np.logspace(-3, 4, 30))).fit(X_fit[tr], y[tr])
        p[te] = m.predict(X_pred[te])
    return p


def gains(C, pred, n_score, base, packs=PACKS):
    return {k: 100 * (sorted_value(C, pred, k, n_score) / base[k] - 1) for k in packs}


def load():
    import pandas as pd
    from config import PROCESSED_DIR, RESULTS_DIR
    z = np.load(PROCESSED_DIR / "C_full.npz")
    C, ids = z["C_full"].astype(float), z["cell_ids"].astype(int)
    T = np.load(PROCESSED_DIR / "T_eol.npy").astype(float)
    prot = pd.read_csv(PROCESSED_DIR / "meta.csv").set_index("cell_id").loc[ids, "protocol_id"].to_numpy()
    folds = pd.read_csv(PROCESSED_DIR / "folds.csv").set_index("cell_id").loc[ids, "fold"].to_numpy()
    fz = np.load(PROCESSED_DIR / "features_v2.npz", allow_pickle=True)
    names = list(fz["feature_names"])
    fids = [int(c) for c in fz["cell_ids"]]
    order = [fids.index(i) for i in ids]
    s7b = json.loads((RESULTS_DIR / "stage2_final_features.json").read_text(encoding="utf-8"))["main"]["features"]
    X = fz["X"][order][:, :, [names.index(f) for f in s7b]]          # (셀, 진단량, 특징)
    budgets = [int(b) for b in fz["budgets"]]
    return dict(C=C, T=T, prot=prot, folds=folds, X=X, budgets=budgets, ids=ids)


def model_preds(D, prot=None, known=None):
    """이력 관련 모델의 fold 밖 예측(log T). prot·known으로 오류·누락 이력을 넣을 수 있다."""
    C, T, folds = D["C"], D["T"], D["folds"]
    prot = D["prot"] if prot is None else prot
    H = history_onehot(prot, np.unique(D["prot"]), known)
    y = np.log(T)
    cap = C[:, [1]]
    out = {"history_only": (0, ridge_oof(H, y, folds)),
           "cap_history": (0, ridge_oof(np.column_stack([cap, H]), y, folds))}
    for b, n in enumerate(D["budgets"]):
        out[f"x{n}_history"] = (n, ridge_oof(np.column_stack([D["X"][:, b], H]), y, folds))
    return out


def gp_median(reps, budget=10):
    """Stage 3 예측 수명 중앙값(fold 밖), 반복 평균의 log. 샘플이 없으면 None."""
    try:
        from common.samples import load_samples
    except Exception:
        return None
    meds = []
    for r in reps:
        try:
            S = load_samples(r, np.full(86, budget))
        except Exception as e:                                       # 파일 없음 등
            print(f"GP 샘플 반복 {r} 읽기 실패: {e}")
            return None
        t = np.where(np.isnan(S.t_eol), 1951.0, S.t_eol)              # 범위 안 미도달은 상한(teol_sd와 같은 규칙)
        meds.append(np.log(np.median(t, axis=1)))
    return np.mean(meds, axis=0)


def protocol_spread(prot, y, folds):
    """fold 밖: 학습 셀에서 프로토콜별 log 수명 표준편차(셀이 1개면 전체 표준편차)."""
    s = np.zeros(len(y))
    for k in np.unique(folds):
        tr, te = folds != k, folds == k
        allsd = y[tr].std()
        for i in np.where(te)[0]:
            m = tr & (prot == prot[i])
            s[i] = y[m].std() if m.sum() >= 2 else allsd
    return s


# ------------------------------------------------------------------ 5-2c
def policy_eval(C, T, preds, spread, known, frac, base5):
    """한 재고(이력 보유 마스크 known)에서 정책별 셀 예측·진단량·현행 대비 %·진단 셀-사이클."""
    N = len(T)
    out = {}

    def score(pred, n):
        g = gains(C, pred, n, base5)
        return {"rho": spearman(pred, T), "diag_cells": int((n > N_INTAKE).sum()),
                "extra_cell_cycles": int((n - N_INTAKE).sum()), **{f"gain_{k}": g[k] for k in PACKS}}

    # Z 진단 없음
    pz = np.where(known, preds["cap_history"], preds["cap"])
    out["Z_no_diag"] = score(pz, np.full(N, N_INTAKE))
    # A 전수 진단
    pa = np.where(known, preds["x10_history"], preds["x10"])
    out["A_all_diag"] = score(pa, np.full(N, N_DIAG))
    # B 이력 우선
    pb = np.where(known, preds["cap_history"], preds["x10"])
    nb = np.where(known, N_INTAKE, N_DIAG)
    out["B_history_first"] = score(pb, nb)
    # C 적응형: 이력 있는 셀 중 프로토콜 안 편차 상위 frac
    for f in frac:
        kn = np.where(known)[0]
        pick = kn[np.argsort(-spread[kn], kind="stable")[: int(round(f * len(kn)))]]
        dg = ~known.copy()
        dg[pick] = True
        pc = np.where(known & ~dg, preds["cap_history"], np.where(known, preds["x10_history"], preds["x10"]))
        out[f"C_adaptive_{int(f * 100)}"] = score(pc, np.where(dg, N_DIAG, N_INTAKE))
    return out


# ------------------------------------------------------------------ LFP
def lfp_check():
    """UConn LFP 24셀: 시험 단위 G(같은 1차 조건) 원핫, 1차 방전 전류 중앙값. leave-one-out 리지."""
    import pandas as pd
    from config import PROCESSED_DIR
    u = PROCESSED_DIR / "uconn"
    if not (u / "C_uconn.npz").exists():
        return None
    z = np.load(u / "C_uconn.npz", allow_pickle=True)
    CL, ids, thr = z["C_full"].astype(float), [str(c) for c in z["cell_ids"]], float(z["eol_Ah"])
    TL = np.load(u / "T_eol_uconn.npy").astype(float)
    m = pd.read_csv(u / "uconn_meta.csv", encoding="utf-8-sig").set_index("cell").loc[ids]
    grp = m.index.str.extract(r"G(\d+)", expand=False).astype(int).to_numpy()
    cur = m["fl_i_dchg_med"].to_numpy(float)
    N = len(TL)
    loo = np.arange(N)
    y = np.log(TL)
    G = history_onehot(grp)
    cap = CL[:, [1]]
    preds = {"current": CL[:, 1],
             "group": ridge_oof(G, y, loo),
             "fl_current": ridge_oof(cur[:, None], y, loo),
             "cap_group": ridge_oof(np.column_stack([cap, G]), y, loo),
             "cap_group_flcur": ridge_oof(np.column_stack([cap, G, cur]), y, loo)}
    packs = (4, 8)
    n5 = np.full(N, N_INTAKE)
    base = {k: sorted_value(CL, CL[:, 1], k, n5, thr) for k in packs}
    rows = []
    for name, pr in preds.items():
        row = {"model": name, "rho": spearman(pr, TL)}
        for k in packs:
            row[f"gain_{k}"] = 100 * (sorted_value(CL, pr, k, n5, thr) / base[k] - 1)
        rows.append(row)
    import pandas as pd  # noqa: F811
    return pd.DataFrame(rows), {"cells": N, "groups": int(len(np.unique(grp))),
                                "single_cell_groups": int((pd.Series(grp).value_counts() == 1).sum())}


def main(argv=None):
    import pandas as pd
    from config import RESULTS_DIR
    from analysis_assembly_10n import subsets
    p = argparse.ArgumentParser(description="Stage 5-2: 1차 사용 이력의 가치와 이력 기반 진단 정책")
    p.add_argument("--draws", type=int, default=30, help="무작위 수준마다 반복 수")
    p.add_argument("--subsets", type=int, default=100)
    p.add_argument("--seed", type=int, default=20261211)
    p.add_argument("--gp-reps", type=int, nargs="*", default=[], help="GP 10사이클 + 이력 결합에 쓸 Stage 3 반복")
    a = p.parse_args(argv)

    D = load()
    C, T, folds, prot = D["C"], D["T"], D["folds"], D["prot"]
    N = len(T)
    out = RESULTS_DIR / "analysis_history"
    out.mkdir(parents=True, exist_ok=True)
    n10 = np.full(N, N_DIAG)
    base = {k: sorted_value(C, C[:, 1], k, n10) for k in PACKS}
    y = np.log(T)
    levels = np.unique(prot)

    # ---------------- 5-2a: 모델 비교
    preds = {"current": (0, C[:, 1])}
    for b, n in enumerate(D["budgets"]):
        preds[f"x{n}"] = (n, ridge_oof(D["X"][:, b], y, folds))
    preds.update(model_preds(D))
    gpm = gp_median(a.gp_reps) if a.gp_reps else None
    if gpm is not None:
        H = history_onehot(prot)
        preds["gp10"] = (10, gpm)
        preds["gp10_history"] = (10, ridge_oof(np.column_stack([gpm[:, None], H]), y, folds))
        preds["gp10_cap_history"] = (10, ridge_oof(np.column_stack([gpm[:, None], C[:, [1]], H]), y, folds))
    rows = []
    for name, (n, pr) in preds.items():
        gf = gains(C, pr, n10, base)
        gn = gains(C, pr, np.full(N, max(n, 10)), base)
        rows.append({"model": name, "diag_cycles": n, "rho": spearman(pr, T),
                     **{f"free_{k}": gf[k] for k in PACKS}, **{f"net_{k}": gn[k] for k in PACKS}})
    mdf = pd.DataFrame(rows)
    mdf.to_csv(out / "models.csv", index=False)

    gp_ref = None
    pf = RESULTS_DIR / "analysis_ranking" / "points.csv"
    if pf.exists():
        pts = pd.read_csv(pf)
        g = pts[pts.point == "gp10"].groupby("pack_size")[["rho", "gain_net"]].mean()
        if len(g):
            gp_ref = g

    # ---------------- 5-2a: 64셀 부분집합 강건성
    sub_models = ["x10", "history_only", "cap_history", "x10_history", "x20_history"]
    sub_models += [m for m in ("gp10", "gp10_history", "gp10_cap_history") if m in preds]
    srows = []
    for si, idx in enumerate(subsets(N, a.subsets)):
        Cs, ns = C[idx], np.full(len(idx), 10)
        for k in PACKS:
            vc = sorted_value(Cs, C[idx, 1], k, ns)
            for name in sub_models:
                n, pr = preds[name]
                v = sorted_value(Cs, pr[idx], k, np.full(len(idx), max(n, 10)))
                srows.append({"subset": si, "pack_size": k, "model": name, "gain_net": 100 * (v / vc - 1)})
    sdf = pd.DataFrame(srows)
    sdf.to_csv(out / "subsets.csv", index=False)
    print("5-2a 완료", flush=True)

    # ---------------- 5-2b: 이력 오류·누락 민감도
    g = np.random.default_rng(a.seed)
    # 입고 용량만의 예측: log T를 용량에 1변수 선형 사상(전체 셀로 맞춤). 순위는 현행과 같고 값의 척도만 log T에 맞춘다.
    # (fold별 리지로 맞추면 fold마다 기울기·절편이 달라 셀 순위가 섞여 ρ가 현행보다 낮아지는 인공물이 생김)
    cap_pred = np.polyval(np.polyfit(C[:, 1], y, 1), C[:, 1])
    H_true = history_onehot(prot, levels)
    sens = []

    def rec(kind, lv, r, name, pr):
        gn = gains(C, pr, n10, base)
        sens.append({"kind": kind, "level": lv, "draw": r, "model": name, "rho": spearman(pr, T),
                     **{f"gain_{k}": gn[k] for k in PACKS}})

    for lv in ERR_RATES:
        for r in range(1 if lv == 0 else a.draws):
            bad = corrupt(prot, lv, g, levels)
            mp = model_preds(D, prot=bad)                         # 학습·예측 모두 틀린 이력
            for name in ("cap_history", "x10_history"):
                rec("error_all", lv, r, name, mp[name][1])
            Hb = history_onehot(bad, levels)                      # 학습은 맞는 이력, 새 셀 이력만 틀림
            rec("error_new", lv, r, "cap_history",
                ridge_oof2(np.column_stack([C[:, [1]], H_true]), np.column_stack([C[:, [1]], Hb]), y, folds))
            rec("error_new", lv, r, "x10_history",
                ridge_oof2(np.column_stack([D["X"][:, 0], H_true]), np.column_stack([D["X"][:, 0], Hb]), y, folds))
    for lv in COVERAGES:
        for r in range(1 if lv in (0.0, 1.0) else a.draws):
            known = np.zeros(N, bool)
            known[g.choice(N, int(round(lv * N)), replace=False)] = True
            rec("coverage", lv, r, "cap_history", np.where(known, preds["cap_history"][1], cap_pred))
    sedf = pd.DataFrame(sens)
    sedf.to_csv(out / "sensitivity.csv", index=False)
    print("5-2b 완료", flush=True)

    # ---------------- 5-2c: 혼합 재고 진단 정책
    # 진단한 셀의 예측: GP 샘플이 있으면 GP 10사이클(이력 있으면 GP + 이력), 없으면 리지 10사이클
    use_gp = "gp10" in preds
    pol_preds = {"cap": cap_pred, "cap_history": preds["cap_history"][1],
                 "x10": preds["gp10" if use_gp else "x10"][1],
                 "x10_history": preds["gp10_history" if use_gp else "x10_history"][1]}
    print(f"5-2c 진단 셀 예측 모델: {'GP 10사이클' if use_gp else '리지 10사이클(GP 샘플 없음)'}", flush=True)
    spread = protocol_spread(prot, y, folds)
    n5 = np.full(N, N_INTAKE)
    base5 = {k: sorted_value(C, C[:, 1], k, n5) for k in PACKS}
    prow = []
    for lv in COVERAGES:
        for r in range(1 if lv in (0.0, 1.0) else a.draws):
            known = np.zeros(N, bool)
            known[g.choice(N, int(round(lv * N)), replace=False)] = True
            for pol, res in policy_eval(C, T, pol_preds, spread, known, ADAPT_FRACS, base5).items():
                prow.append({"coverage": lv, "draw": r, "policy": pol, **res})
    pdf = pd.DataFrame(prow)
    pdf.to_csv(out / "policies.csv", index=False)
    print("5-2c 완료", flush=True)

    # ---------------- LFP
    lf = lfp_check()
    if lf is not None:
        lf[0].to_csv(out / "lfp.csv", index=False)

    # ---------------- 화면 요약
    pd.set_option("display.width", 220)
    print("\n== 5-2a 모델별 순위 정확도와 현행 대비 재고 누적 용량 증가율(%), 86셀 전체")
    print("   free: 모든 셀 n = 10으로 채점 / net: 모델이 쓴 진단량으로 채점(진단 비용 반영)")
    show = mdf.set_index("model")[["diag_cycles", "rho"] + [f"net_{k}" for k in PACKS] + [f"free_{k}" for k in PACKS]]
    print(show.round(3).to_string())
    if gp_ref is not None:
        print("참고 GP 10사이클(analysis_ranking): ρ %.3f, net %s" % (gp_ref["rho"].mean(),
              " / ".join(f"{v:.1f}" for v in gp_ref["gain_net"])))
    print(f"\n== 5-2a 64셀 부분집합 {a.subsets}개: 현행 대비 % 평균 [하위 5%] (현행을 이긴 비율 %)")
    s = sdf.groupby(["model", "pack_size"])["gain_net"]
    tab = (s.mean().round(1).astype(str) + " [" + s.quantile(0.05).round(1).astype(str) + "] ("
           + (s.apply(lambda x: (x > 0).mean() * 100)).round(0).astype(int).astype(str) + ")").unstack()
    print(tab.to_string())
    print("\n== 5-2b 민감도: 평균 ρ / 현행 대비 % (4·8·12·16직렬), n = 10 채점")
    agg = sedf.groupby(["kind", "model", "level"])[["rho"] + [f"gain_{k}" for k in PACKS]].mean().round(3)
    print(agg.to_string())
    print(f"\n== 5-2c 정책 (진단 셀 예측: {'GP' if use_gp else '리지'} 10사이클): 현행(n = 5) 대비 % (4·8·12·16직렬), 진단 셀 수, 추가 셀-사이클")
    pag = pdf.groupby(["coverage", "policy"])[["rho", "diag_cells", "extra_cell_cycles"]
                                              + [f"gain_{k}" for k in PACKS]].mean().round(2)
    print(pag.to_string())
    if lf is not None:
        print(f"\n== LFP(UConn) 이력: 셀 {lf[1]['cells']}개, 시험 단위 {lf[1]['groups']}개"
              f"(셀 1개뿐인 단위 {lf[1]['single_cell_groups']}개), leave-one-out, 현행(n = 5) 대비 %")
        print(lf[0].round(3).to_string(index=False))
    print(f"\n저장: {out}/models.csv, subsets.csv, sensitivity.csv, policies.csv, lfp.csv")


if __name__ == "__main__":
    main()
