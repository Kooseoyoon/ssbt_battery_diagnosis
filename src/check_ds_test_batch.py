"""Deep Sorting 2차 시험 묶음 점검: 같은 1차 프로토콜 셀이 2차 시험을 함께(같은 챔버·같은 시기) 받았는가

원자료에 채널·날짜 열이 없어 간접 단서 두 가지를 본다.
  1) 실내 온도 동조: Aux_Temperature_1을 Test_Time 1시간 구간 평균으로 만들고, 시간 차분(추세 제거)의
     셀 쌍 상관을 계산. 같은 챔버에서 동시에 돈 셀은 온도 출렁임이 같이 움직여 상관이 높다.
     같은 프로토콜 쌍과 다른 프로토콜 쌍의 평균 상관을 비교하고, 프로토콜 라벨을 섞은 순열 검정으로 p값
  2) 시작 오프셋: 파일 첫 행의 Test_Time(2차 시험 이전 단계 길이)을 프로토콜별로 비교
  3) 묶음 효과 vs 이력 효과 분리: 셀 쌍을 (같은/다른 프로토콜) × (온도 동조/비동조)로 나눠
     수명 차이 |Δ log T_eol|를 비교. 동조 = 쌍 상관 > --sync(기본 0.3)
       - 이력 효과면: 같은 프로토콜 쌍은 동조 여부와 무관하게 수명이 비슷
       - 묶음 효과면: 동조 쌍은 프로토콜이 달라도 수명이 비슷, 같은 프로토콜이라도 비동조면 덜 비슷
해석
  - 같은 프로토콜 쌍 상관이 다른 프로토콜 쌍보다 뚜렷이 높고 p < 0.05 → 프로토콜끼리 묶어 시험한 흔적.
    이력 효과에 2차 시험 묶음 효과가 섞였을 수 있음
  - 차이가 없거나 전체가 비슷하게 높음(모두 함께 시험) → 묶음 혼입 근거 없음

    python src/check_ds_test_batch.py --data ~/SSBT/Dataset/Second_life_phase
출력: results/analysis_history/test_batch_cells.csv, test_batch_pairs.csv, test_batch_summary.txt,
      test_batch_profiles.npz(시간별 온도, 다시 실행할 때 CSV를 다시 읽지 않음)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

COLS = ["Test_Time(s)", "Aux_Temperature_1(C)", "Battery_ID", "Protocol_ID"]


def read_cell(path, hours):
    import pandas as pd
    d = pd.read_csv(path, usecols=COLS)
    bid, pid = int(d["Battery_ID"].iloc[0]), int(d["Protocol_ID"].iloc[0])
    t = d["Test_Time(s)"].to_numpy(float)
    temp = d["Aux_Temperature_1(C)"].to_numpy(float)
    h = np.floor(t / 3600).astype(int)
    ok = (h >= 0) & (h < hours) & np.isfinite(temp)
    s = np.bincount(h[ok], temp[ok], minlength=hours)
    c = np.bincount(h[ok], minlength=hours)
    prof = np.where(c > 0, s / np.maximum(c, 1), np.nan)
    return {"battery_id": bid, "protocol_id": pid, "file": Path(path).name, "rows": len(d),
            "t_first_h": t[0] / 3600, "t_last_h": t[-1] / 3600, "temp_mean": float(np.nanmean(temp))}, prof


def pair_corr(P):
    """시간 차분 후 셀 쌍 상관(둘 다 값이 있는 구간만)."""
    D = np.diff(P, axis=1)
    n = len(D)
    R = np.full((n, n), np.nan)
    for i in range(n):
        for j in range(i + 1, n):
            m = np.isfinite(D[i]) & np.isfinite(D[j])
            if m.sum() >= 48:
                R[i, j] = R[j, i] = np.corrcoef(D[i, m], D[j, m])[0, 1]
    return R


def within_between(R, lab):
    iu = np.triu_indices(len(lab), 1)
    r = R[iu]
    same = lab[iu[0]] == lab[iu[1]]
    ok = np.isfinite(r)
    return np.nanmean(r[ok & same]), np.nanmean(r[ok & ~same]), int((ok & same).sum()), int((ok & ~same).sum())


def main(argv=None):
    import pandas as pd
    p = argparse.ArgumentParser(description="Deep Sorting 2차 시험 묶음 점검")
    p.add_argument("--data", required=True, help="Second_life_phase CSV 폴더")
    p.add_argument("--hours", type=int, default=2000, help="Test_Time 앞쪽 몇 시간까지 볼지")
    p.add_argument("--perm", type=int, default=5000)
    p.add_argument("--sync", type=float, default=0.3, help="온도 동조로 볼 쌍 상관 기준")
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)

    out = Path(a.out) if a.out else Path(__file__).resolve().parents[1] / "results" / "analysis_history"
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "test_batch_profiles.npz"
    if cache.exists() and (out / "test_batch_cells.csv").exists() and int(np.load(cache)["hours"]) == a.hours:
        cells = pd.read_csv(out / "test_batch_cells.csv")
        P = np.load(cache)["P"]
        print(f"저장된 시간별 온도 사용: {cache}", flush=True)
    else:
        files = sorted(Path(a.data).expanduser().glob("*.csv"), key=lambda x: int(x.stem) if x.stem.isdigit() else 0)
        if not files:
            sys.exit(f"CSV가 없음: {a.data}")
        rows, profs = [], []
        for i, f in enumerate(files, 1):
            r, pr = read_cell(f, a.hours)
            rows.append(r)
            profs.append(pr)
            if i % 10 == 0:
                print(f"  읽음 {i}/{len(files)}", flush=True)
        cells = pd.DataFrame(rows)
        P = np.vstack(profs)
        np.savez_compressed(cache, P=P, hours=a.hours)
    lab = cells["protocol_id"].to_numpy()

    R = pair_corr(P)
    w, b, nw, nb = within_between(R, lab)
    g = np.random.default_rng(0)
    diff0 = w - b
    perm = np.array([np.subtract(*within_between(R, g.permutation(lab))[:2]) for _ in range(a.perm)])
    pval = (np.sum(perm >= diff0) + 1) / (a.perm + 1)
    iu = np.triu_indices(len(lab), 1)
    allr = R[iu][np.isfinite(R[iu])]

    # 시작 오프셋: 프로토콜 안 분산이 프로토콜 사이보다 작은가(설명 비율 R^2)
    tf = cells["t_first_h"].to_numpy()
    r2 = 1 - cells.groupby("protocol_id")["t_first_h"].transform(lambda s: s - s.mean()).var() / tf.var() if tf.var() > 0 else np.nan

    # 3) 쌍별 수명 차이 (Battery_ID ↔ C_full cell_ids)
    pair_lines = []
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from config import PROCESSED_DIR
        ids = np.load(PROCESSED_DIR / "C_full.npz")["cell_ids"].astype(int)
        T = dict(zip(ids, np.load(PROCESSED_DIR / "T_eol.npy").astype(float)))
        lt = np.array([np.log(T[b]) if b in T else np.nan for b in cells["battery_id"]])
        ii, jj = iu
        pairs = pd.DataFrame({"a": cells["battery_id"].to_numpy()[ii], "b": cells["battery_id"].to_numpy()[jj],
                              "r": R[iu], "same_protocol": lab[ii] == lab[jj], "dlogT": np.abs(lt[ii] - lt[jj])})
        pairs = pairs[np.isfinite(pairs.r) & np.isfinite(pairs.dlogT)]
        pairs["sync"] = pairs.r > a.sync
        pairs.to_csv(out / "test_batch_pairs.csv", index=False)
        q = pairs.groupby(["same_protocol", "sync"])["dlogT"].agg(["mean", "median", "size"]).round(3)
        rnd = pairs["dlogT"].mean()
        pair_lines = [
            f"[동조 쌍 수] 쌍 상관 > {a.sync}: 같은 프로토콜 {int(pairs[pairs.same_protocol].sync.sum())}/{int(pairs.same_protocol.sum())}쌍, "
            f"다른 프로토콜 {int(pairs[~pairs.same_protocol].sync.sum())}/{int((~pairs.same_protocol).sum())}쌍",
            f"[수명 차이 |Δ log T|] 전체 쌍 평균 {rnd:.3f}. (같은 프로토콜, 동조) 별 평균·중앙값·쌍 수:",
            q.to_string(),
            "읽는 법: 같은 프로토콜이면 동조 여부와 무관하게 작으면 이력 효과, 동조 쌍이면 프로토콜이 달라도 작으면 묶음 효과",
        ]
    except Exception as e:                                           # 처리된 수명 파일이 없으면 생략
        pair_lines = [f"[수명 차이] 생략: {e}"]

    cells.to_csv(out / "test_batch_cells.csv", index=False)
    lines = [
        f"셀 {len(cells)}개, 프로토콜 {cells.protocol_id.nunique()}종, 앞쪽 {a.hours}시간",
        f"[온도 동조] 셀 쌍 상관(시간 차분): 전체 평균 {allr.mean():.3f} (중앙값 {np.median(allr):.3f}, 쌍 {len(allr)}개)",
        f"  같은 프로토콜 쌍 {w:.3f} ({nw}쌍) vs 다른 프로토콜 쌍 {b:.3f} ({nb}쌍), 차이 {diff0:+.3f}, 순열 p = {pval:.4f}",
        f"[시작 오프셋] 첫 행 Test_Time(시간): 범위 {tf.min():.1f}~{tf.max():.1f}, 프로토콜이 설명하는 분산 비율 {r2:.2f}",
        "프로토콜별 첫 행 Test_Time 평균(시간)·셀 수:",
        cells.groupby("protocol_id")["t_first_h"].agg(["mean", "std", "size"]).round(2).to_string(),
        *pair_lines,
    ]
    txt = "\n".join(lines)
    (out / "test_batch_summary.txt").write_text(txt, encoding="utf-8")
    print("\n" + txt)
    print(f"\n저장: {out}/test_batch_cells.csv, test_batch_pairs.csv, test_batch_summary.txt")


if __name__ == "__main__":
    main()
