"""P3: 条件墙钟收紧（S5u-cond）+ ACI 在线校准。

目标: s = log(T / req)（用户墙钟的乘性修正，负值=收紧）
方法: XGBoost 分位数回归 q=0.95 条件分位 + split conformal 残差修正（静态）
      + ACI 在线更新覆盖水平 beta_t（顺序处理测试作业，err_t = 1[T > U_t]）
输出: results/p3_summary.csv, results/p3_cond_<trace>.csv（含 U_cond_static / U_cond_aci，供仿真合并）
"""
import pathlib
import sys
import time

import numpy as np
import pandas as pd
import xgboost as xgb

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from p1_predict_calibrate import CAPACITY, build_features, conf_quantile, load_swf

ROOT = pathlib.Path(r"D:\trae-workspace\projects\jos-conformal-backfill")
RES = ROOT / "results"
DELTA = 0.05
GAMMA = 0.005
BETA_MIN, BETA_MAX = 0.80, 0.995


def quantile_at(sorted_scores, level):
    n = len(sorted_scores)
    k = int(np.ceil((n + 1) * level))
    k = min(max(k, 1), n)
    return float(sorted_scores[k - 1])


def main():
    rows = []
    for fname, cap in CAPACITY.items():
        p = ROOT / "data" / "raw" / fname
        if not p.exists():
            continue
        t0 = time.time()
        a = load_swf(p)
        a = a[np.argsort(a[:, 0], kind="stable")]
        n = len(a)
        X, log_run = build_features(a)
        run, reqt, sub = a[:, 2], a[:, 3], a[:, 0]
        s = log_run - np.log(reqt)
        i_tr = int(n * 0.60); i_cal = int(n * 0.75)
        tr, cal, te = slice(0, i_tr), slice(i_tr, i_cal), slice(i_cal, n)
        model = xgb.XGBRegressor(
            n_estimators=300, max_depth=8, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, tree_method="hist", n_jobs=8, random_state=0,
            objective="reg:quantileerror", quantile_alpha=0.95)
        model.fit(X.iloc[tr], s[tr])
        q_cal = model.predict(X.iloc[cal])
        q_te = model.predict(X.iloc[te])
        r_cal = s[cal] - q_cal
        r_cal_sorted = np.sort(r_cal)
        c_stat = conf_quantile(r_cal, DELTA)
        U_stat = reqt[te] * np.exp(q_te + c_stat)
        cov_stat = float(np.mean(run[te] <= U_stat))

        # ACI: 顺序处理测试作业
        beta = 1.0 - DELTA
        U_aci = np.empty(len(q_te))
        betas = np.empty(len(q_te))
        errs = np.empty(len(q_te))
        for i in range(len(q_te)):
            c_t = quantile_at(r_cal_sorted, beta)
            u = reqt[te][i] * np.exp(q_te[i] + c_t)
            U_aci[i] = u; betas[i] = beta
            e = 1.0 if run[te][i] > u else 0.0
            errs[i] = e
            beta = float(np.clip(beta + GAMMA * (e - DELTA), BETA_MIN, BETA_MAX))
        cov_aci = float(np.mean(run[te] <= U_aci))

        # 分 4 段覆盖率
        def seg_cov(flag, k=4):
            idx = np.array_split(np.arange(len(flag)), k)
            return [float(flag[ii].mean()) for ii in idx if len(ii)]
        seg_stat = seg_cov(run[te] <= U_stat)
        seg_aci = seg_cov(run[te] <= U_aci)
        out = pd.DataFrame({
            "job_idx": np.arange(i_cal, n),
            "U_cond_static": U_stat, "U_cond_aci": U_aci,
            "beta_aci": betas, "aci_err": errs,
        })
        out.to_csv(RES / f"p3_cond_{fname.replace('.swf.gz','')}.csv", index=False)
        np.savez(RES / f"p3_calib_{fname.replace('.swf.gz','')}.npz",
                 q95_test=q_te, r_cal_sorted=r_cal_sorted, i_cal=i_cal, n_total=n)
        rec = {
            "trace": fname, "n_test": int(len(q_te)),
            "static_cov": cov_stat, "aci_cov": cov_aci,
            "static_seg_min": min(seg_stat), "static_seg_max": max(seg_stat),
            "aci_seg_min": min(seg_aci), "aci_seg_max": max(seg_aci),
            "static_width_med": float(np.median(U_stat / run[te])),
            "aci_width_med": float(np.median(U_aci / run[te])),
            "static_tighten_med": float(np.median(U_stat / reqt[te])),
            "aci_tighten_med": float(np.median(U_aci / reqt[te])),
            "q95_med_ratio_pred_actual": float(np.median(reqt[te] * np.exp(q_te) / run[te])),
            "beta_end": float(beta),
        }
        rows.append(rec)
        print(f"[{fname[:12]}] static cov={cov_stat:.3f} seg=[{min(seg_stat):.2f},{max(seg_stat):.2f}] "
              f"tight={rec['static_tighten_med']:.3f} | aci cov={cov_aci:.3f} "
              f"seg=[{min(seg_aci):.2f},{max(seg_aci):.2f}] tight={rec['aci_tighten_med']:.3f} "
              f"({time.time()-t0:.1f}s)")
    df = pd.DataFrame(rows)
    df.to_csv(RES / "p3_summary.csv", index=False)
    print("saved ->", RES / "p3_summary.csv")


if __name__ == "__main__":
    main()
