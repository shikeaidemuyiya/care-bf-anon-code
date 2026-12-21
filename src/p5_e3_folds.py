"""P5: E3 多折（5 traces × 5 rolling-origin folds = 25 配对单元）+ 影子利用率 + 配对检验。

每折: train 0..(0.4+0.1f), cal ..(0.5+0.1f), test ..(0.6+0.1f)（扩展窗口 rolling-origin）。
每折重训: 点预测 XGBoost（用于 SPT/价值选择）与 q95 分位数模型（用于条件共形上界）。
方法: user, oracle, s6_static(δ=5%), s6_aci(δ=5%), s6_aci_d10(δ=10%), s6_value_aci(δ=5%),
      s6_user_aci(δ=5%, 保留侧纯用户), hybrid_fcfs(δ=5%, 固定每作业水平/FCFS)
输出: results/p5_e3_units.csv, p5_e3_summary.csv, p5_e3_tests.csv, p5_e3_h1.json
"""
import json
import pathlib
import sys
import time

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import wilcoxon

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from p1_predict_calibrate import CAPACITY, build_features, conf_quantile, load_swf
import p2_easy_sim as p2
import p4_s6_experiments as p4

RES = pathlib.Path(r"D:\trae-workspace\projects\jos-conformal-backfill\results")
FOLDS = 5
METHODS = ["user", "oracle", "s6_static", "s6_aci", "s6_aci_d10", "s6_value_aci",
           "s6_user_aci", "hybrid_fcfs"]
KEEP = ["shadow_overrun_rate", "job_overrun_rate", "delay_mean", "bsld", "wait_mean",
        "backfill_rate", "shadow_utilization", "shadow_avail_cpu_h", "backfill_cpu_h",
        "shadow_bf_count", "utilization", "delta_bf_end"]
RNG = np.random.default_rng(0)


def run_units():
    rows = []
    for trace, cap in CAPACITY.items():
        p = pathlib.Path(r"D:\trae-workspace\projects\jos-conformal-backfill\data\raw") / trace
        if not p.exists():
            continue
        a = load_swf(p)
        a = a[np.argsort(a[:, 0], kind="stable")]
        n = len(a)
        X, log_run = build_features(a)
        reqt = a[:, 3]
        s = log_run - np.log(reqt)
        for f in range(FOLDS):
            t0 = time.time()
            i_tr_end = int(n * (0.4 + 0.1 * f))
            i_cal_end = int(n * (0.5 + 0.1 * f))
            i_te_end = int(n * (0.6 + 0.1 * f))
            tr = slice(0, i_tr_end); cal = slice(i_tr_end, i_cal_end); te = slice(i_cal_end, i_te_end)
            m_pt = xgb.XGBRegressor(n_estimators=250, max_depth=8, learning_rate=0.05,
                                    subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                                    n_jobs=8, random_state=0, objective="reg:squarederror")
            m_pt.fit(X.iloc[tr], log_run[tr])
            pred = np.exp(m_pt.predict(X.iloc[te]))
            m_q = xgb.XGBRegressor(n_estimators=250, max_depth=8, learning_rate=0.05,
                                   subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                                   n_jobs=8, random_state=0, objective="reg:quantileerror",
                                   quantile_alpha=0.95)
            m_q.fit(X.iloc[tr], s[tr])
            q_cal = m_q.predict(X.iloc[cal]); q_te = m_q.predict(X.iloc[te])
            rcal_sorted = np.sort(s[cal] - q_cal)
            df = pd.DataFrame({"submit": a[te, 0], "run": a[te, 2], "reqt": a[te, 3],
                               "procs": a[te, 4].astype(int), "pred": pred}).sort_values(
                "submit", kind="stable").reset_index(drop=True)
            # q_te 与 df 同序（te 已是按 submit 排序的切片）
            res_map = {}
            res_map["user"] = p2.simulate(df, cap, "user")
            res_map["oracle"] = p2.simulate(df, cap, "oracle")
            res_map["s6_static"] = p4.simulate_s6(df, cap, q_te, rcal_sorted, delta=0.05, aci=False,
                                                  selection="spt", reservation="max")
            res_map["s6_aci"] = p4.simulate_s6(df, cap, q_te, rcal_sorted, delta=0.05, aci=True,
                                               selection="spt", reservation="max")
            res_map["s6_aci_d10"] = p4.simulate_s6(df, cap, q_te, rcal_sorted, delta=0.10, aci=True,
                                                   selection="spt", reservation="max")
            res_map["s6_value_aci"] = p4.simulate_s6(df, cap, q_te, rcal_sorted, delta=0.05, aci=True,
                                                     selection="value", reservation="max")
            res_map["s6_user_aci"] = p4.simulate_s6(df, cap, q_te, rcal_sorted, delta=0.05, aci=True,
                                                    selection="spt", reservation="user")
            res_map["hybrid_fcfs"] = p4.simulate_s6(df, cap, q_te, rcal_sorted, delta=0.05, aci=False,
                                                    selection="fcfs", reservation="user")
            for m, r in res_map.items():
                rec = {"trace": trace, "fold": f, "method": m, "n_test": len(df),
                       "test_t0": float(a[te, 0][0]), "test_t1": float(a[te, 0][-1])}
                for k in KEEP:
                    rec[k] = r.get(k, np.nan)
                rows.append(rec)
            r5 = res_map["s6_aci"]
            print(f"[{trace[:12]}][f{f}] n={len(df)} s6_aci over={r5['shadow_overrun_rate']:.3f} "
                  f"bsld={r5['bsld']:.1f} shutil={r5['shadow_utilization']:.3f} ({time.time()-t0:.1f}s)")
    units = pd.DataFrame(rows)
    units.to_csv(RES / "p5_e3_units.csv", index=False)
    print("saved ->", RES / "p5_e3_units.csv")
    return units


def bootstrap_ci(x, n_boot=10000):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return (np.nan, np.nan)
    idx = RNG.integers(0, len(x), size=(n_boot, len(x)))
    means = x[idx].mean(axis=1)
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def analyze(units):
    # 汇总: 每方法 median [IQR]
    summ = []
    for m in METHODS:
        d = units[units["method"] == m]
        rec = {"method": m, "n_units": len(d)}
        for k in ["shadow_overrun_rate", "bsld", "wait_mean", "shadow_utilization",
                  "backfill_rate", "delay_mean", "job_overrun_rate"]:
            v = d[k].astype(float)
            rec[f"{k}_median"] = float(v.median())
            rec[f"{k}_q25"] = float(v.quantile(0.25))
            rec[f"{k}_q75"] = float(v.quantile(0.75))
            rec[f"{k}_mean"] = float(v.mean())
        summ.append(rec)
    summ = pd.DataFrame(summ)
    summ.to_csv(RES / "p5_e3_summary.csv", index=False)
    print("\n== summary (median [IQR]) ==")
    for _, r in summ.iterrows():
        print(f"{r['method']:14s} over={r['shadow_overrun_rate_median']:.3f} "
              f"[{r['shadow_overrun_rate_q25']:.3f},{r['shadow_overrun_rate_q75']:.3f}] "
              f"bsld={r['bsld_median']:.1f} [{r['bsld_q25']:.1f},{r['bsld_q75']:.1f}] "
              f"wait={r['wait_mean_median']:.0f} shutil={r['shadow_utilization_median']:.3f} "
              f"bf={r['backfill_rate_median']:.3f}")

    # H1: s6_aci 影子超窗率 ≤ 5%（bootstrap 95% CI 上界 ≤ 6%）
    h1 = {}
    for m, target in [("s6_aci", 0.05), ("s6_aci_d10", 0.10)]:
        v = units[units["method"] == m]["shadow_overrun_rate"].astype(float).values
        lo, hi = bootstrap_ci(v)
        h1[m] = {"target_delta": target, "n": int(len(v)), "mean": float(v.mean()),
                 "median": float(np.median(v)), "boot_ci_low": lo, "boot_ci_high": hi,
                 "frac_le_target": float((v <= target).mean())}
    (RES / "p5_e3_h1.json").write_text(json.dumps(h1, indent=2), encoding="utf-8")
    print("\n== H1 ==", json.dumps(h1, indent=2))

    # 配对检验: s6_aci vs 各对照
    piv = units.pivot_table(index=["trace", "fold"], columns="method", values=["bsld", "wait_mean", "shadow_utilization"])
    tests = []
    base = "s6_aci"
    for comp in ["user", "oracle", "s6_static", "s6_aci_d10", "s6_value_aci", "s6_user_aci", "hybrid_fcfs"]:
        for metric in ["bsld", "wait_mean", "shadow_utilization"]:
            a = piv[(metric, base)]; b = piv[(metric, comp)]
            diff = (a - b).dropna()
            if len(diff) == 0:
                continue
            try:
                stat, pval = wilcoxon(diff.values, alternative="two-sided", zero_method="wilcox")
            except Exception:
                stat, pval = np.nan, np.nan
            try:
                _, p_one = wilcoxon(diff.values, alternative="less", zero_method="wilcox")
            except Exception:
                p_one = np.nan
            n = len(diff)
            npos = int((diff > 0).sum()); nneg = int((diff < 0).sum())
            lo, hi = bootstrap_ci(diff.values)
            tests.append({
                "base": base, "comp": comp, "metric": metric, "n_pairs": n,
                "median_diff": float(np.median(diff)), "mean_diff": float(diff.mean()),
                "boot_ci_low": lo, "boot_ci_high": hi,
                "wilcoxon_two_sided_p": float(pval) if np.isfinite(pval) else np.nan,
                "wilcoxon_one_sided_less_p": float(p_one) if np.isfinite(p_one) else np.nan,
                "cliffs_delta_paired": float((npos - nneg) / n) if n else np.nan,
                "n_base_better": npos, "n_comp_better": nneg,
            })
    tests = pd.DataFrame(tests)
    tests.to_csv(RES / "p5_e3_tests.csv", index=False)
    print("\n== paired tests (s6_aci vs comp) ==")
    print(tests[["comp", "metric", "median_diff", "mean_diff", "boot_ci_low", "boot_ci_high",
                 "wilcoxon_two_sided_p", "wilcoxon_one_sided_less_p", "cliffs_delta_paired"]].round(4).to_string(index=False))


if __name__ == "__main__":
    units = run_units()
    analyze(units)
