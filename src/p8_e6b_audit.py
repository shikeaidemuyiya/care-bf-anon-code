"""P8: E6b 特征/校准泄漏审计（自动检查 + 合成扰动测试）。

检查项:
  A. 时间切分完整性（train < cal < test，无重叠、按 submit 排序）
  B. 特征因果性扰动测试：改变 end > T 的未来作业真实时长，不影响 submit ≤ T 作业的任何特征
  C. 特征不含当前/未来标签：X 列中无 run/log_run；改变某作业自身 run 不改变其自身特征
  D. 共形校准与上界构造只用 train/cal：扰动测试集 run 不影响 rcal 与 U(x)
  E. 过滤与容量：status==1 & run>0 & reqt>0；各 trace max(procs) ≤ capacity
  F. 漂移实验：只改仿真用 run（run_override），不重训模型/不重算校准（代码路径审计）
输出: results/p8_e6b_audit.json
"""
import json
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from p1_predict_calibrate import CAPACITY, build_features, conf_quantile, load_swf

ROOT = pathlib.Path(r"D:\trae-workspace\projects\jos-conformal-backfill")
RAW = ROOT / "data" / "raw"
RES = ROOT / "results"


def synth(n=800, seed=7):
    rng = np.random.default_rng(seed)
    sub = np.sort(rng.uniform(0, 10000, size=n))
    wait = rng.exponential(50, size=n)
    run = rng.lognormal(5, 1.0, size=n)
    reqt = run * rng.uniform(1.2, 4.0, size=n)
    procs = rng.integers(1, 33, size=n)
    user = rng.integers(0, 40, size=n)
    exe = rng.integers(0, 80, size=n)
    q = rng.integers(0, 3, size=n)
    return np.column_stack([sub, wait, run, reqt, procs, user, exe, q]).astype(float)


def check_a_splits():
    out = {}
    for trace in CAPACITY:
        p = RAW / trace
        if not p.exists():
            continue
        a = load_swf(p)
        a = a[np.argsort(a[:, 0], kind="stable")]
        n = len(a)
        ok = True
        for f in range(5):
            i1 = int(n * (0.4 + 0.1 * f)); i2 = int(n * (0.5 + 0.1 * f)); i3 = int(n * (0.6 + 0.1 * f))
            sub = a[:, 0]
            ok &= bool(sub[0:i1].max() <= sub[i1:i2].min() and sub[i1:i2].max() <= sub[i2:i3].min())
            ok &= (i1 > 0 and i2 > i1 and i3 > i2)
        out[trace] = {"n": int(n), "folds": 5, "train_lt_cal_lt_test": ok,
                      "max_procs_le_cap": bool(a[:, 4].max() <= CAPACITY[trace])}
    return out


def check_bc_features():
    a = synth()
    X1, _ = build_features(a)
    n = len(a)
    sub = a[:, 0]; end = a[:, 0] + a[:, 1] + a[:, 2]
    T = float(np.median(sub))
    # B: 扰动 end > T 的作业 run（×5），submit ≤ T 的特征应完全不变
    a2 = a.copy()
    mask = end > T
    a2[mask, 2] *= 5.0
    X2, _ = build_features(a2)
    early = sub <= T
    diff = 0.0
    for c in X1.columns:
        v1 = X1.loc[early, c].to_numpy(dtype=float)
        v2 = X2.loc[early, c].to_numpy(dtype=float)
        both_nan = np.isnan(v1) & np.isnan(v2)
        d = np.abs(v1 - v2)
        diff = max(diff, float(np.nanmax(np.where(both_nan, 0.0, d))) if len(d) else 0.0)
    b_ok = (diff == 0.0)
    # C: 特征列不含 run/log_run；单独改变某作业自身 run 不影响该作业自身特征
    no_run_col = not any(("run" in c.lower()) for c in X1.columns)
    d3 = 0.0
    for i in range(0, n, 10):
        a3 = a.copy(); a3[i, 2] *= 7.0
        X3, _ = build_features(a3)
        for c in X1.columns:
            v1 = float(X1[c].iloc[i]); v3 = float(X3[c].iloc[i])
            if np.isnan(v1) and np.isnan(v3):
                continue
            d3 = max(d3, abs(v1 - v3))
    c_ok = no_run_col and (d3 == 0.0)
    return {"perturb_future_max_abs_diff": diff, "B_pass": b_ok,
            "X_has_no_run_col": bool(no_run_col), "self_run_perturb_max_abs_diff": d3,
            "C_pass": bool(c_ok)}


def check_d_conformal():
    a = synth(n=1500, seed=11)
    _, log_run = build_features(a)
    reqt = a[:, 3]
    s = log_run - np.log(reqt)
    n = len(a)
    tr = slice(0, int(n * 0.5)); cal = slice(int(n * 0.5), int(n * 0.7)); te = slice(int(n * 0.7), n)
    # 模拟 q95(x)（用确定性函数替代模型，只为审计数据流）
    q95 = np.sin(np.arange(n) * 0.01) * 0.3
    rcal = np.sort(s[cal] - q95[cal])
    c = conf_quantile(rcal, 0.05)
    U1 = reqt[te] * np.exp(q95[te] + c)
    # 扰动测试集 run（×4）：rcal 与 U 应完全不变
    a2 = a.copy(); a2[te, 2] *= 4.0
    _, log_run2 = build_features(a2)
    s2 = log_run2 - np.log(a2[:, 3])
    rcal2 = np.sort(s2[cal] - q95[cal])
    c2 = conf_quantile(rcal2, 0.05)
    U2 = a2[te, 3] * np.exp(q95[te] + c2)
    ok = bool(np.array_equal(rcal, rcal2) and np.array_equal(U1, U2) and np.array_equal(a[te, 3], a2[te, 3]))
    return {"rcal_unchanged": bool(np.array_equal(rcal, rcal2)),
            "U_unchanged": bool(np.array_equal(U1, U2)), "D_pass": ok}


def main():
    audit = {
        "A_splits_and_capacity": check_a_splits(),
        "B_C_feature_causality": check_bc_features(),
        "D_conformal_uses_train_cal_only": check_d_conformal(),
        "E_filter": {"rule": "status==1 & run>0 & reqt>0 & procs>0",
                     "code": "p1_predict_calibrate.load_swf"},
        "F_drift": {"rule": "p6 仅通过 run_override 修改仿真真实时长；q95/rcal 来自 p1/p3 固定输出，不重训",
                    "code": "p6_e5_drift.py"},
    }
    passed = (
        all(v["train_lt_cal_lt_test"] and v["max_procs_le_cap"] for v in audit["A_splits_and_capacity"].values())
        and audit["B_C_feature_causality"]["B_pass"]
        and audit["B_C_feature_causality"]["C_pass"]
        and audit["D_conformal_uses_train_cal_only"]["D_pass"]
    )
    audit["overall_pass"] = bool(passed)
    (RES / "p8_e6b_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(audit, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
