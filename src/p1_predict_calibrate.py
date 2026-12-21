"""P1: 因果运行时预测 + split conformal 上界 + 用户估计共形收紧（5 个 PWA trace）。

对每个 trace（rolling-origin 时间切分 60/15/25）:
  - 特征只用提交时刻可知信息 + 已完成作业的历史统计（end <= submit，严格因果）
  - XGBoost 点预测 log(runtime)
  - split conformal: U_ml(x) = exp(yhat + q_{1-delta}(residual_cal))
  - 用户估计共形收紧: U_user(x) = req * exp(q_{1-delta}(log(T/req)_cal))
输出:
  results/p1_summary.csv / p1_summary.json
  results/p1_test_pred_<trace>.csv （供 P2 仿真使用）
"""
import gzip
import json
import pathlib
import time

import numpy as np
import pandas as pd
import xgboost as xgb

ROOT = pathlib.Path(r"D:\trae-workspace\projects\jos-conformal-backfill")
RAW = ROOT / "data" / "raw"
RES = ROOT / "results"
RES.mkdir(parents=True, exist_ok=True)

# trace -> (机器总处理器数, 备注)
CAPACITY = {
    "SDSC-SP2-1998-4.2-cln.swf.gz": 128,
    "HPC2N-2002-2.2-cln.swf.gz": 240,
    "LANL-CM5-1994-4.1-cln.swf.gz": 1024,
    "SDSC-BLUE-2000-4.2-cln.swf.gz": 1152,
    "DAS2-fs4-2003-1.1-cln.swf.gz": 64,
}
DELTAS = [0.05, 0.10]


def load_swf(path):
    cols = []
    with gzip.open(path, "rt", errors="ignore") as f:
        for line in f:
            if not line.strip() or line.startswith(";"):
                continue
            p = line.split()
            if len(p) < 11:
                continue
            try:
                sub, wait, run = float(p[1]), float(p[2]), float(p[3])
                alloc = int(float(p[4])); reqp = int(float(p[7])); reqt = float(p[8])
                status = int(float(p[10])); user = int(float(p[11])); exe = int(float(p[13]))
                q = int(float(p[14])) if len(p) > 14 else -1
            except ValueError:
                continue
            if status != 1 or run <= 0 or reqt <= 0:
                continue
            procs = reqp if reqp > 0 else alloc
            if procs <= 0:
                continue
            cols.append((sub, wait, run, reqt, procs, user, exe, q))
    a = np.array(cols, dtype=np.float64)
    return a


def build_features(a):
    """严格因果特征：按 submit 顺序扫描，历史只含 end<=submit 的已完成作业。"""
    sub, wait, run = a[:, 0], a[:, 1], a[:, 2]
    reqt, procs = a[:, 3], a[:, 4]
    user, exe, q = a[:, 5].astype(np.int64), a[:, 6].astype(np.int64), a[:, 7].astype(np.int64)
    n = len(a)
    end = sub + wait + run
    order_sub = np.argsort(sub, kind="stable")
    order_end = np.argsort(end, kind="stable")
    log_run = np.log(run)

    f = {k: np.full(n, np.nan, dtype=np.float64) for k in [
        "u_cnt", "u_mean", "u_std", "u_last", "e_cnt", "e_mean", "glob_cnt", "glob_mean"]}
    u_stat = {}  # uid -> [cnt, sum, sumsq, last]
    e_stat = {}  # eid -> [cnt, sum]
    g_cnt, g_sum = 0, 0.0
    pe = 0
    for i in order_sub:
        t = sub[i]
        while pe < n and end[order_end[pe]] <= t:
            j = order_end[pe]; pe += 1
            uj, ej, lr = user[j], exe[j], log_run[j]
            s = u_stat.get(uj)
            if s is None:
                u_stat[uj] = [1, lr, lr * lr, lr]
            else:
                s[0] += 1; s[1] += lr; s[2] += lr * lr; s[3] = lr
            se = e_stat.get(ej)
            if se is None:
                e_stat[ej] = [1, lr]
            else:
                se[0] += 1; se[1] += lr
            g_cnt += 1; g_sum += lr
        s = u_stat.get(user[i])
        if s and s[0] > 0:
            m = s[1] / s[0]
            var = max(0.0, s[2] / s[0] - m * m)
            f["u_cnt"][i] = s[0]; f["u_mean"][i] = m; f["u_std"][i] = var ** 0.5; f["u_last"][i] = s[3]
        se = e_stat.get(exe[i])
        if se and se[0] > 0:
            f["e_cnt"][i] = se[0]; f["e_mean"][i] = se[1] / se[0]
        f["glob_cnt"][i] = g_cnt
        f["glob_mean"][i] = g_sum / g_cnt if g_cnt else np.nan

    hour = (sub % 86400.0) / 3600.0
    day = (sub / 86400.0)
    X = pd.DataFrame({
        "log_reqt": np.log(reqt),
        "log_procs": np.log(procs.astype(float)),
        "reqt_over_umean": np.log(reqt) - f["u_mean"],
        "hour_sin": np.sin(2 * np.pi * hour / 24.0),
        "hour_cos": np.cos(2 * np.pi * hour / 24.0),
        "day": day,
        "user": user.astype(np.float32),
        "exec": exe.astype(np.float32),
        "queue": q.astype(np.float32),
        **{k: v.astype(np.float32) for k, v in f.items()},
    })
    return X, log_run


def conf_quantile(scores, delta):
    """split conformal 的有限样本修正分位。"""
    n = len(scores)
    k = int(np.ceil((n + 1) * (1 - delta)))
    k = min(max(k, 1), n)
    return float(np.partition(scores, k - 1)[k - 1])


def main():
    rows = []
    for fname, cap in CAPACITY.items():
        p = RAW / fname
        if not p.exists():
            print("MISSING", fname); continue
        t0 = time.time()
        a = load_swf(p)
        a = a[np.argsort(a[:, 0], kind="stable")]
        n = len(a)
        X, log_run = build_features(a)
        sub = a[:, 0]; run = a[:, 2]; reqt = a[:, 3]
        i_tr = int(n * 0.60); i_cal = int(n * 0.75)
        tr, cal, te = slice(0, i_tr), slice(i_tr, i_cal), slice(i_cal, n)
        model = xgb.XGBRegressor(
            n_estimators=300, max_depth=8, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, tree_method="hist", n_jobs=8, random_state=0,
            objective="reg:squarederror")
        model.fit(X.iloc[tr], log_run[tr])
        pred_cal = model.predict(X.iloc[cal])
        pred_te = model.predict(X.iloc[te])
        res_cal = log_run[cal] - pred_cal
        res_te = log_run[te] - pred_te
        # 用户估计残差（log 空间）
        ureq_cal = np.log(run[cal]) - np.log(reqt[cal])
        ureq_te = np.log(run[te]) - np.log(reqt[te])

        out = pd.DataFrame({
            "job_idx": np.arange(i_cal, n),
            "submit": sub[te], "run": run[te], "reqt": reqt[te],
            "wait": a[te, 1], "procs": a[te, 4].astype(int),
            "pred_log": pred_te, "pred": np.exp(pred_te),
            "u_mean": X["u_mean"].values[te],
        })
        rec = {"trace": fname, "capacity": cap, "n_total": int(n), "n_train": int(i_tr),
               "n_cal": int(i_cal - i_tr), "n_test": int(n - i_cal),
               "test_t_start": float(sub[i_cal]), "test_t_end": float(sub[-1]),
               "user_med_ratio_test": float(np.median(reqt[te] / run[te])),
               "user_cov_at_delta05": float(np.mean(run[te] <= reqt[te])),
               "ml_log_mae": float(np.mean(np.abs(res_te))),
               "ml_med_abs_pct_err": float(np.median(np.abs(np.exp(pred_te - np.log(run[te])) - 1))),
               "user_log_mae": float(np.mean(np.abs(ureq_te))),
               "hist_log_mae": float(np.nanmean(np.abs(X["u_mean"].values[te] - np.log(run[te]))))}
        for d in DELTAS:
            q_hi = conf_quantile(res_cal, d)
            U_ml = np.exp(pred_te + q_hi)
            out[f"U_ml_d{int(d*100):02d}"] = U_ml
            rec[f"ml_q_d{int(d*100):02d}"] = q_hi
            rec[f"ml_cov_test_d{int(d*100):02d}"] = float(np.mean(run[te] <= U_ml))
            rec[f"ml_width_med_d{int(d*100):02d}"] = float(np.median(U_ml / run[te]))
            q_u = conf_quantile(ureq_cal, d)
            U_user = reqt[te] * np.exp(q_u)
            out[f"U_user_d{int(d*100):02d}"] = U_user
            rec[f"user_q_d{int(d*100):02d}"] = q_u
            rec[f"user_tighten_factor_d{int(d*100):02d}"] = float(np.exp(q_u))
            rec[f"user_conf_cov_test_d{int(d*100):02d}"] = float(np.mean(run[te] <= U_user))
            rec[f"user_conf_width_med_d{int(d*100):02d}"] = float(np.median(U_user / run[te]))
        out.to_csv(RES / f"p1_test_pred_{fname.replace('.swf.gz','')}.csv", index=False)
        rows.append(rec)
        print(f"[{fname}] n={n} test={n-i_cal} | ml_mae={rec['ml_log_mae']:.3f} "
              f"cov@5%={rec['ml_cov_test_d05']:.3f} width={rec['ml_width_med_d05']:.2f} | "
              f"user_tighten@5%={rec['user_tighten_factor_d05']:.3f} "
              f"ucov@5%={rec['user_conf_cov_test_d05']:.3f} | {time.time()-t0:.1f}s")
    df = pd.DataFrame(rows)
    df.to_csv(RES / "p1_summary.csv", index=False)
    (RES / "p1_summary.json").write_text(df.to_json(orient="records", indent=2), encoding="utf-8")
    print("saved ->", RES / "p1_summary.csv")


if __name__ == "__main__":
    main()
