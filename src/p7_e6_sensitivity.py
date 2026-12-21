"""P7: E6 敏感性实验（γ、校准窗、负载缩放、跨 trace 迁移；δ 见 E3 前沿）。

输出: results/p7_e6_gamma.csv, p7_e6_calwin.csv, p7_e6_load.csv, p7_e6_transfer.csv
"""
import pathlib
import sys
import time

import numpy as np
import pandas as pd
import xgboost as xgb

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from p1_predict_calibrate import build_features, load_swf
import p2_easy_sim as p2
import p4_s6_experiments as p4

RES = pathlib.Path(r"D:\trae-workspace\projects\jos-conformal-backfill\results")
RAW = pathlib.Path(r"D:\trae-workspace\projects\jos-conformal-backfill\data\raw")
TRACES = ["SDSC-SP2-1998-4.2-cln", "LANL-CM5-1994-4.1-cln", "SDSC-BLUE-2000-4.2-cln"]
DELTA = 0.05
load_trace = p4.load_trace


def s6_metrics(df, cap, q95, rcal, delta=DELTA, gamma=0.02):
    r = p4.simulate_s6(df, cap, q95, rcal, delta=delta, aci=True, gamma=gamma,
                       selection="spt", reservation="max")
    blk = [r.get(f"blk_over_{b}", np.nan) for b in range(4)]
    r["track_err"] = abs(r["shadow_overrun_rate"] - delta)
    r["blk_mae"] = float(np.nanmean([abs(v - delta) for v in blk]))
    return r


def exp_gamma():
    rows = []
    for trace in TRACES:
        df, q95, rcal = load_trace(trace)
        cap = p4.CAP[trace]
        for gamma in [0.005, 0.01, 0.02, 0.05, 0.1]:
            r = s6_metrics(df, cap, q95, rcal, gamma=gamma)
            rows.append({"trace": trace, "gamma": gamma, **{k: r[k] for k in [
                "shadow_overrun_rate", "track_err", "blk_mae", "bsld", "wait_mean", "delta_bf_end"]}})
            print(f"[gamma {trace[:11]} g={gamma}] over={r['shadow_overrun_rate']:.3f} "
                  f"trk={r['track_err']:.3f} blk={r['blk_mae']:.3f} bsld={r['bsld']:.1f}")
    pd.DataFrame(rows).to_csv(RES / "p7_e6_gamma.csv", index=False)


def exp_calwin():
    rows = []
    for trace in TRACES:
        a = load_swf(RAW / f"{trace}.swf.gz")
        a = a[np.argsort(a[:, 0], kind="stable")]
        n = len(a)
        X, log_run = build_features(a)
        reqt = a[:, 3]
        s = log_run - np.log(reqt)
        df, _, _ = load_trace(trace)
        cap = p4.CAP[trace]
        i_test0 = int(n * 0.75)
        for cal_frac in [0.05, 0.10, 0.20, 0.30]:
            t0 = time.time()
            i_cal0 = int(n * (0.75 - cal_frac))
            tr = slice(0, i_cal0); cal = slice(i_cal0, i_test0); te = slice(i_test0, n)
            m = xgb.XGBRegressor(n_estimators=250, max_depth=8, learning_rate=0.05,
                                 subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                                 n_jobs=8, random_state=0, objective="reg:quantileerror",
                                 quantile_alpha=0.95)
            m.fit(X.iloc[tr], s[tr])
            q_cal = m.predict(X.iloc[cal]); q_te = m.predict(X.iloc[te])
            rcal = np.sort(s[cal] - q_cal)
            r = s6_metrics(df, cap, q_te, rcal)
            rows.append({"trace": trace, "cal_frac": cal_frac, "n_cal": i_test0 - i_cal0,
                         **{k: r[k] for k in ["shadow_overrun_rate", "track_err", "blk_mae",
                                              "bsld", "wait_mean", "delta_bf_end"]}})
            print(f"[calwin {trace[:11]} cal={cal_frac:.2f} n={i_test0-i_cal0}] "
                  f"over={r['shadow_overrun_rate']:.3f} bsld={r['bsld']:.1f} ({time.time()-t0:.1f}s)")
    pd.DataFrame(rows).to_csv(RES / "p7_e6_calwin.csv", index=False)


def exp_load():
    rows = []
    for trace in TRACES:
        df, q95, rcal = load_trace(trace)
        cap = p4.CAP[trace]
        t_start = df["submit"].min()
        for load in [0.7, 1.0, 1.3, 1.6]:
            d = df.copy()
            d["submit"] = t_start + (df["submit"] - t_start) / load
            r_s6 = s6_metrics(d, cap, q95, rcal)
            r_u = p2.simulate(d, cap, "user")
            for m, r in [("s6_aci", r_s6), ("user", r_u)]:
                rows.append({"trace": trace, "load_factor": load, "method": m,
                             "shadow_overrun_rate": r["shadow_overrun_rate"],
                             "bsld": r["bsld"], "wait_mean": r["wait_mean"],
                             "backfill_rate": r["backfill_rate"]})
            print(f"[load {trace[:11]} rho={load}] s6 over={r_s6['shadow_overrun_rate']:.3f} "
                  f"bsld={r_s6['bsld']:.1f} | user bsld={r_u['bsld']:.1f}")
    pd.DataFrame(rows).to_csv(RES / "p7_e6_load.csv", index=False)


def exp_transfer():
    loaded = {t: load_trace(t) for t in TRACES}
    rows = []
    for tgt in TRACES:
        df, q95, _ = loaded[tgt]
        cap = p4.CAP[tgt]
        for src in TRACES:
            _, _, rcal_src = loaded[src]
            r = s6_metrics(df, cap, q95, rcal_src)
            rows.append({"target": tgt, "source": src, "same": tgt == src,
                         **{k: r[k] for k in ["shadow_overrun_rate", "track_err", "blk_mae",
                                              "bsld", "wait_mean", "delta_bf_end"]}})
            print(f"[transfer {src[:6]}->{tgt[:11]}] over={r['shadow_overrun_rate']:.3f} "
                  f"trk={r['track_err']:.3f} bsld={r['bsld']:.1f} d_end={r['delta_bf_end']:.3f}")
    pd.DataFrame(rows).to_csv(RES / "p7_e6_transfer.csv", index=False)


if __name__ == "__main__":
    exp_gamma()
    exp_calwin()
    exp_load()
    exp_transfer()
