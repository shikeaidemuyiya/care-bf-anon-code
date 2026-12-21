"""P10: 主表口径整理（主 trace SP2/LANL/BLUE vs 边界 trace HPC2N/DAS2 分层；配对检验为主）。

输入: results/p5_e3_units.csv
输出: results/p10_main_table.csv, p10_main_tests.csv, p10_main_h1.json
"""
import json
import pathlib

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

RES = pathlib.Path(r"D:\trae-workspace\projects\jos-conformal-backfill\results")
MAIN = ["SDSC-SP2-1998-4.2-cln.swf.gz", "LANL-CM5-1994-4.1-cln.swf.gz", "SDSC-BLUE-2000-4.2-cln.swf.gz"]
BOUNDARY = ["HPC2N-2002-2.2-cln.swf.gz", "DAS2-fs4-2003-1.1-cln.swf.gz"]
METHODS = ["user", "oracle", "s6_static", "s6_aci", "s6_aci_d10", "s6_value_aci",
           "s6_user_aci", "hybrid_fcfs"]
RNG = np.random.default_rng(0)


def boot_ci(x, n_boot=10000):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    idx = RNG.integers(0, len(x), size=(n_boot, len(x)))
    m = x[idx].mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    units = pd.read_csv(RES / "p5_e3_units.csv")
    units["group"] = np.where(units["trace"].isin(MAIN), "main", "boundary")
    # 分层汇总
    rows = []
    for g in ["main", "boundary"]:
        d0 = units[units["group"] == g]
        for m in METHODS:
            d = d0[d0["method"] == m]
            if len(d) == 0:
                continue
            rec = {"group": g, "method": m, "n_units": len(d)}
            for k in ["shadow_overrun_rate", "bsld", "wait_mean", "shadow_utilization",
                      "backfill_rate", "delay_mean"]:
                v = d[k].astype(float)
                rec[f"{k}_median"] = float(v.median())
                rec[f"{k}_q25"] = float(v.quantile(0.25))
                rec[f"{k}_q75"] = float(v.quantile(0.75))
                rec[f"{k}_mean"] = float(v.mean())
            rows.append(rec)
    summ = pd.DataFrame(rows)
    summ.to_csv(RES / "p10_main_table.csv", index=False)
    print("== main traces (n=15 units): median [IQR] ==")
    for _, r in summ[summ["group"] == "main"].iterrows():
        print(f"{r['method']:14s} over={r['shadow_overrun_rate_median']:.3f} "
              f"[{r['shadow_overrun_rate_q25']:.3f},{r['shadow_overrun_rate_q75']:.3f}] "
              f"bsld={r['bsld_median']:.1f} [{r['bsld_q25']:.1f},{r['bsld_q75']:.1f}] "
              f"wait={r['wait_mean_median']:.0f} shutil={r['shadow_utilization_median']:.3f} "
              f"bf={r['backfill_rate_median']:.3f}")
    print("\n== boundary traces (n=10 units): median ==")
    for _, r in summ[summ["group"] == "boundary"].iterrows():
        print(f"{r['method']:14s} over={r['shadow_overrun_rate_median']:.3f} "
              f"bsld={r['bsld_median']:.1f} wait={r['wait_mean_median']:.0f} "
              f"shutil={r['shadow_utilization_median']:.3f} bf={r['backfill_rate_median']:.3f}")

    main_u = units[units["group"] == "main"]
    h1 = {}
    for m, tgt in [("s6_aci", 0.05), ("s6_aci_d10", 0.10)]:
        v = main_u[main_u["method"] == m]["shadow_overrun_rate"].astype(float).values
        lo, hi = boot_ci(v)
        h1[m] = {"target_delta": tgt, "n": int(len(v)), "mean": float(v.mean()),
                 "median": float(np.median(v)), "boot_ci_low": lo, "boot_ci_high": hi,
                 "frac_le_target": float((v <= tgt).mean())}
    (RES / "p10_main_h1.json").write_text(json.dumps(h1, indent=2), encoding="utf-8")
    print("\n== H1 (main traces only, n=15) ==", json.dumps(h1, indent=2))

    piv = main_u.pivot_table(index=["trace", "fold"], columns="method",
                             values=["bsld", "wait_mean", "shadow_utilization"])
    tests = []
    for comp in ["user", "oracle", "s6_static", "s6_aci_d10", "s6_value_aci", "s6_user_aci", "hybrid_fcfs"]:
        for metric in ["bsld", "wait_mean", "shadow_utilization"]:
            a = piv[(metric, "s6_aci")]; b = piv[(metric, comp)]
            diff = (a - b).dropna()
            n = len(diff)
            try:
                _, p2s = wilcoxon(diff.values, alternative="two-sided", zero_method="wilcox")
            except Exception:
                p2s = np.nan
            try:
                _, p_less = wilcoxon(diff.values, alternative="less", zero_method="wilcox")
            except Exception:
                p_less = np.nan
            lo, hi = boot_ci(diff.values)
            tests.append({"base": "s6_aci", "comp": comp, "metric": metric, "n_pairs": n,
                          "median_diff": float(np.median(diff)), "mean_diff": float(diff.mean()),
                          "boot_ci_low": lo, "boot_ci_high": hi,
                          "wilcoxon_two_sided_p": float(p2s) if np.isfinite(p2s) else np.nan,
                          "wilcoxon_one_sided_less_p": float(p_less) if np.isfinite(p_less) else np.nan,
                          "cliffs_delta_paired": float(((diff > 0).sum() - (diff < 0).sum()) / n)})
    tests = pd.DataFrame(tests)
    tests.to_csv(RES / "p10_main_tests.csv", index=False)
    print("\n== paired tests (main traces, n=15) ==")
    print(tests[["comp", "metric", "median_diff", "mean_diff", "boot_ci_low", "boot_ci_high",
                 "wilcoxon_two_sided_p", "cliffs_delta_paired"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
