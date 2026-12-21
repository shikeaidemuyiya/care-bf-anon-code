"""P6: E5 多 seeds 漂移实验（3 traces × 3 场景 × 10 seeds × 3 方法）。

场景（按测试窗口时间四分位分段，对真实时长乘因子；每作业叠加 seed 相关的 lognormal 抖动）:
  slow_x1.5   : [1.0, 1.0, 1.5, 1.5]
  fast_x0.6   : [1.0, 1.0, 0.6, 0.6]
  phase_shift : [1.0, 1.4, 0.7, 1.5]
方法: user, s6_static (δ=5%, SPT, reservation=max, 无 ACI), s6_aci (同上 + ACI γ=0.02)
指标: 整体/分块影子超窗率、跟踪误差 |overall−δ|、分块 MAE、BSLD、等待
输出: results/p6_e5_runs.csv, p6_e5_summary.csv, p6_e5_tests.csv
"""
import pathlib
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import p2_easy_sim as p2
import p4_s6_experiments as p4
load_trace = p4.load_trace

RES = pathlib.Path(r"D:\trae-workspace\projects\jos-conformal-backfill\results")
TRACES = ["SDSC-SP2-1998-4.2-cln", "LANL-CM5-1994-4.1-cln", "SDSC-BLUE-2000-4.2-cln"]
SCENARIOS = {
    "slow_x1.5": [1.0, 1.0, 1.5, 1.5],
    "fast_x0.6": [1.0, 1.0, 0.6, 0.6],
    "phase_shift": [1.0, 1.4, 0.7, 1.5],
}
SEEDS = list(range(10))
DELTA = 0.05
METHODS = ["user", "s6_static", "s6_aci"]


def drift_factors(n, blocks, seed, sigma=0.10):
    idx = np.array_split(np.arange(n), 4)
    base = np.ones(n)
    for b, ii in enumerate(idx):
        base[ii] = blocks[b]
    rng = np.random.default_rng(1000 + seed)
    noise = np.exp(rng.normal(0.0, sigma, size=n))
    return np.clip(base * noise, 0.4, 2.5)


def main():
    runs = []
    for trace in TRACES:
        df, q95, rcal = load_trace(trace)
        cap = p4.CAP[trace]
        n = len(df)
        base_run = df["run"].values.astype(np.float64)
        for scen, blocks in SCENARIOS.items():
            for seed in SEEDS:
                t0 = time.time()
                run_d = base_run * drift_factors(n, blocks, seed)
                df_d = df.copy(); df_d["run"] = run_d
                r_user = p2.simulate(df_d, cap, "user")
                r_st = p4.simulate_s6(df, cap, q95, rcal, delta=DELTA, aci=False,
                                      selection="spt", reservation="max", run_override=run_d)
                r_ac = p4.simulate_s6(df, cap, q95, rcal, delta=DELTA, aci=True, gamma=0.02,
                                      selection="spt", reservation="max", run_override=run_d)
                for m, r in [("user", r_user), ("s6_static", r_st), ("s6_aci", r_ac)]:
                    rec = {"trace": trace, "scenario": scen, "seed": seed, "method": m,
                           "shadow_overrun_rate": r["shadow_overrun_rate"],
                           "bsld": r["bsld"], "wait_mean": r["wait_mean"],
                           "delta_bf_end": r.get("delta_bf_end", np.nan),
                           "track_err": abs(r["shadow_overrun_rate"] - DELTA)}
                    for b in range(4):
                        rec[f"blk_{b}"] = r.get(f"blk_over_{b}", np.nan)
                    blk = [rec[f"blk_{b}"] for b in range(4)]
                    rec["blk_mae"] = float(np.nanmean([abs(v - DELTA) for v in blk]))
                    runs.append(rec)
                print(f"[{trace[:11]}][{scen:11s}][s{seed}] "
                      f"over u/st/ac={r_user['shadow_overrun_rate']:.3f}/"
                      f"{r_st['shadow_overrun_rate']:.3f}/{r_ac['shadow_overrun_rate']:.3f} "
                      f"blk_ac={[round(r_ac.get(f'blk_over_{b}',np.nan),2) for b in range(4)]} "
                      f"({time.time()-t0:.1f}s)")
    runs = pd.DataFrame(runs)
    runs.to_csv(RES / "p6_e5_runs.csv", index=False)

    # 汇总: trace × scenario × method（跨 seeds 均值）
    summ = runs.groupby(["trace", "scenario", "method"]).agg(
        over_mean=("shadow_overrun_rate", "mean"), over_sd=("shadow_overrun_rate", "std"),
        track_err_mean=("track_err", "mean"), blk_mae_mean=("blk_mae", "mean"),
        bsld_mean=("bsld", "mean"), wait_mean=("wait_mean", "mean"),
        delta_end_mean=("delta_bf_end", "mean"),
        blk0=("blk_0", "mean"), blk1=("blk_1", "mean"), blk2=("blk_2", "mean"), blk3=("blk_3", "mean"),
    ).reset_index()
    summ.to_csv(RES / "p6_e5_summary.csv", index=False)
    print("\n== E5 summary (mean over 10 seeds) ==")
    for _, r in summ.iterrows():
        print(f"{r['trace'][:11]:11s} {r['scenario']:11s} {r['method']:9s} "
              f"over={r['over_mean']:.3f}±{r['over_sd']:.3f} |trk|={r['track_err_mean']:.3f} "
              f"blkMAE={r['blk_mae_mean']:.3f} blk=[{r['blk0']:.2f},{r['blk1']:.2f},{r['blk2']:.2f},{r['blk3']:.2f}] "
              f"bsld={r['bsld_mean']:.1f} d_end={r['delta_end_mean']:.3f}")

    # 配对检验: s6_aci vs s6_static（n=90 个 (trace,scenario,seed) 单元）
    piv = runs.pivot_table(index=["trace", "scenario", "seed"], columns="method",
                           values=["shadow_overrun_rate", "track_err", "blk_mae", "bsld", "wait_mean"])
    tests = []
    for metric in ["shadow_overrun_rate", "track_err", "blk_mae", "bsld", "wait_mean"]:
        a = piv[(metric, "s6_aci")]; b = piv[(metric, "s6_static")]
        diff = (a - b).dropna()
        n = len(diff)
        try:
            stat, p2s = wilcoxon(diff.values, alternative="two-sided", zero_method="wilcox")
        except Exception:
            stat, p2s = np.nan, np.nan
        try:
            _, p_less = wilcoxon(diff.values, alternative="less", zero_method="wilcox")
        except Exception:
            p_less = np.nan
        rng = np.random.default_rng(0)
        idx = rng.integers(0, n, size=(10000, n))
        means = diff.values[idx].mean(axis=1)
        tests.append({"metric": metric, "n_pairs": n, "mean_diff_aci_minus_static": float(diff.mean()),
                      "median_diff": float(np.median(diff)),
                      "boot_ci_low": float(np.percentile(means, 2.5)),
                      "boot_ci_high": float(np.percentile(means, 97.5)),
                      "wilcoxon_two_sided_p": float(p2s) if np.isfinite(p2s) else np.nan,
                      "wilcoxon_one_sided_less_p": float(p_less) if np.isfinite(p_less) else np.nan,
                      "cliffs_delta_paired": float(((diff > 0).sum() - (diff < 0).sum()) / n)})
    tests = pd.DataFrame(tests)
    tests.to_csv(RES / "p6_e5_tests.csv", index=False)
    print("\n== paired tests (s6_aci vs s6_static, n=90) ==")
    print(tests.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
