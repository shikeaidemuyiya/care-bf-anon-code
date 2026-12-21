"""P2: EASY backfilling 离散事件仿真（仅测试窗口，5 traces × 多估计模式）。

模式（估计函数 est(job) 用于保留/回填判定）:
  user        : 用户 RequestedTime（S2）
  ml          : XGBoost 点预测（S3）
  ml_buf15    : 点预测 ×1.5（S4）
  ml_buf20    : 点预测 ×2.0（S4b）
  user_conf   : 用户估计 + 共形上界 U_user_d05（S5u）
  ml_conf     : 点预测 + 每作业共形上界 U_ml_d05（S5，Centile-style 均分）
  oracle      : 真实运行时间（S8）
  care_simple : S6-lite：U_ml_d05 认证 + 在跑作业用 U 剩余上界做稳健保留 + 认证候选按 pred*procs 价值选择

指标: 影子级超窗率(有回填的影子)、作业级超窗率、平均/p95 队首延迟 D、BSLD、平均等待、
      makespan、利用率、回填率。
输出: results/p2_results.csv / p2_results.json
"""
import json
import pathlib
import time

import numpy as np
import pandas as pd

ROOT = pathlib.Path(r"D:\trae-workspace\projects\jos-conformal-backfill")
RES = ROOT / "results"
CAP = {
    "SDSC-SP2-1998-4.2-cln": 128, "HPC2N-2002-2.2-cln": 240,
    "LANL-CM5-1994-4.1-cln": 1024, "SDSC-BLUE-2000-4.2-cln": 1152,
    "DAS2-fs4-2003-1.1-cln": 64,
}
MODES = ["user", "ml", "ml_buf15", "ml_buf20", "user_conf", "ml_conf", "oracle", "care_simple",
         "cond_static", "cond_aci", "cond_hybrid", "cond_hybrid_static"]
BSLD_TAU = 10.0


def estimates(df, mode):
    if mode == "user": return df["reqt"].values
    if mode == "ml": return df["pred"].values
    if mode == "ml_buf15": return df["pred"].values * 1.5
    if mode == "ml_buf20": return df["pred"].values * 2.0
    if mode == "user_conf": return df["U_user_d05"].values
    if mode == "ml_conf": return df["U_ml_d05"].values
    if mode == "oracle": return df["run"].values
    if mode == "care_simple": return df["U_ml_d05"].values
    if mode == "cond_static": return df["U_cond_static"].values
    if mode == "cond_aci": return df["U_cond_aci"].values
    if mode in ("cond_hybrid", "cond_hybrid_static"): return df["reqt"].values
    raise ValueError(mode)


def admit_estimates(df, mode, est):
    """准入估计：cond_hybrid 系列用条件共形上界做候选准入，同时保留用户估计做大保留影子。"""
    if mode == "cond_hybrid": return df["U_cond_aci"].values
    if mode == "cond_hybrid_static": return df["U_cond_static"].values
    return est


def simulate(df, cap, mode, return_jobs=False):
    df = df.sort_values("submit", kind="stable").reset_index(drop=True)
    n = len(df)
    sub = df["submit"].values.astype(np.float64)
    run = df["run"].values.astype(np.float64)
    procs = df["procs"].values.astype(np.int64)
    est = estimates(df, mode)
    est_adm = admit_estimates(df, mode, est)
    val = df["pred"].values * df["procs"].values  # 选择价值（仅 care_simple 用）
    cap = max(cap, int(procs.max()))
    robust = (mode == "care_simple")

    free = cap
    # 运行中: list of dict(start, finish, est_finish, procs, idx)
    running = []
    queue = []  # job indices, FIFO by submit
    ai = 0
    t = sub[0] if n else 0.0
    waits = np.zeros(n); starts = np.zeros(n); finishes = np.zeros(n)
    is_bf = np.zeros(n, dtype=bool)
    n_shadow = n_shadow_bf = n_shadow_over = 0
    delays = []          # 每个"有回填的影子"的 D
    n_bf_jobs = n_bf_over_jobs = 0
    sh_avail = 0.0       # 影子可用 CPU·秒 = free_at_t * (t_res - t)
    sh_filled = 0.0      # 影子内回填填充 CPU·秒
    bf_cpu_s = 0.0       # 回填作业总 CPU·秒

    def release_at(t_now):
        nonlocal free, running
        if not running:
            return
        keep = []
        for r in running:
            if r["finish"] <= t_now + 1e-9:
                free += r["procs"]
            else:
                keep.append(r)
        running = keep

    def next_event_time(t_now):
        nxt = sub[ai] if ai < n else np.inf
        for r in running:
            if r["finish"] < nxt:
                nxt = r["finish"]
        return nxt

    while ai < n or queue or running:
        # 1) 入队到达
        while ai < n and sub[ai] <= t + 1e-9:
            queue.append(ai); ai += 1
        # 2) 释放完成
        release_at(t)
        # 3) 调度循环
        while True:
            if not queue:
                break
            h = queue[0]
            if procs[h] <= free:
                # 启动队首
                queue.pop(0)
                st = t; waits[h] = st - sub[h]; starts[h] = st; finishes[h] = st + run[h]
                free -= procs[h]
                running.append({"start": st, "finish": st + run[h],
                                "est_finish": st + est[h], "procs": procs[h], "idx": h})
                continue
            # 队首阻塞 -> 计算保留 t_res
            need = procs[h] - free
            if robust:
                # 在跑作业完成估计 = start + U_total（conformal 上界）
                rel = sorted([(r["start"] + est[r["idx"]], r["procs"]) for r in running])
            else:
                rel = sorted([(r["est_finish"], r["procs"]) for r in running])
            acc = 0; t_res = t
            for ef, pp in rel:
                acc += pp
                t_res = ef
                if acc >= need:
                    break
            if acc < need:
                t_res = t + 1e3  # 理论上不会发生（running 总会释放完）
            # 回填候选
            if robust:
                cand = []
                for pos in range(1, len(queue)):
                    j = queue[pos]
                    if procs[j] <= free and t + est_adm[j] <= t_res + 1e-9:
                        cand.append(pos)
                cand.sort(key=lambda pos: -val[queue[pos]])
                started_any = False; Dmax = 0.0; over_any = False
                picked = []
                for pos in cand:
                    j = queue[pos]
                    if procs[j] <= free:
                        picked.append(j)
                        free -= procs[j]
                        st = t; waits[j] = st - sub[j]; starts[j] = st; finishes[j] = st + run[j]
                        is_bf[j] = True; started_any = True
                        running.append({"start": st, "finish": st + run[j],
                                        "est_finish": st + est[j], "procs": procs[j], "idx": j})
                        if st + run[j] > t_res + 1e-9:
                            over_any = True; Dmax = max(Dmax, st + run[j] - t_res)
                        n_bf_jobs += 1
                        if st + run[j] > t_res + 1e-9: n_bf_over_jobs += 1
                if picked:
                    for j in picked: queue.remove(j)
                    n_shadow += 1; n_shadow_bf += 1
                    if over_any: n_shadow_over += 1
                    delays.append(Dmax)
            else:
                started_any = False; Dmax = 0.0; over_any = False; picked = []
                free_before = free
                if t_res > t + 1e-9:
                    sh_avail += free_before * (t_res - t)
                pos = 1
                while pos < len(queue):
                    j = queue[pos]
                    if procs[j] <= free and t + est_adm[j] <= t_res + 1e-9:
                        free -= procs[j]
                        st = t; waits[j] = st - sub[j]; starts[j] = st; finishes[j] = st + run[j]
                        is_bf[j] = True; started_any = True
                        running.append({"start": st, "finish": st + run[j],
                                        "est_finish": st + est[j], "procs": procs[j], "idx": j})
                        if st + run[j] > t_res + 1e-9:
                            over_any = True; Dmax = max(Dmax, st + run[j] - t_res)
                        n_bf_jobs += 1
                        if st + run[j] > t_res + 1e-9: n_bf_over_jobs += 1
                        sh_filled += procs[j] * max(0.0, min(st + run[j], t_res) - t)
                        bf_cpu_s += procs[j] * run[j]
                        picked.append(pos)
                        pos += 1
                    else:
                        pos += 1
                if picked:
                    for pos in reversed(picked): queue.pop(pos)
                    n_shadow += 1; n_shadow_bf += 1
                    if over_any: n_shadow_over += 1
                    delays.append(Dmax)
            if not started_any:
                break
        # 4) 推进时间
        nt = next_event_time(t)
        if not np.isfinite(nt):
            break
        t = nt

    waits = starts - sub
    bsl = (waits + run) / np.maximum(run, BSLD_TAU)
    horizon = finishes.max() - sub.min()
    util = float((run * procs).sum() / (cap * horizon)) if horizon > 0 else 0.0
    delays = np.array(delays) if delays else np.zeros(1)
    res = {
        "mode": mode, "n_jobs": n,
        "shadow_overrun_rate": float(n_shadow_over / n_shadow_bf) if n_shadow_bf else 0.0,
        "job_overrun_rate": float(n_bf_over_jobs / n_bf_jobs) if n_bf_jobs else 0.0,
        "shadow_bf_count": int(n_shadow_bf),
        "delay_mean": float(delays.mean()), "delay_p95": float(np.percentile(delays, 95)),
        "delay_max": float(delays.max()),
        "bsld": float(bsl.mean()), "bsld_p95": float(np.percentile(bsl, 95)),
        "wait_mean": float(waits.mean()), "wait_p95": float(np.percentile(waits, 95)),
        "makespan": float(horizon), "utilization": util,
        "backfill_rate": float(is_bf.mean()),
        "shadow_utilization": float(sh_filled / sh_avail) if sh_avail > 0 else 0.0,
        "shadow_avail_cpu_h": float(sh_avail / 3600.0),
        "backfill_cpu_h": float(bf_cpu_s / 3600.0),
    }
    if return_jobs:
        jobs = pd.DataFrame({"submit": sub, "run": run, "procs": procs,
                             "start": starts, "finish": finishes, "is_bf": is_bf})
        return res, jobs
    return res


def main():
    rows = []
    for trace, cap in CAP.items():
        f = RES / f"p1_test_pred_{trace}.csv"
        if not f.exists():
            print("MISSING", f); continue
        df = pd.read_csv(f)
        p3f = RES / f"p3_cond_{trace}.csv"
        if p3f.exists():
            df = df.merge(pd.read_csv(p3f)[["job_idx", "U_cond_static", "U_cond_aci"]],
                          on="job_idx", how="left")
        for mode in MODES:
            if mode.startswith("cond_") and "U_cond_static" not in df.columns:
                continue
            t0 = time.time()
            r = simulate(df, cap, mode)
            r["trace"] = trace
            rows.append(r)
            print(f"[{trace[:12]}][{mode:11s}] sh_over={r['shadow_overrun_rate']:.3f} "
                  f"job_over={r['job_overrun_rate']:.3f} Dmean={r['delay_mean']:.0f} "
                  f"bsld={r['bsld']:.1f} wait={r['wait_mean']:.0f} util={r['utilization']:.3f} "
                  f"bf={r['backfill_rate']:.3f} ({time.time()-t0:.1f}s)")
    out = pd.DataFrame(rows)[["trace", "mode", "n_jobs", "shadow_overrun_rate", "job_overrun_rate",
                              "shadow_bf_count", "delay_mean", "delay_p95", "delay_max",
                              "bsld", "bsld_p95", "wait_mean", "wait_p95", "makespan",
                              "utilization", "backfill_rate"]]
    out.to_csv(RES / "p2_results.csv", index=False)
    (RES / "p2_results.json").write_text(out.to_json(orient="records", indent=2), encoding="utf-8")
    print("saved ->", RES / "p2_results.csv")


if __name__ == "__main__":
    main()
