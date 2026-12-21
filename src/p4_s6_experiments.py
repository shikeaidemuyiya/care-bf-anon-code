"""P4: 完整 S6（风险预算分配 + 价值/风险选择 + ACI）+ E3 δ 前沿 + E5 漂移验证 + E8 校验。

S6 设定:
  - 保留侧（running 作业剩余估计）默认沿用用户 RequestedTime（保持影子长度）；可选 robust=δ/2 用共形上界
  - 准入侧: 候选回填作业用条件共形上界 U(x; δ_j) 认证，影子内 Σδ_j ≤ δ_bf
    选择: 对 k=1..K，每作业分 δ_bf/k，认证池按价值 pred*procs 贪心选 k 个，取总价值最大者
  - ACI: 影子结束后 err=1[任一超窗]，δ_bf ← clip(δ_bf + γ(err−δ), 0.002, 0.5)
输出: results/p4_frontier.csv, results/p4_drift.csv, results/p4_sanity.json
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
BSLD_TAU = 10.0
DELTAS = [0.01, 0.02, 0.05, 0.10, 0.20]
FRONTIER_TRACES = ["SDSC-SP2-1998-4.2-cln", "LANL-CM5-1994-4.1-cln", "SDSC-BLUE-2000-4.2-cln"]


def load_trace(trace):
    df = pd.read_csv(RES / f"p1_test_pred_{trace}.csv").sort_values("submit", kind="stable").reset_index(drop=True)
    z = np.load(RES / f"p3_calib_{trace}.npz")
    return df, z["q95_test"].astype(np.float64), np.sort(z["r_cal_sorted"].astype(np.float64))


def qlevel(rcal_sorted, level):
    n = len(rcal_sorted)
    k = int(np.ceil((n + 1) * level))
    k = min(max(k, 1), n)
    return float(rcal_sorted[k - 1])


def simulate_s6(df, cap, q95, rcal_sorted, delta=0.05, aci=False, gamma=0.02,
                reservation="user", selection="value", run_override=None, maxk=10,
                return_jobs=False):
    n = len(df)
    sub = df["submit"].values.astype(np.float64)
    run = df["run"].values.astype(np.float64) if run_override is None else np.asarray(run_override, dtype=np.float64)
    procs = df["procs"].values.astype(np.int64)
    reqt = df["reqt"].values.astype(np.float64)
    pred = df["pred"].values.astype(np.float64)
    # value: 默认按期望工作量；spt 按 BSLD 收益（短作业优先，1/max(run,10)）
    val = pred * procs if selection != "spt" else 1.0 / np.maximum(pred, BSLD_TAU)
    log_base = np.log(reqt) + q95
    cap = max(cap, int(procs.max()))

    delta_bf = float(delta)
    delta_res = delta * 0.5 if reservation in ("robust", "max") else 0.0
    c_res = qlevel(rcal_sorted, 1.0 - delta_res) if delta_res > 0 else None

    def run_est(j):
        if reservation == "user":
            return reqt[j]
        if reservation == "robust":
            return float(np.exp(log_base[j] + c_res))
        return max(reqt[j], float(np.exp(log_base[j] + c_res)))  # "max": 永不短于用户估计

    free = cap
    running = []  # dict(start, finish, est_finish, procs, idx)
    queue = []
    ai = 0
    t = sub[0] if n else 0.0
    starts = np.zeros(n); finishes = np.zeros(n)
    is_bf = np.zeros(n, dtype=bool)
    n_shadow = n_shadow_bf = n_shadow_over = 0
    n_bf_jobs = n_bf_over_jobs = 0
    delays = []
    shadow_t = []; shadow_over = []
    sh_avail = 0.0; sh_filled = 0.0; bf_cpu_s = 0.0

    while ai < n or queue or running:
        while ai < n and sub[ai] <= t + 1e-9:
            queue.append(ai); ai += 1
        if running:
            keep = []
            for r in running:
                if r["finish"] <= t + 1e-9:
                    free += r["procs"]
                else:
                    keep.append(r)
            running = keep
        while True:
            if not queue:
                break
            h = queue[0]
            if procs[h] <= free:
                queue.pop(0)
                starts[h] = t; finishes[h] = t + run[h]
                free -= procs[h]
                running.append({"start": t, "finish": finishes[h], "est_finish": t + run_est(h),
                                "procs": procs[h], "idx": h})
                continue
            need = procs[h] - free
            rel = sorted([(r["est_finish"], r["procs"]) for r in running])
            acc = 0; t_res = t
            for ef, pp in rel:
                acc += pp; t_res = ef
                if acc >= need:
                    break
            if acc < need:
                t_res = t + 1e3
            picked = []
            free_before = free
            if t_res > t + 1e-9:
                sh_avail += free_before * (t_res - t)
            if selection == "fcfs":
                # 每作业固定水平 δ（无预算分配/无选择），FCFS 顺序
                c = qlevel(rcal_sorted, 1.0 - delta_bf)
                lim = t_res - t
                for pos in range(1, len(queue)):
                    j = queue[pos]
                    if procs[j] <= free and (log_base[j] + c) <= np.log(max(lim, 1e-9)) + 1e-9:
                        picked.append((pos, j))
                        free -= procs[j]
            else:
                cand = [j for j in queue[1:] if procs[j] <= free]
                if cand:
                    cand_arr = np.asarray(cand, dtype=np.int64)
                    cvals = val[cand_arr]
                    lb = log_base[cand_arr]
                    pr = procs[cand_arr]
                    best_val = -1.0; best_js = None
                    lim = max(t_res - t, 1e-9)
                    loglim = np.log(lim)
                    maxk_eff = min(maxk, len(cand))
                    for k in range(1, maxk_eff + 1):
                        c = qlevel(rcal_sorted, 1.0 - delta_bf / k)
                        ok = (lb + c) <= loglim + 1e-9
                        if ok.sum() < k:
                            break
                        idx_ok = np.where(ok)[0]
                        order = idx_ok[np.argsort(-cvals[idx_ok], kind="stable")]
                        free_t = free; vsum = 0.0; sel = []
                        for oi in order:
                            if pr[oi] <= free_t:
                                sel.append(int(cand_arr[oi])); free_t -= int(pr[oi]); vsum += float(cvals[oi])
                                if len(sel) == k:
                                    break
                        if len(sel) == k and vsum > best_val:
                            best_val = vsum; best_js = sel
                    if best_js:
                        for j in best_js:
                            picked.append((None, j))
                            free -= procs[j]
            if picked:
                # 移除并启动
                js = [j for _, j in picked]
                js_set = set(js)
                queue = [h] + [j for j in queue[1:] if j not in js_set]
                Dmax = 0.0; over = False
                for j in js:
                    starts[j] = t; finishes[j] = t + run[j]
                    is_bf[j] = True
                    ef = t + run_est(j)
                    running.append({"start": t, "finish": finishes[j], "est_finish": ef,
                                    "procs": procs[j], "idx": j})
                    n_bf_jobs += 1
                    sh_filled += procs[j] * max(0.0, min(finishes[j], t_res) - t)
                    bf_cpu_s += procs[j] * run[j]
                    if finishes[j] > t_res + 1e-9:
                        over = True; Dmax = max(Dmax, finishes[j] - t_res); n_bf_over_jobs += 1
                n_shadow += 1; n_shadow_bf += 1
                shadow_t.append(t); shadow_over.append(1.0 if over else 0.0)
                if over:
                    n_shadow_over += 1
                delays.append(Dmax)
                if aci:
                    # err > delta 时收紧预算（delta_bf 减小 → 上界更保守）；err < delta 时放宽
                    delta_bf = float(np.clip(delta_bf - gamma * ((1.0 if over else 0.0) - delta), 0.002, 0.5))
                continue
            break
        nt = sub[ai] if ai < n else np.inf
        for r in running:
            if r["finish"] < nt:
                nt = r["finish"]
        if not np.isfinite(nt):
            break
        t = nt

    waits = starts - sub
    bsl = (waits + run) / np.maximum(run, BSLD_TAU)
    horizon = finishes.max() - sub.min()
    delays = np.asarray(delays) if delays else np.zeros(1)
    res = {
        "n_jobs": n,
        "shadow_overrun_rate": float(n_shadow_over / n_shadow_bf) if n_shadow_bf else 0.0,
        "job_overrun_rate": float(n_bf_over_jobs / n_bf_jobs) if n_bf_jobs else 0.0,
        "shadow_bf_count": int(n_shadow_bf),
        "delay_mean": float(delays.mean()), "delay_p95": float(np.percentile(delays, 95)),
        "delay_max": float(delays.max()),
        "bsld": float(bsl.mean()), "wait_mean": float(waits.mean()),
        "wait_p95": float(np.percentile(waits, 95)),
        "utilization": float((run * procs).sum() / (cap * horizon)) if horizon > 0 else 0.0,
        "backfill_rate": float(is_bf.mean()),
        "delta_bf_end": float(delta_bf),
        "shadow_utilization": float(sh_filled / sh_avail) if sh_avail > 0 else 0.0,
        "shadow_avail_cpu_h": float(sh_avail / 3600.0),
        "backfill_cpu_h": float(bf_cpu_s / 3600.0),
    }
    # 4 段超窗率（按影子决策时间）
    if shadow_t:
        st = np.asarray(shadow_t); so = np.asarray(shadow_over)
        edges = np.linspace(sub.min(), sub.max() + 1e-9, 5)
        blk = []
        for b in range(4):
            m = (st >= edges[b]) & (st < edges[b + 1])
            blk.append(float(so[m].mean()) if m.sum() else float("nan"))
        for b, v in enumerate(blk):
            res[f"blk_over_{b}"] = v
    if return_jobs:
        jobs = pd.DataFrame({"submit": sub, "run": run, "procs": procs,
                             "start": starts, "finish": finishes, "is_bf": is_bf})
        return res, jobs
    return res


def run_frontier():
    rows = []
    for trace in FRONTIER_TRACES:
        df, q95, rcal = load_trace(trace)
        cap = CAP[trace]
        for delta in DELTAS:
            for method, kw in [
                ("s6_static", dict(aci=False, selection="value")),
                ("s6_aci", dict(aci=True, selection="value")),
                ("hybrid_fcfs", dict(aci=False, selection="fcfs")),
                ("s6_max_static", dict(aci=False, selection="value", reservation="max")),
                ("s6_spt_static", dict(aci=False, selection="spt")),
                ("s6_spt_aci", dict(aci=True, selection="spt")),
                ("s6_spt_max_static", dict(aci=False, selection="spt", reservation="max")),
                ("s6_spt_max_aci", dict(aci=True, selection="spt", reservation="max")),
            ]:
                t0 = time.time()
                r = simulate_s6(df, cap, q95, rcal, delta=delta, **kw)
                r.update({"trace": trace, "method": method, "delta": delta})
                rows.append(r)
                print(f"[{trace[:11]}][{method:11s}][d={delta:.2f}] over={r['shadow_overrun_rate']:.3f} "
                      f"bsld={r['bsld']:.1f} wait={r['wait_mean']:.0f} bf={r['backfill_rate']:.3f} "
                      f"({time.time()-t0:.1f}s)")
        # user / oracle 参考（与 δ 无关）
        import p2_easy_sim as p2
        for mode in ["user", "oracle"]:
            r = p2.simulate(df, cap, mode)
            r.update({"trace": trace, "method": mode, "delta": np.nan, "delta_bf_end": np.nan})
            rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(RES / "p4_frontier.csv", index=False)
    print("saved ->", RES / "p4_frontier.csv")


def run_drift():
    rows = []
    for trace in ["SDSC-SP2-1998-4.2-cln", "SDSC-BLUE-2000-4.2-cln"]:
        df, q95, rcal = load_trace(trace)
        cap = CAP[trace]
        n = len(df); half = n // 2
        base_run = df["run"].values.astype(np.float64).copy()
        for scen, factor in [("slow_x1.5", 1.5), ("fast_x0.6", 0.6)]:
            run_d = base_run.copy(); run_d[half:] *= factor
            for aci in [False, True]:
                r = simulate_s6(df, cap, q95, rcal, delta=0.05, aci=aci, selection="value", run_override=run_d)
                r.update({"trace": trace, "scenario": scen, "aci": aci})
                rows.append(r)
                print(f"[{trace[:11]}][{scen}][aci={aci}] over={r['shadow_overrun_rate']:.3f} "
                      f"blk=[{r.get('blk_over_0',np.nan):.2f},{r.get('blk_over_1',np.nan):.2f},"
                      f"{r.get('blk_over_2',np.nan):.2f},{r.get('blk_over_3',np.nan):.2f}] "
                      f"bsld={r['bsld']:.1f} delta_end={r['delta_bf_end']:.3f}")
    out = pd.DataFrame(rows)
    out.to_csv(RES / "p4_drift.csv", index=False)
    print("saved ->", RES / "p4_drift.csv")


def run_sanity():
    # E8 基础校验：精确估计下 oracle 超窗率=0、容量不超、回填存在；S6 在极小 δ 下超窗率应下降
    out = {}
    for trace in ["SDSC-SP2-1998-4.2-cln", "LANL-CM5-1994-4.1-cln"]:
        df, q95, rcal = load_trace(trace)
        cap = CAP[trace]
        import p2_easy_sim as p2
        o = p2.simulate(df, cap, "oracle")
        out[trace] = {"oracle_shadow_overrun": o["shadow_overrun_rate"],
                      "oracle_backfill_rate": o["backfill_rate"],
                      "max_procs_le_cap": bool(df["procs"].max() <= cap)}
        assert o["shadow_overrun_rate"] == 0.0
        assert df["procs"].max() <= cap
    (RES / "p4_sanity.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("sanity:", out)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(pathlib.Path(__file__).parent))
    run_sanity()
    run_frontier()
    run_drift()
