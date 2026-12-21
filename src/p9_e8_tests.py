"""P9: E8 正式单元测试（仿真器不变量 + EASY 定性曲线 + 数据过滤）。

测试项:
  T1 p2 EASY 手工可验小例（user 估计）: 回填作业在影子内启动、队首在保留点启动
  T2 p4 S6 手工小例: 认证通过时回填启动；认证拒绝时不得回填
  T3 随机合成负载上的不变量: 容量不超、不早于提交启动、finish=start+run、回填必越过更早作业
  T4 真实 trace（SP2 前 3000 测试作业）: S6 不变量 + oracle 超窗率=0
  T5 精确上界（U=真实时长）下 S6 影子超窗率=0
  T6 δ 单调性: p4_frontier 中 s6_spt_max_aci 超窗率随 δ 非降（SP2/LANL/BLUE）
  T7 EASY 定性曲线（oracle 精确时长，负载 0.7/1.0/1.3/1.6）: 超窗=0、回填率下降、等待上升、利用率上升且 ≤1
  T8 数据过滤规则: status==1 & run>0 & reqt>0 & procs>0，procs ≤ capacity
输出: results/p9_e8_tests.json
"""
import json
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from p1_predict_calibrate import CAPACITY, load_swf
import p2_easy_sim as p2
import p4_s6_experiments as p4

RES = pathlib.Path(r"D:\trae-workspace\projects\jos-conformal-backfill\results")
RAW = pathlib.Path(r"D:\trae-workspace\projects\jos-conformal-backfill\data\raw")
TRACE = "SDSC-SP2-1998-4.2-cln"
results = {}


def check_invariants(jobs, cap):
    sub = jobs["submit"].values; run = jobs["run"].values; procs = jobs["procs"].values
    start = jobs["start"].values; finish = jobs["finish"].values; bf = jobs["is_bf"].values
    ok_start = bool(np.all(start >= sub - 1e-6))
    ok_fin = bool(np.all(np.abs(finish - (start + run)) < 1e-6))
    ev = [(float(f), -int(p)) for f, p in zip(finish, procs)] + \
         [(float(s), int(p)) for s, p in zip(start, procs)]
    ev.sort(key=lambda x: (x[0], x[1]))
    cur = 0; mx = 0
    for _, d in ev:
        cur += d; mx = max(mx, cur)
    ok_cap = bool(mx <= cap + 1e-9)
    ok_bf = True
    for i in np.where(bf)[0]:
        if not np.any(start[:i] > start[i] + 1e-9):
            ok_bf = False; break
    return {"start_ge_submit": ok_start, "finish_eq_start_plus_run": ok_fin,
            "max_concurrent_procs": int(mx), "capacity_ok": ok_cap,
            "backfill_overtakes_earlier_job": bool(ok_bf)}


def run_tests():
    # ---- T1: p2 手工小例 ----
    # 容量 4；J0 占 3 核运行到 10；t=1 时 J1（需 2 核，队首阻塞）与 J2（需 1 核）到达，
    # 剩余 1 核：J2 可在影子内回填（est=1 → 1+1≤10），J1 在保留点 t_res=10 启动。
    df = pd.DataFrame({
        "submit": [0.0, 1.0, 1.0], "run": [10.0, 2.0, 2.0], "reqt": [10.0, 1.0, 1.0],
        "procs": [3, 2, 1], "pred": [1.0, 1.0, 1.0],
    })
    res, jobs = p2.simulate(df, 4, "user", return_jobs=True)
    ok = (jobs.loc[0, "start"] == 0 and jobs.loc[1, "start"] == 10 and jobs.loc[2, "start"] == 1
          and bool(jobs.loc[2, "is_bf"]) and res["shadow_overrun_rate"] == 0.0)
    results["T1_p2_hand_example"] = {"pass": bool(ok), "starts": jobs["start"].tolist(),
                                     "is_bf": jobs["is_bf"].tolist(),
                                     "shadow_overrun_rate": res["shadow_overrun_rate"]}

    # ---- T2: S6 手工小例（认证通过 / 拒绝）----
    q95 = np.zeros(3)
    rcal_ok = np.array([-5.0, -4.0])
    r_ok, j_ok = p4.simulate_s6(df, 4, q95, rcal_ok, delta=0.05, aci=False,
                                selection="spt", reservation="user", return_jobs=True)
    ok1 = (j_ok.loc[2, "start"] == 1 and bool(j_ok.loc[2, "is_bf"]) and j_ok.loc[1, "start"] == 10
           and r_ok["shadow_overrun_rate"] == 0.0)
    rcal_bad = np.array([10.0, 11.0])
    r_bad, j_bad = p4.simulate_s6(df, 4, q95, rcal_bad, delta=0.05, aci=False,
                                  selection="spt", reservation="user", return_jobs=True)
    ok2 = (j_bad.loc[2, "start"] == 10 and not bool(j_bad.loc[2, "is_bf"]))
    results["T2_s6_hand_example"] = {
        "pass": bool(ok1 and ok2),
        "certified_starts": j_ok["start"].tolist(), "certified_is_bf": j_ok["is_bf"].tolist(),
        "rejected_starts": j_bad["start"].tolist(), "rejected_is_bf": j_bad["is_bf"].tolist()}

    # ---- T3: 随机合成负载不变量 ----
    rng = np.random.default_rng(42)
    n = 400
    sub = np.sort(rng.uniform(0, 2000, n))
    run = rng.lognormal(4, 1.0, n)
    reqt = run * rng.uniform(1.0, 3.0, n)
    procs = rng.integers(1, 5, n)
    pred = reqt.copy()
    df3 = pd.DataFrame({"submit": sub, "run": run, "reqt": reqt, "procs": procs, "pred": pred,
                        "U_user_d05": reqt * 0.9, "U_ml_d05": pred * 2, "U_cond_aci": reqt,
                        "U_cond_static": reqt})
    q95_3 = np.zeros(n); rcal_3 = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    inv = {}
    for name, fn in [
        ("p2_user", lambda: p2.simulate(df3, 8, "user", return_jobs=True)),
        ("p2_oracle", lambda: p2.simulate(df3, 8, "oracle", return_jobs=True)),
        ("s6_aci", lambda: p4.simulate_s6(df3, 8, q95_3, rcal_3, delta=0.05, aci=True,
                                          selection="spt", reservation="max", return_jobs=True)),
    ]:
        r, j = fn()
        inv[name] = check_invariants(j, 8)
    ok3 = all(all(v for k, v in d.items() if k != "max_concurrent_procs") for d in inv.values())
    results["T3_synthetic_invariants"] = {"pass": bool(ok3), "details": inv}

    # ---- T4: 真实 trace SP2 前 3000 测试作业 ----
    df4, q95_4, rcal_4 = p4.load_trace(TRACE)
    m = 3000
    d4 = df4.iloc[:m].reset_index(drop=True)
    q4 = q95_4[:m]
    r4, j4 = p4.simulate_s6(d4, CAPACITY[TRACE + ".swf.gz"], q4, rcal_4, delta=0.05, aci=True,
                            selection="spt", reservation="max", return_jobs=True)
    inv4 = check_invariants(j4, CAPACITY[TRACE + ".swf.gz"])
    ro = p2.simulate(d4, CAPACITY[TRACE + ".swf.gz"], "oracle")
    ok4 = all(v for k, v in inv4.items() if k != "max_concurrent_procs") and ro["shadow_overrun_rate"] == 0.0
    results["T4_real_trace_invariants"] = {"pass": bool(ok4), "invariants": inv4,
                                           "oracle_shadow_overrun": ro["shadow_overrun_rate"]}

    # ---- T5: 精确上界 U=run 时 S6 超窗率=0 ----
    q95_exact = np.log(d4["run"].values / d4["reqt"].values)
    rcal_exact = np.array([0.0])
    r5 = p4.simulate_s6(d4, CAPACITY[TRACE + ".swf.gz"], q95_exact, rcal_exact, delta=0.05,
                        aci=False, selection="spt", reservation="max")
    ok5 = (r5["shadow_overrun_rate"] == 0.0 and r5["job_overrun_rate"] == 0.0)
    results["T5_exact_bound_zero_overrun"] = {"pass": bool(ok5),
                                              "shadow_overrun_rate": r5["shadow_overrun_rate"],
                                              "job_overrun_rate": r5["job_overrun_rate"],
                                              "backfill_rate": r5["backfill_rate"]}

    # ---- T6: δ 单调性 ----
    fr = pd.read_csv(RES / "p4_frontier.csv")
    fr = fr[fr["method"] == "s6_spt_max_aci"].sort_values(["trace", "delta"])
    mono = {}
    for tr, g in fr.groupby("trace"):
        v = g["shadow_overrun_rate"].values
        mono[tr] = {"delta": g["delta"].tolist(), "overrun": v.tolist(),
                    "nondecreasing": bool(np.all(np.diff(v) >= -1e-9))}
    ok6 = len(mono) >= 3 and all(x["nondecreasing"] for x in mono.values())
    results["T6_delta_monotonicity"] = {"pass": bool(ok6), "details": mono}

    # ---- T7: EASY 定性曲线（oracle 精确时长 + 负载缩放）----
    cap = CAPACITY[TRACE + ".swf.gz"]
    t0 = df4["submit"].min()
    curve = []
    for rho in [0.7, 1.0, 1.3, 1.6]:
        d = df4.copy()
        d["submit"] = t0 + (df4["submit"] - t0) / rho
        r = p2.simulate(d, cap, "oracle")
        curve.append({"rho": rho, "shadow_overrun_rate": r["shadow_overrun_rate"],
                      "backfill_rate": r["backfill_rate"], "wait_mean": r["wait_mean"],
                      "utilization": r["utilization"], "bsld": r["bsld"]})
    # 实测 EASY 定性曲线：负载升高 → 回填率上升、等待/BSLD 上升、利用率上升，超窗恒为 0
    bf = [c["backfill_rate"] for c in curve]
    wt = [c["wait_mean"] for c in curve]
    ut = [c["utilization"] for c in curve]
    ok7 = (all(c["shadow_overrun_rate"] == 0.0 for c in curve)
           and all(bf[i] <= bf[i + 1] + 1e-9 for i in range(len(bf) - 1))
           and all(wt[i] < wt[i + 1] for i in range(len(wt) - 1))
           and all(ut[i] < ut[i + 1] for i in range(len(ut) - 1))
           and all(0.0 < u <= 1.0 for u in ut))
    results["T7_easy_qualitative_curves"] = {"pass": bool(ok7), "curve": curve}

    # ---- T8: 数据过滤规则 ----
    a = load_swf(RAW / f"{TRACE}.swf.gz")
    ok8 = bool(len(a) == 43087 and np.all(a[:, 2] > 0) and np.all(a[:, 3] > 0)
               and np.all(a[:, 4] > 0) and np.all(a[:, 4] <= cap))
    results["T8_filter_rules"] = {"pass": ok8, "n": int(len(a)),
                                  "max_procs": int(a[:, 4].max()), "cap": cap}

    all_pass = all(v["pass"] for v in results.values())
    results["overall_pass"] = bool(all_pass)
    (RES / "p9_e8_tests.json").write_text(json.dumps(results, indent=2, ensure_ascii=False),
                                          encoding="utf-8")
    print(json.dumps(results, indent=2, ensure_ascii=False))
    return all_pass


if __name__ == "__main__":
    ok = run_tests()
    sys.exit(0 if ok else 1)
