"""P3 仿真：在合并 U_cond_static / U_cond_aci 后，对比 user / user_conf / cond_static / cond_aci / ml_conf / oracle。"""
import pathlib
import sys
import time

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import p2_easy_sim as p2

RES = pathlib.Path(r"D:\trae-workspace\projects\jos-conformal-backfill\results")
MODES = ["user", "user_conf", "cond_static", "cond_aci", "cond_hybrid_static", "cond_hybrid", "ml_conf", "oracle"]
rows = []
for trace, cap in p2.CAP.items():
    df = pd.read_csv(RES / f"p1_test_pred_{trace}.csv")
    df = df.merge(pd.read_csv(RES / f"p3_cond_{trace}.csv")[["job_idx", "U_cond_static", "U_cond_aci"]],
                  on="job_idx", how="left")
    for mode in MODES:
        t0 = time.time()
        r = p2.simulate(df, cap, mode)
        r["trace"] = trace
        rows.append(r)
        print(f"[{trace[:12]}][{mode:11s}] sh_over={r['shadow_overrun_rate']:.3f} "
              f"job_over={r['job_overrun_rate']:.3f} Dmean={r['delay_mean']:.0f} "
              f"bsld={r['bsld']:.1f} wait={r['wait_mean']:.0f} util={r['utilization']:.3f} "
              f"bf={r['backfill_rate']:.3f} ({time.time()-t0:.1f}s)")
out = pd.DataFrame(rows)[["trace", "mode", "n_jobs", "shadow_overrun_rate", "job_overrun_rate",
                          "shadow_bf_count", "delay_mean", "delay_p95", "delay_max", "bsld",
                          "bsld_p95", "wait_mean", "wait_p95", "makespan", "utilization", "backfill_rate"]]
out.to_csv(RES / "p3_sim_results.csv", index=False)
print("saved ->", RES / "p3_sim_results.csv")
