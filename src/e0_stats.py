"""E0: 统计各公开 trace 中用户 Requested Time 相对实际 RunTime 的高估幅度。

输入: data/raw/*.swf.gz (PWA 标准 SWF 格式, 第 9 列为 RequestedTime)
输出: results/e0_summary.json, results/e0_by_trace.csv, results/e0_by_runtime_bucket.csv
"""
import csv
import gzip
import json
import pathlib

import numpy as np

ROOT = pathlib.Path(r"D:\trae-workspace\projects\jos-conformal-backfill")
RAW = ROOT / "data" / "raw"
RES = ROOT / "results"
RES.mkdir(parents=True, exist_ok=True)


def quantiles(x):
    if len(x) == 0:
        return {k: None for k in ("p10", "p25", "p50", "p75", "p90", "p95", "mean")}
    qs = np.percentile(x, [10, 25, 50, 75, 90, 95])
    return {
        "p10": float(qs[0]), "p25": float(qs[1]), "p50": float(qs[2]),
        "p75": float(qs[3]), "p90": float(qs[4]), "p95": float(qs[5]),
        "mean": float(np.mean(x)),
    }


def parse_swf(path):
    """返回 (run, req) 两个数组; 无 RequestedTime 列时返回 None。"""
    run, req = [], []
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith(";"):
                continue
            parts = line.split()
            if len(parts) < 9:
                continue
            try:
                r = float(parts[3]); q = float(parts[8])
            except ValueError:
                continue
            run.append(r); req.append(q)
    if not run:
        return None
    return np.asarray(run, dtype=float), np.asarray(req, dtype=float)


BUCKETS = [(0, 60, "<=60s"), (60, 600, "60-600s"), (600, 3600, "600-3600s"),
           (3600, 1e12, ">3600s")]


def main():
    rows, bucket_rows, summary = [], [], {}
    files = sorted(list(RAW.glob("*.swf.gz")) + list(RAW.glob("*.swf")))
    for p in files:
        try:
            parsed = parse_swf(p)
        except Exception as ex:  # 下载未完成/损坏文件跳过
            print(f"[{p.name}] SKIP incomplete: {ex}")
            continue
        if parsed is None:
            summary[p.name] = {"error": "no data / no RequestedTime column"}
            continue
        run, req = parsed
        has_req = req > 0
        valid = has_req & (run > 0)
        ratio = req[valid] / run[valid]
        rec = {
            "trace": p.name,
            "n_jobs": int(len(run)),
            "n_req_positive": int(has_req.sum()),
            "req_positive_frac": float(has_req.mean()),
            "n_valid": int(valid.sum()),
            "frac_underestimate": float((ratio < 1.0).mean()) if len(ratio) else None,
            "frac_gt_1.1": float((ratio > 1.1).mean()) if len(ratio) else None,
            "frac_gt_1.3": float((ratio > 1.3).mean()) if len(ratio) else None,
            "frac_gt_1.5": float((ratio > 1.5).mean()) if len(ratio) else None,
            "frac_gt_2": float((ratio > 2.0).mean()) if len(ratio) else None,
            "frac_gt_5": float((ratio > 5.0).mean()) if len(ratio) else None,
            "mean_log2_ratio": float(np.mean(np.log2(ratio))) if len(ratio) else None,
        }
        rec.update({f"ratio_{k}": v for k, v in quantiles(ratio).items()})
        rows.append(rec)
        summary[p.name] = rec
        rv, qv = run[valid], req[valid]
        for lo, hi, name in BUCKETS:
            m = (rv > lo) & (rv <= hi)
            if m.sum() == 0:
                continue
            rr = qv[m] / rv[m]
            bucket_rows.append({
                "trace": p.name, "bucket": name, "n": int(m.sum()),
                "ratio_p50": float(np.median(rr)),
                "frac_gt_1.3": float((rr > 1.3).mean()),
                "frac_gt_2": float((rr > 2.0).mean()),
            })
        print(f"[{p.name}] n={len(run)} req>0={has_req.sum()} valid={valid.sum()} "
              f"med_ratio={rec['ratio_p50']:.2f} >1.3={rec['frac_gt_1.3']:.2f} "
              f">2={rec['frac_gt_2']:.2f} <1={rec['frac_underestimate']:.2f}")

    if rows:
        keys = list(rows[0].keys())
        with open(RES / "e0_by_trace.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    if bucket_rows:
        with open(RES / "e0_by_runtime_bucket.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(bucket_rows[0].keys())); w.writeheader(); w.writerows(bucket_rows)
    (RES / "e0_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("saved ->", RES / "e0_summary.json")


if __name__ == "__main__":
    main()
