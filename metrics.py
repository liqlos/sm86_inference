import csv
import json
import os
import sqlite3
import sys
from statistics import mean

path = sys.argv[1]
arm = int(os.environ["SM86_DOWN"])
kernel = "sm86_dn" if arm else "k_moe_dn"
if path.endswith(".sqlite"):
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as db:
        rows = db.execute("""
            select s.value, count(*), sum(end-start), avg(end-start)
            from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.shortName
            group by 1 order by 3 desc
        """).fetchall()
    total = sum(row[2] for row in rows)
    kernels = {name: dict(n=n, us=round(t / 1000, 3), share_pct=round(100 * duration / total, 3))
               for name, n, duration, t in rows if name in (kernel, "k_moe_gu", "gemv_w8_kernel")}
    if kernels[kernel]["n"] != 40 * int(os.environ.get("STEPS", "128")):
        raise RuntimeError("expected 40 down projections per step")
    print("NSYS", json.dumps(dict(arm=arm, total_kernel_ms=round(total / 1e6, 3), kernels=kernels)))
else:
    with open(path) as stream:
        table = [r for r in csv.reader(stream) if len(r) > 10]
    keys = table[0]
    data = [dict(zip(keys, r)) for r in table[2:]]
    if len(data) != 40 or not all(kernel in row["Kernel Name"] for row in data):
        raise RuntimeError("expected all 40 down projections")

    def avg(metric):
        return round(mean(float(row[metric].replace(",", "")) for row in data), 3)

    print("NCU", json.dumps(dict(arm=arm, n=len(data), ns=avg("gpu__time_duration.sum"),
        read_B=avg("dram__bytes_read.sum"), write_B=avg("dram__bytes_write.sum"),
        dram_pct=avg("dram__throughput.avg.pct_of_peak_sustained_elapsed"),
        warps_pct=avg("sm__warps_active.avg.pct_of_peak_sustained_active"),
        tensor_pct=avg("sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed"),
        issue_pct=avg("smsp__issue_active.avg.pct_of_peak_sustained_active"),
        blocks=avg("launch__grid_size"), regs=avg("launch__registers_per_thread"),
        waves=avg("launch__waves_per_multiprocessor"))))
