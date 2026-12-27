import csv
import itertools
import re
import statistics
import sys


METRICS = {
    "us": ("gpu__time_duration.sum", 0.001),
    "read_MB": ("dram__bytes_read.sum", 1e-6),
    "write_MB": ("dram__bytes_write.sum", 1e-6),
    "dram_pct": ("dram__throughput.avg.pct_of_peak_sustained_elapsed", 1),
    "warps_pct": ("sm__warps_active.avg.pct_of_peak_sustained_active", 1),
    "tensor_pct": ("sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed", 1),
    "issue_pct": ("smsp__issue_active.avg.pct_of_peak_sustained_active", 1),
    "waves": ("launch__waves_per_multiprocessor", 1),
}


def group(row):
    name = re.sub(r"^(void )?(flash::|<unnamed>::)?", "", row["Kernel Name"]).replace("(int)", "").split("(")[0]
    return name, int(row["launch__grid_size"].replace(",", "")), int(row["launch__block_size"].replace(",", "")), int(row["launch__registers_per_thread"])


def summarize(path):
    with open(path) as src:
        records = [row for row in csv.reader(src) if len(row) > 10]
    keys, units, *rows = records
    if units[keys.index("gpu__time_duration.sum")] != "ns" or not rows:
        raise ValueError("ncu --csv --page raw --print-units base required")
    result = []
    metrics = METRICS.copy()
    for label, key in (("L2_hit_pct", "lts__t_sector_hit_rate.pct"),
                       ("cycles_s", "sm__cycles_elapsed.avg.per_second"),
                       ("warps_eligible", "smsp__warps_eligible.avg.per_cycle_active"),
                       ("bank_conflicts", "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum"),
                       ("bank_conflicts_st", "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum"),
                       ("local_ld_sectors", "l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum"),
                       ("local_st_sectors", "l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum"),
                       ("warp_instructions", "smsp__inst_executed.sum"),
                       ("global_load_sectors", "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum"),
                       ("L2_read_sectors", "lts__t_sectors_op_read.sum"),
                       ("L2_read_sectors_min", "lts__t_sectors_op_read.min"),
                       ("L2_read_sectors_max", "lts__t_sectors_op_read.max"),
                       ("dram_read_bytes_min", "dram__bytes_read.min"),
                       ("dram_read_bytes_max", "dram__bytes_read.max")):
        if key in keys:
            metrics[label] = key, 1
    # NCU --print-metric-instances values appends per-instance data to some aggregates.
    data = sorted([{k: v.split(" (", 1)[0] if k != "Kernel Name" else v for k, v in zip(keys, r)}
                   for r in rows], key=group)
    for (kernel, blocks, threads, regs), values in itertools.groupby(data, key=group):
        rows = list(values)
        d = dict(kernel=kernel, blocks=blocks, threads=threads, regs=regs, n=len(rows))
        def total(key):
            return sum(float(r[key].replace(",", "")) for r in rows)

        for label, (key, factor) in metrics.items():
            d[label] = round(statistics.mean(float(r[key].replace(",", "")) for r in rows) * factor, 5)
        for key in keys:
            if key.startswith("smsp__warps_issue_stalled_") and key.endswith(".sum"):
                reason = key[len("smsp__warps_issue_stalled_"):-4]
                d[reason + "_pct"] = round(total(key) * 100 / total("smsp__warps_active.sum"), 2)
        result.append(d)
    return sorted(result, key=lambda r: -r["n"] * r["us"])


if __name__ == "__main__":
    data = summarize(sys.argv[1])
    writer = csv.DictWriter(sys.stdout, data[0].keys())
    writer.writeheader()
    writer.writerows(data)
