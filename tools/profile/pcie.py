"""Sample physical GPU counters in a separate process and align them to replay turns."""
import bisect
import csv
import ctypes as C
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time


def record(path, cmd):
    nv = C.CDLL("libnvidia-ml.so.1")
    handle = C.c_void_p()

    def check(code):
        if code:
            raise RuntimeError(f"NVML error {code}")

    def read(fn, *args):
        x = C.c_uint()
        check(fn(handle, *args, C.byref(x)))
        return x.value

    check(nv.nvmlInit_v2())
    gpu = int(os.environ["CUDA_VISIBLE_DEVICES"])
    check(nv.nvmlDeviceGetHandleByIndex_v2(gpu, C.byref(handle)))

    def sample():
        # NVML PCIe flags 1 and 0 are RX and TX, each over the last 20 ms.
        rx = read(nv.nvmlDeviceGetPcieThroughput, 1)
        tx = read(nv.nvmlDeviceGetPcieThroughput, 0)
        return (time.perf_counter_ns() - 10000000, rx, tx, read(nv.nvmlDeviceGetClockInfo, 1),
                read(nv.nvmlDeviceGetPowerUsage), read(nv.nvmlDeviceGetTemperature, 0),
                read(nv.nvmlDeviceGetCurrPcieLinkWidth), read(nv.nvmlDeviceGetCurrPcieLinkGeneration))

    with path.open("x", buffering=1) as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(("mid_ns", "rx_KBps", "tx_KBps", "sm_MHz", "power_mW", "temp_C", "lanes", "generation"))
        w.writerow(sample())
        with subprocess.Popen(cmd) as proc:
            while proc.poll() is None:
                start = time.perf_counter()
                w.writerow(sample())
                time.sleep(max(0, 0.02 - (time.perf_counter() - start)))
    check(nv.nvmlShutdown())
    return proc.returncode


def report(path, sessions):
    with path.open() as f:
        r = csv.reader(f)
        next(r)
        rows = [list(map(int, row)) for row in r]
    times = [row[0] for row in rows]
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("block", "turn", "phase", "ms", "n", "gap_max_ms", "rx_KBps", "tx_KBps",
                  "sm_MHz", "power_W", "max_temp_C", "lanes", "generation"))
    for line in sessions.read_text().splitlines():
        row = json.loads(line)
        start = row["start_ns"]
        for name, key in (("prompt", "ttft_ms"), ("decode", "decode_ms")):
            end = start + round(row[key] * 1e6)
            # Only windows fully inside the measured phase.
            points = rows[bisect.bisect_left(times, start + 10000000):bisect.bisect_right(times, end - 10000000)]
            if points:
                t, rx, tx, clk, mw, temp, width, gen = zip(*points)
                gap = max((b - a for a, b in zip(t, t[1:])), default=0) / 1e6
                out.writerow((row["block"], row["turn"], name, round(row[key], 3), len(t), round(gap, 2),
                              round(statistics.mean(rx)), round(statistics.mean(tx)), round(statistics.mean(clk)),
                              round(statistics.mean(mw) / 1000, 1), max(temp), min(width), min(gen)))
            start = end


if __name__ == "__main__":
    command, path, *args = sys.argv[1:]
    if command == "record":
        sys.exit(record(Path(path), args))
    if command == "report":
        report(Path(path), Path(args[0]))
    else:
        sys.exit("pcie.py record samples.csv COMMAND ... | report samples.csv timings.jsonl")
