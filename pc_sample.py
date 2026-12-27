import csv
import sys
from collections import Counter, defaultdict

inst = defaultdict(Counter)
counts = defaultdict(Counter)
with open(sys.argv[1]) as stream:
    for row in csv.reader(stream):
        if not row:
            continue
        if row[0] == "Kernel Name":
            kernel = row[1].split("(")[0].replace("<unnamed>::", "").replace("void ", "")
            base = None
        elif row[0] == "Address":
            headers = row
        elif row[0].startswith("0x"):
            fields = dict(zip(headers, row))
            addr = int(row[0], 16)
            if base is None:
                base = addr
            key = kernel, addr - base, row[1].strip()
            for metric in ("Instructions Executed", "Warp Stall Sampling (Not-issued Samples)",
                           "stall_lg (Not Issued)", "stall_long_sb (Not Issued)", "stall_barrier (Not Issued)"):
                inst[key][metric] += int(fields[metric].replace(",", "") or "0")
            counts[kernel][key] += int(fields["Warp Stall Sampling (Not-issued Samples)"].replace(",", ""))
w = csv.writer(sys.stdout)
w.writerow(["kernel", "offset", "sass", "warp_instructions", "not_issued", "lg", "long_sb", "barrier"])
for histogram in counts.values():
    for key, n in histogram.most_common(12):
        if n:
            w.writerow([key[0], hex(key[1]), key[2], *inst[key].values()])
