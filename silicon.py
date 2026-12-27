import csv
import statistics
import sys
from collections import defaultdict

for name in sys.argv[1:]:
    groups = defaultdict(list)
    with open(name) as f:
        for row in csv.reader(f):
            if row[0] == "DEVICE":
                print(*row)
            elif row[0] in ("ALU", "CHASE", "OFFSET"):
                groups[tuple(row[:3])].append(int(row[4]) / int(row[6]))
            else:
                groups[tuple(row[:4])].append(float(row[-1]))
    for key, runs in groups.items():
        print(",".join((*key, str(len(runs)), *(f"{statistics.quantiles(runs, n=4)[i]:.3f}" for i in range(3)))))
