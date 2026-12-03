"""Which run were the reports read from?  Compares collected reports with a truth file.

Run:  python check_reports.py collected_element.csv truth_demo.csv
      python check_reports.py collected.csv truth.csv        (mock reports vs their own run)

Reports read from the right graph are typically within 10-30% of the truth.
If many reports are off by more than 50%, they came from a different run (or were copied from elsewhere).
"""
import sys
import numpy as np

data = np.loadtxt(sys.argv[1], delimiter=",", skiprows=1, ndmin=2)
truth = np.loadtxt(sys.argv[2], delimiter=",", skiprows=1)
errs = []
for t, p, y in data:
    i = int(np.argmin(np.abs(truth[:, 0] - t)))
    tp, ty = truth[i, 1], truth[i, 2]
    ep, ey = abs(p - tp) / max(tp, 20), abs(y - ty) / max(ty, 20)
    errs.append((ep, ey))
    print(f"t={t:5.1f}  reported {int(p):4d}/{int(y):4d}   truth {int(tp):4d}/{int(ty):4d}   off by {100 * ep:3.0f}% / {100 * ey:3.0f}%")
e = np.array(errs)
print(f"\n{len(e)} reports. median error: foxes {100 * np.median(e[:, 0]):.0f}%, rabbits {100 * np.median(e[:, 1]):.0f}%")
print(f"reports off by more than 50%: foxes {100 * np.mean(e[:, 0] > 0.5):.0f}%, rabbits {100 * np.mean(e[:, 1] > 0.5):.0f}%")
