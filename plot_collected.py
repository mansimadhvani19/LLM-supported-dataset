"""Graph of what the agent collected through Element, against the true run (truth_demo.csv).
Run:  python plot_collected.py            (reads collected_element.csv)
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA = sys.argv[1] if len(sys.argv) > 1 else "collected_element.csv"
tt, tp, ty = np.loadtxt("truth_demo.csv", delimiter=",", skiprows=1, unpack=True)
ct, cp, cy = np.loadtxt(DATA, delimiter=",", skiprows=1, unpack=True, ndmin=2)

plt.figure(figsize=(9, 4.5))
plt.plot(tt, tp, color="tab:red", lw=1.5, label="foxes (truth)")
plt.plot(tt, ty, color="tab:blue", lw=1.5, label="rabbits (truth)")
plt.scatter(ct, cp, color="tab:red", s=28, label="foxes (collected)")
plt.scatter(ct, cy, color="tab:blue", s=28, label="rabbits (collected)")
plt.xlabel("time"); plt.ylabel("number of animals"); plt.legend(); plt.tight_layout()
plt.savefig("collected_vs_truth_element.png", dpi=130)
print("saved collected_vs_truth_element.png with", len(ct), "collected points")
