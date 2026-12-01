"""Makes the picture the human witness reads the numbers from.

It takes one of the 20 simulator runs in runs.npz, saves its exact values to truth_demo.csv
(for checking the agent's work later), and draws witness_graph.png with a fine grid.
Give the PNG to the witness, but not the CSV.

Run:  python witness_graph.py        (uses run/seed 3)
      python witness_graph.py 5      (uses seed 5)
"""
import csv
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 3
d = np.load("runs.npz")
T, pred, prey = d["t"], d["pred"][seed - 1], d["prey"][seed - 1]

with open("truth_demo.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["t", "predator", "prey"])
    w.writerows(zip(T.tolist(), pred.tolist(), prey.tolist()))

fig, ax = plt.subplots(figsize=(14, 7))
ax.plot(T, pred, color="tab:red", lw=2, label="foxes")
ax.plot(T, prey, color="tab:blue", lw=2, label="rabbits")
ax.set_xticks(np.arange(0, T[-1] + 1, 1))
ax.set_yticks(np.arange(0, max(pred.max(), prey.max()) + 100, 100))
ax.set_yticks(np.arange(0, max(pred.max(), prey.max()) + 100, 20), minor=True)
ax.grid(True, which="major", alpha=0.6)
ax.grid(True, which="minor", alpha=0.2)
ax.tick_params(axis="x", labelsize=8)
ax.set_xlabel("time"); ax.set_ylabel("number of animals"); ax.set_title("Forest: foxes and rabbits")
ax.legend()
plt.tight_layout(); plt.savefig("witness_graph.png", dpi=150)
print(f"saved witness_graph.png (seed {seed}) and truth_demo.csv")
