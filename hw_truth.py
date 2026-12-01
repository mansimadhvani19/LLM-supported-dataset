import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from lv_sim import LV_SIM

sim, _, _ = LV_SIM(x0=(50, 150)).run_sim(max_time=120, max_steps=25000, seed=1)
t = np.asarray(sim["time"])
pred = np.asarray(sim["Predator"])
prey = np.asarray(sim["Prey"])

grid = np.arange(0, t[-1], 1.0)
idx = np.searchsorted(t, grid, side="right") - 1
with open("truth.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["t", "predator", "prey"])
    for g, i in zip(grid, idx):
        w.writerow([g, pred[i], prey[i]])

plt.plot(t, pred, label="Predator")
plt.plot(t, prey, label="Prey")
plt.legend()
plt.savefig("truth.png")
print(len(grid), "rows; max predator", pred.max(), "max prey", prey.max())