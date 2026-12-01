"""Step 1a: generate several independent runs of the forest simulator.

Output: runs.npz  (t, pred, prey) on a 0.5 time-unit grid from 0 to 45.
Run from the repo root (next to lv_sim.py):   python multi_truth.py
"""
import time
import numpy as np
from lv_sim import LV_SIM                      # the course simulator

N_RUNS = 20            # number of independent runs (seeds 1..N_RUNS)
T_END = 45.0           # same horizon as the collected data
DT = 0.5               # grid spacing of the saved runs

GRID = np.arange(0.0, T_END + 1e-9, DT)


def run_once(seed):
    sim, _, _ = LV_SIM(x0=(50, 150)).run_sim(max_time=T_END + 1, max_steps=300000, seed=seed)
    return np.asarray(sim["time"]), np.asarray(sim["Predator"]), np.asarray(sim["Prey"])


all_pred, all_prey = [], []
for seed in range(1, N_RUNS + 1):
    t0 = time.time()
    t, pred, prey = run_once(seed)
    if t[-1] < T_END and not (pred[-1] == 0 and prey[-1] == 0):
        print(f"  warning: seed {seed} stopped at t={t[-1]:.1f} before {T_END} (step limit?)")
    idx = np.searchsorted(t, GRID, side="right") - 1        # last event at or before each grid time
    p, y = pred[idx], prey[idx]
    all_pred.append(p); all_prey.append(y)
    print(f"seed {seed:2d}: max pred {p.max():4d}  max prey {y.max():4d}  "
          f"prey at end {y[-1]:4d}  ({time.time() - t0:.1f}s)")

np.savez("runs.npz", t=GRID, pred=np.array(all_pred), prey=np.array(all_prey))
print("saved runs.npz with", N_RUNS, "runs")
