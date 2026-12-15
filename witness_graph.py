"""Makes the picture the human witness reads from, using the professor's NEW simulator (lv_sim_new.py).

The new simulator has a carrying capacity for rabbits (1,000) and starts with 50 foxes and 100 rabbits.
It runs one random forest, saves the exact values to truth_new.csv (for checking later, do NOT give it
to the witness) and draws witness_graph_new.png with a fine grid (every 1 time unit, every 20 animals).

Run:  python witness_graph_new.py            (seed 3, t = 0 ... 45)
      python witness_graph_new.py --seed 5 --end 60
"""
import argparse
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from lv_sim_new import setup_lotka_volterra_simulation

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=3, help="which random forest to draw")
ap.add_argument("--end", type=float, default=45.0, help="last time point (match collect_element.py --end)")
ap.add_argument("--step", type=float, default=0.5, help="time step of the saved truth")
args = ap.parse_args()

net = setup_lotka_volterra_simulation()          # hunt rate 0.002, as in the professor's default
rng = np.random.default_rng(args.seed).random
P, Q = net.place("Predator"), net.place("Prey")
t, nxt = 0.0, 0.0
T, pred, prey = [], [], []
while nxt <= args.end + 1e-9:
    while t < nxt:                                # fire events until the next recording time
        dt = net.step(rng)
        if dt is None:
            t = float("inf"); break
        t += dt
    T.append(round(nxt, 6)); pred.append(P.get_num_tokens()); prey.append(Q.get_num_tokens())
    nxt += args.step
T, pred, prey = np.array(T), np.array(pred), np.array(prey)

with open("truth_new.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["t", "predator", "prey"])
    w.writerows(zip(T.tolist(), pred.tolist(), prey.tolist()))

fig, ax = plt.subplots(figsize=(14, 7))
ax.plot(T, pred, color="tab:red", lw=2, label="foxes")
ax.plot(T, prey, color="tab:blue", lw=2, label="rabbits")
ax.set_xticks(np.arange(0, T[-1] + 1, 1))
top = max(pred.max(), prey.max()) + 100
ax.set_yticks(np.arange(0, top, 100))
ax.set_yticks(np.arange(0, top, 20), minor=True)
ax.grid(True, which="major", alpha=0.6)
ax.grid(True, which="minor", alpha=0.2)
ax.tick_params(axis="x", labelsize=8)
ax.set_xlabel("time"); ax.set_ylabel("number of animals"); ax.set_title("Forest: foxes and rabbits")
ax.legend()
plt.tight_layout(); plt.savefig("witness_graph_new.png", dpi=150)
print(f"saved witness_graph_new.png (seed {args.seed}, t = 0 ... {args.end:g}) and truth_new.csv")
print("Give the PNG to the witness, not the CSV.")
