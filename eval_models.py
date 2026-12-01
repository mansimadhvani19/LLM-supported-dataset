"""Step 1b: fit the forest model on the human-collected data and check it.

The model has three rates (one shared hunt coefficient):
    predator' = -death * predator + hunt * predator * prey
    prey'     =  birth * prey     - hunt * predator * prey

Needs runs.npz (from multi_truth.py) and collected.csv (from collect.py) in the same folder.
Run:  python eval_models.py                         (uses collected.csv)
      python eval_models.py collected_element.csv   (uses another data file)
Writes: model_rates.json (the fitted rates, for the next steps) and model_check.png
"""
import json
import sys
import warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

warnings.filterwarnings("ignore", category=RuntimeWarning)

H = 3.0                                              # how far ahead (time units) we test prediction
DATA = sys.argv[1] if len(sys.argv) > 1 else "collected.csv"
TRUE = {"death": 0.3, "hunt": 0.002, "birth": 0.5}   # known rates of the simulator, used only for checking


# ---------- 1. fit the three rates on the collected data ----------
def fit_rates():
    t, x, y = np.loadtxt(DATA, delimiter=",", skiprows=1, unpack=True)   # x = predator, y = prey
    step = np.diff(t)
    Ix = 0.5 * (x[1:] + x[:-1]) * step                       # integral of predator between two reports
    Iy = 0.5 * (y[1:] + y[:-1]) * step                       # integral of prey
    Ixy = 0.5 * (x[1:] * y[1:] + x[:-1] * y[:-1]) * step     # integral of predator * prey
    A = np.vstack([np.c_[-Ix, Ixy, 0 * Ix],                  # change in predator = -death*Ix + hunt*Ixy
                   np.c_[0 * Iy, -Ixy, Iy]])                 # change in prey     = -hunt*Ixy + birth*Iy
    rhs = np.r_[np.diff(x), np.diff(y)]
    # human reports have errors proportional to their size, so small counts get the same say as big ones
    w = np.r_[1 / np.maximum(0.5 * (x[1:] + x[:-1]), 20), 1 / np.maximum(0.5 * (y[1:] + y[:-1]), 20)]
    death, hunt, birth = np.linalg.lstsq(A * w[:, None], rhs * w, rcond=None)[0]
    return {"death": float(death), "hunt": float(hunt), "birth": float(birth)}, len(t)


def simulate(r, x0, y0, t_eval):
    f = lambda t, s: [-r["death"] * s[0] + r["hunt"] * s[0] * s[1],
                      r["birth"] * s[1] - r["hunt"] * s[0] * s[1]]
    sol = solve_ivp(f, (t_eval[0], t_eval[-1]), [x0, y0], t_eval=t_eval, method="LSODA", rtol=1e-6, atol=1e-6)
    out = np.full((2, len(t_eval)), np.nan)
    out[:, : sol.y.shape[1]] = np.maximum(sol.y, 0)
    return out


rates, n_obs = fit_rates()
print(f"fitted on {n_obs} human reports from {DATA}:")
for k in ("death", "hunt", "birth"):
    print(f"  {k:5s} = {rates[k]:.5f}   (simulator's true value {TRUE[k]}, error {100 * (rates[k] - TRUE[k]) / TRUE[k]:+.1f}%)")

# ---------- 2. check the model against many random runs ----------
d = np.load("runs.npz")
T, PRED, PREY = d["t"], d["pred"], d["prey"]
n_runs, m = PRED.shape
dt = float(T[1] - T[0])
steps, stride = int(round(H / dt)), int(round(1.0 / dt))

# 2a. predict H time units ahead from the true state of every run, at every time unit
errs = []
for r in range(n_runs):
    for i in range(0, m - steps, stride):
        truth = np.vstack([PRED[r, i + 1: i + steps + 1], PREY[r, i + 1: i + steps + 1]])
        guess = simulate(rates, PRED[r, i], PREY[r, i], T[i: i + steps + 1] - T[i])[:, 1:]
        e = np.abs(np.log1p(guess) - np.log1p(truth))         # error on a log scale (fair for big and small counts)
        errs.append(np.nan_to_num(e, nan=5.0).mean())
short_err = float(np.mean(errs))

# 2b. does the long trajectory stay inside the middle 80% of the runs?
curve = simulate(rates, 50, 150, T)
inside = []
for key, arr in ((0, PRED), (1, PREY)):
    lo, hi = np.percentile(arr, 10, axis=0), np.percentile(arr, 90, axis=0)
    inside.append(np.mean((curve[key] >= lo) & (curve[key] <= hi)))
band = 100 * float(np.mean(inside))

print(f"\nprediction {H:.0f} time units ahead, average error on a log scale: {short_err:.3f}  (0 = perfect)")
print(f"long trajectory inside the middle 80% of the {n_runs} runs: {band:.0f}% of the time")

with open("model_rates.json", "w") as f:
    json.dump({"rates": rates, "short_horizon_error": round(short_err, 4), "inside_band_pct": round(band, 1),
               "n_reports": n_obs, "n_runs": n_runs}, f, indent=2)

# ---------- 3. picture ----------
fig, axs = plt.subplots(1, 2, figsize=(11, 4), sharex=True)
for ax, key, arr, label in ((axs[0], 0, PRED, "predator"), (axs[1], 1, PREY, "prey")):
    for r in range(n_runs):
        ax.plot(T, arr[r], color="0.8", lw=0.8, label="random simulator runs" if r == 0 else None)
    ax.plot(T, curve[key], color="tab:blue", lw=2.2, label="fitted model")
    ax.set_title(f"{label}"); ax.set_xlabel("time"); ax.set_ylim(0, 1300)
axs[0].legend(fontsize=9)
plt.tight_layout(); plt.savefig("model_check.png", dpi=130)
print("saved model_rates.json and model_check.png")
