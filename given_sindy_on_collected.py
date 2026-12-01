"""Runs the course's GIVEN SINDy settings (from sindy.py) on the data the agent collected.

Same recipe as sindy.py: Savitzky-Golay smoothing (window 5), second-order finite-difference
derivatives, library [x, x^2, y^2, x*y], STLSQ with threshold 0.0001. Only the data differs:
the human reports instead of the dense simulator trajectory.  (x = predator, y = prey)

Run:  python given_sindy_on_collected.py                      (uses collected_element.csv)
      python given_sindy_on_collected.py collected.csv        (the 38 mock-witness reports)
Writes: given_sindy_on_collected.png
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pysindy as ps
from scipy.signal import savgol_filter

DATA = sys.argv[1] if len(sys.argv) > 1 else "collected_element.csv"
t, pred, prey = np.loadtxt(DATA, delimiter=",", skiprows=1, unpack=True)
print(f"{len(t)} reports from {DATA}")

X = np.stack((savgol_filter(pred, 5, 2), savgol_filter(prey, 5, 2)), axis=-1)

feature_library = ps.feature_library.CustomLibrary(
    library_functions=[
        lambda x: x,
        lambda x: x * x,
        lambda y: y * y,
        lambda x, y: x * y,
    ]
)
model = ps.SINDy(
    differentiation_method=ps.FiniteDifference(order=2),
    feature_library=feature_library,
    optimizer=ps.optimizers.STLSQ(threshold=0.0001),
)
model.fit(X, t=t, feature_names=["x", "y"])
print("\nequations found by the given method:")
model.print()

t_test = np.arange(0.0, 45.0 + 1e-9, 0.5)
try:
    sim = model.simulate([pred[0], prey[0]], t_test)
except Exception as e:                                   # a bad model can blow up
    print("simulation of the fitted model failed:", e)
    sim = None

plt.figure(figsize=(9, 4.5))
if os.path.exists("truth_demo.csv"):
    tt, tp, ty = np.loadtxt("truth_demo.csv", delimiter=",", skiprows=1, unpack=True)
    plt.plot(tt, tp, color="tab:red", lw=1, alpha=0.5, label="foxes (true run)")
    plt.plot(tt, ty, color="tab:blue", lw=1, alpha=0.5, label="rabbits (true run)")
plt.scatter(t, pred, color="tab:red", s=22, label="foxes (reports)")
plt.scatter(t, prey, color="tab:blue", s=22, label="rabbits (reports)")
if sim is not None:
    n = len(sim)
    plt.plot(t_test[:n], np.clip(sim[:, 0], -200, 2000), "r--", lw=2, label="given SINDy: foxes")
    plt.plot(t_test[:n], np.clip(sim[:, 1], -200, 2000), "b--", lw=2, label="given SINDy: rabbits")
plt.ylim(-200, 1500)
plt.xlabel("time"); plt.ylabel("number of animals"); plt.legend(fontsize=8); plt.tight_layout()
plt.savefig("given_sindy_on_collected.png", dpi=130)
print("\nsaved given_sindy_on_collected.png")
