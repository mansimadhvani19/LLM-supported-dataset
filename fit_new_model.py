"""Fits the practice world (digital twin) to witness reports from the NEW simulator.

Two models are fitted to the same reports:
  1. our model: death, hunt, birth and the rabbit capacity (weighted least squares in integral form)
     -> model_rates_new.json
  2. the GIVEN SINDy recipe (as in given_sindy_on_collected.py: Savitzky-Golay window 5, finite differences,
     library [x, x^2, y^2, x*y], STLSQ threshold 0.0001) -> sindy_model_new.json
Both are simulated from the first report and drawn with the reports and the true run: fit_new.png.

Run:  python fit_new_model.py                                   (collected_element_new.csv, truth_new.csv)
      python fit_new_model.py --reports my_reports.csv --truth truth_new.csv
Then: python sb3_rl_limited.py --rates model_rates_new.json     (RL in our fitted model)
      python sb3_rl_limited.py --sindy sindy_model_new.json     (RL in the given SINDy model)
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
    
from sb3_rl_limited import TRUE, fit_rates, twin_advance

TERMS = ["x", "y", "x^2", "y^2", "xy"]           # x = foxes (humans), y = rabbits
H0 = 0.002                                       # hunt rate while the data were collected


def features(x, y):
    return np.stack([x, y, x * x, y * y, x * y], axis=-1)


def fit_given_sindy(t, pred, prey):
    """The course's given SINDy recipe; returns coefficients on TERMS for foxes' and rabbits'."""
    import pysindy as ps
    from scipy.signal import savgol_filter
    win = 5 if len(t) >= 5 else (len(t) // 2) * 2 - 1
    X = np.stack((savgol_filter(pred, win, 2), savgol_filter(prey, win, 2)), axis=-1)
    lib = ps.feature_library.CustomLibrary(library_functions=[
        lambda x: x, lambda x: x * x, lambda y: y * y, lambda x, y: x * y])
    model = ps.SINDy(differentiation_method=ps.FiniteDifference(order=2), feature_library=lib,
                     optimizer=ps.optimizers.STLSQ(threshold=0.0001))
    try:
        model.fit(X, t=t, feature_names=["x", "y"])
    except TypeError:                            # other pysindy versions take the names in SINDy(...)
        model = ps.SINDy(differentiation_method=ps.FiniteDifference(order=2), feature_library=lib,
                         optimizer=ps.optimizers.STLSQ(threshold=0.0001), feature_names=["x", "y"])
        model.fit(X, t=t)
    print("\ngiven SINDy, equations found:")
    model.print()
    # express the model on our own term list (independent of pysindy's naming): exact, it is linear in them
    rng = np.random.default_rng(0)
    S = rng.uniform(1, 1000, size=(200, 2))
    D = np.array(model.predict(S), dtype=float)      # plain numpy array (pysindy uses its own array type)
    F = features(S[:, 0], S[:, 1])
    fox = np.array(np.linalg.lstsq(F, D[:, 0], rcond=None)[0], dtype=float)
    rab = np.array(np.linalg.lstsq(F, D[:, 1], rcond=None)[0], dtype=float)
    return fox, rab


def sindy_rhs(x, y, fox, rab, h=H0):
    f = features(np.asarray(x, float), np.asarray(y, float))
    scale = np.array([1, 1, 1, 1, h / H0])     # the x*y (hunting) terms scale with the hunt rate
    return f @ (fox * scale), f @ (rab * scale)


def simulate_sindy(x0, y0, fox, rab, t_end, dt=0.05, h=H0):
    x, y = float(x0), float(y0); T, X, Y = [0.0], [x], [y]
    for i in range(int(round(t_end / dt))):
        k1 = sindy_rhs(x, y, fox, rab, h); k2 = sindy_rhs(x + dt / 2 * k1[0], y + dt / 2 * k1[1], fox, rab, h)
        k3 = sindy_rhs(x + dt / 2 * k2[0], y + dt / 2 * k2[1], fox, rab, h)
        k4 = sindy_rhs(x + dt * k3[0], y + dt * k3[1], fox, rab, h)
        x += dt / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]); y += dt / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        if not (np.isfinite(x) and np.isfinite(y)) or abs(x) > 1e5 or abs(y) > 1e5:
            return np.array(T), np.array(X), np.array(Y), False
        T.append((i + 1) * dt); X.append(x); Y.append(y)
    ok = min(min(X), min(Y)) >= 0
    return np.array(T), np.array(X), np.array(Y), ok


def simulate_ours(x0, y0, r, t_end, dt=0.5):
    x, y = float(x0), float(y0); T, X, Y = [0.0], [x], [y]
    for i in range(int(round(t_end / dt))):
        x, y, _, _ = twin_advance(x, y, r["hunt"], r, dt)
        T.append((i + 1) * dt); X.append(x); Y.append(y)
    return np.array(T), np.array(X), np.array(Y)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reports", default="collected_element_new.csv", help="CSV t,predator,prey from the witness")
    ap.add_argument("--truth", default="truth_new.csv", help="true run (only for the graph)")
    a = ap.parse_args()
    t, pred, prey = np.loadtxt(a.reports, delimiter=",", skiprows=1, unpack=True)
    print(f"{len(t)} reports from {a.reports}")

    r = fit_rates(a.reports, logistic=True)
    json.dump({"rates": r, "n_reports": int(len(t)), "source": a.reports}, open("model_rates_new.json", "w"), indent=2)
    print("\nour model (saved to model_rates_new.json):")
    for k in ("death", "hunt", "birth", "capacity"):
        v, tv = r.get(k), TRUE[k]
        print(f"  {k:9s} {v if v is None else round(v, 5)!s:>10}   true {tv}")

    fox, rab = fit_given_sindy(t, pred, prey)
    T150, Xs, Ys, stable = simulate_sindy(pred[0], prey[0], fox, rab, 150.0)
    json.dump({"terms": TERMS, "fox": fox.tolist(), "rabbit": rab.tolist(), "h0": H0, "stable_150": bool(stable),
               "source": a.reports}, open("sindy_model_new.json", "w"), indent=2)
    print(f"given SINDy saved to sindy_model_new.json; stable for 150 time units: {stable}")

    end = float(t[-1])
    To, Xo, Yo = simulate_ours(pred[0], prey[0], r, end)
    Ts, Xs2, Ys2, ok_plot = simulate_sindy(pred[0], prey[0], fox, rab, end)
    plt.figure(figsize=(10, 5))
    if os.path.exists(a.truth):
        tt, tp, ty = np.loadtxt(a.truth, delimiter=",", skiprows=1, unpack=True)
        plt.plot(tt, tp, color="tab:red", lw=1, alpha=0.35, label="foxes (true run)")
        plt.plot(tt, ty, color="tab:blue", lw=1, alpha=0.35, label="rabbits (true run)")
    plt.scatter(t, pred, color="tab:red", s=24, zorder=3, label="foxes (reports)")
    plt.scatter(t, prey, color="tab:blue", s=24, zorder=3, label="rabbits (reports)")
    plt.plot(To, Xo, color="tab:red", lw=2.2, label="our model: foxes")
    plt.plot(To, Yo, color="tab:blue", lw=2.2, label="our model: rabbits")
    if len(Ts) > 1:
        plt.plot(Ts, Xs2, color="darkred", ls="--", lw=1.6, label="given SINDy: foxes")
        plt.plot(Ts, Ys2, color="navy", ls="--", lw=1.6, label="given SINDy: rabbits")
    cap = r.get("capacity")
    plt.title(f"Models fitted to {len(t)} reports: ours (death {r['death']:.3f}, hunt {r['hunt']:.4f}, "
              f"birth {r['birth']:.3f}, capacity {cap:.0f})" if cap else f"Models fitted to {len(t)} reports",
              fontsize=10)
    plt.xlabel("time"); plt.ylabel("number of animals"); plt.legend(fontsize=8, ncol=2)
    plt.tight_layout(); plt.savefig("fit_new.png", dpi=130)
    print("graph saved: fit_new.png")
