import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = np.loadtxt("collected.csv", delimiter=",", skiprows=1)
tr = np.loadtxt("truth.csv", delimiter=",", skiprows=1)[:46]
t, X = d[:, 0], d[:, 1:3]            # X columns: predator (x), prey (y)
x, y = X[:, 0], X[:, 1]
names = ["x", "y", "x*y"]

# library restricted to the Lotka-Volterra structure: [x, y, x*y]
theta = np.stack([x, y, x * y], axis=1)

# ---- A: integral-form SINDy (no derivatives) ----
dt = np.diff(t)[:, None]
theta_int = 0.5 * (theta[1:] + theta[:-1]) * dt   # trapezoid integral per gap
dX = np.diff(X, axis=0)
scale = np.linalg.norm(theta_int, axis=0)          # column normalisation
coefA = np.linalg.lstsq(theta_int / scale, dX, rcond=None)[0] / scale[:, None]
coefA[np.abs(coefA) < 1e-4] = 0.0

print("A: x' =", " + ".join(f"{coefA[i,0]:.4f}*{n}" for i, n in enumerate(names)))
print("A: y' =", " + ".join(f"{coefA[i,1]:.4f}*{n}" for i, n in enumerate(names)))
print("true: x' = -0.3*x + 0.002*x*y ; y' = 0.5*y - 0.002*x*y", flush=True)


def rhs(_, s, c):
    s = np.clip(s, 0.0, 5000.0)      # populations can't be negative or huge
    v = np.array([s[0], s[1], s[0] * s[1]])
    return v @ c


def simulate(c, grid):
    out = np.full((len(grid), 2), np.nan)
    try:
        sol = solve_ivp(rhs, (grid[0], grid[-1]), X[0], t_eval=grid,
                        args=(c,), method="LSODA", rtol=1e-6, atol=1e-6)
        out[:sol.y.shape[1]] = sol.y.T
    except Exception:
        pass
    return out


# ---- B: refine A by fitting the trajectory directly ----
def resid(p):
    c = np.array([[p[0], p[1]], [p[2], p[3]], [p[4], p[5]]])
    s = simulate(c, t)
    s = np.nan_to_num(s, nan=1e6, posinf=1e6, neginf=-1e6)
    return (np.log1p(np.clip(s, 0, None)) - np.log1p(X)).ravel()


fit = least_squares(resid, coefA.ravel(), method="trf", max_nfev=60)
coefB = fit.x.reshape(3, 2)

print("\nB: x' =", " + ".join(f"{coefB[i,0]:.4f}*{n}" for i, n in enumerate(names)))
print("B: y' =", " + ".join(f"{coefB[i,1]:.4f}*{n}" for i, n in enumerate(names)))

grid = tr[:, 0]
plt.plot(grid, tr[:, 1], "b-", label="predator (truth)")
plt.plot(grid, tr[:, 2], "r-", label="prey (truth)")
for c, ls, tag in ((coefA, ":", "A"), (coefB, "--", "B")):
    s = simulate(c, grid)
    plt.plot(grid, s[:, 0], "b" + ls, label=f"predator ({tag})")
    plt.plot(grid, s[:, 1], "r" + ls, label=f"prey ({tag})")
plt.ylim(0, 1200)
plt.legend(fontsize=7)
plt.savefig("sindy_fixed_vs_truth.png")
print("saved sindy_fixed_vs_truth.png")