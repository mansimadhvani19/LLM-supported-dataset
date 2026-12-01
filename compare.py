import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

tr = np.loadtxt("truth.csv", delimiter=",", skiprows=1)
co = np.loadtxt("collected.csv", delimiter=",", skiprows=1)
tmap = {r[0]: (r[1], r[2]) for r in tr}

swaps = 0
for t, pred, prey in co:
    tp, ty = tmap[t]
    straight = abs(pred - tp) + abs(prey - ty)
    swapped = abs(pred - ty) + abs(prey - tp)
    if swapped < straight:
        swaps += 1
        print("possible swap at t =", t, "got", (pred, prey), "truth", (tp, ty))
print(len(co), "rows;", swaps, "possible swaps")

plt.plot(tr[:46, 0], tr[:46, 1], "b-", label="predator (truth)")
plt.plot(tr[:46, 0], tr[:46, 2], "r-", label="prey (truth)")
plt.plot(co[:, 0], co[:, 1], "bo", label="predator (collected)")
plt.plot(co[:, 0], co[:, 2], "ro", label="prey (collected)")
plt.xlabel("time")
plt.legend()
plt.savefig("collected_vs_truth.png")