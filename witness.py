import csv
import random

rows = {}
with open("truth.csv") as f:
    for r in csv.DictReader(f):
        rows[float(r["t"])] = (float(r["predator"]), float(r["prey"]))

TEMPLATES = [
    "I'd say roughly {prey} rabbits and maybe {pred} foxes.",
    "Around {prey} rabbits, {pred} foxes, give or take.",
    "Counted about {pred} foxes and {prey} rabbits.",
    "Hard to tell, but I think {prey} rabbits and {pred} foxes.",
]

def _fuzz(n, rng):
    v = max(0.0, n * rng.gauss(1.0, 0.10))        # about 10% error
    step = 1 if v < 20 else 5 if v < 200 else 10  # humans round big numbers
    return int(round(v / step) * step)

def ask_witness(t, seed=0, p_silent=0.1):
    """Free-text answer about the populations at time t, or None (no reply)."""
    rng = random.Random(f"{seed}-{t}")  # same t gives the same answer
    key = min(rows, key=lambda k: abs(k - t))
    if abs(key - t) > 1.0:
        raise ValueError(f"no ground truth near t={t}")
    if rng.random() < p_silent:
        return None
    pred, prey = rows[key]
    return rng.choice(TEMPLATES).format(pred=_fuzz(pred, rng), prey=_fuzz(prey, rng))

if __name__ == "__main__":
    for t in range(0, 46, 3):
        print(t, "->", ask_witness(t))