#!/usr/bin/env python3
"""
sb3_rl_limited.py - the professor's sb3-rl.py, adapted for the homework of session 02.

What is different from sb3-rl.py:
 1. Practice world: the agent trains on our fitted model (the digital twin), not on the Petri net,
    because the homework asks to "train a RL model based on the SINDy model".
 2. Change limit: the agent decides only every K time units and keeps the hunt rate in between
    (sb3-rl.py chooses a new rate at every simulator event). Every change costs a penalty.
 3. Reward: minus human deaths (our seminar goal), minus the change penalty, and a large penalty
    when foxes (humans) or rabbits fall below DANGER animals.
 4. Check: the trained policy runs in the professor's Petri-net simulator (lv_sim.py) for 150 time units.
 5. Experiment: survival after 150 time units for several change limits K and penalties.

Setup: put this file in the LLM-supported-dataset folder (next to model_rates.json) and save the
professor's new lv_sim.py there as lv_sim_new.py (do NOT replace our own lv_sim.py).

Usage:
  python sb3_rl_limited.py                                # DQN, K = 5, penalty = 1
  python sb3_rl_limited.py --interval 10 --penalty 2
  python sb3_rl_limited.py --algo sac                     # continuous hunt rate, like sb3-rl.py
  python sb3_rl_limited.py --fit collected_element.csv    # fit the twin (4 rates incl. capacity) from reports
  python sb3_rl_limited.py --rates model_rates_new.json   # twin fitted by fit_new_model.py (new simulator)
  python sb3_rl_limited.py --sindy sindy_model_new.json   # the given SINDy model as practice world
  python sb3_rl_limited.py --experiment                   # change-limit study: 9 K values x 3 seeds + penalties
  python sb3_rl_limited.py --experiment --ks 10 15 20 25  # only some K values (faster)
  python sb3_rl_limited.py --tag new ...                  # suffix for all output files (keeps old results)
  python sb3_rl_limited.py --load sb3_model.zip           # redraw sb3_policy.png with the trained agent, no training
  python sb3_rl_limited.py --compare                      # also run a fixed hunt rate of 0.002 for comparison
  (the graph opens automatically when the run ends; add --no-show to only save it)
  sb3_policy.png shows the 20 Petri-net runs and the hunt rate; add --full to also show the fitted model
Outputs: sb3_policy.png, sb3_change_limit.png, sb3_results.json, sb3_model.zip
"""
import argparse
import json

import gymnasium as gym
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from gymnasium import spaces
from stable_baselines3 import DQN, SAC
from stable_baselines3.common.monitor import Monitor

T_END = 150.0                         # time units to survive
START = (50.0, 100.0)                 # start of the professor's lv_sim.py: 50 foxes (humans), 100 rabbits
GAMMA0 = 0.002                        # hunt rate in use at t = 0 (lv_sim.py default)
DANGER = 20.0                         # fewer animals than this counts as dying out
EXTINCT_PENALTY = 100.0
DEATH_SCALE = 100.0                   # reward unit: 100 human deaths
SCALE = 500.0                         # observation scaling
GRID = np.array([0.0005, 0.001, 0.0015, 0.002, 0.0025, 0.003, 0.004, 0.005])   # DQN hunt rates
MAX_HUNT = 0.006                      # SAC: hunt rate = MAX_HUNT * action
CHANGE_TOL = 0.05                     # SAC: steps smaller than 5 % of MAX_HUNT do not count as a change
TRUE = {"death": 0.3, "hunt": 0.002, "birth": 0.5, "capacity": 1000.0}   # professor's lv_sim.py, checking only


# ----------------------------------------------------------------------------- the digital twin
def load_rates(path):
    d = json.load(open(path))
    r = dict(d.get("rates", d))
    r.setdefault("capacity", None)
    return r


def load_sindy(path):
    """Twin from the given SINDy model (sindy_model_new.json, made by fit_new_model.py).

    Terms [x, y, x^2, y^2, xy] for foxes' and rabbits'. The xy (hunting) terms are scaled by
    hunt_rate / h0, where h0 is the hunt rate while the data were collected. Deaths are counted
    as max(0, -coefficient of x in foxes') * foxes.
    """
    d = json.load(open(path))
    fox, rab = np.array(d["fox"], float), np.array(d["rabbit"], float)
    return {"sindy": {"fox": fox, "rabbit": rab, "h0": float(d.get("h0", 0.002))},
            "death": max(0.0, -fox[0]), "hunt": float(d.get("h0", 0.002)), "birth": float(rab[1]),
            "capacity": None, "source": f"given SINDy ({path})"}


def fit_rates(csv_path, logistic=True):
    """Fit death, hunt, birth (and rabbit capacity) from reports t,predator,prey (integral form)."""
    t, x, y = np.loadtxt(csv_path, delimiter=",", skiprows=1, unpack=True)
    dt = np.diff(t)
    Ix, Iy = dt * (x[1:] + x[:-1]) / 2, dt * (y[1:] + y[:-1]) / 2
    Ixy = dt * (x[1:] * y[1:] + x[:-1] * y[:-1]) / 2
    Iyy = dt * (y[1:] ** 2 + y[:-1] ** 2) / 2
    z = 0 * Ix
    Ax = np.c_[-Ix, Ixy, z, z]                  # change in foxes   = -death*Ix + hunt*Ixy
    Ay = np.c_[z, -Ixy, Iy, -Iyy]               # change in rabbits = -hunt*Ixy + birth*Iy - (birth/cap)*Iyy
    wx = 1 / ((x[1:] + x[:-1]) / 2 + 10)        # relative errors, so small counts matter too
    wy = 1 / ((y[1:] + y[:-1]) / 2 + 10)
    A = np.vstack([Ax * wx[:, None], Ay * wy[:, None]])
    b = np.r_[np.diff(x) * wx, np.diff(y) * wy]
    if not logistic:
        A = A[:, :3]
    sol = np.linalg.lstsq(A, b, rcond=None)[0]
    r = {"death": float(sol[0]), "hunt": float(sol[1]), "birth": float(sol[2]), "capacity": None}
    if logistic and sol[3] > 0:
        r["capacity"] = float(sol[2] / sol[3])
    return r


def twin_advance(x, y, h, r, duration, dt=0.05):
    """Integrate the fitted model for `duration` time units (RK4). Returns x, y, deaths, lowest count."""
    cap = r.get("capacity")
    d, b = r["death"], r["birth"]
    sd = r.get("sindy")

    if sd is not None:                           # the given SINDy model as practice world
        fox, rab, s_h = sd["fox"], sd["rabbit"], h / sd["h0"]

        def f(a, c):
            xy = a * c * s_h
            return (fox[0] * a + fox[1] * c + fox[2] * a * a + fox[3] * c * c + fox[4] * xy,
                    rab[0] * a + rab[1] * c + rab[2] * a * a + rab[3] * c * c + rab[4] * xy)
    else:                                        # our fitted rates (optionally with rabbit capacity)
        def f(a, c):
            growth = b * c * (1 - c / cap) if cap else b * c
            return -d * a + h * a * c, growth - h * a * c

    n = max(1, int(round(duration / dt)))
    dt = duration / n
    deaths, low = 0.0, min(x, y)
    for _ in range(n):
        k1 = f(x, y)
        k2 = f(x + dt / 2 * k1[0], y + dt / 2 * k1[1])
        k3 = f(x + dt / 2 * k2[0], y + dt / 2 * k2[1])
        k4 = f(x + dt * k3[0], y + dt * k3[1])
        xn = min(max(x + dt / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]), 0.0), 1e6)
        yn = min(max(y + dt / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]), 0.0), 1e6)
        deaths += d * dt * (x + xn) / 2
        x, y = xn, yn
        low = min(low, x, y)
    return x, y, deaths, low


def choose(algo, action, current):
    """Turn an agent action into a hunt rate; small SAC steps keep the current rate (no change)."""
    if algo == "dqn":
        h = GRID[np.asarray(action, dtype=int)]
        changed = np.abs(h - current) > 1e-12
    else:
        h = np.clip(np.asarray(action, dtype=float).reshape(-1), 0, 1) * MAX_HUNT
        changed = np.abs(h - current) > CHANGE_TOL * MAX_HUNT
    return np.where(changed, h, current), changed


def observe(x, y, h, t):
    return np.array([x / SCALE, y / SCALE, h / MAX_HUNT, t / T_END], dtype=np.float32)


class TwinEnv(gym.Env):
    """Gym environment on the fitted model; one step = one decision every K time units."""

    def __init__(self, rates, K=5, penalty=1.0, algo="dqn", jitter=0.1):
        super().__init__()
        self.r, self.K, self.penalty, self.algo, self.jitter = rates, float(K), penalty, algo, jitter
        self.observation_space = spaces.Box(0.0, np.inf, shape=(4,), dtype=np.float32)
        if algo == "dqn":
            self.action_space = spaces.Discrete(len(GRID))
        else:
            self.action_space = spaces.Box(0.0, 1.0, shape=(1,), dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        j = 0.0 if (options or {}).get("exact") else self.jitter
        self.x = START[0] * (1 + j * self.np_random.standard_normal())
        self.y = START[1] * (1 + j * self.np_random.standard_normal())
        self.h, self.t = GAMMA0, 0.0
        return observe(self.x, self.y, self.h, self.t), {}

    def step(self, action):
        h, changed = choose(self.algo, action, self.h)
        self.h = float(h.item() if np.ndim(h) else h)
        dur = min(self.K, T_END - self.t)
        self.x, self.y, deaths, low = twin_advance(self.x, self.y, self.h, self.r, dur)
        self.t += dur
        died = low < DANGER
        reward = -deaths / DEATH_SCALE - self.penalty * float(np.any(changed)) - EXTINCT_PENALTY * died
        terminated = bool(died or self.t >= T_END - 1e-9)
        return observe(self.x, self.y, self.h, self.t), float(reward), terminated, False, {"deaths": deaths}


def train(rates, K, penalty, algo="dqn", episodes=300, seed=0):
    steps = int(episodes * np.ceil(T_END / K))
    env = Monitor(TwinEnv(rates, K, penalty, algo))
    start = max(50, min(1000, steps // 5))
    if algo == "dqn":
        model = DQN("MlpPolicy", env, learning_rate=1e-3, buffer_size=50_000, learning_starts=start,
                    batch_size=64, gamma=0.99, train_freq=1, target_update_interval=500,
                    exploration_fraction=0.4, exploration_final_eps=0.02,
                    policy_kwargs=dict(net_arch=[64, 64]), seed=seed, verbose=0)
    else:
        model = SAC("MlpPolicy", env, learning_rate=3e-4, buffer_size=50_000, learning_starts=start,
                    batch_size=128, gamma=0.99, seed=seed, verbose=0)
    model.learn(total_timesteps=steps)
    return model, np.array(env.get_episode_rewards())


# ----------------------------------------------------------------------------- checking the policy
def rollout_twin(model, rates, K, penalty, algo):
    env = TwinEnv(rates, K, penalty, algo)
    obs, _ = env.reset(options={"exact": True})
    t, xs, ys, hs = [0.0], [env.x], [env.y], [env.h]
    changes, deaths, done = 0, 0.0, False
    while not done:
        a, _ = model.predict(obs, deterministic=True)
        h, ch = choose(algo, a, env.h)
        changes += int(np.any(ch))
        hval = float(h.item() if np.ndim(h) else h)
        for _ in range(int(round(min(K, T_END - env.t) / 0.5))):     # fine grid for the plot
            env.x, env.y, dd, _ = twin_advance(env.x, env.y, hval, rates, 0.5)
            env.t += 0.5; deaths += dd
            t.append(env.t); xs.append(env.x); ys.append(env.y); hs.append(hval)
        env.h = hval
        obs = observe(env.x, env.y, env.h, env.t)
        done = env.t >= T_END - 1e-9
    return dict(t=np.array(t), x=np.array(xs), y=np.array(ys), h=np.array(hs), changes=changes, deaths=deaths)


def petri_setup():
    """The professor's new simulator: saved as lv_sim_new.py next to this script (your old lv_sim.py stays)."""
    try:
        from lv_sim_new import setup_lotka_volterra_simulation
    except ImportError:
        from lv_sim import setup_lotka_volterra_simulation
    return setup_lotka_volterra_simulation


def run_petri(model, K, algo, seeds, fixed=None):
    """Run the policy in the professor's Petri-net simulator, one run per seed."""
    setup_lotka_volterra_simulation = petri_setup()
    runs = []
    for s in seeds:
        net = setup_lotka_volterra_simulation()
        rng = np.random.default_rng(s).random
        P, Q = net.place("Predator"), net.place("Prey")
        h, t, next_dec, next_rec = GAMMA0, 0.0, 0.0, 1.0
        deaths = changes = 0
        rec = {"t": [0.0], "x": [P.get_num_tokens()], "y": [Q.get_num_tokens()], "h": [h]}
        while t < T_END:
            if t >= next_dec - 1e-9:
                if fixed is None:
                    a, _ = model.predict(observe(P.get_num_tokens(), Q.get_num_tokens(), h, t), deterministic=True)
                    hn, ch = choose(algo, a, h)
                    h = float(hn.item() if np.ndim(hn) else hn); changes += int(np.any(ch))
                else:
                    h = fixed
                net.exp_predator_huntrate.globals["gamma"] = h
                next_dec += K
            x0 = P.get_num_tokens()
            dt = net.step(rng)
            if dt is None:                      # nothing can happen any more (everything died)
                break
            t += dt
            deaths += int(P.get_num_tokens() < x0)
            while next_rec <= min(t, T_END):
                rec["t"].append(next_rec); rec["x"].append(P.get_num_tokens())
                rec["y"].append(Q.get_num_tokens()); rec["h"].append(h); next_rec += 1.0
        x, y = P.get_num_tokens(), Q.get_num_tokens()
        rec.update(survived=bool(x > 0 and y > 0 and t >= T_END), deaths=deaths, changes=changes)
        runs.append(rec)
    return runs


def run_fast(model, K, algo, runs=200, seed=1, dt=0.01, fixed=None):
    """Same rules as lv_sim.py (hunt, death, logistic birth) as a fast tau-leaping simulation."""
    rng = np.random.default_rng(seed)
    x = np.full(runs, START[0]); y = np.full(runs, START[1]); h = np.full(runs, GAMMA0)
    deaths = np.zeros(runs); changes = np.zeros(runs); t = 0.0
    while t < T_END - 1e-9:
        if fixed is None:
            obs = np.stack([x / SCALE, y / SCALE, h / MAX_HUNT, np.full(runs, t / T_END)], 1).astype(np.float32)
            a, _ = model.predict(obs, deterministic=True)
            h, ch = choose(algo, a, h); changes += ch
        else:
            h = np.full(runs, fixed)
        for _ in range(int(round(min(K, T_END - t) / dt))):
            n_hunt = rng.poisson(h * x * y * dt)
            n_die = rng.poisson(TRUE["death"] * x * dt)
            n_born = rng.poisson(np.maximum(TRUE["birth"] * y * (1 - y / TRUE["capacity"]), 0) * dt)
            x = np.maximum(x + n_hunt - n_die, 0); y = np.maximum(y - n_hunt + n_born, 0); deaths += n_die
        t += min(K, T_END - t)
    alive = (x > 0) & (y > 0)
    return dict(survival=float(alive.mean()), deaths=float(deaths.mean()), changes=float(changes.mean()))


# ----------------------------------------------------------------------------- graphs
def open_file(path):
    """Show a saved graph in the computer's normal image viewer (Windows, Mac or Linux)."""
    import os, subprocess, sys
    try:
        if sys.platform.startswith("win"):
            os.startfile(os.path.abspath(path))
        elif sys.platform == "darwin":
            subprocess.Popen(["open", path])
        else:
            subprocess.Popen(["xdg-open", path])
    except Exception as e:                       # no viewer available: the file is still saved
        print(f"(could not open {path} automatically: {e})")


def plot_policy(model, rates, K, penalty, algo, curve=None, seeds=range(20), fname="sb3_policy.png",
                compare=False, full=False):
    """Graph of the trained agent in the Petri-net simulator: populations of 20 runs and the hunt rate."""
    ro = rollout_twin(model, rates, K, penalty, algo)
    runs = run_petri(model, K, algo, seeds)
    base = run_petri(None, T_END, algo, seeds, fixed=GAMMA0) if compare else None
    surv = np.mean([r["survived"] for r in runs])
    deaths = np.mean([r["deaths"] for r in runs]); changes = np.mean([r["changes"] for r in runs])
    if full:                                   # optional: also the agent in the fitted model (twin)
        fig, ax = plt.subplots(4, 1, figsize=(10, 11), gridspec_kw={"height_ratios": [2, 1, 2, 1.2]})
        ax[0].plot(ro["t"], ro["x"], color="tab:red", label="humans (foxes)")
        ax[0].plot(ro["t"], ro["y"], color="tab:blue", label="rabbits")
        ax[0].axhline(DANGER, color="grey", lw=0.8)
        ax[0].set_ylabel("animals (twin)"); ax[0].legend(fontsize=8)
        ax[0].set_title(f"{algo.upper()} policy in the fitted model: K = {K:g}, penalty = {penalty:g}, "
                        f"{ro['changes']} changes, {ro['deaths']:.0f} human deaths", fontsize=10)
        ax[1].step(ro["t"], ro["h"], where="post", color="black"); ax[1].set_ylabel("hunt rate")
        pop, rate = ax[2], ax[3]
    else:
        fig, (pop, rate) = plt.subplots(2, 1, figsize=(10, 7), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    for i, r in enumerate(runs):
        pop.plot(r["t"], r["x"], color="tab:red", alpha=0.3, label="humans (foxes)" if i == 0 else None)
        pop.plot(r["t"], r["y"], color="tab:blue", alpha=0.3, label="rabbits" if i == 0 else None)
    pop.set_ylabel("animals"); pop.legend(fontsize=9, loc="upper left")
    title = (f"{algo.upper()} policy in the Petri-net simulator (K = {K:g}, penalty = {penalty:g}): "
             f"{surv:.0%} of {len(runs)} runs survive t = {T_END:g}")
    if compare:
        title += f" (fixed rate {GAMMA0}: {np.mean([r['survived'] for r in base]):.0%})"
    pop.set_title(title, fontsize=11)
    for r in runs:
        rate.step(r["t"], r["h"], where="post", color="black", alpha=0.25)
    rate.set_ylabel("hunt rate"); rate.set_xlabel("time")
    rate.set_title(f"Hunt rate chosen by the agent: {changes:.1f} changes per run, "
                   f"{deaths:.0f} human deaths on average", fontsize=11)
    fig.tight_layout(); fig.savefig(fname, dpi=130); plt.close(fig)
    return ro, runs, base


KS = (1, 2, 5, 10, 15, 20, 25, 50, 150)
PENALTIES = (0, 0.5, 2, 5, 20)


def jsonable(r):
    """Rates as plain JSON (arrays of a SINDy twin become lists)."""
    out = {}
    for k, v in r.items():
        out[k] = jsonable(v) if isinstance(v, dict) else (v.tolist() if isinstance(v, np.ndarray) else v)
    return out


def summarize(entries, key):
    """Mean and standard deviation over the training seeds, per setting."""
    out = []
    for val in sorted({e[key] for e in entries}):
        es = [e for e in entries if e[key] == val]
        row = {key: val, "n_seeds": len(es)}
        for m in ("survival", "deaths", "changes"):
            v = np.array([e[m] for e in es], float)
            row[m], row[m + "_sd"] = float(v.mean()), float(v.std())
        row["survival_min"] = float(min(e["survival"] for e in es))
        out.append(row)
    return out


def experiment(rates, algo, Ks=KS, penalties=PENALTIES, seeds=3, episodes=300, out="sb3_results.json",
               fresh=False, plot="sb3_change_limit.png"):
    """Change-limit study: for every K (and penalty) train `seeds` agents and test each in 200 runs.

    Every finished training is saved to `out` at once, so an interrupted run continues where it stopped.
    """
    import os
    data = {"rates": jsonable(rates), "seeds": seeds, "episodes": episodes, "interval": [], "penalty": []}
    if os.path.exists(out) and not fresh:
        old = json.load(open(out))
        if old.get("episodes") == episodes and "interval" in old and all("seed" in e for e in old["interval"]):
            data["interval"], data["penalty"] = old["interval"], old.get("penalty", [])
            print(f"continuing from {out}: {len(data['interval'])} + {len(data['penalty'])} trainings already done")

    def done(kind, key, val, sd):
        return any(e[key] == val and e["seed"] == sd for e in data[kind])

    jobs = [("interval", "K", float(K), s) for K in Ks for s in range(seeds)]
    jobs += [("penalty", "penalty", float(p), s) for p in penalties for s in range(seeds)]
    todo = [j for j in jobs if not done(*j)]
    print(f"{len(todo)} trainings to do ({len(jobs)} in total)")
    for i, (kind, key, val, sd) in enumerate(todo, 1):
        K, pen = (val, 0.0) if kind == "interval" else (1.0, val)
        model, _ = train(rates, K, pen, algo, episodes, seed=1000 * sd + int(10 * val))
        ro = rollout_twin(model, rates, K, pen, algo)
        f = run_fast(model, K, algo, seed=1 + sd)
        data[kind].append({key: val, "seed": sd, "changes_twin": ro["changes"], **f})
        json.dump(data, open(out, "w"), indent=1)
        print(f"  [{i}/{len(todo)}] {key} = {val:g}, seed {sd}: survival {f['survival']:4.0%}, "
              f"deaths {f['deaths']:7.0f}, changes {f['changes']:5.1f}", flush=True)
    rows = [r for r in summarize(data["interval"], "K") if r["K"] in [float(k) for k in Ks]]
    prow = [r for r in summarize(data["penalty"], "penalty") if r["penalty"] in [float(p) for p in penalties]]
    data["summary"] = {"interval": rows, "penalty": prow}
    json.dump(data, open(out, "w"), indent=1)
    print("\nchange limit (mean ± sd over seeds)")
    for r in rows:
        print(f"  K = {r['K']:5g}: survival {100*r['survival']:5.1f} ± {100*r['survival_sd']:4.1f} %  "
              f"(worst seed {100*r['survival_min']:.0f} %), deaths {r['deaths']:7.0f} ± {r['deaths_sd']:5.0f}, "
              f"changes {r['changes']:5.1f}")
    print("penalty per change (K = 1)")
    for r in prow:
        print(f"  penalty {r['penalty']:5g}: changes {r['changes']:5.1f} ± {r['changes_sd']:4.1f}, "
              f"survival {100*r['survival']:5.1f} ± {100*r['survival_sd']:4.1f} %")
    ok = [r["K"] for r in rows if r["survival_min"] >= 0.95]
    safe = 0
    for r in rows:                                 # largest K such that every K up to it is safe
        if r["survival_min"] >= 0.95:
            safe = r["K"]
        else:
            break
    if rows:
        print(f"lowest change limit with >= 95 % survival in every seed: a change every {safe:g} time units"
              if safe else "no K reached 95 % survival in every seed")
    plot_experiment(rows, prow, plot)
    return rows, prow


def plot_experiment(rows, prow, fname="sb3_change_limit.png"):
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    if rows:
        Ks = [r["K"] for r in rows]; x = np.arange(len(Ks))
        a0 = ax[0]; b0 = a0.twinx()
        b0.bar(x, [r["deaths"] for r in rows], yerr=[r["deaths_sd"] for r in rows], width=0.5,
               color="tab:orange", alpha=0.35, capsize=3, label="human deaths")
        a0.errorbar(x, [100 * r["survival"] for r in rows], yerr=[100 * r["survival_sd"] for r in rows],
                    fmt="o-", color="tab:green", lw=2.5, capsize=4, label="% surviving")
        a0.set_zorder(b0.get_zorder() + 1); a0.patch.set_visible(False)
        a0.set_xticks(x); a0.set_xticklabels([f"{k:g}" for k in Ks]); a0.set_ylim(-5, 108)
        a0.axhline(95, color="grey", ls="--", lw=0.8)
        a0.set_xlabel("K: hunt rate may change every K time units")
        a0.set_ylabel(f"% of 200 runs surviving t = {T_END:g}", color="tab:green")
        b0.set_ylabel("human deaths", color="tab:orange")
        n = rows[0]["n_seeds"]
        a0.set_title(f"Change limit: survival and deaths (mean ± sd over {n} trained agents)", fontsize=10)
    if prow:
        P = [r["penalty"] for r in prow]; x = np.arange(len(P))
        a1 = ax[1]; b1 = a1.twinx()
        a1.bar(x, [r["changes"] for r in prow], yerr=[r["changes_sd"] for r in prow], width=0.5,
               color="0.35", alpha=0.75, capsize=3)
        b1.errorbar(x, [100 * r["survival"] for r in prow], yerr=[100 * r["survival_sd"] for r in prow],
                    fmt="s-", color="tab:green", lw=2.5, capsize=4)
        a1.set_xticks(x); a1.set_xticklabels([f"{p:g}" for p in P])
        a1.set_xlabel("penalty per change (K = 1)"); a1.set_ylabel("changes per run")
        b1.set_ylim(-5, 108); b1.set_ylabel("% surviving", color="tab:green")
        a1.set_title("Penalty per change: fewer changes, survival kept?", fontsize=10)
    fig.tight_layout(); fig.savefig(fname, dpi=130); plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--rates", default="model_rates.json", help="fitted rates of the twin")
    p.add_argument("--fit", help="CSV of reports (t,predator,prey): fit the twin with a rabbit capacity")
    p.add_argument("--sindy", help="use the given SINDy model as practice world (sindy_model_new.json)")
    p.add_argument("--algo", choices=["dqn", "sac"], default="dqn")
    p.add_argument("--interval", type=float, default=5, help="K: hunt rate may change every K time units")
    p.add_argument("--penalty", type=float, default=1.0, help="negative reward per change")
    p.add_argument("--episodes", type=int, default=300, help="training episodes in the twin")
    p.add_argument("--experiment", action="store_true", help="change-limit study (several K, penalties, seeds)")
    p.add_argument("--seeds", type=int, default=3, help="experiment: trained agents per setting")
    p.add_argument("--ks", type=float, nargs="+", default=list(KS), help="experiment: values of K")
    p.add_argument("--penalties", type=float, nargs="+", default=list(PENALTIES), help="experiment: penalties")
    p.add_argument("--fresh", action="store_true", help="experiment: start again, ignore saved results")
    p.add_argument("--tag", default="", help="suffix for all output files, e.g. --tag new")
    p.add_argument("--load", help="use an already trained agent (e.g. sb3_model.zip) instead of training")
    p.add_argument("--compare", action="store_true", help="also run a fixed hunt rate of 0.002 for comparison")
    p.add_argument("--no-show", action="store_true", help="only save the graphs, do not open them")
    p.add_argument("--full", action="store_true", help="also show the agent in the fitted model (4 panels)")
    a = p.parse_args()
    sfx = f"_{a.tag}" if a.tag else ""
    rates = load_sindy(a.sindy) if a.sindy else fit_rates(a.fit) if a.fit else load_rates(a.rates)
    print("practice world:", rates.get("source", "") or {k: v for k, v in rates.items() if k != "sindy"})
    if a.experiment:
        experiment(rates, a.algo, Ks=a.ks, penalties=a.penalties, seeds=a.seeds, episodes=a.episodes,
                   out=f"sb3_results{sfx}.json", fresh=a.fresh, plot=f"sb3_change_limit{sfx}.png")
        print(f"graph saved: sb3_change_limit{sfx}.png   results saved: sb3_results{sfx}.json")
        if not a.no_show:
            open_file(f"sb3_change_limit{sfx}.png")
    else:
        if a.load:
            model, curve = (DQN if a.algo == "dqn" else SAC).load(a.load), None
            print(f"loaded agent: {a.load}")
        else:
            model, curve = train(rates, a.interval, a.penalty, a.algo, a.episodes)
            model.save(f"sb3_model{sfx}")
        ro, runs, base = plot_policy(model, rates, a.interval, a.penalty, a.algo, curve, compare=a.compare,
                                     full=a.full, fname=f"sb3_policy{sfx}.png")
        print(f"twin: {ro['changes']} changes, {ro['deaths']:.0f} deaths")
        line = (f"Petri net: {np.mean([r['survived'] for r in runs]):.0%} survive, "
                f"{np.mean([r['deaths'] for r in runs]):.0f} deaths, {np.mean([r['changes'] for r in runs]):.1f} changes")
        if base is not None:
            line += (f" | fixed {GAMMA0}: {np.mean([r['survived'] for r in base]):.0%} survive, "
                     f"{np.mean([r['deaths'] for r in base]):.0f} deaths")
        print(line)
        print(f"graph saved: sb3_policy{sfx}.png")
        if not a.no_show:
            open_file(f"sb3_policy{sfx}.png")
