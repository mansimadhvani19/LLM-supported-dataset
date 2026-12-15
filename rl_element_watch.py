#!/usr/bin/env python3
"""
rl_element_watch.py - live demo (watch mode): the trained RL agent runs in the professor's simulator,
and our bot reports every decision in the Element room. Nobody has to answer.

Needs, in the same folder: sb3_model.zip (made by sb3_rl_limited.py), sb3_rl_limited.py, lv_sim_new.py,
element_io.py, and the Matrix login in pandp/.env (the same as for collect_element.py).

Usage:
  python rl_element_watch.py --dry-run          # test: print the messages here, send nothing
  python rl_element_watch.py                    # live: K = 5, one message every 2 seconds
  python rl_element_watch.py --seed 3 --delay 1 # another random run, faster messages
  python rl_element_watch.py --interval 10      # only if the model was trained with --interval 10
"""
import argparse
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import DQN, SAC

import sb3_rl_limited as S

LOW = 30          # warn in the chat when a population falls below this many animals


def run_episode(model, K, algo, seed, report):
    """One run of the professor's Petri-net simulator, controlled by the agent every K time units."""
    net = S.petri_setup()()
    rng = np.random.default_rng(seed).random
    P, Q = net.place("Predator"), net.place("Prey")
    h, t, next_dec, next_rec = S.GAMMA0, 0.0, 0.0, 1.0
    deaths = changes = 0
    rec = {"t": [0.0], "x": [P.get_num_tokens()], "y": [Q.get_num_tokens()], "h": [h]}
    gone = None
    report(f"🌲 RL demo starts: {P.get_num_tokens()} humans, {Q.get_num_tokens()} rabbits, hunt rate {h:.4f}. "
           f"The agent may change the hunt rate every {K:g} time units, until t = {S.T_END:g}.")
    while t < S.T_END:
        if t >= next_dec - 1e-9:
            x, y = P.get_num_tokens(), Q.get_num_tokens()
            a, _ = model.predict(S.observe(x, y, h, t), deterministic=True)
            hn, ch = S.choose(algo, a, h)
            hn = float(hn.item() if np.ndim(hn) else hn)
            changed = bool(np.any(ch))
            msg = f"t = {next_dec:g}: {x} humans, {y} rabbits → "
            msg += f"new hunt rate {hn:.4f} (was {h:.4f})" if changed else f"hunt rate stays {h:.4f}"
            if min(x, y) < LOW:
                msg += f"   ⚠️ {'rabbits' if y < x else 'humans'} are low"
            report(msg)
            changes += changed
            h = hn
            net.exp_predator_huntrate.globals["gamma"] = h
            next_dec += K
        x0 = P.get_num_tokens()
        dt = net.step(rng)
        if dt is None:
            gone = "everything"
            break
        t += dt
        deaths += int(P.get_num_tokens() < x0)
        while next_rec <= min(t, S.T_END):
            rec["t"].append(next_rec); rec["x"].append(P.get_num_tokens())
            rec["y"].append(Q.get_num_tokens()); rec["h"].append(h); next_rec += 1.0
        if P.get_num_tokens() == 0 or Q.get_num_tokens() == 0:
            gone = "humans" if P.get_num_tokens() == 0 else "rabbits"
            break
    x, y = P.get_num_tokens(), Q.get_num_tokens()
    if gone is None:
        report(f"✅ The forest survived to t = {S.T_END:g}: {x} humans, {y} rabbits. "
               f"{changes} hunt-rate changes, {deaths} human deaths.")
    else:
        report(f"❌ The {gone} died out at t = {t:.0f}. {changes} hunt-rate changes, {deaths} human deaths so far.")
    return rec, gone is None, deaths, changes


def plot_run(rec, K, fname="watch_run.png"):
    fig, ax = plt.subplots(2, 1, figsize=(9, 5.5), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    ax[0].plot(rec["t"], rec["x"], color="tab:red", label="humans")
    ax[0].plot(rec["t"], rec["y"], color="tab:blue", label="rabbits")
    ax[0].set_ylabel("animals"); ax[0].legend(fontsize=8)
    ax[0].set_title(f"RL agent in the Petri-net simulator (decides every {K:g} time units)", fontsize=10)
    ax[1].step(rec["t"], rec["h"], where="post", color="black")
    ax[1].set_ylabel("hunt rate"); ax[1].set_xlabel("time")
    fig.tight_layout(); fig.savefig(fname, dpi=120); plt.close(fig)
    return fname


def send_image(ch, path):
    """Upload a PNG into the Element room (uses the client inside element_io.ElementChannel)."""
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        resp, _ = ch._run(ch.client.upload(f, content_type="image/png",
                                           filename=os.path.basename(path), filesize=size))
    uri = getattr(resp, "content_uri", None)
    if not uri:
        raise RuntimeError(f"upload failed: {resp}")
    ch._run(ch.client.room_send(ch.room_id, message_type="m.room.message", content={
        "msgtype": "m.image", "body": os.path.basename(path), "url": uri,
        "info": {"mimetype": "image/png", "size": size}}))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="sb3_model.zip", help="trained agent from sb3_rl_limited.py")
    p.add_argument("--algo", choices=["dqn", "sac"], default="dqn", help="the algorithm the model was trained with")
    p.add_argument("--interval", type=float, default=5, help="K used in training (sb3_rl_limited.py --interval)")
    p.add_argument("--seed", type=int, default=0, help="random run of the simulator")
    p.add_argument("--delay", type=float, default=2.0, help="seconds between chat messages")
    p.add_argument("--dry-run", action="store_true", help="print the messages instead of sending them")
    p.add_argument("--no-image", action="store_true", help="do not post the graph at the end")
    a = p.parse_args()
    model = (DQN if a.algo == "dqn" else SAC).load(a.model)
    ch = None
    if a.dry_run:
        report = print
    else:
        from element_io import ElementChannel
        ch = ElementChannel().connect()
        print("connected to Element, sending messages ...")

        def report(msg):
            print(msg)
            ch.send(msg)
            time.sleep(a.delay)
    try:
        rec, survived, deaths, changes = run_episode(model, a.interval, a.algo, a.seed, report)
        png = plot_run(rec, a.interval)
        print(f"graph saved: {png}")
        if ch is not None and not a.no_image:
            try:
                send_image(ch, png)
                print("graph posted to Element")
            except Exception as e:                       # the text messages are the important part
                print(f"could not post the graph: {e}")
    finally:
        if ch is not None:
            ch.close()