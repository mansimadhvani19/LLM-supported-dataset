"""Data collection through Element: the agent asks a human witness, parses the reply, and checks it.

Per question: an LLM agent writes the message -> it is posted in the Element room -> the human replies in
free text -> a second LLM agent extracts the two counts -> Python validates them (whole numbers, plausible
range, and each number must really appear in the reply). One re-ask is sent if the reply is unreadable.

Run:  python collect_element.py                     (asks at t = 0, 2, 4 ... 44)
      python collect_element.py --interval 3        (asks every 3 time units)
Outputs: collected_element.csv, collection_log_element.csv, raw_chat_element.csv
"""
import argparse
import csv
import json
import os
import re

os.environ["CREWAI_TRACING_ENABLED"] = "false"
from dotenv import load_dotenv
load_dotenv("pandp/.env", override=True)
from crewai import Agent, Crew, Task, LLM

from element_io import ElementChannel

ap = argparse.ArgumentParser()
ap.add_argument("--interval", type=float, default=2.0, help="time units between two questions")
ap.add_argument("--end", type=float, default=45.0, help="last time point to ask about")
ap.add_argument("--timeout", type=int, default=240, help="seconds to wait for each reply")
args = ap.parse_args()

MAX_COUNT = 5000
TIMES = [int(v) if float(v).is_integer() else v
         for v in (round(i * args.interval, 2) for i in range(int(args.end / args.interval) + 1))]


def label(t):
    return str(int(t)) if float(t).is_integer() else str(t)


llm = LLM(
    model=os.environ["MODEL"].removeprefix("openai/"),
    provider="openai",
    base_url=os.environ["OPENAI_BASE_URL"],
    api_key=os.environ["OPENAI_API_KEY"],
)

asker = Agent(
    role="Field coordinator",
    goal="Ask a human witness, politely and briefly, for the current animal counts.",
    backstory="You write short chat messages. You never invent numbers.",
    llm=llm, verbose=False,
)
clerk = Agent(
    role="Field data clerk",
    goal="Turn a witness's free-text reply into exact predator and prey counts.",
    backstory="You only report numbers that are explicitly written in the reply. You never guess.",
    llm=llm, verbose=False,
)


def compose_question(t):
    fallback = (f"Hi! Looking at the forest graph at time t = {label(t)}: how many foxes and how many "
                f"rabbits are there? Whole numbers please, rough estimates are fine.")
    task = Task(
        description=(f"Write ONE short, friendly chat message to a human witness asking how many foxes and how "
                     f"many rabbits they see in the forest at time t = {label(t)} on the graph. Ask for whole "
                     f"numbers and say rough estimates are fine. Mention t = {label(t)} exactly once. "
                     f"Output only the message text."),
        expected_output="One short chat message.",
        agent=asker,
    )
    try:
        text = Crew(agents=[asker], tasks=[task], verbose=False).kickoff().raw.strip().strip('"')
    except Exception:
        return fallback
    return text if text and f"t = {label(t)}" in text and len(text) < 400 else fallback


def parse_reply(reply):
    task = Task(
        description=(
            'A witness wrote this about the animal populations: "{reply}"\n'
            "Foxes are the predators, rabbits are the prey. Extract the two counts. "
            "Ignore any time values such as 't = 6'.\n"
            "Respond with ONLY a single-line JSON object, no prose, no code fences: "
            '{{"predator": <number or null>, "prey": <number or null>}}. '
            "Use null for anything not explicitly stated."
        ),
        expected_output='One-line JSON like {"predator": 50, "prey": 150}',
        agent=clerk,
    )
    return Crew(agents=[clerk], tasks=[task], verbose=False).kickoff(inputs={"reply": reply}).raw


def validate(raw, reply):
    """Return (predator, prey, error). error is None when the parse is usable. Decimals are rounded."""
    m = re.search(r"\{.*?\}", raw, re.S)
    if not m:
        return None, None, "no JSON in output"
    try:
        d = json.loads(m.group(0))
        raw_vals = (("predator", d["predator"]), ("prey", d["prey"]))
    except Exception as e:
        return None, None, f"bad JSON: {e}"
    written = {float(n) for n in re.findall(r"\d+(?:\.\d+)?", reply)}      # numbers the witness really wrote
    out = []
    for name, v in raw_vals:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return None, None, f"{name} not a number: {v!r}"
        if float(v) not in written:
            return None, None, f"{name} {v} not present in the reply (hallucination?)"
        iv = int(round(v))
        if not 0 <= iv <= MAX_COUNT:
            return None, None, f"{name} out of range: {iv}"
        out.append(iv)
    return out[0], out[1], None


ch = ElementChannel()
good = open("collected_element.csv", "w", newline="")
logf = open("collection_log_element.csv", "w", newline="")
rawf = open("raw_chat_element.csv", "w", newline="")
good_w, log_w, raw_w = csv.writer(good), csv.writer(logf), csv.writer(rawf)
good_w.writerow(["t", "predator", "prey"]); log_w.writerow(["t", "problem", "reply"]); raw_w.writerow(["t", "question", "reply"])
n_good = n_bad = 0
try:
    ch.connect()
    ch.send(f"Starting data collection: I will ask for the fox and rabbit counts at {len(TIMES)} time points. "
            f"Please answer each question in this room.")
    for t in TIMES:
        ch.flush()
        question = compose_question(t)
        ch.send(question)
        reply = ch.wait_for_reply(timeout=args.timeout)
        raw_w.writerow([t, question, reply or ""]); rawf.flush()
        if reply is None:
            log_w.writerow([t, "no response", ""]); logf.flush(); n_bad += 1
            print(t, "no response")
            continue
        pred, prey, err = validate(parse_reply(reply), reply)
        if err:                                           # one re-ask with a clearer request
            ch.send(f"I could not read two numbers from that. Please reply with digits, for example "
                    f"'120 foxes and 300 rabbits' (time t = {label(t)}).")
            reply2 = ch.wait_for_reply(timeout=args.timeout)
            if reply2:
                raw_w.writerow([t, "(re-ask)", reply2]); rawf.flush()
                pred, prey, err = validate(parse_reply(reply2), reply2)
                reply = reply2
        if err:
            log_w.writerow([t, err, reply]); logf.flush(); n_bad += 1
            print(t, "REJECTED:", err)
            continue
        good_w.writerow([t, pred, prey]); good.flush(); n_good += 1
        print(t, "predator", pred, "prey", prey)
        ch.send(f"Noted for t = {label(t)}: {pred} foxes, {prey} rabbits. Thank you!")
    ch.send("Data collection finished. Thank you!")
finally:
    good.close(); logf.close(); rawf.close(); ch.close()

print(f"\n{n_good} usable rows, {n_bad} skipped. See collected_element.csv, collection_log_element.csv, raw_chat_element.csv")
