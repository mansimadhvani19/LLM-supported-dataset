import csv
import json
import os
import re

os.environ["CREWAI_TRACING_ENABLED"] = "false"
from dotenv import load_dotenv
from crewai import Agent, Crew, Task, LLM

from witness import ask_witness   # later: swap for a function that uses Element

load_dotenv("pandp/.env", override=True)          # same .env the CrewAI example uses

TIMES = range(0, 46)               # t = 0..45, one question per time unit
MAX_COUNT = 5000                   # reject impossible values

llm = LLM(
    model=os.environ["MODEL"].removeprefix("openai/"),
    provider="openai",
    base_url=os.environ["OPENAI_BASE_URL"],
    api_key=os.environ["OPENAI_API_KEY"],
)

agent = Agent(
    role="Field data clerk",
    goal="Turn a witness's free-text reply into exact predator and prey counts.",
    backstory="You only report numbers that are explicitly written in the reply. You never guess.",
    llm=llm,
    verbose=False,
)

def parse_reply(reply):
    task = Task(
        description=(
            'A witness wrote this about the animal populations: "{reply}"\n'
            "Foxes are the predators, rabbits are the prey. Extract the two counts.\n"
            "Respond with ONLY a single-line JSON object, no prose, no code fences: "
            '{{"predator": <integer or null>, "prey": <integer or null>}}. '
            "Use null for anything not explicitly stated."
        ),
        expected_output='One-line JSON like {"predator": 50, "prey": 150}',
        agent=agent,
    )
    out = Crew(agents=[agent], tasks=[task], verbose=False).kickoff(inputs={"reply": reply})
    return out.raw

def validate(raw, reply):
    """Return (predator, prey, error). error is None when the parse is usable."""
    m = re.search(r"\{.*?\}", raw, re.S)
    if not m:
        return None, None, "no JSON in output"
    try:
        d = json.loads(m.group(0))
        pred, prey = d["predator"], d["prey"]
    except Exception as e:
        return None, None, f"bad JSON: {e}"
    for name, v in (("predator", pred), ("prey", prey)):
        if not isinstance(v, int) or isinstance(v, bool):
            return None, None, f"{name} not an integer: {v!r}"
        if not 0 <= v <= MAX_COUNT:
            return None, None, f"{name} out of range: {v}"
    numbers = {int(n) for n in re.findall(r"\d+", reply)}
    if pred not in numbers or prey not in numbers:
        return None, None, "parsed number not present in the reply (hallucination?)"
    return pred, prey, None

good, log = [], []
for t in TIMES:
    reply = ask_witness(t)
    if reply is None:
        log.append((t, "no response", ""))
        print(t, "no response")
        continue
    raw = parse_reply(reply)
    pred, prey, err = validate(raw, reply)
    if err:
        log.append((t, err, reply))
        print(t, "REJECTED:", err)
        continue
    good.append((t, pred, prey))
    print(t, "predator", pred, "prey", prey)

with open("collected.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["t", "predator", "prey"])
    w.writerows(good)
with open("collection_log.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["t", "problem", "reply"])
    w.writerows(log)

print(f"\n{len(good)} usable rows, {len(log)} skipped. See collected.csv and collection_log.csv")