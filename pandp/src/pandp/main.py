#!/usr/bin/env python
import os
import sys
import warnings
from typing import Union

from pandp.crew import Pandp
from pandp.input_sim_crew import InputSimCrew

warnings.filterwarnings("ignore", category=SyntaxWarning, module="pysbd")

# Windows terminals often default stdout/stderr to cp1252, which chokes on the
# unicode characters (emoji in crewai's own logs, math symbols in reports)
# that show up in LLM output. Fall back to replacing anything unencodable
# instead of crashing.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

# This main file is intended to be a way for you to run your
# crew locally, so refrain from adding unnecessary logic into this file.

# Default figure: cpn.png in the repo root (two levels above this package).
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
DEFAULT_IMAGE = os.path.join(_REPO_ROOT, "cpn.png")


def _inputs():
    # Allow overriding the image path from the command line: `crewai run <path>`
    image_path = "C:\\Users\\lokij\\Desktop\\Ostfalia\\HiWi\\LV_CPN\\LV-petri-RL\\simulation.png" 
    return {"image_path": os.path.abspath(image_path)}

def _chat_loop(reporter: Union[Pandp, InputSimCrew], report: str) -> None:
    """Interactive follow-up Q&A loop about a just-generated report.

    `reporter` is any crew object exposing `answer_followup(report, question,
    history)` - both `Pandp` and `InputSimCrew` implement it.
    """
    print("\nAsk follow-up questions about the report above.")
    print("Type 'exit', 'quit' or press Ctrl+D/Ctrl+C to stop.\n")

    history_turns: list[str] = []
    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not question:
            continue
        if question.lower() in {"exit", "quit", "q"}:
            break

        history = "\n".join(history_turns) if history_turns else ""
        try:
            answer = reporter.answer_followup(report=report, question=question, history=history)
        except Exception as e:
            print(f"\nAssistant: Sorry, I ran into an error answering that: {e}\n")
            continue

        print(f"\nAssistant: {answer}\n")
        history_turns.append(f"Q: {question}\nA: {answer}")


def run():
    """Run the crew, print the report, then chat about it."""
    try:
        pandp = Pandp()
        result = pandp.crew().kickoff(inputs=_inputs())
        report = str(result)

        print("\n" + "=" * 70)
        print(report)
        print("=" * 70)

        _chat_loop(pandp, report)
    except Exception as e:
        raise Exception(f"An error occurred while running the crew: {e}")


def train():
    """Train the crew for a given number of iterations."""
    try:
        Pandp().crew().train(
            n_iterations=int(sys.argv[1]), filename=sys.argv[2], inputs=_inputs()
        )
    except Exception as e:
        raise Exception(f"An error occurred while training the crew: {e}")


def replay():
    """Replay the crew execution from a specific task."""
    try:
        Pandp().crew().replay(task_id=sys.argv[1])
    except Exception as e:
        raise Exception(f"An error occurred while replaying the crew: {e}")


def test():
    """Test the crew execution and returns the results."""
    try:
        Pandp().crew().test(
            n_iterations=int(sys.argv[1]), eval_llm=sys.argv[2], inputs=_inputs()
        )
    except Exception as e:
        raise Exception(f"An error occurred while testing the crew: {e}")


def simulate_user_input():
    """Fully chat-driven CPN simulation: no upfront form, no random batch.

    Tell it input values in plain language (or press Enter on the first turn
    to run the reference defaults), and it runs that one simulation plus the
    automated graph tests. After that, keep chatting: ask questions about the
    run, or give new/changed input values to trigger another run - the crew
    decides from each message which one you mean, via
    `InputSimCrew.route_message`.
    """
    from pandp.cpn_sim import BASE_INPUT, REFERENCE_DIR, SAMPLES_DIR, SampleParams, run_sample

    print("Chat about a Lotka-Volterra CPN simulation.")
    print(
        "Tell me input values to run one (e.g. 'pred0=60, prey0=200'), press Enter to "
        "run the reference defaults, ask questions about the last run, or give new "
        "values any time to run it again."
    )
    print("Type 'exit', 'quit' or press Ctrl+D/Ctrl+C to stop.\n")

    input_sim = InputSimCrew()
    current_params: dict = dict(BASE_INPUT)
    current_report = ""
    history_turns: list[str] = []
    sample_id = 0
    has_run = False

    def _run_and_explain(overrides: dict) -> None:
        nonlocal current_report, sample_id, has_run
        sample_id += 1
        current_params.update(overrides)
        params = SampleParams(
            pred0=int(current_params["pred0"]),
            prey0=int(current_params["prey0"]),
            hunt_rate_coef=float(current_params["hunt_rate_coef"]),
            predator_death_coef=float(current_params["predator_death_coef"]),
            prey_birth_coef=float(current_params["prey_birth_coef"]),
            seed=sample_id,
        )
        print("\nRunning the simulation and automated tests...")
        try:
            result = run_sample(
                sample_id,
                params=params,
                samples_dir=SAMPLES_DIR / "custom",
                reference_dir=REFERENCE_DIR / "custom",
            )
        except Exception as e:
            print(f"\nAssistant: The simulation failed to run: {e}\n")
            return
        if result.error:
            print(f"\nAssistant: The simulation failed: {result.error}\n")
            return
        print(f"Wrote graph to {result.plot_path}")

        try:
            current_report = input_sim.explain_sample(result.to_json())
        except Exception as e:
            print(f"\nAssistant: Sorry, I ran into an error explaining that run: {e}\n")
            return
        has_run = True
        print("\n" + "=" * 70)
        print(current_report)
        print("=" * 70 + "\n")

    while True:
        try:
            message = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if message.lower() in {"exit", "quit", "q"}:
            break

        if not message:
            if not has_run:
                _run_and_explain({})
            continue

        history = "\n".join(history_turns) if history_turns else ""
        try:
            action, params_delta = input_sim.route_message(
                message=message,
                current_params=current_params,
                has_run=has_run,
                history=history,
            )
        except Exception as e:
            print(f"\nAssistant: Sorry, I couldn't process that: {e}\n")
            continue

        if action == "simulate":
            _run_and_explain(params_delta)
            history_turns.append(
                f"User: {message}\nAssistant: ran a new simulation and explained the results."
            )
            continue

        if not has_run:
            print(
                "\nAssistant: I haven't run a simulation yet - give me some input "
                "values or press Enter to use the reference defaults.\n"
            )
            continue

        try:
            answer = input_sim.answer_followup(
                report=current_report, question=message, history=history
            )
        except Exception as e:
            print(f"\nAssistant: Sorry, I ran into an error answering that: {e}\n")
            continue

        print(f"\nAssistant: {answer}\n")
        history_turns.append(f"Q: {message}\nA: {answer}")


def run_with_trigger():
    """Run the crew with a trigger payload (JSON string as first argument)."""
    import json

    if len(sys.argv) < 2:
        raise Exception("No trigger payload provided. Please provide a JSON payload as argument.")
    try:
        trigger_payload = json.loads(sys.argv[1])
    except json.JSONDecodeError:
        raise Exception("Invalid JSON payload provided as argument")

    inputs = {**_inputs(), "crewai_trigger_payload": trigger_payload}
    try:
        return Pandp().crew().kickoff(inputs=inputs)
    except Exception as e:
        raise Exception(f"An error occurred while running the crew with trigger: {e}")
