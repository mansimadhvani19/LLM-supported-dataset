"""Standalone crew for one user-driven CPN simulation at a time, chatted about.

Kept separate from ``pandp.crew.Pandp`` on purpose: it reuses the same
``config/agents.yaml`` but points at its own ``config/input_sim_tasks.yaml``,
and it leaves the existing figure-analysis crew (and its outputs) untouched.

There is no fixed multi-task pipeline here (no randomised batch to run) - the
user drives everything through chat, one message at a time:
``route_message`` decides whether a message supplies/changes simulation
inputs or is a follow-up question, ``explain_sample`` reports on a run the
caller already executed, and ``answer_followup`` answers questions about the
last report. All three build and run a standalone ``Task``/``Crew`` so none
of them are picked up by an automatic pipeline.
"""

import json
import os
from typing import Any, Dict, List, Tuple

from crewai import Agent, Crew, Process, Task
from crewai.agents.agent_builder.base_agent import BaseAgent
from crewai.project import CrewBase, agent
from dotenv import load_dotenv

load_dotenv()

model = os.getenv("MODEL")

_ALLOWED_PARAM_KEYS = {
    "pred0",
    "prey0",
    "hunt_rate_coef",
    "predator_death_coef",
    "prey_birth_coef",
}


@CrewBase
class InputSimCrew:
    """Chat-driven single-run CPN simulation + explanation crew."""

    agents_config = "config/agents.yaml"
    tasks_config = "config/input_sim_tasks.yaml"

    agents: List[BaseAgent]
    tasks: List[Task]

    @agent
    def simulation_chat_analyst(self) -> Agent:
        return Agent(
            config=self.agents_config["simulation_chat_analyst"],  # type: ignore[index]
            llm=model,
            verbose=True,
        )

    def route_message(
        self, message: str, current_params: Dict[str, Any], has_run: bool, history: str = ""
    ) -> Tuple[str, Dict[str, Any]]:
        """Decide whether a chat message wants a (re)run or is a follow-up question.

        Returns (action, params) where action is "simulate" or "followup" and
        params holds only the input keys the user actually mentioned. Falls
        back to ("followup", {}) if the model's reply isn't parseable JSON,
        so a glitchy response degrades to "answer from the last report"
        rather than crashing the chat loop.
        """
        route_task = Task(
            config=self.tasks_config["route_message_task"],  # type: ignore[index]
            agent=self.simulation_chat_analyst(),
        )
        route_crew = Crew(
            agents=[self.simulation_chat_analyst()],
            tasks=[route_task],
            process=Process.sequential,
            verbose=False,
        )
        result = route_crew.kickoff(
            inputs={
                "message": message,
                "current_params": json.dumps(current_params),
                "has_run": "yes" if has_run else "no",
                "history": history or "(none yet)",
            }
        )

        raw = str(result).strip()
        if raw.startswith("```"):
            raw = raw.strip("`")
            raw = raw.split("\n", 1)[1] if "\n" in raw else raw

        try:
            parsed = json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            return "followup", {}

        if not isinstance(parsed, dict):
            return "followup", {}

        action = parsed.get("action")
        if action not in {"simulate", "followup"}:
            action = "followup"

        params = parsed.get("params")
        if not isinstance(params, dict):
            params = {}
        params = {k: v for k, v in params.items() if k in _ALLOWED_PARAM_KEYS}

        return action, params

    def explain_sample(self, sample_json: str) -> str:
        """Explain one already-run, user-supplied CPN simulation.

        Takes an already-computed sample result (JSON from
        ``cpn_sim.run_sample``) and turns it into a report - it never runs
        the simulation itself.
        """
        report_task = Task(
            config=self.tasks_config["single_sample_report_task"],  # type: ignore[index]
            agent=self.simulation_chat_analyst(),
        )
        report_crew = Crew(
            agents=[self.simulation_chat_analyst()],
            tasks=[report_task],
            process=Process.sequential,
            verbose=True,
        )
        result = report_crew.kickoff(inputs={"sample_json": sample_json})
        return str(result)

    def answer_followup(self, report: str, question: str, history: str = "") -> str:
        """Answer one chatbot-style follow-up question about the last report."""
        qa_task = Task(
            config=self.tasks_config["followup_task"],  # type: ignore[index]
            agent=self.simulation_chat_analyst(),
        )
        qa_crew = Crew(
            agents=[self.simulation_chat_analyst()],
            tasks=[qa_task],
            process=Process.sequential,
            verbose=False,
        )
        result = qa_crew.kickoff(
            inputs={
                "report": report,
                "question": question,
                "history": history or "(none yet)",
            }
        )
        return str(result)
