import os

from crewai import Agent, Crew, LLM, Process, Task
from crewai.agents.agent_builder.base_agent import BaseAgent
from crewai.project import CrewBase, agent, crew, task
from dotenv import load_dotenv
from typing import List

from pandp.tools.custom_tool import ImageDescriptionTool

load_dotenv()

model = os.getenv("MODEL")
image_model = os.getenv("IMAGE_MODEL")

def _text_llm() -> LLM:
    """LLM used by the agents themselves, pointed at the configured OpenAI-compatible endpoint."""
   
    return LLM(
        model=model,
        image_model=image_model,
        base_url=os.getenv("OPENAI_BASE_URL"),
        api_key=os.getenv("OPENAI_API_KEY"),
    )


@CrewBase
class Pandp():
    """Pandp crew: describe a predator-prey simulation figure and report on it."""

    agents: List[BaseAgent]
    tasks: List[Task]

    @agent
    def vision_analyst(self) -> Agent:
        return Agent(
            config=self.agents_config['vision_analyst'],  # type: ignore[index]
            tools=[ImageDescriptionTool()],
            llm=image_model,
            verbose=True,
        )

    @agent
    def reporting_analyst(self) -> Agent:
        return Agent(
            config=self.agents_config['reporting_analyst'],  # type: ignore[index]
            llm=model,
            verbose=True,
        )

    @task
    def figure_analysis_task(self) -> Task:
        return Task(
            config=self.tasks_config['figure_analysis_task'],  # type: ignore[index]
        )

    @task
    def reporting_task(self) -> Task:
        return Task(
            config=self.tasks_config['reporting_task'],  # type: ignore[index]
            output_file='report.md',
        )

    @crew
    def crew(self) -> Crew:
        """Creates the Pandp crew"""
        return Crew(
            agents=self.agents,
            tasks=self.tasks,
            process=Process.sequential,
            verbose=True,
            tracing=True,
        )

    def answer_followup(self, report: str, question: str, history: str = "") -> str:
        """Answer one chatbot-style follow-up question about an already-generated report.

        Deliberately built and run standalone (not via a @task method) so it is
        never picked up by the main sequential crew() and can be invoked
        repeatedly in a chat loop once the report has been produced.
        """
        qa_task = Task(
            config=self.tasks_config['followup_task'],  # type: ignore[index]
            agent=self.reporting_analyst(),
        )
        qa_crew = Crew(
            agents=[self.reporting_analyst()],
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
