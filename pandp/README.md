# pandp

A [crewAI](https://crewai.com) project with two LLM tools for the Lotka-Volterra
Coloured Petri Net (CPN) model defined in `../lv_sim.py`:

1. **Chat-driven simulation** (`uv run simulate`): you give input values in plain
   language, it runs the simulation plus automated checks, explains the result,
   and answers follow-up questions.
2. **Figure explainer** (`uv run pandp` / `crewai run`): a vision agent describes
   the existing simulation figure, a reporting agent writes a report, and you can
   then ask questions about it.

## Installation

Requires Python 3.10–3.13 and [uv](https://docs.astral.sh/uv/).

```bash
pip install uv
cd pandp
uv sync
```

Without uv, install the pinned versions with pip:

```bash
cd pandp
python -m venv .venv
.venv/Scripts/activate      # Windows; on Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install -e . --no-deps  # makes the `simulate` / `pandp` commands available
```

`requirements.txt` is generated from `uv.lock`. After changing dependencies,
regenerate it with
`uv export --format requirements-txt --no-hashes --no-emit-project --no-annotate --no-header -o requirements.txt`.

The dependencies include the simulation stack (`snakes`, `snakes_spn`, numpy,
scipy, matplotlib). `cpn_sim.py` adds the repo root to `sys.path` so it can
import `lv_sim.py`.

Create `pandp/.env`:

```env
OPENAI_API_KEY=...
MODEL=...            # chat model used by the agents
IMAGE_MODEL=...      # optional, vision model for the figure explainer
OPENAI_BASE_URL=...  # optional, for an OpenAI-compatible endpoint
```

## Chat-driven simulation

```bash
uv run simulate
```

The chat starts right away, with no setup form:

- **Press Enter** on the first turn to run the reference defaults
  (`pred0=50, prey0=150, hunt_rate_coef=0.002, predator_death_coef=0.3,
  prey_birth_coef=0.5`). No LLM call is needed for this.
- **Give values** in any wording, e.g. `pred0=60, prey0=200` or
  `try a higher hunt rate of 0.003`. Only the values you mention change; the
  others stay as they were in the previous run.
- **Ask questions** about the last run, e.g. `why did the prey peak first?`
- Type `exit` / `quit` to stop.

For each message, an LLM step decides whether you want a new simulation or an
answer to a question. For a simulation, the tool:

1. runs `LV_SIM` with the current parameters
2. applies two automated checks:
   - **oscillatory**: both populations keep oscillating
   - **predator_lags_prey**: predator peaks come after prey peaks
3. writes a plot to `samples/custom/` and a JSON record (CPN model structure,
   time series, verdict) to `reference/custom/`. Both folders are git-ignored.
4. explains the run in plain language

## Figure explainer

```bash
uv run pandp        # or: uv run run_crew / crewai run
```

The agents (`vision_analyst`, then `reporting_analyst`) analyse
`../simulation.png` and print a report. The report is then followed by a
question-and-answer chat. The image path is set in `_inputs()` in
`src/pandp/main.py`.

## Other entry points

| Command                              | Purpose |
|--------------------------------------|---------|
| `uv run train <n_iterations> <file>` | Train the figure crew with crewAI |
| `uv run replay <task_id>`            | Replay the figure crew from a task |
| `uv run test <n_iterations> <llm>`   | Evaluate the figure crew with crewAI |
| `uv run run_with_trigger '<json>'`   | Run the figure crew with a trigger payload |

## Project layout

| Path | What it is |
|------|------------|
| `src/pandp/main.py` | Entry points and the chat loops |
| `src/pandp/cpn_sim.py` | Runs a simulation and the automated checks, writes the plot and JSON record (no LLM) |
| `src/pandp/input_sim_crew.py` | `InputSimCrew`: decides what each chat message is asking for, explains runs, answers follow-ups |
| `src/pandp/crew.py` | `Pandp`: the figure-explainer crew |
| `src/pandp/tools/custom_tool.py` | `ImageDescriptionTool`, the vision tool used by the figure crew |
| `src/pandp/config/agents.yaml` | Agent definitions |
| `src/pandp/config/tasks.yaml` | Figure-crew tasks |
| `src/pandp/config/input_sim_tasks.yaml` | Chat-simulation tasks (`route_message_task`, `single_sample_report_task`, `followup_task`) |
| `reference/sample_*.json`, `test_report.md` | Records and the report from an earlier randomised-input test batch (12 samples, all passed) |
| `report.md` | Report output from the figure crew |
