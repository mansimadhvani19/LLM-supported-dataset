# LV-petri-RL

Stochastic simulation of the Lotka-Volterra predator-prey system as a Coloured
Petri Net (CPN). The repo also has experiments that recover the rate equations
from simulated data (SINDy / STLSQ), plus an LLM-driven tool (`pandp/`) for running
and explaining simulations through a chat.

## The model

`lv_sim.py` builds the net with [SNAKES](https://snakes.ibisc.univ-evry.fr/) and
the [`snakes_spn`](https://github.com/xenomorph1096/snakes_spn) stochastic-Petri-net
plugin.

| Place      | Initial tokens (default) |
|------------|--------------------------|
| `Predator` | 50                       |
| `Prey`     | 150                      |

| Transition            | Effect                    | Default rate       |
|-----------------------|---------------------------|--------------------|
| `Predator hunts prey` | Predator +1, Prey −1      | `0.002 · x · y`    |
| `Predator dies`       | Predator −1               | `0.3 · y`          |
| `Prey born`           | Prey +1                   | `0.5 · x`          |

You can replace any rate function with the `expression_functions` argument:

```python
from lv_sim import LV_SIM

sim, labels, time_key = LV_SIM(x0=(50, 150)).run_sim(max_time=300, max_steps=10000, seed=0, plot=True)
# sim["time"], sim["Predator"], sim["Prey"]
```

## Repository layout

| Path                  | What it is |
|-----------------------|------------|
| `lv_sim.py`           | `LV_SIM`: builds and runs the CPN model |
| `optimizers.py`       | Custom PySINDy optimizers: `STLSQ` variants with Gaussian ridge regression / uncertainty propagation |
| `sindy.py`            | Fits a PySINDy model with a custom library (`x, x², y², xy`) to a smoothed CPN trajectory and plots the predicted trajectory against it |
| `sindyy.py`           | Gradient-descent STLSQ that learns the rate coefficients through the stoichiometry matrix `S`; writes `cpn.png` |
| `spindy.py`           | Early stub of the STLSQ-over-SPN approach |
| `cpn.png`, `simulation.png` | Reference figures of the simulated trajectories |
| `test_report.md`      | Report from an earlier randomised-input test batch (12 samples, all passed) |
| `pandp/`              | crewAI project: chat-driven CPN simulation and figure explanation (see below) |
| `Pipfile`, `requirements.txt` | Dependencies for the root scripts |

## Setup

### Root scripts (`lv_sim.py`, SINDy experiments)

Python 3.11+. Install from `requirements.txt` (it pins `pysindy` and `snakes_spn`
to specific git commits):

```bash
python -m venv .venv
.venv/Scripts/activate      # Windows; on Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python sindy.py
```

Or use Pipenv: `pipenv install && pipenv run python sindy.py`.

> The `Scripts/`, `Lib/`, `Include/` and `pyvenv.cfg` checked in at the repo
> root belong to an old virtualenv whose base interpreter no longer exists.
> Don't use them. Create a fresh environment as shown above.

### `pandp/` (crewAI tools)

Managed with [uv](https://docs.astral.sh/uv/) and Python 3.10–3.13. Its
dependencies include the simulation stack (`snakes`, `snakes_spn`, numpy, scipy,
matplotlib), so the same environment can import `lv_sim.py` from the repo root.

```bash
cd pandp
uv sync
```

Create `pandp/.env`:

```env
OPENAI_API_KEY=...
MODEL=...            # chat model used by the agents
IMAGE_MODEL=...      # optional, vision model for the figure crew
OPENAI_BASE_URL=...  # optional, for an OpenAI-compatible endpoint
```

## Using `pandp`

Run these from `pandp/`:

```bash
# Chat-driven simulation: say inputs in plain language
# (e.g. "pred0=60, prey0=200, hunt rate 0.003"), press Enter to run the
# defaults, and ask follow-up questions about the result.
uv run simulate

# Explain the existing simulation figure with a vision agent, then chat about it
uv run pandp          # or: crewai run
```

For each simulation run, the tool:

1. runs `LV_SIM` with the chosen `pred0`, `prey0`, `hunt_rate_coef`,
   `predator_death_coef`, `prey_birth_coef`
2. applies two automated checks: the populations oscillate, and predator peaks
   lag prey peaks
3. writes a plot to `pandp/samples/custom/` and a JSON record (model structure,
   time series, verdict) to `pandp/reference/custom/`. Both folders are
   git-ignored.
4. asks the LLM to explain the result

Earlier batch-test records are kept in `pandp/reference/sample_*.json`.
