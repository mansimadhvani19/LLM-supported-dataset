"""Coloured-Petri-Net (Lotka-Volterra) simulation + automated graph tests.

This module is deliberately self-contained so it can be exercised from a unit
test or driven by ``pandp.main.simulate_user_input`` with user-chosen inputs.

It NEVER writes to the repository's existing figures (``simulation.png`` /
``cpn.png``) or to ``report.md`` - every run drops a fresh PNG under
``pandp/samples/custom/`` and returns a JSON-serialisable result dict.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Any, Dict, Optional

# --- make the repo-root modules (lv_sim.py, spn_tools) importable -------------
_PANDP_DIR = Path(__file__).resolve().parents[2]          # .../LV-petri-RL/pandp
_REPO_ROOT = _PANDP_DIR.parent                            # .../LV-petri-RL
for _p in (_REPO_ROOT, _PANDP_DIR):
    if (_p / "lv_sim.py").exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

SAMPLES_DIR = _PANDP_DIR / "samples"
# Reference store: the tested CPN model structure + the full simulation record
# for every sample, kept separately from the throw-away PNGs in samples/.
REFERENCE_DIR = _PANDP_DIR / "reference"

# Reference ("already there") input numbers - the default for any value the
# user doesn't override; never touches the files that hold the original graph.
BASE_INPUT = {
    "pred0": 50,
    "prey0": 150,
    "hunt_rate_coef": 0.002,
    "predator_death_coef": 0.3,
    "prey_birth_coef": 0.5,
}


@dataclass
class SampleParams:
    pred0: int
    prey0: int
    hunt_rate_coef: float
    predator_death_coef: float
    prey_birth_coef: float
    seed: int
    max_time: float = 120.0
    max_steps: int = 25000


@dataclass
class SampleResult:
    sample_id: int
    params: Dict[str, Any]
    n_points: int
    t_end: float
    predator_max: float
    prey_max: float
    predator_peaks: int
    prey_peaks: int
    predator_lag_time: float
    checks: Dict[str, bool] = field(default_factory=dict)
    passed: bool = False
    plot_path: str = ""
    reference_path: str = ""
    error: Optional[str] = None

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)


def cpn_model_spec(p: SampleParams) -> Dict[str, Any]:
    """Structural description of the Lotka-Volterra Coloured Petri Net that was tested.

    Mirrors ``lv_sim.LV_SIM`` so the reference store records exactly which model
    (places, transitions, arcs, rate functions) produced each sample.
    """
    return {
        "name": "Lotka-Volterra CPN Model",
        "engine": "snakes + snakes_spn (Gillespie SSA)",
        "source": "lv_sim.LV_SIM",
        "places": [
            {"name": "Predator", "initial_tokens": p.pred0},
            {"name": "Prey", "initial_tokens": p.prey0},
        ],
        "transitions": [
            {
                "name": "Predator hunts prey",
                "rate_function": f"abs({p.hunt_rate_coef} * Prey * Predator)",
                "inputs": {"Predator": "y", "Prey": "x"},
                "outputs": {"Predator": "y + 1", "Prey": "x - 1"},
            },
            {
                "name": "Predator dies",
                "rate_function": f"abs({p.predator_death_coef} * Predator)",
                "inputs": {"Predator": "y"},
                "outputs": {"Predator": "y - 1"},
            },
            {
                "name": "Prey born",
                "rate_function": f"abs({p.prey_birth_coef} * Prey)",
                "inputs": {"Prey": "X"},
                "outputs": {"Prey": "X + 1"},
            },
        ],
        "rate_coefficients": {
            "hunt_rate_coef": p.hunt_rate_coef,
            "predator_death_coef": p.predator_death_coef,
            "prey_birth_coef": p.prey_birth_coef,
        },
        "reference_coefficients": {
            "hunt_rate_coef": BASE_INPUT["hunt_rate_coef"],
            "predator_death_coef": BASE_INPUT["predator_death_coef"],
            "prey_birth_coef": BASE_INPUT["prey_birth_coef"],
        },
    }


_CPN_MODEL_DOC = """# Tested CPN model - Lotka-Volterra Coloured Petri Net

Every file `sample_NN.json` in this folder is the full reference record for one
user-driven run: the CPN model that was simulated, the exact inputs given (or
defaulted), the complete simulation time series, and the automated graph-test
verdict.

The **existing** `simulation.png` / `cpn.png` / `report.md` in the repo are never
touched - this folder and `pandp/samples/` hold only the chat-driven runs.

## Model structure (from `lv_sim.LV_SIM`)

Places (coloured tokens = integer population counts):

| Place    | Reference initial |
|----------|--------------------|
| Predator | 50                 |
| Prey     | 150                |

Transitions (stochastic, Gillespie rates):

| Transition          | Rate function                     | Effect                     |
|---------------------|-----------------------------------|----------------------------|
| Predator hunts prey | `hunt_coef * Prey * Predator`      | Predator +1, Prey -1       |
| Predator dies       | `death_coef * Predator`            | Predator -1                |
| Prey born           | `birth_coef * Prey`                | Prey +1                    |

Reference rate coefficients: `hunt_coef = 0.002`, `death_coef = 0.3`,
`birth_coef = 0.5` - used for any value the user doesn't override.

## Automated tests recorded per sample

1. **oscillatory** - at least 2 peaks in each of the smoothed Predator and Prey
   series (classic predator-prey cycles).
2. **predator_lags_prey** - cross-correlation lag between the series is positive,
   i.e. the predator peak follows the prey peak.
"""


_MAX_STORED_POINTS = 2500


def _thin(seq, step):
    return seq[::step] if step > 1 else list(seq)


def _write_reference(sample_id, p: SampleParams, sim, result: "SampleResult", ref_dir: Path) -> str:
    ref_dir.mkdir(parents=True, exist_ok=True)
    (ref_dir / "README.md").write_text(_CPN_MODEL_DOC, encoding="utf-8")

    n_raw = len(sim["time"])
    step = max(1, -(-n_raw // _MAX_STORED_POINTS))  # ceil division

    record = {
        "sample_id": sample_id,
        "cpn_model": cpn_model_spec(p),
        "simulation": {
            "params": asdict(p),
            "n_points": result.n_points,
            "t_end": result.t_end,
            "series_note": (
                f"time series thinned by {step}x for storage "
                f"({len(_thin(sim['time'], step))} of {n_raw} raw points)"
                if step > 1
                else f"full time series ({n_raw} points)"
            ),
            "time": [round(float(v), 5) for v in _thin(sim["time"], step)],
            "Predator": [int(v) for v in _thin(sim["Predator"], step)],
            "Prey": [int(v) for v in _thin(sim["Prey"], step)],
        },
        "tests": {
            "predator_peaks": result.predator_peaks,
            "prey_peaks": result.prey_peaks,
            "predator_lag_time": result.predator_lag_time,
            "checks": result.checks,
            "passed": result.passed,
        },
        "graph": result.plot_path,
    }
    out_path = ref_dir / f"sample_{sample_id:02d}.json"
    out_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return str(out_path)


def _build_sim(p: SampleParams):
    from lv_sim import LV_SIM  # imported lazily; needs snakes_spn

    expression_functions = {
        "hunt_rate": (lambda x, y, h=p.hunt_rate_coef: h * x * y),
        "predator_death_rate": (lambda y, d=p.predator_death_coef: d * y),
        "prey_birth_rate": (lambda x, b=p.prey_birth_coef: b * x),
    }
    return LV_SIM(x0=(p.pred0, p.prey0), expression_functions=expression_functions)


def _resample(t, y, n):
    import numpy as np

    grid = np.linspace(float(t.min()), float(t.max()), n)
    return grid, np.interp(grid, t, y)


def _smooth(a, n):
    from scipy.signal import savgol_filter

    window = min(31, n if n % 2 else n - 1)
    if window < 5:
        return a
    return savgol_filter(a, window, 3)


def _count_peaks(a):
    from scipy.signal import find_peaks

    span = float(a.max() - a.min())
    if span <= 0:
        return 0
    peaks, _ = find_peaks(a, prominence=span * 0.15, distance=max(1, len(a) // 20))
    return int(len(peaks))


def _lag_time(pred, prey, dt):
    """Positive result => predator series is delayed relative to prey series."""
    import numpy as np

    a = pred - pred.mean()
    b = prey - prey.mean()
    if not np.any(a) or not np.any(b):
        return 0.0
    corr = np.correlate(a, b, mode="full")
    lags = np.arange(-len(a) + 1, len(a))
    return float(lags[int(np.argmax(corr))] * dt)


def _plot(sample_id, p: SampleParams, sim, out_dir: Path) -> str:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"sample_{sample_id:02d}.png"

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(sim["time"], sim["Predator"], label="Predator", color="#1f77b4")
    ax.plot(sim["time"], sim["Prey"], label="Prey", color="#ff7f0e")
    ax.set_xlabel("time")
    ax.set_ylabel("population")
    ax.set_title(
        f"Sample {sample_id:02d}  x0=({p.pred0},{p.prey0})  "
        f"hunt={p.hunt_rate_coef}  death={p.predator_death_coef}  birth={p.prey_birth_coef}"
    )
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return str(out_path)


def run_sample(
    sample_id: int,
    params: SampleParams,
    samples_dir: Optional[Path] = None,
    reference_dir: Optional[Path] = None,
) -> SampleResult:
    """Run one CPN simulation with the given inputs, save its graph, and run
    the automated tests.

    Also writes a full reference record (model + time series + verdict) to
    ``pandp/reference/sample_NN.json``.
    """
    import numpy as np

    out_dir = Path(samples_dir) if samples_dir else SAMPLES_DIR
    ref_dir = Path(reference_dir) if reference_dir else REFERENCE_DIR

    try:
        sim_model = _build_sim(params)
        sim, _, _ = sim_model.run_sim(
            max_time=params.max_time, max_steps=params.max_steps, seed=params.seed
        )
    except Exception as exc:  # noqa: BLE001 - surface to the agent/report
        return SampleResult(
            sample_id=sample_id,
            params=asdict(params),
            n_points=0,
            t_end=0.0,
            predator_max=0.0,
            prey_max=0.0,
            predator_peaks=0,
            prey_peaks=0,
            predator_lag_time=0.0,
            checks={"oscillatory": False, "predator_lags_prey": False},
            passed=False,
            error=f"simulation failed: {exc}",
        )

    t = np.asarray(sim["time"], dtype=float)
    pred = np.asarray(sim["Predator"], dtype=float)
    prey = np.asarray(sim["Prey"], dtype=float)

    n = 600
    grid, pred_u = _resample(t, pred, n)
    _, prey_u = _resample(t, prey, n)
    dt = float(grid[1] - grid[0])
    pred_s = _smooth(pred_u, n)
    prey_s = _smooth(prey_u, n)

    pred_peaks = _count_peaks(pred_s)
    prey_peaks = _count_peaks(prey_s)
    lag = _lag_time(pred_s, prey_s, dt)

    oscillatory = pred_peaks >= 2 and prey_peaks >= 2
    predator_lags_prey = lag > 0.0

    plot_path = _plot(sample_id, params, sim, out_dir)

    checks = {
        "oscillatory": bool(oscillatory),
        "predator_lags_prey": bool(predator_lags_prey),
    }
    result = SampleResult(
        sample_id=sample_id,
        params=asdict(params),
        n_points=int(len(t)),
        t_end=round(float(t.max()), 3),
        predator_max=round(float(pred.max()), 2),
        prey_max=round(float(prey.max()), 2),
        predator_peaks=pred_peaks,
        prey_peaks=prey_peaks,
        predator_lag_time=round(lag, 3),
        checks=checks,
        passed=all(checks.values()),
        plot_path=plot_path,
    )
    try:
        result.reference_path = _write_reference(sample_id, params, sim, result, ref_dir)
    except Exception as exc:  # noqa: BLE001 - reference store is best-effort
        result.reference_path = f"ERROR writing reference: {exc}"
    return result
