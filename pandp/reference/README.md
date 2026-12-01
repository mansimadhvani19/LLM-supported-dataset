# Tested CPN model - Lotka-Volterra Coloured Petri Net

Every file `sample_NN.json` in this folder is the full reference record for one
tested sample: the CPN model that was simulated, the randomised inputs, the
complete simulation time series, and the automated graph-test verdict.

The **existing** `simulation.png` / `cpn.png` / `report.md` in the repo are never
touched - this folder and `pandp/samples/` hold only the randomised-input runs.

## Model structure (from `lv_sim.LV_SIM`)

Places (coloured tokens = integer population counts):

| Place    | Reference initial | Randomised range |
|----------|-------------------|------------------|
| Predator | 50                | 20 - 120         |
| Prey     | 150               | 50 - 260         |

Transitions (stochastic, Gillespie rates):

| Transition          | Rate function                     | Effect                     |
|---------------------|-----------------------------------|----------------------------|
| Predator hunts prey | `hunt_coef * Prey * Predator`      | Predator +1, Prey -1       |
| Predator dies       | `death_coef * Predator`            | Predator -1                |
| Prey born           | `birth_coef * Prey`                | Prey +1                    |

Reference rate coefficients: `hunt_coef = 0.002`, `death_coef = 0.3`,
`birth_coef = 0.5`. Randomised ranges: `[0.0015, 0.0035]`, `[0.20, 0.45]`,
`[0.35, 0.65]`.

## Automated tests recorded per sample

1. **oscillatory** - at least 2 peaks in each of the smoothed Predator and Prey
   series (classic predator-prey cycles).
2. **predator_lags_prey** - cross-correlation lag between the series is positive,
   i.e. the predator peak follows the prey peak.
