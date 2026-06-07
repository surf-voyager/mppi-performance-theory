# When can a sampling-based predictive controller track a path? A sharp large-deviation feasibility threshold, with application to nonlinear underactuated vehicles

Reproducibility code for the paper

> Z. Yan, X. Min, T. Chen, H. Chen,
> *When can a sampling-based predictive controller track a path? A sharp
> large-deviation feasibility threshold, with application to nonlinear
> underactuated vehicles.*

This repository contains everything needed to reproduce the numerical results:
the sampling-based **MPPI** controller, the **closed-form theory** functions
(geometric wall, sampling-coverage large-deviation rate, Gumbel crossing
probability), a **reduced-order Python simulator**, and an optional
**full-order HoloOcean (Fossen-dynamics) validation layer**.

The paper studies *when* a sampling-based predictive controller can track a
nonlinear AUV along a curved path. It identifies three feasibility conditions —
**C1** geometric, **C2** bandwidth, **C3** sampling-coverage — and proves a
high-probability tracking theorem, a no-accumulation result, a corridor
fixed-point, and a long-run boundary-crossing rate. Every claim has a matching
numerical experiment in this repository.

---

## 1. Repository layout

```
.
├── mppi/                 # Plant-agnostic free-energy MPPI controller (paper Sec. 2.2)
│   ├── mppi_controller.py    #   receding-horizon estimator
│   ├── cost.py               #   Frenet quadratic stage cost
│   ├── rollout.py            #   K-batch H-horizon rollout
│   └── sampling.py           #   Gaussian perturbation sampler
│
├── theory/               # Closed-form quantities used by the experiments
│   ├── mahalanobis.py        #   Mahalanobis / coverage distance D²
│   ├── gumbel.py             #   Gumbel double-exponential crossing probability (Sec. 3.3)
│   └── delta_u_star.py       #   closed-form control deviation δu*(κ)
│
├── sim_python/           # Reduced-order Python simulator (most paper figures)
│   ├── models/               #   AUV dynamics, Frenet frame, Phi_AUV scalars (Sec. 2.1)
│   ├── scenarios/            #   one module per experiment (C1, C2, C3, Theorem 1, …)
│   ├── mc/                   #   Monte-Carlo grid sampler + parallel dispatcher
│   ├── analysis/             #   metric extraction from result tables
│   ├── scripts/              #   figure/metric helpers for the smoke run
│   ├── configs/              #   one YAML per experiment (the run spec)
│   ├── tests/                #   pytest suite (fast theory/identity checks)
│   └── run_stage_00_smoke.py #   single-episode closed-loop smoke driver
│
├── sim_holoocean/        # Optional full-order HoloOcean (Fossen) layer (Sec. 5–6)
│   ├── scenarios/            #   sim-to-real grid, bring-up, pitch transient
│   ├── analysis/             #   sim-to-real consistency + applications
│   ├── mc/                   #   single-process HoloOcean dispatcher
│   ├── scripts/              #   HoloOcean environment probe
│   └── configs/              #   HoloOcean run specs
│
├── requirements.txt
├── LICENSE
└── README.md
```

The four packages `mppi`, `theory`, `sim_python`, `sim_holoocean` are imported
relative to the repository root. The MPPI controller and reduced-order model
are shared: the HoloOcean layer reuses `mppi/*` and `sim_python.models` and only
swaps the *plant* (the controller's internal model is unchanged).

---

## 2. Installation

Requires **Python 3.10+**.

```bash
# from the repository root
python -m venv .venv && source .venv/bin/activate     # optional
pip install -r requirements.txt
```

This installs the dependencies for the reduced-order simulator, the controller,
the theory functions, and the analysis/test layers (`numpy`, `scipy`, `pandas`,
`PyYAML`, `matplotlib`, `pyarrow`, `joblib`, `pytest`).

All commands below are run **from the repository root** so that `mppi`,
`theory`, `sim_python`, and `sim_holoocean` are importable. If you prefer not to
rely on the current directory, prefix commands with `PYTHONPATH=.` (e.g.
`PYTHONPATH=. python -m sim_python.mc.dispatcher …`).

The optional HoloOcean layer has extra requirements — see [Section 6](#6-optional-full-order-holoocean-validation).

---

## 3. Quick start (no simulation data needed)

The fastest way to confirm the install and exercise the controller and theory
is the module self-tests and the test suite. These are deterministic and run in
seconds.

```bash
# Controller + theory self-tests (each prints a short PASS report)
python -m mppi.mppi_controller     # single MPPI step, latency check
python -m mppi.cost                # Frenet quadratic cost identities
python -m theory.gumbel            # Gumbel 50%-crossing = ln(1/ln 2) ≈ 0.36651
python -m theory.mahalanobis       # coverage distance D²
python -m theory.delta_u_star      # closed-form δu*(κ)

# Reduced-order model self-tests
python -m sim_python.models.phi_auv          # AUV performance scalars
python -m sim_python.models.frenet           # Frenet projection identities
python -m sim_python.scenarios.controller_zoo

# Full test suite (geometric wall, coverage law, tracking bound, …)
python -m pytest sim_python/tests -q
```

A few sweep-scale assertions are marked `skip` in the unit suite because they
require the full Monte-Carlo runs of [Section 5](#5-reproducing-the-paper-results)
to reach statistical power; the message on each explains what reproduces it.

### Closed-loop smoke run + diagnostic figures

```bash
python -m sim_python.run_stage_00_smoke
# writes sim_python/results/stage_00_smoke/{trajectory.parquet, summary.json, …}

python -m sim_python.scripts.make_a1_figures     # trajectory / cost / latency figures
python -m sim_python.scripts.turn_radius_probe   # turn-radius cross-check vs R_min(u)
```

This runs one closed-loop episode (AUV + Frenet error dynamics + MPPI on a
straight path) and produces the diagnostic figures under
`sim_python/results/stage_00_smoke/figures/`.

---

## 4. How a run works

Every experiment is a **Monte-Carlo sweep** described by one YAML config. The
dispatcher reads the config, builds the parameter grid, runs the named scenario
on each grid point (in parallel), and writes a single result table:

```bash
python -m sim_python.mc.dispatcher \
    --config sim_python/configs/<experiment>.yaml \
    --out    results/<experiment>

# add --smoke N to run only the first N grid rows as a quick check
```

Output:

- `results/<experiment>/mc.parquet` — one row per (grid point × seed) with the
  per-episode metrics (failure flag, `sup|e_perp|`, latency percentiles, …).
- `results/<experiment>/summary.json` — run metadata (row counts, schema check).

The config's `scenario:` field selects which experiment module is run; the
`sampling:` block defines the grid; `parallel.n_jobs` sets the worker count.
The MPPI tuning is fixed for all sweeps by `sim_python/configs/nominal_anchor.yaml`
(calibrated once on the benign-tracking sweep, `stage_01_anchor.yaml`).

The quantities plotted in the paper are then extracted from `mc.parquet` with
the helpers in `sim_python/analysis/` (see the mapping below).

---

## 5. Reproducing the paper results

Each row below is one experiment: run the dispatcher on the listed config to
regenerate its result table, then read out the quantity with the listed analysis
module. Section numbers refer to the paper.

| Paper result | Section | Config(s) | Scenario | What it shows |
|---|---|---|---|---|
| Geometric feasibility wall (**C1**) | 3.1, 4.1 | `stage_02_C1_horizontal.yaml`, `stage_02_C1_vertical.yaml` | `c1_probe`, `c1_vertical_probe` | failure rate vs curvature crosses the closed-form C1 wall, shared by all controllers |
| Bandwidth (**C2**) | 3.2 | `stage_03_C2_bandwidth.yaml`, `stage_03_C2_non_accumulation.yaml` | `c2_bandwidth_probe`, `c2_non_accumulation_probe` | tracking degradation vs commanded-curvature bandwidth |
| Sampling-coverage exponential tail (**C3**) | 3.3, 4.2 | `stage_04_C3_coverage.yaml` | `c3_coverage` | `log p_cover` linear in ½D² with slope ≈ −1 |
| Crossing probability (**C3**) | 3.3, 4.2 | `stage_04_gumbel_sigmoid.yaml` | `gumbel_crossing` | Gumbel double-exponential `P_succ(Δ₃)`, 50%-cross at ≈0.367 |
| High-probability tracking (**Theorem 1**) | 3.4, 4.3 | `stage_06_theorem1.yaml` | `theorem1_finiteN` | realized failure rate stays under the finite-horizon bound |
| No accumulation | 3.5, 4.3 | `stage_07_N8.yaml` | `N8_spiral_probe` | cumulative error stays bounded over repeated maneuvers |
| Corridor fixed-point | 3.6 | `stage_08_D17.yaml` | `d17_iteration` | corridor map is a contraction (fitted rate r < 1) |
| Long-run boundary-crossing rate | 3.7, 4.4 | `stage_09_TG.yaml` | `long_run_renewal` | empirical `ρ_fail` converges to the renewal rate `1/E[Δs]` |
| Sim-to-real on full-order Fossen plant | 5 | `sim_holoocean/configs/stage_HC_grid.yaml` | `sim_to_real_grid` | failure rate & error vs curvature, reduced-order vs full-order |
| Trackability-oracle applications | 6 | `sim_holoocean/configs/stage_HC_grid.yaml` | `sim_to_real_grid` | constraint-aware planning, success vs curvature, corridor containment |

The `stage_05_R*` configs are higher-resolution re-runs of the C3 coverage and
Gumbel sweeps (more seeds / curvature levels) for the tight statistical gates;
the `stage_12_*` configs probe the C1/C3 boundary regimes. The
`stage_06_R*` configs continue the Theorem 1 sweep at additional horizons.

**Analysis helpers** (read a `mc.parquet`, return the paper quantity):

- `sim_python/analysis/epsilon_decomposition.py` — coverage / tracking-error decomposition (C3).
- `sim_python/analysis/no_accumulation.py` — cumulative-error ratios (no-accumulation).
- `sim_python/analysis/banach_fit.py` — contraction-rate fit for the corridor fixed-point.
- `sim_python/analysis/long_run_rate.py` — long-run boundary-crossing rate / renewal estimate.

Each analysis module has a `__main__` self-test (`python -m sim_python.analysis.<name>`)
that exercises its math on a synthetic input, so you can check it without a sweep.

> **Note on compute.** The full sweeps are sized for statistical power and can
> take from minutes to a few hours depending on `parallel.n_jobs` and your CPU.
> Use `--smoke N` for a quick functional check, or reduce `n_seeds_per_grid` /
> the grid `values` in the config for a faster, coarser reproduction.

---

## 6. Optional: full-order HoloOcean validation

The `sim_holoocean` package closes the sim-to-real loop (paper Sec. 5–6): the
**same** MPPI controller and internal model are run against HoloOcean's
full-order Fossen torpedo (the "truth" plant) instead of the reduced-order
model.

This layer is **not required** for the reduced-order results above. It has extra
prerequisites:

- the [HoloOcean](https://holoocean.byu.edu/) simulator (tested with **2.3.0**)
  and its **Ocean** world package,
- a **GPU** (the rendering/physics backend),

```bash
pip install holoocean==2.3.0
# then download the Ocean world package via the HoloOcean API, e.g.:
python -c "import holoocean; holoocean.install('Ocean')"

# probe that the engine + GPU are visible
python -m sim_holoocean.scripts.probe_remote

# run the sim-to-real grid (writes mc.parquet for the Fossen plant)
python -m sim_holoocean.mc.dispatcher \
    --config sim_holoocean/configs/stage_HC_grid.yaml \
    --out    results/ho_grid
```

The closed-loop HoloOcean scenarios raise a clear error if `holoocean` is not
installed. The pure-numpy analysis self-tests
(`python -m sim_holoocean.analysis.consistency`,
`python -m sim_holoocean.analysis.pitch_fit`) run without the engine.

---

## 7. Reproducibility notes

- **Determinism.** Every scenario constructs an explicit
  `numpy.random.Generator(PCG64(seed))`; there is no reliance on a global seed.
  The per-row seed is derived from `seed_master` and the row index, so a sweep is
  bit-reproducible for a fixed config and worker layout.
- **Fixed controller.** All sweeps share the single calibrated MPPI tuning in
  `nominal_anchor.yaml`; it is never re-tuned per scenario.
- **AUV parameters.** The reduced-order performance scalars in
  `sim_python/models/phi_auv.py` are fixed literals from a published torpedo-AUV
  baseline study (steady-state speed, minimum turning radius, rise time, etc.).

---

## 8. Citation

If you use this code, please cite the paper:

```bibtex
@article{yan_mppi_feasibility,
  title   = {When can a sampling-based predictive controller track a path?
             A sharp large-deviation feasibility threshold, with application
             to nonlinear underactuated vehicles},
  author  = {Yan, Zheping and Min, Xuyu and Chen, Tao and Chen, Hailun},
  note    = {College of Intelligent Systems Science and Engineering,
             Harbin Engineering University}
}
```

## 9. License

Released under the MIT License — see [LICENSE](LICENSE).
