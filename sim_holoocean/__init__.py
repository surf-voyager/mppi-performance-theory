"""sim_holoocean: full-order HoloOcean validation layer for the feasibility theory.

Package root. This layer closes the sim-to-real loop: the locked reduced-order
MPPI anchor (`sim_python/configs/nominal_anchor.yaml`) is run closed-loop,
headless, driving HoloOcean's Fossen full-order torpedo (the truth plant), and
the resulting trajectory parquet (`engine="ho"`) is fetched and schema-checked
locally against the single-simulation output contract (accompanying paper,
Sec. 5).

Truth plant     : Fossen full-order torpedo (HoloOcean 2.3.0 Ocean package).
MPPI internal   : reduced-order Nomoto model (imported from `sim_python.models`
                  plus the shared `mppi/*` package) — identical to the
                  reduced-order (Python) simulation; only the plant differs.
Execution       : the closed-loop scenarios require a working HoloOcean install
                  and a GPU. The pure-arithmetic `__main__` self-tests (no
                  holoocean import) run anywhere.

The shared `mppi/*` package and `sim_python.models` (reduced-order rollout model
plus Frenet geometry) are the only cross-package imports: they constitute the
plant-agnostic controller-internal model. The plant simulation modules of the
reduced-order (Python) simulation are deliberately NOT imported, so the two
layers stay isolated and share data only.
"""
