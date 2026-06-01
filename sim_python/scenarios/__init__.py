"""Scenario package — closed-loop simulation entry points.

Each module exposes a `simulate_<name>(anchor_yaml_dict, phi_auv, seed) -> dict`
contract. Scenarios are pure functions: no global state, no I/O. The MC
dispatcher (`sim_python.mc.dispatcher`) calls them per grid row.

Scenarios in this package
-------------------------
- `benign_tracking`  (anchor sweep)  — straight + smooth S-curve.

Further scenarios:
- `c1_probe`         (C1 necessity probe; speed-aware r-cap wall).
- `c2_non_accumulation` (Δs vs s95).
- `c3_coverage`      (log p_cover smoke).
- `gumbel_crossing`  (corridor-crossing application).
- `homochiral_spiral` (no-accumulation adversarial input).
- `long_run_renewal` (long-run failure rate).
"""
