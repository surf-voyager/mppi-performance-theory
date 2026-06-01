"""Full-order HoloOcean closed-loop scenarios (accompanying paper, Sec. 5).

Modules
-------
- `mppi_ho_bringup` — the locked reduced-order MPPI anchor driving the
                      HoloOcean Fossen full-order torpedo (truth plant) along a
                      benign low-κ path. The only module importing `holoocean`.

The MPPI controller (`mppi/*`) and its internal reduced-order rollout model +
Frenet geometry (`sim_python.models`) are imported unchanged, so the controller
is identical to the reduced-order (Python) simulation — only the plant differs.
The full-order plant is HoloOcean Fossen, reached via the env, never via the
MPPI rollout. The reduced-order benign-tracking scenario provides the structural
pattern but is not imported here.
"""
