"""Full-order HoloOcean analysis helpers (pure-numpy, no holoocean).

Post-processing for the open-loop plant-characterization probes. These modules
import ONLY numpy/pandas — never holoocean — so they run locally as well as on
the GPU host after fetch-back.

See `sim_holoocean/analysis/pitch_fit.py` for the pitch-transient fit.
"""
