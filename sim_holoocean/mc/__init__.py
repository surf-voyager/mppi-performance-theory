"""Monte Carlo / dispatch framework for the full-order HoloOcean sweeps.

Modules
-------
- `schema`     — trajectory + summary parquet column schema + validators
                 (single-simulation output contract + `engine="ho"`).
- `dispatcher` — single-process, headless, sequential row driver + parquet writer
                 (no joblib: the HoloOcean env is not fork-safe).
"""
