"""Monte Carlo framework for the parameter sweeps.

Modules
-------
- `schema`       — parquet column schema + validator.
- `sampler_lhs`  — grid / LHS sampling over `(λ, Σ_scale, K, H)` × seeds.
- `dispatcher`   — joblib parallel driver, parquet writer.

The dispatcher is responsible for passing an explicit
`np.random.Generator(np.random.PCG64(seed))` to each scenario call; seeds
are deterministic and never reused.
"""
