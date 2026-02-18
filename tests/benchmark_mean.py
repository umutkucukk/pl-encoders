"""Benchmark MeanEncoder: scikit-learn TargetEncoder vs pl-encoders (Polars).

Run from project root: uv run python tests/benchmark_mean.py
Optional: pip install pandas to include the scikit-learn comparison.
"""

import time

import numpy as np
import polars as pl

from pl_encoders import MeanEncoder

# Optional: scikit-learn comparison (requires pandas)
try:
    import pandas as pd
    from sklearn.preprocessing import TargetEncoder

    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

# --- Setup ---
N_ROWS = 100_000
N_CATS = 5_000
SMOOTHING = 10.0

print(f"Generating {N_ROWS:,} rows, {N_CATS:,} categories...")
rng = np.random.default_rng(42)
categories = [f"cat_{i}" for i in range(N_CATS)]
feature_col = rng.choice(categories, size=N_ROWS)
target_col = rng.integers(0, 2, size=N_ROWS).astype(np.float64)

X_pl = pl.DataFrame({"feature": feature_col})
y_pl = pl.Series("target", target_col)

results = {}

# --- 1. Scikit-learn TargetEncoder (if pandas available) ---
if HAS_SKLEARN:
    print("\nRunning scikit-learn TargetEncoder...")
    X_pd = pd.DataFrame({"feature": feature_col})
    y_pd = pd.Series(target_col, name="target")
    sk_encoder = TargetEncoder(smooth=SMOOTHING)

    start = time.perf_counter()
    sk_encoder.fit(X_pd, y_pd)
    sk_out = sk_encoder.transform(X_pd)
    sk_time = time.perf_counter() - start
    print(f"  Fit+transform: {sk_time:.4f}s")
    results["sklearn"] = sk_out.flatten()

else:
    sk_time = None
    print("\nSkipping scikit-learn (install pandas for comparison).")

# --- 2. pl-encoders MeanEncoder ---
print("\nRunning pl-encoders MeanEncoder (Polars)...")
pl_encoder = MeanEncoder(variables=["feature"], target="target", smoothing=SMOOTHING)

start = time.perf_counter()
pl_encoder.fit(X_pl, y_pl)
pl_out = pl_encoder.transform(X_pl)
pl_time = time.perf_counter() - start
print(f"  Fit+transform: {pl_time:.4f}s")
results["pl_encoders"] = pl_out.to_numpy().flatten()

# --- Summary ---
print("\n" + "=" * 40)
if sk_time is not None:
    print(f"  pl-encoders vs sklearn: {sk_time / pl_time:.2f}x")

    diff = np.abs(results["sklearn"] - results["pl_encoders"])
    is_match = np.allclose(results["sklearn"], results["pl_encoders"], atol=1e-5)
    print("\nComparison results:")
    print(f"Exact Match (atol=1e-5): {is_match}")
else:
    print(f"  pl-encoders fit+transform: {pl_time:.4f}s")
print("=" * 40)
