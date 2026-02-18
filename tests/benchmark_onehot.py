"""Benchmark OneHotEncoder: pl-encoders vs scikit-learn.

Run from project root:

  uv run python tests/benchmark_onehot.py

This compares:
- pl_encoders.OneHotEncoder (Polars, drop_first=False)
- sklearn.preprocessing.OneHotEncoder (NumPy, handle_unknown='ignore')

It reports fit+transform time for each and checks numerical similarity of outputs.
"""

import time

import numpy as np
import polars as pl
from sklearn.preprocessing import OneHotEncoder as SKOneHotEncoder

from pl_encoders import OneHotEncoder as PLOneHotEncoder


# --- Setup ---
N_ROWS = 100_000
N_CATS = 5_000

print(f"Generating {N_ROWS:,} rows, {N_CATS:,} categories...")
rng = np.random.default_rng(42)
categories = [f"cat_{i}" for i in range(N_CATS)]
feature_col = rng.choice(categories, size=N_ROWS)

X_pl = pl.DataFrame({"feature": feature_col})

results = {}


# --- 1. scikit-learn OneHotEncoder ---
print("\nRunning scikit-learn OneHotEncoder...")
X_np = feature_col.reshape(-1, 1)

sk_encoder = SKOneHotEncoder(handle_unknown="ignore", sparse_output=False)

start = time.perf_counter()
sk_out = sk_encoder.fit_transform(X_np)  # shape: (N_ROWS, n_categories)
sk_time = time.perf_counter() - start
print(f"  Fit+transform: {sk_time:.4f}s")

# Column names like feature_cat_x, to align with Polars naming
sk_categories = sk_encoder.categories_[0]
sk_col_names = [f"feature_{c}" for c in sk_categories]
results["sklearn"] = (sk_out, sk_col_names)


# --- 2. pl-encoders OneHotEncoder ---
print("\nRunning pl-encoders OneHotEncoder (Polars)...")
pl_encoder = PLOneHotEncoder(variables=["feature"], drop_first=False)

start = time.perf_counter()
X_pl_enc = pl_encoder.fit_transform(X_pl)
pl_time = time.perf_counter() - start
print(f"  Fit+transform: {pl_time:.4f}s")

# Extract only dummy columns and align column order with sklearn
pl_dummy_cols = [c for c in X_pl_enc.columns if c.startswith("feature_")]
pl_dummy_cols_sorted = sorted(pl_dummy_cols)
pl_arr = X_pl_enc.select(pl_dummy_cols_sorted).to_numpy()

results["pl_encoders"] = (pl_arr, pl_dummy_cols_sorted)


# --- Summary & similarity ---
print("\n" + "=" * 50)
ratio = sk_time / pl_time
if ratio >= 1:
    print(f"  pl-encoders vs sklearn: {ratio:.2f}x faster")
else:
    print(f"  sklearn vs pl-encoders: {1/ratio:.2f}x faster")

sk_arr, sk_cols = results["sklearn"]
pl_arr, pl_cols = results["pl_encoders"]

print("\nOutput comparison:")

if sk_arr.shape != pl_arr.shape:
    print(f"  Shape mismatch: sklearn {sk_arr.shape}, pl-encoders {pl_arr.shape}")
else:
    # Reorder pl columns to match sklearn column order
    col_index_map = {name: i for i, name in enumerate(pl_cols)}
    try:
        pl_reordered = pl_arr[:, [col_index_map[name] for name in sk_cols]]
        match = np.allclose(sk_arr, pl_reordered, rtol=1e-9, atol=1e-9)
        print(f"  Exact match (allclose rtol=1e-9): {match}")
        if not match:
            diff = np.abs(sk_arr - pl_reordered)
            print(f"  Max |sk - pl|: {np.nanmax(diff):.6e}")
    except KeyError as e:
        print(f"  Column alignment failed, missing column in pl-encoders: {e}")

print("=" * 50)

