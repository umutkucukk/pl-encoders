## pl-encoders

**Scikit-learn compatible encoders using pure Polars expressions.**

`pl-encoders` provides a small collection of *stateful* categorical encoders that operate on
`polars.DataFrame` / `polars.Series` while exposing the familiar scikit-learn transformer API:
`fit`, `transform`, and `fit_transform`.

### What you get

- **Polars-native transforms**: implemented via Polars expressions + joins (no Pandas/NumPy conversion).
- **Stateful encoders**: `fit()` learns mappings/statistics; `transform()` applies them to new data.
- **Sklearn-style interface**: all encoders inherit from `BaseEstimator` / `TransformerMixin`.

### Encoders included

- **`OneHotEncoder`**: one-hot/dummy encoding (optionally `drop_first`).
- **`FrequencyEncoder`**: encodes categories by frequency ratio or raw count.
- **`RareLabelEncoder`**: replaces infrequent categories with a single label (default `"Rare"`).
- **`MeanEncoder`**: target mean encoding with smoothing.
- **`MovingAverageEncoder`**: moving-average / EWMA-style target encoding per category.

### Installation

Once published to PyPI:

```bash
pip install pl-encoders
```

For local development (editable install):

```bash
pip install -e ".[dev]"
```

If you use `uv`, the equivalent is:

```bash
uv pip install -e ".[dev]"
```

### Quick start

```python
import polars as pl
from pl_encoders import OneHotEncoder

X = pl.DataFrame(
    {
        "city": ["London", "Paris", "London", "Berlin"],
        "value": [1, 2, 3, 4],
    }
)

enc = OneHotEncoder(variables=["city"])
X_enc = enc.fit_transform(X)
print(X_enc)
```

### Target encoding (`MeanEncoder`)

```python
import polars as pl
from pl_encoders import MeanEncoder

X = pl.DataFrame({"city": ["London", "Paris", "London", "Berlin", "Paris"]})
y = pl.Series("target", [1, 0, 1, 0, 1])

enc = MeanEncoder(variables=["city"], target="target", smoothing=10.0)
X_enc = enc.fit_transform(X, y)
print(X_enc)
```

### Notes / behavior

- **Inputs**: encoders expect `polars.DataFrame` for `X` and (when required) a `polars.Series` for `y`.
- **Column handling**:
  - `RareLabelEncoder` keeps the original column name and replaces rare values.
  - Most other encoders **replace** the encoded column (e.g. `"city"`) with numeric output, or expand it
    into dummy columns (one-hot) and drop the original.
- **Unseen categories**:
  - `FrequencyEncoder`: unseen → `0`
  - `MeanEncoder` / `MovingAverageEncoder`: unseen → global mean learned at fit time
  - `OneHotEncoder`: unseen → all dummy columns `0`

### Development

```bash
ruff check .
mypy .
pytest
```

### Requirements

- Python 3.9+
- Polars 1.0.0+
- scikit-learn 1.2.0+