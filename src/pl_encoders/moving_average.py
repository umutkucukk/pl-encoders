"""Moving average (EWMA / rolling) target encoder."""

from typing import Literal, Optional
import polars as pl
from .base import BasePolarsEncoder


class MovingAverageEncoder(BasePolarsEncoder):
    """
    Target encoding using a weighted moving average per category.

    Weight scheme is chosen by the `decay` parameter:
    - "exponential": EWMA via Polars ewm_mean(half_life=...). Weights decay
      exponentially so that after `half_life` rows the weight is halved.
    - "linear": Simple moving average (uniform weights) over the last `window`
      rows within each category.

    At transform time, each category is encoded by the last moving-average
    value seen for that category during fit. Unseen categories get global_mean_.
    """

    def __init__(
        self,
        variables: list[str],
        target: str,
        decay: Literal["exponential", "linear"] = "exponential",
        half_life: int = 10,
        window: int = 10,
    ) -> None:
        self.variables = variables
        self.target = target
        self.decay = decay
        self.half_life = half_life
        self.window = window
        if self.decay not in ("exponential", "linear"):
            raise ValueError('decay must be "exponential" or "linear".')
        if self.half_life < 1:
            raise ValueError("Parameter 'half_life' must be >= 1.")
        if self.window < 1:
            raise ValueError("Parameter 'window' must be >= 1.")

    def _running_mean_expr(self, var: str) -> pl.Expr:
        """Return the running weighted-mean expression for the target over `var`."""
        base = pl.col(self.target)
        if self.decay == "exponential":
            return base.ewm_mean(half_life=self.half_life).over(var)
        else:
            return base.rolling_mean(window_size=self.window).over(var)

    def _fit(self, X: pl.DataFrame, y: Optional[pl.Series] = None) -> "MovingAverageEncoder":
        if y is None:
            raise ValueError("MovingAverageEncoder requires a target series 'y'.")
        self._validate_input_columns(X, self.variables)
        df = X.with_columns(y.alias(self.target))
        global_mean_result = y.mean()
        if global_mean_result is None:
            raise ValueError(
                "Cannot compute global mean: target series contains only null values."
            )
        self.global_mean_ = global_mean_result
        self.encoding_map_ = {}

        for var in self.variables:
            last_values = (
                df.with_columns(self._running_mean_expr(var).alias("encoded_value"))
                .group_by(var)
                .agg(pl.col("encoded_value").last())
            )
            self.encoding_map_[var] = last_values
        return self

    def _transform(self, X: pl.DataFrame) -> pl.DataFrame:
        self._validate_input_columns(X, self.variables)
        result = X
        for var in self.variables:
            result = (
                self._left_join(result, self.encoding_map_[var], on=var)
                .with_columns(pl.col("encoded_value").fill_null(self.global_mean_))
                .drop(var)
                .rename({"encoded_value": var})
            )
        return result

    def fit_transform(self, X: pl.DataFrame, y: Optional[pl.Series] = None) -> pl.DataFrame:
        if y is None:
            raise ValueError("MovingAverageEncoder requires a target series 'y'.")
        self.fit(X, y)
        work = X.with_columns(y.alias(self.target))
        result = work
        for var in self.variables:
            result = result.with_columns(
                self._running_mean_expr(var)
                .shift(1)
                .over(var)
                .fill_null(self.global_mean_)
                .alias(var)
            )
        return result.drop(self.target)
