"""Mean (target) encoder with smoothing."""

from typing import Optional
import polars as pl
from .base import BasePolarsEncoder


class MeanEncoder(BasePolarsEncoder):
    def __init__(self, variables: list[str], target: str, smoothing: float = 10.0) -> None:
        self.variables = variables
        self.target = target
        self.smoothing = smoothing

    def _fit(
        self, X: pl.DataFrame, y: Optional[pl.Series] = None
    ) -> "MeanEncoder":
        if y is None:
            raise ValueError("MeanEncoder requires a target series 'y' for fitting.")
        if self.smoothing < 0:
            raise ValueError("Smoothing factor must be a non-negative value.")

        self._validate_input_columns(X, self.variables)

        df = X.with_columns(y.alias(self.target))
        global_mean_result = df.select(pl.col(self.target).mean()).item()
        if global_mean_result is None:
            raise ValueError(
                "Cannot compute global mean: target series contains only null values."
            )
        self.global_mean_ = global_mean_result
        self.encoding_map_ = {}

        for var in self.variables:
            agg_df = (
                df.group_by(var)
                .agg([
                    pl.col(self.target).mean().alias("category_mean"),
                    pl.len().alias("count"),
                ])
                .with_columns(
                    (
                        (pl.col("count") * pl.col("category_mean") + self.smoothing * self.global_mean_)
                        / (pl.col("count") + self.smoothing)
                    ).alias("encoded_value")
                )
                .select([var, "encoded_value"])
            )
            self.encoding_map_[var] = agg_df

        return self

    def _transform(self, X: pl.DataFrame) -> pl.DataFrame:
        self._validate_input_columns(X, self.variables)

        result = X
        for var in self.variables:
            mapping = self.encoding_map_[var]
            result = (
                self._left_join(result, mapping, on=var)
                .with_columns(pl.col("encoded_value").fill_null(self.global_mean_))
                .drop(var)
                .rename({"encoded_value": var})
            )
        return result
