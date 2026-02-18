"""Frequency encoder: replace categories by frequency or count."""

from typing import Optional
import polars as pl
from .base import BasePolarsEncoder


class FrequencyEncoder(BasePolarsEncoder):
    """
    Replaces categories by their frequency (ratio of total rows) or raw count.
    Unseen categories at transform time are encoded as 0.
    """

    def __init__(self, variables: list[str], ratio: bool = True) -> None:
        self.variables = variables
        self.ratio = ratio

    def _fit(self, X: pl.DataFrame, y: Optional[pl.Series] = None) -> "FrequencyEncoder":
        self._validate_input_columns(X, self.variables)
        self.encoding_map_ = {}
        total_rows = len(X)

        for var in self.variables:
            agg_df = X.group_by(var).len()
            if self.ratio:
                agg_df = agg_df.with_columns((pl.col("len") / total_rows).alias("encoded_value"))
            else:
                agg_df = agg_df.rename({"len": "encoded_value"})

            self.encoding_map_[var] = agg_df.select([var, "encoded_value"])

        return self

    def _transform(self, X: pl.DataFrame) -> pl.DataFrame:
        result = X
        for var in self.variables:
            result = (
                self._left_join(result, self.encoding_map_[var], on=var)
                .with_columns(pl.col("encoded_value").fill_null(0))
                .drop(var)
                .rename({"encoded_value": var})
            )
        return result
