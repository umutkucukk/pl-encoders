"""Rare label encoder: group infrequent categories into a single label."""

from typing import Optional
import polars as pl
from .base import BasePolarsEncoder


class RareLabelEncoder(BasePolarsEncoder):
    """
    Groups infrequent categories into a single label (e.g. 'Rare').
    Categories with count >= tol * n_samples are kept; others are replaced.
    """

    def __init__(self, variables: list[str], tol: float = 0.05, replace_with: str = "Rare") -> None:
        self.variables = variables
        self.tol = tol
        self.replace_with = replace_with
        if not 0 <= self.tol <= 1:
            raise ValueError("Parameter 'tol' must be in [0, 1].")

    def _fit(self, X: pl.DataFrame, y: Optional[pl.Series] = None) -> "RareLabelEncoder":
        self._validate_input_columns(X, self.variables)
        self.frequent_labels_ = {}
        threshold = self.tol * len(X)

        for var in self.variables:
            frequent_df = (
                X.group_by(var)
                .len()
                .filter(pl.col("len") >= threshold)
                .select(var)
            )
            self.frequent_labels_[var] = frequent_df[var].to_list()

        return self

    def _transform(self, X: pl.DataFrame) -> pl.DataFrame:
        result = X
        for var in self.variables:
            # Handle nulls explicitly since is_in() doesn't match nulls in Polars
            # Check if None is in frequent_labels (nulls are treated as a category)
            null_is_frequent = None in self.frequent_labels_[var]
            
            result = result.with_columns(
                pl.when(pl.col(var).is_null())
                .then(
                    # If null is frequent, keep it; otherwise replace
                    pl.when(pl.lit(null_is_frequent))
                    .then(pl.col(var))
                    .otherwise(pl.lit(self.replace_with))
                )
                .when(pl.col(var).is_in(self.frequent_labels_[var]))
                .then(pl.col(var))
                .otherwise(pl.lit(self.replace_with))
                .alias(var)
            )
        return result
