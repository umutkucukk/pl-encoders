"""One-hot (dummy) encoder."""

from typing import Optional
import polars as pl
from .base import BasePolarsEncoder


class OneHotEncoder(BasePolarsEncoder):
    def __init__(self, variables: list[str], drop_first: bool = False) -> None:
        self.variables = variables
        self.drop_first = drop_first

    def _fit(
        self, X: pl.DataFrame, y: Optional[pl.Series] = None
    ) -> "OneHotEncoder":
        self._validate_input_columns(X, self.variables)
        self.encoding_map_ = {}

        for var in self.variables:
            unique_values = X.select(var).unique().sort(var)
            dummy_map = unique_values.to_dummies(columns=[var], drop_first=self.drop_first)
            self.encoding_map_[var] = pl.concat([unique_values, dummy_map], how="horizontal")

        return self

    def _transform(self, X: pl.DataFrame) -> pl.DataFrame:
        self._validate_input_columns(X, self.variables)

        result = X
        for var in self.variables:
            mapping = self.encoding_map_[var]
            new_cols = [c for c in mapping.columns if c != var]

            result = (
                self._left_join(result, mapping, on=var)
                .drop(var)
                .with_columns(pl.col(new_cols).fill_null(0))
            )
        return result
