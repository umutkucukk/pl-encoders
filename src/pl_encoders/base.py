"""Base encoder class for scikit-learn compatible Polars encoders."""

from typing import Optional
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted
import polars as pl


class BasePolarsEncoder(BaseEstimator, TransformerMixin):
    """
    Base class for scikit-learn compatible encoders using Polars DataFrames.
    
    This class provides a foundation for implementing encoders that work with
    Polars DataFrames and follow scikit-learn's estimator/transformer interface.
    All subclasses must implement `_fit` and `_transform` methods.
    """

    def __init__(self) -> None:
        """
        Initialize the encoder.
        
        Scikit-learn requires __init__ to only assign parameters.
        No logic should happen here.
        """
        pass

    def _validate_input_columns(
        self, X: pl.DataFrame, required_columns: list[str]
    ) -> None:
        """
        Validate that the input DataFrame contains all required columns.
        
        Parameters
        ----------
        X : pl.DataFrame
            Input Polars DataFrame to validate.
        required_columns : list[str]
            List of column names that must be present in X.
            
        Raises
        ------
        ValueError
            If any required columns are missing from X.
        """
        missing_cols = set(required_columns) - set(X.columns)
        if missing_cols:
            raise ValueError(f"Missing columns: {list(missing_cols)}")

    def _left_join(
        self, left: pl.DataFrame, right: pl.DataFrame, *, on: str
    ) -> pl.DataFrame:
        """
        Left join that treats null keys as equal when supported.

        Polars renamed `join_nulls` -> `nulls_equal` in v1.24. This helper keeps
        compatibility across Polars versions while ensuring null categories can
        be joined to learned mappings.
        """
        try:
            return left.join(right, on=on, how="left", nulls_equal=True)
        except TypeError:
            # Older Polars
            return left.join(right, on=on, how="left", join_nulls=True)

    def fit(
        self, X: pl.DataFrame, y: Optional[pl.Series] = None
    ) -> "BasePolarsEncoder":
        """
        Fit the encoder to the training data.
        
        Parameters
        ----------
        X : pl.DataFrame
            Training data as a Polars DataFrame.
        y : Optional[pl.Series], default=None
            Target values. Some encoders may require this parameter.
            
        Returns
        -------
        self : BasePolarsEncoder
            Returns the instance itself.
        """
        self.feature_names_in_ = X.columns
        self._fit(X, y)
        # Scikit-learn convention: learned attributes use trailing underscore
        self.fitted_ = True
        return self

    def transform(self, X: pl.DataFrame) -> pl.DataFrame:
        """
        Transform the input DataFrame using the fitted encoder.
        
        Parameters
        ----------
        X : pl.DataFrame
            Input data to transform as a Polars DataFrame.
            
        Returns
        -------
        pl.DataFrame
            Transformed data as a Polars DataFrame.
            
        Raises
        ------
        NotFittedError
            If the encoder has not been fitted yet.
        """
        check_is_fitted(self, "fitted_")
        return self._transform(X)

    def fit_transform(
        self, X: pl.DataFrame, y: Optional[pl.Series] = None
    ) -> pl.DataFrame:
        """
        Fit the encoder and transform the input DataFrame.
        
        Parameters
        ----------
        X : pl.DataFrame
            Input data as a Polars DataFrame.
        y : Optional[pl.Series], default=None
            Target values. Some encoders may require this parameter.
            
        Returns
        -------
        pl.DataFrame
            Transformed data as a Polars DataFrame.
        """
        return self.fit(X, y).transform(X)

    def _fit(
        self, X: pl.DataFrame, y: Optional[pl.Series] = None
    ) -> "BasePolarsEncoder":
        """
        Internal fit method to be implemented by subclasses.
        
        Parameters
        ----------
        X : pl.DataFrame
            Training data as a Polars DataFrame.
        y : Optional[pl.Series], default=None
            Target values.
            
        Returns
        -------
        self : BasePolarsEncoder
            Returns the instance itself.
            
        Raises
        ------
        NotImplementedError
            Must be implemented by subclasses.
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} must implement _fit method"
        )

    def _transform(self, X: pl.DataFrame) -> pl.DataFrame:
        """
        Internal transform method to be implemented by subclasses.
        
        Parameters
        ----------
        X : pl.DataFrame
            Input data to transform as a Polars DataFrame.
            
        Returns
        -------
        pl.DataFrame
            Transformed data as a Polars DataFrame.
            
        Raises
        ------
        NotImplementedError
            Must be implemented by subclasses.
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} must implement _transform method"
        )