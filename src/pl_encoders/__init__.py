"""pl-encoders: Scikit-learn compatible encoders using pure Polars expressions."""

from .base import BasePolarsEncoder
from .frequency import FrequencyEncoder
from .mean import MeanEncoder
from .moving_average import MovingAverageEncoder
from .onehot import OneHotEncoder
from .rare_label import RareLabelEncoder

__version__ = "0.1.0"
__all__ = [
    "BasePolarsEncoder",
    "FrequencyEncoder",
    "MeanEncoder",
    "MovingAverageEncoder",
    "OneHotEncoder",
    "RareLabelEncoder",
]
