import polars as pl
import pytest

from pl_encoders import (
    OneHotEncoder,
    FrequencyEncoder,
    RareLabelEncoder,
    MeanEncoder,
    MovingAverageEncoder,
)


def test_one_hot_encoder_basic():
    X = pl.DataFrame(
        {
            "city": ["London", "Paris", "London", "Berlin"],
            "value": [1, 2, 3, 4],
        }
    )

    enc = OneHotEncoder(variables=["city"], drop_first=False)
    X_enc = enc.fit_transform(X)

    assert "city" not in X_enc.columns
    expected_dummy_cols = {"city_Berlin", "city_London", "city_Paris"}
    assert expected_dummy_cols.issubset(set(X_enc.columns))
    first_row = X_enc.row(0, named=True)
    assert first_row["city_London"] == 1
    assert first_row["city_Paris"] == 0
    assert first_row["city_Berlin"] == 0


def test_frequency_encoder_ratio_and_unseen():
    X = pl.DataFrame({"city": ["A", "A", "A", "B", "B", "C"]})
    enc = FrequencyEncoder(variables=["city"], ratio=True)
    X_enc = enc.fit_transform(X)
    encoded_values = X_enc["city"].to_list()
    assert encoded_values[0] == pytest.approx(0.5)
    X_new = pl.DataFrame({"city": ["D"]})
    X_new_enc = enc.transform(X_new)
    assert X_new_enc["city"][0] == 0


def test_frequency_encoder_count_mode():
    X = pl.DataFrame({"city": ["A", "A", "B", "B", "B"]})
    enc = FrequencyEncoder(variables=["city"], ratio=False)
    X_enc = enc.fit_transform(X)
    counts = X_enc["city"].to_list()
    assert counts.count(2) == 2
    assert counts.count(3) == 3


def test_rare_label_encoder_groups_infrequent():
    X = pl.DataFrame({"city": ["A", "A", "A", "B", "B", "C"]})
    enc = RareLabelEncoder(variables=["city"], tol=0.3, replace_with="Rare")
    X_enc = enc.fit_transform(X)
    assert set(X_enc["city"].to_list()) == {"A", "B", "Rare"}
    assert X_enc["city"].to_list().count("Rare") == 1


def test_mean_encoder_with_smoothing_and_unseen():
    X = pl.DataFrame({"city": ["A", "A", "B", "B"]})
    y = pl.Series("target", [0, 0, 1, 1])
    enc = MeanEncoder(variables=["city"], target="target", smoothing=1.0)
    X_enc = enc.fit_transform(X, y)
    values = X_enc["city"].to_list()
    assert values[0] == pytest.approx(0.5 / 3)
    assert values[2] == pytest.approx(2.5 / 3)
    X_new = pl.DataFrame({"city": ["C"]})
    X_new_enc = enc.transform(X_new)
    assert X_new_enc["city"][0] == pytest.approx(0.5)


def test_moving_average_encoder_linear_window_and_fit_transform():
    X = pl.DataFrame({"city": ["A", "A", "A", "A"]})
    y = pl.Series("target", [1.0, 3.0, 5.0, 7.0])
    enc = MovingAverageEncoder(
        variables=["city"], target="target", decay="linear", window=2,
    )
    X_enc = enc.fit_transform(X, y)
    values = X_enc["city"].to_list()
    assert values == pytest.approx([4.0, 4.0, 2.0, 4.0])


def test_one_hot_encoder_with_nulls():
    X = pl.DataFrame({"city": ["London", None, "Paris", "London", None], "value": [1, 2, 3, 4, 5]})
    enc = OneHotEncoder(variables=["city"], drop_first=False)
    X_enc = enc.fit_transform(X)
    assert "city" not in X_enc.columns
    null_cols = [c for c in X_enc.columns if "city" in c]
    assert len(null_cols) >= 3
    X_new = pl.DataFrame({"city": [None, "London"]})
    X_new_enc = enc.transform(X_new)
    assert "city" not in X_new_enc.columns


def test_one_hot_encoder_with_zero_values():
    X = pl.DataFrame({"category": ["0", "1", "0", "2"], "value": [1, 2, 3, 4]})
    enc = OneHotEncoder(variables=["category"], drop_first=False)
    X_enc = enc.fit_transform(X)
    assert "category" not in X_enc.columns
    assert "category_0" in X_enc.columns or "category__0" in X_enc.columns


def test_frequency_encoder_with_nulls():
    X = pl.DataFrame({"city": ["A", "A", None, "B", None, "B"]})
    enc = FrequencyEncoder(variables=["city"], ratio=True)
    X_enc = enc.fit_transform(X)
    assert "city" in X_enc.columns
    assert X_enc["city"].null_count() == 0
    X_new = pl.DataFrame({"city": [None, "C"]})
    X_new_enc = enc.transform(X_new)
    assert X_new_enc["city"].null_count() == 0


def test_frequency_encoder_with_all_nulls():
    X = pl.DataFrame({"city": [None, None, None]})
    enc = FrequencyEncoder(variables=["city"], ratio=True)
    X_enc = enc.fit_transform(X)
    assert X_enc["city"].null_count() == 0
    assert all(v == pytest.approx(1.0) for v in X_enc["city"].to_list())


def test_rare_label_encoder_with_nulls():
    X = pl.DataFrame({"city": ["A"] * 6 + ["B"] * 2 + [None] * 2})
    enc = RareLabelEncoder(variables=["city"], tol=0.3, replace_with="Rare")
    X_enc = enc.fit_transform(X)
    assert X_enc["city"].null_count() == 0
    assert set(X_enc["city"].to_list()) == {"A", "Rare"}


def test_rare_label_encoder_with_all_nulls():
    X = pl.DataFrame({"city": [None, None, None]})
    enc = RareLabelEncoder(variables=["city"], tol=0.9, replace_with="Rare")
    X_enc = enc.fit_transform(X)
    assert X_enc["city"].null_count() == 3
    assert X_enc["city"].to_list() == [None, None, None]


def test_rare_label_encoder_null_handling_frequent():
    X = pl.DataFrame({"city": [None, None, None, "A", "B"]})
    enc = RareLabelEncoder(variables=["city"], tol=0.4, replace_with="Rare")
    X_enc = enc.fit_transform(X)
    assert X_enc["city"].null_count() == 3
    assert X_enc["city"].to_list().count("Rare") == 2


def test_mean_encoder_with_nulls_in_X():
    X = pl.DataFrame({"city": ["A", "A", None, "B", None]})
    y = pl.Series("target", [1, 0, 1, 1, 0])
    enc = MeanEncoder(variables=["city"], target="target", smoothing=1.0)
    X_enc = enc.fit_transform(X, y)
    assert X_enc["city"].null_count() == 0
    assert all(isinstance(v, (int, float)) for v in X_enc["city"].to_list())


def test_mean_encoder_with_nulls_in_y():
    X = pl.DataFrame({"city": ["A", "A", "B", "B"]})
    y = pl.Series("target", [1.0, None, 1.0, 0.0])
    enc = MeanEncoder(variables=["city"], target="target", smoothing=1.0)
    X_enc = enc.fit_transform(X, y)
    assert X_enc["city"].null_count() == 0


def test_mean_encoder_with_all_nulls_in_y():
    X = pl.DataFrame({"city": ["A", "B"]})
    y = pl.Series("target", [None, None])
    enc = MeanEncoder(variables=["city"], target="target", smoothing=1.0)
    with pytest.raises(ValueError, match="Cannot compute global mean"):
        enc.fit_transform(X, y)


def test_mean_encoder_with_zero_target_values():
    X = pl.DataFrame({"city": ["A", "A", "B", "B"]})
    y = pl.Series("target", [0, 0, 0, 0])
    enc = MeanEncoder(variables=["city"], target="target", smoothing=1.0)
    X_enc = enc.fit_transform(X, y)
    assert X_enc["city"].null_count() == 0
    assert all(abs(v) < 0.1 for v in X_enc["city"].to_list())


def test_moving_average_encoder_with_nulls_in_X():
    X = pl.DataFrame({"city": ["A", "A", None, "B"]})
    y = pl.Series("target", [1.0, 2.0, 3.0, 4.0])
    enc = MovingAverageEncoder(variables=["city"], target="target", decay="linear", window=2)
    X_enc = enc.fit_transform(X, y)
    assert X_enc["city"].null_count() == 0


def test_moving_average_encoder_with_nulls_in_y():
    X = pl.DataFrame({"city": ["A", "A", "A"]})
    y = pl.Series("target", [1.0, None, 3.0])
    enc = MovingAverageEncoder(variables=["city"], target="target", decay="linear", window=2)
    X_enc = enc.fit_transform(X, y)
    assert X_enc["city"].null_count() == 0


def test_moving_average_encoder_with_zero_target():
    X = pl.DataFrame({"city": ["A", "A", "A"]})
    y = pl.Series("target", [0.0, 0.0, 0.0])
    enc = MovingAverageEncoder(variables=["city"], target="target", decay="linear", window=2)
    X_enc = enc.fit_transform(X, y)
    assert X_enc["city"].null_count() == 0
    assert all(abs(v) < 0.1 for v in X_enc["city"].to_list())


def test_moving_average_encoder_with_all_nulls_in_y():
    X = pl.DataFrame({"city": ["A", "B"]})
    y = pl.Series("target", [None, None])
    enc = MovingAverageEncoder(variables=["city"], target="target", decay="linear", window=2)
    with pytest.raises(ValueError, match="Cannot compute global mean"):
        enc.fit_transform(X, y)


def test_empty_dataframe():
    X = pl.DataFrame({"city": []})
    enc = OneHotEncoder(variables=["city"])
    X_enc = enc.fit_transform(X)
    assert len(X_enc) == 0
    assert "city" not in X_enc.columns
    enc = FrequencyEncoder(variables=["city"])
    X_enc = enc.fit_transform(X)
    assert len(X_enc) == 0
    assert "city" in X_enc.columns
    enc = RareLabelEncoder(variables=["city"])
    X_enc = enc.fit_transform(X)
    assert len(X_enc) == 0


def test_single_row_dataframe():
    X = pl.DataFrame({"city": ["A"]})
    enc = OneHotEncoder(variables=["city"])
    X_enc = enc.fit_transform(X)
    assert len(X_enc) == 1
    enc = FrequencyEncoder(variables=["city"], ratio=True)
    X_enc = enc.fit_transform(X)
    assert X_enc["city"][0] == pytest.approx(1.0)
    enc = RareLabelEncoder(variables=["city"], tol=0.5)
    X_enc = enc.fit_transform(X)
    assert X_enc["city"][0] == "A"


def test_missing_column_error():
    X = pl.DataFrame({"other_col": [1, 2, 3]})
    enc = OneHotEncoder(variables=["city"])
    with pytest.raises(ValueError, match="Missing columns"):
        enc.fit_transform(X)


def test_target_encoders_with_missing_y():
    X = pl.DataFrame({"city": ["A", "B"]})
    enc = MeanEncoder(variables=["city"], target="target")
    with pytest.raises(ValueError, match="requires a target series"):
        enc.fit_transform(X, y=None)
    enc = MovingAverageEncoder(variables=["city"], target="target")
    with pytest.raises(ValueError, match="requires a target series"):
        enc.fit_transform(X, y=None)


def test_target_encoders_with_mismatched_length():
    X = pl.DataFrame({"city": ["A", "B", "C"]})
    y = pl.Series("target", [1, 0])
    enc = MeanEncoder(variables=["city"], target="target")
    with pytest.raises((ValueError, pl.exceptions.ShapeError)):
        enc.fit_transform(X, y)
