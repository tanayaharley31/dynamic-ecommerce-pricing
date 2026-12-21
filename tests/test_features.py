import numpy as np
import pandas as pd
import pytest

from src.features import build_features
from src.train import evaluate


def sales(prices, products=None, categories=None):
    n = len(prices)
    return pd.DataFrame({
        "ts": pd.date_range("2018-01-01", periods=n, freq="D"), "price": prices,
        "product_id": products or ["p"] * n, "seller_id": ["s"] * n,
        "category": categories or ["c"] * n, "product_weight_g": 100.0,
        "product_length_cm": 10.0, "product_height_cm": 10.0, "product_width_cm": 10.0,
        "product_photos_qty": 1, "product_description_lenght": 50, "product_name_lenght": 10})


def test_history_uses_past_only():
    f = build_features(sales([10.0, 20.0, 40.0]))
    assert np.isnan(f["prod_last"][0])
    assert f["prod_last"].tolist()[1:] == [10, 20]
    assert f["prod_mean"].tolist()[1:] == [10, 15]
    assert f["reference_price"].tolist()[1:] == [10, 20]


def test_no_feature_depends_on_current_price():
    base = sales([10.0, 20.0, 40.0, 30.0], products=list("abab"), categories=list("xyxy"))
    changed = base.copy()
    changed.loc[3, "price"] = 9999.0  # last sale: nothing earlier or concurrent may move
    pd.testing.assert_frame_equal(build_features(base), build_features(changed))


def test_category_window_is_aligned_with_rows():
    f = build_features(sales([10.0, 100.0, 20.0, 200.0], products=list("abcd"),
                             categories=["z", "a", "z", "a"]))
    assert f["cat_mean_30d"].tolist()[2:] == [10, 100]


def test_evaluate():
    m = evaluate([100, 100, 100], [104, 120, 100], [100, 90, 100])
    assert m["within_5pct"] == pytest.approx(2 / 3)
    assert m["n_price_moves"] == 1 and m["direction_accuracy_on_moves"] == 1.0
