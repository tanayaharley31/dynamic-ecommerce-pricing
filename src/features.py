"""Leakage-free pricing features for the Olist marketplace.

Every feature for a sale uses only information available *before* that sale.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CACHE = ROOT / "cache" / "features.parquet"


def load_sales(data_dir: Path = DATA) -> pd.DataFrame:
    items = pd.read_csv(data_dir / "olist_order_items_dataset.csv")
    orders = pd.read_csv(data_dir / "olist_orders_dataset.csv",
                         usecols=["order_id", "order_status", "order_purchase_timestamp"],
                         parse_dates=["order_purchase_timestamp"])
    products = pd.read_csv(data_dir / "olist_products_dataset.csv")
    names = pd.read_csv(data_dir / "product_category_name_translation.csv", encoding="utf-8-sig")
    products = products.merge(names, how="left", on="product_category_name")
    products["category"] = products["product_category_name_english"].fillna("unknown")
    products = products.drop(columns=["product_category_name", "product_category_name_english"])
    # Buying 3 units creates 3 identical rows. Keep one, otherwise a sale's own
    # price would leak into its "previous price" feature.
    items = items.drop_duplicates(["order_id", "product_id", "seller_id"])
    df = items.merge(orders, on="order_id").merge(products, on="product_id", how="left")
    df = df[~df["order_status"].isin(["canceled", "unavailable"])]
    df = df.rename(columns={"order_purchase_timestamp": "ts"})
    return df.sort_values(["ts", "order_id", "product_id"], ignore_index=True)


def _prior_window(df: pd.DataFrame, key: str, days: int, stat: str) -> pd.Series:
    """Trailing time-window statistic per group, excluding the current timestamp."""
    rolled = (df.set_index("ts").groupby(key)["price"]
              .rolling(f"{days}D", closed="left").agg(stat))
    order = df.groupby(key).indices
    positions = np.concatenate([order[k] for k in sorted(order)])
    return pd.Series(rolled.to_numpy(), index=positions).sort_index()


def build_features(sales: pd.DataFrame) -> pd.DataFrame:
    df = sales.reset_index(drop=True)
    f = pd.DataFrame(index=df.index)
    ts = df["ts"]

    # Temporal
    f["month"], f["day"], f["dow"], f["hour"] = (ts.dt.month, ts.dt.day, ts.dt.dayofweek, ts.dt.hour)
    f["weekend"] = (f["dow"] >= 5).astype(int)
    f["quarter"] = ts.dt.quarter
    f["trend_days"] = (ts - pd.Timestamp("2016-09-01")).dt.days
    f["black_friday"] = ((f["month"] == 11) & (f["day"] >= 20)).astype(int)
    f["pre_christmas"] = ((f["month"] == 12) & (f["day"] <= 25)).astype(int)

    # This product's own price history (any seller)
    prod = df.groupby("product_id")["price"]
    f["prod_last"], f["prod_last2"] = prod.shift(1), prod.shift(2)
    f["prod_n_prior"] = prod.cumcount()
    prior = prod.shift(1).groupby(df["product_id"])
    f["prod_mean"] = prior.expanding().mean().droplevel(0)
    f["prod_std"] = prior.expanding().std().droplevel(0)
    f["prod_min"], f["prod_max"] = prior.cummin(), prior.cummax()
    f["prod_roll3"] = prior.rolling(3, min_periods=1).mean().droplevel(0)
    f["prod_roll10"] = prior.rolling(10, min_periods=1).mean().droplevel(0)
    f["prod_days_since"] = (ts - df.groupby("product_id")["ts"].shift(1)).dt.total_seconds() / 86400
    f["prod_last_change"] = f["prod_last"] / f["prod_last2"] - 1

    # Same product, same seller vs. any seller
    pair = df.groupby(["product_id", "seller_id"])["price"]
    f["pair_last"], f["pair_n_prior"] = pair.shift(1), pair.cumcount()
    f["market_vs_seller"] = f["prod_last"] / f["pair_last"]

    # Competitive context: recent prices in the category
    f["cat_mean_30d"] = _prior_window(df, "category", 30, "mean")
    f["cat_median_30d"] = _prior_window(df, "category", 30, "median")
    f["cat_std_30d"] = _prior_window(df, "category", 30, "std")
    f["cat_sales_7d"] = _prior_window(df, "category", 7, "count")
    f["cat_sales_30d"] = _prior_window(df, "category", 30, "count")
    f["demand_ratio"] = f["cat_sales_7d"] / f["cat_sales_30d"]

    # Seller positioning
    sell = df.groupby("seller_id")["price"].shift(1).groupby(df["seller_id"])
    f["seller_mean"] = sell.expanding().mean().droplevel(0)
    f["seller_n_prior"] = df.groupby("seller_id").cumcount()
    f["prod_vs_cat"] = f["prod_last"] / f["cat_median_30d"]
    f["seller_vs_cat"] = f["seller_mean"] / f["cat_mean_30d"]

    # Product attributes
    f["weight_g"] = df["product_weight_g"]
    f["volume_cm3"] = df["product_length_cm"] * df["product_height_cm"] * df["product_width_cm"]
    f["density"] = f["weight_g"] / f["volume_cm3"]
    f["photos"] = df["product_photos_qty"]
    f["desc_len"] = df["product_description_lenght"]  # (sic) column name in the dataset
    f["name_len"] = df["product_name_lenght"]

    f = f.replace([np.inf, -np.inf], np.nan)
    # Reference price: best guess before modelling. The model learns a correction to it.
    reference = (f["pair_last"].fillna(f["prod_last"]).fillna(f["seller_mean"])
                 .fillna(f["cat_median_30d"]))
    f["reference_price"] = reference.fillna(df["price"].expanding().median().shift(1)).fillna(100.0)
    return f


def feature_table(use_cache: bool = True) -> pd.DataFrame:
    """Features plus ts, price and ids. Cached so that retraining skips this step."""
    if use_cache and CACHE.exists():
        return pd.read_parquet(CACHE)
    sales = load_sales()
    out = build_features(sales)
    out[["ts", "price", "product_id"]] = sales[["ts", "price", "product_id"]]
    CACHE.parent.mkdir(exist_ok=True)
    out.to_parquet(CACHE)
    return out
