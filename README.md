# Dynamic E-Commerce Pricing Engine

Recommends prices for the [Olist Brazilian marketplace](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)
(101,953 sales) from 40 temporal, competitive, and product features. XGBoost is tuned with Optuna under
walk-forward validation, and each recommendation can be explained with a SHAP waterfall.

## Results (most recent 20% of sales, from 25 May 2018)

| Sales | Method | Within 5% of actual price | Within 10% | MAE (R$) |
|---|---|---|---|---|
| Products sold before (14,124) | XGBoost | 86.8% | 92.1% | 3.19 |
| | Last price | 87.2% | 92.0% | 2.96 |
| Same seller sold it before (13,652) | XGBoost | 88.6% | 93.2% | 2.76 |
| | Last price | 88.8% | 93.2% | 2.47 |
| First-ever sale (6,267) | XGBoost | 7.1% | 14.7% | 77.68 |
| | Seller or category average | 7.1% | 13.0% | 90.51 |
| All (20,391) | XGBoost | 62.3% | 68.3% | 26.09 |
| | Baseline | 62.6% | 67.7% | 29.87 |

- **For products with a price history, "charge the last price" is as good as the model.** Olist prices
  rarely move, so the high within-5% figure mostly reflects stability.
- **The model helps with new products**, cutting the average error by 14%.
- When a price did move by more than 1%, the model called the direction correctly 68% of the time.
- Caching engineered features cut a retraining run from 2.6 s to 1.2 s (54%, median of 5 runs, tuning excluded).

![Example explanation](results/waterfall_1.png)

## What changed from the course version

The first version ([notebook](notebooks/course_project_random_forest.ipynb)) reported R² = 0.98. Two of
its inputs were `price_difference_from_avg` and `price_difference_from_min`, which are computed from the
price being predicted, so the model could reconstruct the answer. This version uses only information
available before each sale, and `tests/test_features.py` checks that.

## Run it

Download the Kaggle dataset and put the CSV files in `data/`, then:

```bash
pip install -r requirements.txt
python -m pytest
python -m src.train --trials 10
```

## Credits

Began as a DATA 602 group project (University of Maryland, Fall 2025) by Tanaya Harley, Aditi Katale, and
Dhanraj Nandurkar. The notebook is the group's work.
