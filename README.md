# decision-focused-inventory-forecasting
Does better demand forecasting lead to better inventory and pricing decisions? ML forecasting + optimization.


# Decision-Focused Inventory Forecasting

**Research question:** Does a more accurate demand forecast lead to better inventory decisions, and can quantile forecasts that match the decision (instead of average forecasts) improve profit under uncertainty?

This project combines machine learning (LightGBM demand forecasting) with a classic operations model (the newsvendor problem) on real retail transaction data.

## Key result

![Policy comparison across 4 rolling test windows](policy_comparison.png)

Average profit as a percentage of the perfect-information ("oracle") profit, across 4 rolling test windows:

| Policy | cost ratio 0.05 | 0.10 | 0.20 | 0.30 | 0.50 |
|---|---|---|---|---|---|
| Naive (last week) | 56.4 | 53.7 | 47.5 | 39.5 | 13.7 |
| Moving average (4 weeks) | 62.3 | 60.0 | 54.5 | 47.4 | 24.7 |
| LightGBM median forecast | 55.1 | 54.1 | 51.7 | 48.5 | 38.5 |
| Empirical quantile (last 5 weeks) | 74.3 | 66.9 | 56.0 | 47.9 | 34.2 |
| **LightGBM quantile forecast** | **81.1** | **72.9** | **61.6** | **52.7** | **38.5** |

Main findings:
- The LightGBM quantile policy was the best (or tied for best) in all 4 time windows at every cost ratio. At a 0.5 cost ratio it is the same model as the median policy, so that column is a tie by construction.
- **Accuracy is not the same as decision quality.** The LightGBM median model has good point accuracy, but at a 0.05 cost ratio it earns only 55.1% of oracle profit. The same model family trained for the 95% quantile earns 81.1%.
- The quantile models are well calibrated: the 90% model covered demand 90.4% of the time (95% model: 94.8%), compared with 78.9% and 80.6% for the simple empirical-percentile baseline.
- Training objective matters for forecast accuracy: on one test split, LightGBM trained with absolute error reached a WAPE of 0.610, versus 0.743 with squared error and 0.699 for the best simple rule.

## Method

1. **Data:** UCI Online Retail II (about 1.07M transactions, Dec 2009 to Dec 2011), cleaned (returns, non-product codes, zero prices removed) and aggregated to weekly demand per product. Products with fewer than 60 selling weeks are excluded (1,390 products kept).
2. **Features:** lagged sales (1, 2, 3, 4, 8 weeks), rolling means (4, 8 weeks), average weekly price, week of year, month.
3. **Forecasts:** LightGBM models trained for the median and for the 70/80/90/95% quantiles, compared with naive, moving-average and empirical-quantile baselines.
4. **Decisions:** newsvendor ordering. Selling price is the product's weekly price, unit cost is a fixed fraction of price (the "cost ratio"), unsold stock has no value and unmet demand is lost. The target quantile for each cost ratio is 1 minus the cost ratio.
5. **Evaluation:** rolling backtest with 4 test windows (13 weeks each, starting Jan, Apr, Jul and Oct 2011). Models are retrained on data before each window. Profit is reported as a percentage of the perfect-information profit.

## Limitations

- The dataset has no cost data, so the cost ratios are assumptions.
- The data is from 2009 to 2011 and one UK online retailer, so the numbers should not be read as describing today's market. The goal is to study the method, and the code can be pointed at newer data.
- The test span is about one year, and later windows reuse earlier data for training, so this is a rolling backtest and not independent experiments.
- The model has no holding costs, no lead times, no order-size constraints, and prices are treated as given.

## Planned next steps

- Joint pricing and inventory decisions (price-demand response).
- Robustness checks under stronger demand shifts.
- Extension to causal/uplift modeling for promotions.

## Reproduce

1. Open the notebook `01_data_exploration.ipynb` in Google Colab.
2. Download the dataset in the notebook with:
   `wget "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"`
3. Run the cells in order. A free Colab runtime is enough (no GPU needed).

## Data and license

Dataset: Chen, D. (2012). Online Retail II. UCI Machine Learning Repository. https://doi.org/10.24432/C5CG6D (CC BY 4.0).
Code: MIT License.
