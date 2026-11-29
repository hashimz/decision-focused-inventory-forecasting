# decision-focused-inventory-forecasting
Does better demand forecasting lead to better inventory and pricing decisions? ML forecasting + optimization.


# Decision-Focused Inventory Forecasting

**Research question:** Does a more accurate demand forecast lead to better inventory decisions, and can quantile forecasts that match the decision (instead of average forecasts) improve profit under uncertainty?

This project combines machine learning (LightGBM demand forecasting) with a classic operations model (the newsvendor problem) on real retail transaction data.

## Key result

![Policy comparison across 4 rolling test windows](policy_comparison.png)

*Chart note: this chart was produced with an earlier version of the model that used the same-week price as a feature (see "Methodological note" below). It is being regenerated with the corrected model; the table below already uses the corrected numbers.*

Average profit as a percentage of the perfect-information ("oracle") profit, across 4 rolling test windows:

| Policy | cost ratio 0.05 | 0.10 | 0.20 | 0.30 | 0.50 |
|---|---|---|---|---|---|
| Naive (last week) | 56.4 | 53.7 | 47.5 | 39.5 | 13.7 |
| Moving average (4 weeks) | 62.3 | 60.0 | 54.5 | 47.4 | 24.7 |
| LightGBM median forecast | 54.9 | 53.7 | 51.1 | 47.7 | 36.8 |
| Empirical quantile (last 5 weeks) | 74.3 | 66.9 | 56.0 | 47.9 | 34.2 |
| **LightGBM quantile forecast** | **78.9** | **70.6** | **59.3** | **50.6** | **36.8** |

LightGBM models use the previous week's price (known to a planner in advance), not the current week's.

Main findings:
- The LightGBM quantile policy has the highest average profit at every cost ratio (tied with the median policy at 0.5, where they are the same model by construction), and it beat the empirical-quantile baseline in all 4 windows at every cost ratio.
- **Accuracy is not the same as decision quality.** The LightGBM median model earns only 54.9% of oracle profit at a 0.05 cost ratio, while the same model family trained for the 95% quantile earns 78.9%.
- Much of the gain over naive and moving-average rules comes from ordering at the right quantile. The empirical-quantile baseline already captures a large part of it (74.3% at 0.05), and the LightGBM model adds a smaller but consistent improvement (about 2.6 to 4.6 points).

## Method

1. **Data:** UCI Online Retail II (about 1.07M transactions, Dec 2009 to Dec 2011), cleaned (returns, non-product codes, zero prices removed) and aggregated to weekly demand per product. Products with fewer than 60 selling weeks are excluded (1,390 products kept).
2. **Features:** lagged sales (1, 2, 3, 4, 8 weeks), rolling means (4, 8 weeks), previous week's average price, week of year, month.
3. **Forecasts:** LightGBM models trained for the median and for the 70/80/90/95% quantiles, compared with naive, moving-average and empirical-quantile baselines.
4. **Decisions:** newsvendor ordering. Selling price is the product's weekly price, unit cost is a fixed fraction of price (the "cost ratio"), unsold stock has no value and unmet demand is lost. The target quantile for each cost ratio is 1 minus the cost ratio.
5. **Evaluation:** rolling backtest with 4 test windows (13 weeks each, starting Jan, Apr, Jul and Oct 2011). Models are retrained on data before each window. Profit is reported as a percentage of the perfect-information profit.

## Methodological note: a data-leakage correction

An earlier version of the models used the current week's average price (revenue divided by units sold that week) as a feature. That value is computed from the demand being predicted, so it leaks information. Re-running with no price feature, or with only the previous week's price, lowered the LightGBM quantile results by about 2 to 3 points but did not change the main conclusions. All numbers in the table above use the previous week's price. The forecast-accuracy (WAPE) and calibration results from the earlier version are being recomputed and are not reported here until then.

## Price signal check

Estimating how demand responds to price (a two-way fixed-effects log-log regression, product and week effects removed) gave elasticities between about -0.75 and -2.22 depending on how weekly price is defined (weighted-average, lagged, median or most common transaction price). The wide spread means the data does not support a single reliable elasticity, so the planned pricing step will treat elasticity as an uncertain parameter. The weighted-average price is mechanically linked to order size and is likely to overstate the effect.

## Limitations

- The dataset has no cost data, so the cost ratios are assumptions.
- The data is from 2009 to 2011 and one UK online retailer, so the numbers should not be read as describing today's market. The goal is to study the method, and the code can be pointed at newer data.
- The test span is about one year, and later windows reuse earlier data for training, so this is a rolling backtest and not independent experiments.
- The model has no holding costs, no lead times, no order-size constraints, and prices are treated as given.
- Price effects here are associations in observational data, not proven causal effects.

## Planned next steps

- Recompute forecast accuracy and calibration with the corrected features
