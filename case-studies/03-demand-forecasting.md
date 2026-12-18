# Case study 3: Demand forecasting for a grocery chain

*Part of the [case studies](README.md) for AI Systems Design Lectures.*

**Core challenge:** forecast millions of small, noisy time series every night, without letting the future leak into training, and keep the pipeline running when the world shifts.

> [!NOTE]
> The company, its numbers and its costs are invented for teaching. They are chosen to be plausible and to make the arithmetic easy to follow. They are not statistics about any real retailer.

---

## 1 Scenario

**Larder Market** is a fictional grocery chain with 400 stores. Each store carries about 15,000 products (SKUs). Every morning, the ordering system sends orders to suppliers and to the chain's warehouses. Today those orders come from a spreadsheet formula: average sales over the last four weeks, plus a safety margin that store managers adjust by hand.

Two problems keep coming up. Fresh produce is thrown away in some stores while shelves are empty in others. And the formula falls apart around holidays, promotions and heat waves. The chain wants a forecasting system that feeds the ordering system directly.

## 2 Requirements and constraints

All numbers are illustrative.

| Requirement | Value | Why it matters |
|:--|:--|:--|
| Series | 400 stores × 15,000 SKUs = 6 million store-SKU series | Too many to model one by one |
| Horizon | Daily forecasts for the next 1 to 14 days | Fresh goods need short horizons, warehouse orders longer ones |
| Volume | $6{,}000{,}000 \times 14 = 84$ million forecasts a night | Batch scale |
| Time window | Sales data lands at 00:30; orders are due at 06:00 | The whole pipeline must finish in about 5 hours |
| Forecasting budget | About 2 hours of that window | About 11,700 forecasts a second |
| Output | A quantile, not just a mean, per product | Order quantity depends on the cost of too much vs too little |
| Overrides | Store managers can adjust forecasts | Local knowledge, such as a school fair, matters |

The throughput arithmetic: $84{,}000{,}000 / 7{,}200 \text{ s} \approx 11{,}667$ forecasts a second. That is easy for a gradient-boosted model spread over a few machines, but it leaves no room for a slow, per-series model.

## 3 Problem framing

**Does this need ML?** The current formula is a reasonable baseline and it already works for stable products. ML is worth it where patterns are complex and changing: promotions, holidays, weather and new products (Lecture 1). Expect ML to help most on the products that cause the most waste and stockouts, not uniformly.

**Business objective.** Minimize the combined cost of waste (unsold goods) and lost sales (empty shelves), while keeping availability above a target.

**ML framing: regression, with quantiles.** For each store, SKU and day in the next 14, predict the distribution of demand, or at least one quantile of it. Why a quantile? Because the right order quantity depends on the costs. This is the classic **newsvendor** result: order up to the quantile

$$
q^\ast = \frac{C_u}{C_u + C_o}
$$

where $C_u$ is the cost of one unit too few (lost margin) and $C_o$ the cost of one unit too many (what you lose if it does not sell).

| Product | Price | Unit cost | $C_u$ | $C_o$ | Order to quantile |
|:--|:--|:--|:--|:--|:--|
| Strawberries, spoil in 3 days | \$4.00 | \$2.50 | \$1.50 | \$2.50 | $1.5/4.0 = 0.375$ |
| Canned beans, keep for years | \$1.20 | \$0.70 | \$0.50 | \$0.05 holding | $0.5/0.55 \approx 0.91$ |

For strawberries, ordering a bit *below* the median demand is right, because waste is costly. For canned beans, order well above it. A single "best forecast" cannot serve both. Train with the **pinball (quantile) loss** for quantile $\tau$:

$$
L_\tau(y, \hat{y}) = \tau \max(y - \hat{y}, 0) + (1 - \tau) \max(\hat{y} - y, 0)
$$

**One global model, not 6 million.** Train one model across all series, with store, SKU and category features. Most series are sparse (many days with zero or one sale), and a global model borrows strength across similar products. Per-series classical models, such as exponential smoothing, are useful baselines and fallbacks.

## 4 Data and labels

**Sources.** Point-of-sale transactions, aggregated to store-SKU-day. Inventory and stockout records. Prices and promotion calendars. Store attributes (size, region, opening date). Holiday and school calendars. Weather forecasts. Product attributes (category, shelf life, case pack size).

**The label is sales, but the target is demand.** When a shelf is empty, sales are zero, but demand was not. These days are **censored**. If you train on them as true zeros, the model learns that demand is low in stores that often run out, orders less, runs out more, and the loop continues. This is a **degenerate feedback loop** (Lecture 7) that hurts the stores with the worst availability. Mitigations:

- Flag days with a recorded stockout, or with zero sales for a product that normally sells every day.
- Drop those days from the loss, or treat the observed sales as a lower bound.
- Track forecast bias by store, and check whether under-forecasting is concentrated in some stores.

**Data quality** (Lecture 3). A store's sales feed can arrive late, twice, or not at all. A till upgrade can change units (packs to items). Validate every night: row counts per store, sum of sales against yesterday and the same day last week, share of nulls, unknown SKUs. A failed check should stop the pipeline for that store, not silently produce zero forecasts.

## 5 Features

**The time rule** (Lecture 4). A forecast made on the night of day $t$ for day $t + h$ can only use data known by the end of day $t$. Every lag and window must be computed relative to the **forecast origin** $t$, not the target day.

*Example.* On Monday night you forecast Thursday ($h = 3$). "Sales yesterday" relative to Thursday is Wednesday's sales, which you do not have. Use "sales on Monday," "mean sales over the 7 days ending Monday," and "sales on the same weekday last week" (the Thursday before), with horizon $h$ as a feature.

| Group | Examples | Leakage trap |
|:--|:--|:--|
| Lags | Sales on the origin day; same weekday 1, 2 and 52 weeks before the target | Lags shorter than the horizon |
| Rolling windows | 7-, 28- and 91-day means and standard deviations ending at the origin (Lecture 4) | Windows that include the target day |
| Calendar | Day of week, week of year, days to the next holiday, payday | None if calendars are known ahead |
| Price and promotion | Planned price, planned promotion type, discount depth | Using the promotion that *actually ran* instead of the one planned at the origin |
| Weather | Forecast temperature and rain for the target day, as issued at the origin | Using observed weather, which is only known afterward |
| Store and product | Store size and region, category, shelf life, embedding of SKU | Product fields edited after launch |
| Availability | Share of days in stock over the last 28 days | Stock status on the target day |

**Seasonality.** Weekly patterns are strong (weekends), so day-of-week is essential. Annual patterns need at least two years of history. Moving holidays, such as Easter or Lunar New Year, change date every year, so use "days to holiday," not week of year.

**Feature generalization** (Lecture 4). A feature that only exists for a quarter of SKUs, such as a supplier lead time, may help the model on those and confuse it on the rest. Check the coverage of each feature by category.

## 6 Model and baselines

**Baselines** (Lecture 5). Any model has to beat these, and for some series it will not:

1. **Seasonal naive:** demand on day $t + h$ equals sales on the same weekday last week.
2. **The current formula:** four-week average plus safety margin.
3. **Exponential smoothing** per series, for the series with enough history.

**Main model.** Gradient-boosted trees with a quantile loss, one model per quantile needed (or one model with quantile as an input), trained on all series together. Trees handle the mix of numeric and categorical features, train in hours, and predict fast enough for the batch window. Deep sequence models can do better on rich history, but they cost more to train and debug; earn them with measured gain.

**Post-processing.** Convert forecasts to orders: round to case packs, respect minimum order quantities and shelf capacity, and apply manager overrides. Keep these rules outside the model, in code that can be tested.

## 7 Offline evaluation

**Time-based splits only** (Lecture 4). A random split puts Tuesday's sales in training and Wednesday's in test, and the model learns that week's conditions. Use a **rolling-origin backtest**: pick several origin dates, and for each one train on everything before it and test on the next 14 days.

```mermaid
flowchart LR
    subgraph F1["Fold 1"]
        A1["Train: up to Jan 31"] --> B1["Test: Feb 1 to 14"]
    end
    subgraph F2["Fold 2"]
        A2["Train: up to Feb 28"] --> B2["Test: Mar 1 to 14"]
    end
    subgraph F3["Fold 3"]
        A3["Train: up to Mar 31"] --> B3["Test: Apr 1 to 14, includes Easter"]
    end
```

Make sure at least one fold contains a holiday and one contains a large promotion.

**Metrics.**

- **WAPE** (weighted absolute percentage error), $\sum |y - \hat{y}| / \sum y$. Unlike MAPE, it does not explode when actual sales are zero, which is common.
- **Pinball loss** for each quantile used in ordering.
- **Coverage**: the share of days on which actual demand fell below the $\tau$ quantile. It should be close to $\tau$. This is calibration for quantiles (Lecture 5).
- **Bias**, $\sum (\hat{y} - y) / \sum y$. A small average error can hide a model that is always low.

*Worked example.* Over four days, actual sales are 10, 0, 5 and 25. The model predicts 12, 1, 4 and 20. Absolute errors are 2, 1, 1 and 5, so WAPE is $9/40 = 22.5\%$. MAPE is undefined because of the zero. The seasonal naive baseline predicted 8, 2, 6 and 15, with errors 2, 2, 1 and 10, so WAPE $15/40 = 37.5\%$. The model wins on these four days. Report this across thousands of series, not four.

**Slices.** Fresh vs ambient products, fast vs slow sellers, new products, new stores, promotion days, holiday weeks, and each region. Weight results by cost: a 20% error on strawberries matters more than 20% on birthday candles.

**Simulate the business.** The real test is cost. Replay the backtest through the ordering rules and estimate waste and stockouts against the current formula.

## 8 Deployment and serving

This is **batch prediction** (Lecture 6). Nobody needs a forecast in 50 ms; they need 84 million forecasts by 06:00. Batch prediction is cheaper, easier to check before anyone uses it, and easy to roll back: keep yesterday's forecasts.

**Pipeline orchestration** (Lecture 9). The nightly run is a directed graph of steps, managed by a workflow orchestrator such as Airflow, Argo or Prefect:

```mermaid
flowchart TD
    S["Wait for sales feeds<br/>all 400 stores"] --> V["Validate data"]
    V -->|"pass"| F["Build features as of origin"]
    V -->|"fail for a store"| K["Use last good forecast<br/>for that store, alert"]
    F --> P["Batch predict<br/>84M forecasts"]
    P --> Q["Check forecasts<br/>ranges, totals vs last week"]
    Q --> O["Post-process to orders<br/>case packs, overrides"]
    K --> O
    O --> X["Publish to ordering system<br/>before 06:00"]
    W["Weekly: retrain, backtest, compare"] -.-> P
```

Design points:

- **Idempotent steps.** Rerunning a step for the same date gives the same result, so a failed night can be retried safely.
- **Backfills.** When a feature changes, the orchestrator recomputes it for past dates, so training data stays consistent.
- **Checks on outputs, not just inputs.** If a store's total forecast is three times last week's, hold it for review rather than ordering three times as much.
- **Deadline fallback.** If the run is not done by 05:30, publish yesterday's forecasts shifted by a day, and page someone.

**Rolling out a new model.** Run it in **shadow** for a few weeks: produce its forecasts alongside the current ones and compare against actual sales. Then switch a set of stores, chosen at random within regions, and compare waste and availability against the rest (Lecture 8). Store-level randomization matters, because one store's orders do not affect another's.

## 9 Monitoring and continual learning

**Labels come daily** (actual sales), so you can measure real accuracy with a one-day lag, unlike in fraud detection.

**Monitor:**

- Pipeline health: run time, step failures, stores with late feeds, share of forecasts that used a fallback.
- Accuracy: WAPE, bias and quantile coverage by day, region and category.
- Input drift: price levels, promotion frequency, share of new SKUs (Lecture 7).
- Overrides: how often managers change forecasts, and by how much. A rising override rate in one category is an early warning.

**Kinds of shift** (Lecture 7).

- **Covariate shift:** a new store opens in a new region; prices rise across the board with inflation.
- **Concept drift:** a shock changes behavior, such as a pandemic moving spending from restaurants to groceries, or a competitor opening nearby.
- **Expected seasonality is not drift.** Sales rising in December is normal. Compare against the same period last year, or the alerts will fire every holiday.

**Retraining cadence** (Lecture 8). Predict nightly; retrain weekly. Test that choice with the freshness experiment: train models with windows ending at different dates and compare them on the same test weeks. After a large shock, retrain sooner, and consider down-weighting data from before the shock. Every retrained model must pass the backtest and beat the current model on cost before it is promoted. Record the data version, code version and model version for each run, so any forecast can be traced (Lecture 5).

## 10 Responsible AI and risks

The stakes are lower than in credit or health, but they are not zero.

- **Unequal availability.** The stockout feedback loop hits stores that already run out most, which may be stores in lower-income areas with smaller back rooms. Monitor availability and bias by store, not just chain-wide.
- **Labor.** Forecasts often drive staff schedules too. An under-forecast means fewer shifts and overworked staff. Share forecasts with the people affected, and let them flag problems.
- **Food waste.** The quantile choice is also an environmental choice. Make the costs used in $q^\ast$ explicit and reviewed, not hidden in code.
- **Human overrides** (Lecture 10). Managers know about the school fair. Make overrides easy, log them, and measure whether they help. Do not let the system silently undo them.
- **Suppliers.** Sudden swings in orders push costs onto small suppliers. Smoothing orders across days is a business rule worth adding.

## 11 Trade-offs

| Decision | Option A | Option B | What should decide it |
|:--|:--|:--|:--|
| Model scope | One model per series | One global model | Sparse series and the batch window favor global; keep per-series baselines |
| Output | Point forecast | Quantiles | The cost of too much vs too little differs by product |
| Prediction mode | Batch, nightly | Online, on request | Orders are placed once a day; batch is cheaper and checkable |
| Retraining | Nightly | Weekly | Freshness experiment; cost of retraining and validation |
| Stockout days | Train on them as zeros | Treat as censored | Censored is more correct; needs reliable stockout data |
| Overrides | Ignore after launch | Keep and measure | Local knowledge vs inconsistency |

## 12 Design it yourself

**Q1.** A teammate shows a model with 12% WAPE, against 30% for the current formula. The split was random by row. What is wrong?

<details>
<summary>Model answer</summary>

A random split of time series leaks: neighboring days of the same series land in both train and test, and rolling features computed over all data include test days. Rebuild with a rolling-origin backtest, features computed as of each origin, and lags at least as long as the horizon. Expect the gap to the formula to shrink.

</details>

**Q2.** For fresh-cut flowers, price is \$10, unit cost is \$4, and unsold flowers are thrown away. Which quantile should you order to? What changes if unsold flowers can be sold the next day at half price?

<details>
<summary>Model answer</summary>

$C_u = 10 - 4 = 6$ and $C_o = 4$, so $q^\ast = 6/10 = 0.6$. If leftovers sell for \$5 the next day, $C_o = 4 - 5 = -1$: you make money on leftovers, so there is no overage cost and you would order far more. In practice the half-price sales cannibalize full-price ones and shelf space is limited, so you would cap the order with a business rule. The point is that the quantile comes from costs, which can change.

</details>

**Q3.** One store's forecasts for milk have fallen every week for two months. Sales have fallen too. Is the model right?

<details>
<summary>Model answer</summary>

Maybe not. Check stockouts: if the store keeps running out, sales are censored, the model learns lower demand, orders less, and runs out more. Look at in-stock rates and at sales in the first hours after delivery. If this is the loop, treat stockout days as censored, and compare with similar stores.

</details>

**Q4.** The weather feature looks very important in the backtest but the model does worse in production. Why?

<details>
<summary>Model answer</summary>

The backtest probably used observed weather for the target day, which is only known afterward. Production uses forecasts issued at the origin, which are less accurate, especially 10 days ahead. Rebuild the training data from archived weather forecasts as issued at each origin. This is leakage from using a value you would not have at prediction time.

</details>

**Q5.** At 05:10 the pipeline is still waiting for sales data from 12 stores. What should happen?

<details>
<summary>Model answer</summary>

Do not block all 400 stores. Run the other 388 as normal. For the 12, use the last good forecast shifted by a day (or a seasonal naive fallback) and flag the orders as fallback. Alert the on-call engineer. When the data arrives, backfill so training data is complete. This needs the orchestrator to handle per-store partitions and idempotent steps.

</details>

**Q6.** How would you decide whether to retrain daily instead of weekly?

<details>
<summary>Model answer</summary>

Run the freshness experiment from Lecture 8: train models on windows ending 0, 1 and 7 days before a fixed set of test weeks, and compare cost-weighted error. Convert the gain into money saved on waste and stockouts. Compare that with the added compute and validation work. Repeat for fresh and ambient categories, since the answer may differ.

</details>

## 13 Lectures referenced

| Topic | Notes | Notebook |
|:--|:--|:--|
| When ML beats a formula | [Lecture 1](../notes/01-overview-of-ai-systems.md) | [01-when-to-use-ml](../notebooks/01-when-to-use-ml.ipynb) |
| Business objective, regression framing, losses | [Lecture 2](../notes/02-objectives-framing-and-data.md) | [02-objectives-and-framing](../notebooks/02-objectives-and-framing.ipynb) |
| Data quality, batch processing | [Lecture 3](../notes/03-data-engineering-and-training-data.md) | — |
| Time-series windows, leakage, generalization | [Lecture 4](../notes/04-feature-engineering.md) | [04-data-leakage](../notebooks/04-data-leakage.ipynb) |
| Baselines, calibration, slices, versioning | [Lecture 5](../notes/05-model-development-and-evaluation.md) | [05-baselines-calibration-and-slices](../notebooks/05-baselines-calibration-and-slices.ipynb) |
| Batch prediction | [Lecture 6](../notes/06-deployment-and-prediction-service.md) | — |
| Shift, feedback loops, monitoring | [Lecture 7](../notes/07-distribution-shifts-and-monitoring.md) | [07-detecting-distribution-shift](../notebooks/07-detecting-distribution-shift.ipynb) |
| Retraining cadence, shadow, staged rollout | [Lecture 8](../notes/08-continual-learning-and-testing-in-production.md) | [08-testing-in-production](../notebooks/08-testing-in-production.ipynb) |
| Orchestrators, schedulers, backfills | [Lecture 9](../notes/09-infrastructure-and-mlops.md) | [09-pipelines-and-infrastructure](../notebooks/09-pipelines-and-infrastructure.ipynb) |
| Humans in the loop, fairness | [Lecture 10](../notes/10-ethics-and-responsible-ai.md) | [10-fairness-metrics](../notebooks/10-fairness-metrics.ipynb) |
