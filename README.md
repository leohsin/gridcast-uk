# GridCast UK — Electricity Demand Forecasting

**Can regional weather forecasts make Great Britain's electricity demand more predictable?**

GridCast UK is an independent data science proof of concept for forecasting half-hourly electricity demand in Great Britain. It tests whether regional weather forecasts improve predictions beyond historical demand and calendar patterns, using a chronological evaluation designed to respect the timing of available information.

**Result: 26.25% lower mean absolute error and 26.40% lower root mean squared error on a held-out 2026 test period.**

`Python` · `scikit-learn` · `pandas` · `Time-series forecasting` · `Energy analytics`

## Results at a glance

| Model | MAE ↓ (MW) | RMSE ↓ (MW) |
| --- | ---: | ---: |
| Demand + calendar control | 1,416.3 | 1,927.0 |
| Demand + calendar + regional weather | **1,044.6** | **1,418.3** |
| Relative error reduction | **26.25%** | **26.40%** |

**Test period:** January–September 2026. Both models use the same complete observations, estimator and hyperparameters. The weather model adds 32 regional weather features to the 10 control features.

![Actual and predicted electricity demand during the first week of the 2026 test period](reports/figures/final_test_first_week_2026.png)

*The first week of the held-out evaluation illustrates how the two models track observed demand. The table above summarises performance across the full available test period, rather than this illustrative week alone.*

[Overall results (CSV)](reports/tables/final_test_metrics_2026.csv) · [Monthly results (CSV)](reports/tables/final_test_monthly_metrics_2026.csv)

## 1. The problem

Electricity supply and demand must be balanced continuously. Energy analysts and planners need estimates of future demand to anticipate periods of high electricity usage and assess potential planning risks.

Historical demand captures regular daily and weekly patterns, but those patterns alone may miss changes associated with weather. The project investigates a practical decision: **is the additional complexity of regional weather data justified by more accurate demand forecasts?**

The intended users are energy analysts and planners who want to understand when a weather-informed forecast adds value, how its performance varies over time and where its errors remain. This is a proposed use case, not a finding from user interviews or a deployed operational system. The project evaluates predictive accuracy rather than financial savings or operational impact.

## 2. Data and feature engineering

| Data source | Coverage and purpose |
| --- | --- |
| National Energy System Operator (NESO) | Half-hourly GB demand, January 2021–September 2026 |
| Open-Meteo Previous Runs API | Archived weather forecasts; weather-model development uses data from 7 March 2024 onward |
| Calendar and public holidays | Time-of-day, weekday, month, weekend and separate England & Wales and Scotland holiday indicators |

The prediction target is `national_demand_mw`, measured in megawatts. The final model contains **42 input features**:

- **10 demand and calendar features:** hour, weekday, month, weekend, two holiday indicators, 1-day, 2-day and 7-day demand lags, and previous-day demand change.
- **32 weather features:** temperature, shortwave radiation, cloud cover and wind speed for Birmingham, Cardiff, Edinburgh, Glasgow, Leeds, London, Manchester and Newcastle.

**Key data preparation decisions:**

| Challenge | Approach | Why it matters |
| --- | --- | --- |
| Weather information availability | Use archived `previous_day1` forecasts instead of realised weather | Reduces the risk of evaluating with weather information unavailable at prediction time |
| Different temporal resolutions | Interpolate hourly weather forecasts to half-hourly intervals | Aligns weather inputs with demand observations |
| Daylight-saving transitions | Match demand lags by settlement date and period | Accounts for days with 46, 48 or 50 settlement periods |
| Incomplete observations | Use the same complete rows for both final models | Makes the error comparison fairer |

Earlier experiments also examined cyclical calendar encodings. The final feature list is defined in the [evaluation script](scripts/evaluation/evaluate_final_test_2026.py).

## 3. Methodology

The experiments progress from simple seasonal baselines to machine learning, then test whether additional weather variables improve the model.

```mermaid
flowchart TD
    A[NESO demand] --> C[Demand and calendar features]
    B[Archived weather forecasts] --> D[Regional weather features]
    C --> E[Demand and calendar control]
    C --> F[Regional weather model]
    D --> F
    E --> G[Matched chronological evaluation]
    F --> G
    G --> H[Error analysis and visualisation]
```

The experiments address three successive questions:

| Research question | Experiment and rationale |
| --- | --- |
| How much can historical demand explain? | Previous-day, previous-week and weighted seasonal baselines establish reference performance. |
| Can machine learning capture additional patterns? | Ridge regression provides a linear comparator; histogram gradient boosting can capture nonlinear relationships and feature interactions. |
| Does weather add predictive value? | Matched weather ablation and regional-versus-average comparisons isolate the incremental predictive benefit of the additional inputs. |

This progression makes it possible to assess the value of added complexity rather than simply report the performance of a single model.

**Validation design:**

| Stage | Training | Validation / test |
| --- | --- | --- |
| Initial expanding-window experiments | 2021; 2021–2022; 2021–2023 | 2022; 2023; 2024, respectively |
| Weather-model selection | Weather-covered 2024 | 2025 |
| Final evaluation | Weather-covered 2024–2025 | January–September 2026 |

Chronological splits reflect the forecasting task: models learn from earlier periods and are evaluated on later observations. Random row-level splits would not provide the same test of performance on future periods. The documented research protocol reserves 2026 for evaluation after model selection. Both final models use scikit-learn's `HistGradientBoostingRegressor` with `learning_rate=0.05`, `max_leaf_nodes=15` and `max_iter=400`. In the final comparison, incomplete rows are removed using the full feature set before either model is fitted or evaluated.

The forecasting setup is next-calendar-day, same-settlement-period prediction, not a fixed daily issuance of an entire day's forecasts.

## 4. What the experiments reveal

### Weather improved forecasts in every evaluated month

![Monthly mean absolute error for the control and regional weather models in 2026](reports/figures/final_test_mae_by_month_2026.png)

The improvement was largest early in the year: 35.7% in January, 35.6% in February and 32.7% in March. Across the nine evaluated months, the reduction ranged from 17.1% to 35.7%. This suggests that weather inputs are useful beyond the winter months, although the size of their benefit varies over time. An analyst could use this breakdown to identify periods that warrant closer examination rather than assuming that the headline improvement applies equally throughout the year.

### Temperature was the strongest individual weather input in the ablation study

| Weather inputs added to control | 2025 MAE (MW) |
| --- | ---: |
| None | 1,531 |
| Temperature | 1,394 |
| Solar radiation | 1,442 |
| Temperature and radiation | 1,299 |
| All weather variables | **1,157** |

These are matched 2025 development comparisons, not final-test scores. They indicate that the weather variables provide complementary predictive information. Grouped permutation importance also ranked temperature highest; this measures model reliance, not a causal effect.

### Geographic detail provided a further improvement

In a separate matched 2025 experiment, the regional representation reduced MAE from approximately 1,154 MW to 1,131 MW compared with four nationally averaged weather inputs. The additional predictive benefit was modest relative to the larger gain from introducing weather information in the first place. This highlights a design trade-off: more granular inputs can improve accuracy, but introduce more data dependencies. A simpler weather representation could be worth considering when maintenance or data availability is a constraint.

### Lower average error does not eliminate bias

On the 2026 holdout, the regional model's mean signed error (actual minus predicted demand) was −192.5 MW, compared with −122.1 MW for the control. The weather model reduced overall error but overpredicted on average, with a larger average signed bias than the control. For a planning application, this motivates monitoring both signed errors and absolute errors instead of relying on a single aggregate accuracy metric.

## 5. Explore the repository

| Path | Purpose |
| --- | --- |
| [`notebooks/`](notebooks/) | Exploratory data analysis |
| [`src/gridcast_uk/`](src/gridcast_uk/) | Reusable data, feature, model and evaluation modules |
| [`scripts/data/`](scripts/data/) | Data downloads and dataset construction |
| [`scripts/experiments/`](scripts/experiments/) | Baselines, model selection, ablation and importance experiments |
| [`scripts/evaluation/`](scripts/evaluation/) | Frozen final-test evaluation |
| [`scripts/reporting/`](scripts/reporting/) | Result tables and figures |
| [`reports/`](reports/) | Saved evaluation outputs |
| [`tests/`](tests/) | Automated tests |
| `data/raw/`, `data/processed/` | Local datasets (excluded from version control) |

## 6. Reproduce the evaluation

Requires Python 3.12 or later and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/leohsin/gridcast-uk.git
cd gridcast-uk
uv sync --locked
uv run pytest
```

The raw and processed datasets are not committed. A fresh clone therefore supports environment setup and test execution, but final evaluation requires preparing the local datasets using the existing data scripts. The evaluation expects:

```text
data/processed/demand_features_with_regional_weather_2024_2025.parquet
data/processed/demand_features_with_regional_weather_2026.parquet
```

With these inputs available, run from the repository root:

```bash
uv run python scripts/evaluation/evaluate_final_test_2026.py
uv run python scripts/reporting/report_final_test_2026.py
```

The evaluation writes `data/processed/final_test_predictions_2026.parquet`; the reporting script reads it to regenerate results under `reports/`. The committed CSVs above can be inspected without downloading or rebuilding data.

## 7. Limitations and future work

- The weather archive provides a shorter training history than the demand dataset.
- Eight cities approximate geographic weather variation but are not weighted by regional electricity consumption or embedded generation.
- The evaluation covers the available January–September 2026 period, not a full calendar year.
- The current approach is not a production fixed-origin forecast; a deployment would need explicitly defined forecast issuance times and input-availability checks.
- The prototype does not yet demonstrate live deployment or operational impact.

The V1 model and reported results are frozen. A proposed next iteration is an interactive results explorer for energy analysts to compare observed and predicted demand, inspect errors over selected periods, and compare the control and weather-informed models. The explorer would use saved evaluation outputs rather than present them as live forecasts.

Future development would also improve data preparation reproducibility and establish explicit forecast issuance and input-availability rules before considering live deployment. These are proposed improvements, not completed functionality.

## Author

**Leo Hsin** · MSc Data Science, University College London · BSc Mathematics, King's College London
