# GridCast UK
[![Live Dashboard](https://img.shields.io/badge/Live%20Dashboard-Streamlit-0F766E?style=for-the-badge&logo=streamlit&logoColor=white)](https://gridcast-uk.streamlit.app/)

**24-hour-ahead electricity demand forecasting for Great Britain**

An end-to-end data science research project investigating how historical demand, calendar effects and archived regional weather forecasts can improve national electricity demand predictions — and where those predictions still fail.

`Python 3.12` · `pandas` · `scikit-learn` · `Plotly` · `Streamlit` · `uv`

[Portfolio report (PDF)](reports/research_report/GridCast_UK_Portfolio_Report.pdf) · [Technical report (PDF)](reports/research_report/GridCast_UK_Research_Report.pdf) · [Evaluation results (CSV)](reports/results/evaluation/final_metrics.csv) · [Run the dashboard](#run-the-dashboard)

## Results at a glance

| **52.00%** | **1,017.32 MW** | **3.952%** | **103,296** |
| :---: | :---: | :---: | :---: |
| MAE reduction vs persistence | Best evaluation MAE | Best-model WAPE | Historical half-hourly observations |

The recent-demand histogram gradient boosting model reduces MAE from 2,119.34 MW to 1,017.32 MW across 15,648 half-hourly evaluation intervals in 2026. Under more restrictive demand-lag assumptions, gradient boosting reduces MAE by 49.74% against a weekly historical benchmark.

> **Research scope:** These are historical evaluation results under assumed information availability, not verified live forecasting performance. The evaluation period was explored in an earlier version of the project and is not a completely untouched holdout.

## Interactive research dashboard

The six-page Streamlit application turns the frozen experiment into an interactive research experience. Visitors can explore demand patterns, compare predictions, investigate forecasting failures and assess model behaviour without retraining models.

| Page | What you can explore |
| --- | --- |
| Overview | Headline results, scenario comparison and research context |
| Demand Explorer | Historical trends, seasonal intraday profiles and weekday/weekend patterns |
| Forecast Explorer | Actual versus predicted demand, selected-period metrics and signed forecast errors |
| Model Performance | Benchmark comparisons, validation-to-evaluation changes and bootstrap intervals |
| Error Analysis | Temporal and weather-conditioned errors, worst intervals and case studies |
| Model Interpretation | Standardised Ridge coefficients and grouped/individual permutation importance |

The application reads compact, versioned Parquet exports and stored research tables. It validates the core snapshot and evaluation metrics before displaying results. The dashboard is available locally; no hosted deployment is claimed here.

## The research question

Electricity demand varies with time of day, season, weather and consumer behaviour. Forecasting that demand ahead of time can support electricity-system planning. GridCast UK investigates three connected questions:

- How much can statistical and machine learning models improve upon simple historical benchmarks?
- How does performance differ under alternative assumptions about the demand history available at forecast time?
- Under which conditions do otherwise accurate models fail, and which predictors do they rely on?

The target is NESO's `national_demand_mw` series, not electricity prices or a direct measure of total end-use consumption. Each half-hourly target has a forecast origin 24 elapsed hours earlier.

## Data and experimental design

| Component | Description |
| --- | --- |
| Historical demand | 1 January 2021–22 November 2026; 103,296 half-hourly observations |
| Weather | Archived Open-Meteo `previous_day1` forecasts for eight GB locations |
| Calendar | Cyclical time features, weekdays, weekends and public holiday indicators |
| Feature engineering | 77 candidate predictors across calendar, lagged demand, historical summaries, regional weather and interactions |
| Chronological validation | 2025 validation period; 16,848 common selection intervals |
| Final training | 31,248 observations after the training-label availability buffer |
| Historical evaluation | 1 January–22 November 2026; 15,648 common intervals |
| Forecast horizon | 24 elapsed hours; fixed fitted models throughout evaluation |

Weather inputs cover temperature, shortwave radiation, cloud cover and wind speed for Birmingham, Cardiff, Edinburgh, Glasgow, Leeds, London, Manchester and Newcastle. Hourly archived forecasts are aligned to half-hourly targets. Time-series alignment uses UTC; UK local time is used for calendar features and display, retaining daylight-saving transitions.

### Two information availability scenarios

| | Conservative | Recent demand |
| --- | --- | --- |
| Demand history | Older demand lags (14, 21 and 28 days before target) and associated summaries | Also permits 24.5-hour, two-day and seven-day lags and associated summaries |
| Reference benchmark | Mean demand at the same settlement time 14, 21 and 28 days earlier | Persistence using the 24.5-hour demand lag |
| Fitted architectures | Ridge regression; histogram gradient boosting | Ridge regression; histogram gradient boosting |

Both scenarios use calendar information and archived forecast weather in their fitted models. Neither scenario is a verified operational information set: historical demand publication and weather delivery timestamps were not independently established.

Model development includes feature ablation, 213 hyperparameter trials and chronological selection by MAE. Primary and challenger designations were frozen from validation before the final evaluation run; fitted models were subsequently refitted on the final training sample and held fixed throughout evaluation.

## Forecasting performance

All six configurations are evaluated on the same 15,648 target intervals. Lower MAE, RMSE and WAPE indicate better accuracy. Improvement is measured relative to each scenario's own reference benchmark.

| Scenario | Model | Frozen role | MAE (MW) ↓ | RMSE (MW) ↓ | WAPE ↓ | MAE reduction ↑ |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Conservative | Weekly historical average | Baseline | 2,279.35 | 3,107.37 | 8.855% | — |
| Conservative | Ridge | Primary | 1,380.77 | 1,807.88 | 5.364% | 39.42% |
| Conservative | Histogram gradient boosting | Challenger | **1,145.51** | **1,500.18** | **4.450%** | **49.74%** |
| Recent demand | Persistence (24.5h) | Baseline | 2,119.34 | 2,892.89 | 8.234% | — |
| Recent demand | Ridge | Challenger | 1,170.06 | 1,530.88 | 4.546% | 44.79% |
| Recent demand | Histogram gradient boosting | Primary | **1,017.32** | **1,376.81** | **3.952%** | **52.00%** |

[Full evaluation metrics](reports/results/evaluation/final_metrics.csv) · [Frozen model configuration](reports/results/final_model_config.json)

### Beyond the headline metrics

**Ranking stability.** Conservative Ridge narrowly wins during 2025 validation, but its gradient boosting challenger achieves lower MAE during 2026 evaluation. Reporting both models rather than relabelling the winner preserves the original selection decision.

**Statistical evidence.** Paired circular moving-block bootstrap comparisons use daily mean absolute-loss differences, with 10,000 resamples and block lengths of 7, 14 and 28 days. For recent-demand gradient boosting versus persistence, the 7-day-block 95% interval for MAE reduction is 1,001.33–1,202.70 MW. All 18 reported intervals are positive; these are conditional, unadjusted intervals rather than independent tests or guarantees about future performance. [Statistical comparisons](reports/results/evaluation/statistical_comparisons.csv)

**Failure analysis.** All four fitted models have their highest intraday MAE between 10:30 and 13:00 UK time. Ridge outperforms gradient boosting in both scenarios when forecast solar radiation exceeds 500 W/m². On Easter Sunday, 5 April 2026 at 14:30 BST, the strongest aggregate model predicts 24.56 GW against 16.29 GW observed demand — an 8.27 GW overprediction. These are retrospective findings, not validated model-switching rules.

**Model interpretation.** Grouped permutation experiments reveal strong reliance on recent demand in the recent-demand gradient boosting model. Permuting this information subfamily increases evaluation MAE by about 3,853 MW. Standardised Ridge coefficients and individual permutation importance provide complementary views of fitted behaviour, not causal effects.

## Project architecture

For a detailed breakdown of the research pipeline, application architecture,
artifact provenance and reproducibility boundaries, see the
[architecture documentation](docs/architecture.md).

```mermaid
flowchart TD
    A[NESO historical demand] --> C[Data preparation and validation]
    B[Open-Meteo archived forecasts] --> C
    C --> D[Calendar, demand and weather features]
    D --> E[Chronological model selection]
    E --> F[Frozen configurations and final evaluation]
    F --> G[Statistical, error and interpretation analyses]
    C --> H[Dashboard data exports]
    F --> H
    G --> I[Research reports]
    G --> J[Streamlit dashboard]
    H --> J
```

```text
gridcast-uk/
├── app/                  # Streamlit pages, analytical helpers and shared UI
├── data/
│   ├── dashboard/        # Committed research snapshot and fingerprints
│   ├── raw/              # Local downloaded data (ignored)
│   └── processed/        # Local prepared research data (ignored)
├── notebooks/            # Executed exploratory and model development notebooks
├── reports/
│   ├── research_report/  # Portfolio and technical PDFs, report inputs
│   └── results/          # Frozen configurations and analytical CSV outputs
├── scripts/
│   ├── data/             # Data acquisition, preparation and features
│   ├── models/           # Selection, evaluation and diagnostics
│   ├── reports/          # Figure export and report generation
│   └── dashboard/        # Validated dashboard export
├── src/                  # Reusable research package
├── tests/                # Research, analytical and application tests
├── .streamlit/           # Application theme
├── pyproject.toml
└── uv.lock
```

## Run the dashboard

Prerequisites: [Git](https://git-scm.com/), [uv](https://docs.astral.sh/uv/) and Python 3.12 or a compatible interpreter managed by uv.

```bash
git clone https://github.com/leohsin/gridcast-uk.git
cd gridcast-uk
uv sync --locked
uv run --locked python -m streamlit run app/Home.py
```

Open the local URL printed by Streamlit (normally `http://localhost:8501`). These instructions assume the checked-out revision includes the completed dashboard and its committed research artifacts; the default branch must contain them before portfolio publication.

The dashboard does not require downloading the original raw data, retraining models or configuring weather API credentials.

### Testing and reproducibility

```bash
uv lock --check
uv run --locked python -m pytest -q
```

At the completed application development checkpoint, 135 tests passed, including analytical tests, six Streamlit page smoke tests and presentation regression tests. This is a recorded local test result, not a claim about a continuously running CI workflow.

The dashboard verifies the published snapshot against its [data manifest](data/dashboard/data_manifest.json), frozen model configuration and stored final metrics. To reproduce the dashboard export from the original local research inputs, first verify the source snapshot:

**Independent installation verified:** The dashboard was tested from a
clean Git worktree using Python 3.12.14 and the committed dependency
lockfile. All 57 dashboard-specific tests passed without access to
the original raw or processed research datasets.

```bash
uv run --locked python scripts/dashboard/prepare_dashboard_data.py --check-only
```

This command requires the original local processed demand, feature and prediction Parquet files; it does not regenerate data. The raw and processed datasets are not committed. Fresh API downloads may differ from the frozen research snapshot because historical data can be revised. The published dashboard and reports reproduce the recorded evaluation; exact end-to-end retraining requires the original input snapshot and the research configuration.

## Research limitations

- **Availability assumptions:** Demand publication and archived weather delivery timestamps were not verified. The research uses a 13-day training-label buffer and experimental historical demand lags, not a guaranteed operational publication schedule.
- **Evaluation history:** The 2026 period was explored in an earlier version. The later chronological evaluation is informative but is not a completely untouched holdout.
- **Data revisions:** Applicability of the October 2026 demand-data quality notice to the frozen snapshot is unresolved.
- **Generalisation:** Comparisons are specific to this GB national-demand series, evaluated dates, models and information assumptions. No live forecast deployment or operational savings have been established.
- **Interpretation:** Weather-conditioned errors and permutation importance describe retrospective associations and model sensitivity; they do not identify causal effects.

## Reports and further reading

| Artifact | Purpose |
| --- | --- |
| [Portfolio report](reports/research_report/GridCast_UK_Portfolio_Report.pdf) | Concise, visual summary of the research and principal findings |
| [Technical research report](reports/research_report/GridCast_UK_Research_Report.pdf) | Full methodology, results, statistical evidence and limitations |
| [Evaluation results](reports/results/evaluation/) | Detailed accuracy, error and interpretation tables |
| [Validation results](reports/results/validation/) | Benchmark selection, feature ablations and tuning outputs |
| [Dashboard dataset documentation](data/dashboard/README.md) | Export schema, provenance and data attribution |

## Data sources and attribution

**Supported by National Energy SO Open Data.** Demand data: [NESO Historic Demand Data](https://www.neso.energy/data-portal/historic-demand-data) ([NESO Open Data Licence](https://www.neso.energy/data-portal/neso-open-licence)).

Weather forecasts: [Open-Meteo Previous Runs API](https://open-meteo.com/en/docs/previous-runs-api), attributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) as documented in the dashboard dataset documentation.

The project selects and transforms source data and derives its own forecasts, research figures and metrics. These outputs are not issued or endorsed by NESO or Open-Meteo. Source data terms are distinct from the licensing of original project code and documentation.

## Licence

Original project software is licensed under the
[MIT License](LICENSE).

Research reports, datasets and other non-software materials
are subject to their respective copyright and licensing terms.

See [Licensing and attribution](NOTICE.md) for details
of third-party data rights and source acknowledgements.

## Author

**Ruo-Hao (Leo) Hsin** · [GitHub](https://github.com/leohsin)

Independent applied data science research in time-series forecasting, machine learning and energy analytics.
