# GridCast UK — Architecture and research workflow

[Back to project README](../README.md)

GridCast UK separates offline forecasting research from a read-only interactive presentation layer. The dashboard uses a fixed historical snapshot; it does not train models, retrieve live weather or issue operational forecasts.

## 1. System architecture

```mermaid
flowchart TD
    A[NESO historic demand] --> C[Download and prepare data]
    B[Open-Meteo archived forecasts] --> C
    C --> D[(Local processed demand and weather)]
    D --> E[Build calendar, demand and weather features]
    E --> F[(Local feature matrix)]
    F --> G[Chronological benchmark selection, ablation and tuning]
    G --> H[Frozen model configuration and validation tables]
    F --> I[Final training and historical evaluation]
    H --> I
    I --> J[(Local final predictions)]
    I --> K[Final evaluation metrics]
    J --> L[Statistical, error and interpretation analyses]
    F --> L
    H --> L
    K --> L
    L --> M[Stored diagnostic tables]
    D --> N[Validate and export dashboard snapshot]
    F --> N
    H --> N
    J --> N
    K --> N
    N --> O[(Committed Parquet exports and manifest)]
    K --> P[Read-only dashboard data layer]
    H --> P
    O --> P
    M --> P
    P --> Q[Six Streamlit pages]
    H --> R[Research reports]
    K --> R
    M --> R
```

The diagram shows logical dependencies, not an automated task scheduler. The research scripts are run offline. Reports and dashboard exports are published as versioned artifacts. The application does not execute the research scripts when a visitor changes a control.

## 2. Offline research pipeline

| Stage | Responsibility | Entry points / outputs |
| --- | --- | --- |
| Acquisition | Retrieve historical national demand and archived regional forecast weather | [`download_data.py`](../scripts/data/download_data.py) |
| Preparation | Clean and align data before constructing predictors | [`prepare_data.py`](../scripts/data/prepare_data.py) |
| Feature engineering | Construct calendar, lagged-demand, historical-summary, weather and interaction predictors | [`build_features.py`](../scripts/data/build_features.py); local `data/processed/features.parquet` |
| Benchmark and architecture evaluation | Compare historical baselines, Ridge and histogram gradient boosting under two information scenarios | [`evaluate_baselines.py`](../scripts/models/evaluate_baselines.py), [`evaluate_ridge.py`](../scripts/models/evaluate_ridge.py), [`evaluate_gradient_boosting.py`](../scripts/models/evaluate_gradient_boosting.py) |
| Selection | Shortlist candidates, tune hyperparameters and freeze primary/challenger choices using chronological validation | [`shortlist_candidates.py`](../scripts/models/shortlist_candidates.py), [`tune_models.py`](../scripts/models/tune_models.py), [`extend_tuning.py`](../scripts/models/extend_tuning.py), [`freeze_models.py`](../scripts/models/freeze_models.py) |
| Final evaluation | Refit the selected configurations on the final training sample and evaluate fixed models on common target intervals | [`evaluate_final.py`](../scripts/models/evaluate_final.py); [final metrics](../reports/results/evaluation/final_metrics.csv) |
| Diagnostics | Paired forecast comparisons, temporal/conditional errors, extreme failures and model interpretation | [`compare_forecasts.py`](../scripts/models/compare_forecasts.py), `scripts/models/analyse_*.py`; [evaluation tables](../reports/results/evaluation/) |
| Reporting | Export research figures and assemble reports | [`export_report_figures.py`](../scripts/reports/export_report_figures.py), [`build_research_report.py`](../scripts/reports/build_research_report.py) |
| Dashboard publication | Verify source provenance, targets, coverage and numerical metrics before exporting compact datasets | [`prepare_dashboard_data.py`](../scripts/dashboard/prepare_dashboard_data.py) |

This is a responsibility map rather than a fully specified rerun recipe. In particular, a fresh download is not guaranteed to reproduce the original source bytes. The executed notebooks provide additional research context, while the frozen configuration and CSV outputs record the selected experiment.

### Forecast and time contract

- Target: `national_demand_mw` at each half-hourly `settlement_start`.
- Forecast origin: 24 elapsed hours before the target, rather than a single fixed daily issuance time.
- Internal timestamps: UTC. Calendar features and display use Europe/London, preserving 46- and 50-interval clock-change days.
- Historical coverage: 1 January 2021 through 22 November 2026 (103,296 intervals).
- Chronological selection: 2025, 16,848 common validation intervals.
- Final model fitting: 31,248 training observations; a 13-day training-label availability buffer is used.
- Evaluation: 1 January through 22 November 2026 (15,648 common target intervals), with fixed fitted models.

### Information availability and model roles

| Scenario | Demand history assumptions | Baseline | Validation-selected primary | Challenger |
| --- | --- | --- | --- | --- |
| Conservative | 14-, 21- and 28-day target-relative lags and associated summaries | Three-week historical average at those lags | Ridge | Histogram gradient boosting |
| Recent demand | Also permits 24.5-hour, two-day and seven-day lags and associated summaries | 24.5-hour persistence | Histogram gradient boosting | Ridge |

Fitted models also use selected calendar and archived regional weather predictors. Model roles are determined by validation, not by retrospective evaluation rankings. Actual historical demand publication and weather delivery timestamps were not verified; neither scenario is an established operational information set.

The authoritative selection record is [`final_model_config.json`](../reports/results/final_model_config.json), supported by the [validation results](../reports/results/validation/).

## 3. Published artifact boundary

| Artifact | Contents | Availability |
| --- | --- | --- |
| `data/raw/` | Original downloaded inputs | Local; ignored by Git |
| `data/processed/demand.parquet` | Prepared historical demand | Local; ignored by Git |
| `data/processed/features.parquet` | Full research feature matrix | Local; ignored by Git |
| `data/processed/final_predictions.parquet` | Original final evaluation predictions | Local; ignored by Git |
| [`historical_demand.parquet`](../data/dashboard/historical_demand.parquet) | 103,296 rows, two columns: timestamp and observed demand | Committed |
| [`evaluation_predictions.parquet`](../data/dashboard/evaluation_predictions.parquet) | 15,648 rows, nine columns: target time, origin, observed demand and six prediction series | Committed |
| [`data_manifest.json`](../data/dashboard/data_manifest.json) | Source fingerprints, export fingerprints, schema, coverage and protocol | Committed |
| [`final_model_config.json`](../reports/results/final_model_config.json) | Frozen model features, parameters, selection metrics and protocol | Committed |
| [`reports/results/`](../reports/results/) | Validation, final metrics, statistical and diagnostic tables | Committed |
| [Portfolio report](../reports/research_report/GridCast_UK_Portfolio_Report.pdf) and [technical report](../reports/research_report/GridCast_UK_Research_Report.pdf) | Research communication | Committed |

The published application does not require the full feature matrix or original downloaded weather files. Weather-conditioned and interpretation views use precomputed research tables. The dashboard is therefore a reproducible presentation of the recorded experiment, not a self-contained archive of every training input.

## 4. Application architecture

```mermaid
flowchart TD
    A[Dashboard Parquet files and manifest] --> D[app/data_access.py]
    B[Frozen configuration, selection and final metrics] --> D
    C[Supplementary research CSV tables] --> D
    D --> E[Validated snapshot and cached data access]
    E --> F[Analytical helper modules]
    E --> G[Overview]
    F --> H[Five analytical pages]
    I[Shared theme and UI components] --> G
    I --> H
    J[Local report PDFs] --> G
```

| Layer | Implementation | Responsibility |
| --- | --- | --- |
| Data access | [`app/data_access.py`](../app/data_access.py) | Snapshot loading, core integrity checks, model registry, date filters, common metrics and cached CSV access |
| Analytical helpers | `app/demand_analysis.py`, `forecast_analysis.py`, `performance_analysis.py`, `error_analysis.py`, `interpretation_analysis.py` | Testable data transformations, aggregations and diagnostic-table checks |
| Shared presentation | [`app/components.py`](../app/components.py), [`app/theme.py`](../app/theme.py), [Streamlit configuration](../.streamlit/config.toml) | Consistent metrics, chart styling, tables, notices, attribution and report downloads |
| Entry point | [`app/Home.py`](../app/Home.py) | Research summary and navigation |
| Analytical views | [`app/pages/`](../app/pages/) | Historical demand, forecasts, performance, error analysis and interpretation |

Streamlit caches core data and supplementary tables using file-stat signatures as part of the cache key. The core loader validates the recorded files when loading the snapshot; it does not rehash all files on every widget interaction. Page controls filter or aggregate the existing data rather than producing new predictions.

The Forecast Explorer computes metrics from original half-hourly observations even when the chart displays daily means. MAE improvement always uses the model's own scenario benchmark evaluated on the same selected rows. Signed error is prediction minus observed demand; positive values denote overprediction. Weather-conditioned results describe the full evaluation period rather than an arbitrary date selection.

## 5. Integrity and validation

### Offline exporter

`prepare_dashboard_data.py` checks that the local feature bytes match the frozen configuration and that the final metric table refers to the same dataset and configuration. It validates UTC timestamps, regular half-hourly coverage, exact forecast horizons and agreement between historical demand and evaluation targets. It recomputes MAE, RMSE, WAPE, bias and benchmark improvement for all six models. Export generation records source and output SHA-256 fingerprints and checks the exported Parquet round trip.

The `--check-only` mode validates the **original local inputs** and metrics without writing dashboard files. It does not by itself validate the currently published Parquet bytes.

### Dashboard loader

`load_dashboard()` verifies five published artifact fingerprints: both Parquet exports, the frozen configuration, final metrics and the frozen selection source. It verifies schema, file sizes, coverage, protocol, model roles, target alignment and the full metric scorecard. Feature provenance is cross-checked through recorded hashes; the unavailable local feature matrix is not independently rehashed at runtime.

Supplementary diagnostic CSVs are loaded separately and checked by the relevant analytical helpers where applicable. They are not individually fingerprinted by the core loader, and bootstrap or permutation experiments are not recomputed in the UI. Hash consistency establishes integrity relative to the recorded manifest, not authenticity against an external trusted archive.

Git attributes preserve binary PDF and Parquet artifacts and disable text conversion on the three fingerprinted configuration/CSV files so platform line-ending conversion cannot silently change their hashes.

### Test coverage

At application commit `74a424e`, the recorded local regression run passed 135 tests:

| Layer | Tests |
| --- | ---: |
| Research pipeline | 78 |
| Dashboard data access and analytical helpers | 48 |
| Streamlit page smoke tests | 6 |
| Presentation regression tests | 3 |
| Total | 135 |

Page smoke tests establish that the pages execute without application errors in their tested states. They do not exhaustively test every interactive widget state or guarantee hosted deployment compatibility.

## 6. Reproducibility levels

**Published dashboard:** from a checkout containing the completed application and committed artifacts, run the following from the project root:

```bash
uv sync --locked
uv run --locked python -m streamlit run app/Home.py
```

The original raw and processed inputs are not required to launch this dashboard. No live forecasting service is involved.

**Recorded research snapshot:** with the original local processed demand, feature and final prediction files present, verify the exporter inputs without writing outputs:

```bash
uv run --locked python scripts/dashboard/prepare_dashboard_data.py --check-only
```

To regenerate the dashboard exports from those inputs, omit `--check-only`. Regeneration writes dashboard artifacts; preserve the published snapshot and review changed fingerprints before committing any replacements.

**Full research rerun:** use the offline scripts, notebooks and frozen configuration as a guide. Exact reproduction of the recorded experiment additionally requires the original source snapshot, compatible dependencies and matching research settings. Revised upstream data or a changed feature matrix must be treated as a new experiment, not silently substituted for the published snapshot.

## 7. Scope and limitations

The evaluation period was explored in an earlier project version; it is not a completely untouched holdout. Source availability and the effect of subsequent data revisions are not fully established. Statistical comparisons are conditional on the selected historical sample and models. Conditional error patterns, coefficients and permutation importance do not identify causal effects.

The application makes no claim of production monitoring, automated retraining, live forecasts or verified operational savings. See the [technical report](../reports/research_report/GridCast_UK_Research_Report.pdf) for the full methodological discussion and the [dashboard data documentation](../data/dashboard/README.md) for source attribution.
