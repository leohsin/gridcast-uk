# GridCast UK — Data Documentation

## Data Sources

| Source | Description | Resolution |
|---|---|---|
| NESO | Historical Great Britain national electricity demand | 30 minutes |
| Open-Meteo Previous Runs API | Archived regional weather forecasts | 1 hour |

- NESO: https://www.neso.energy/data-portal
- Open-Meteo: https://open-meteo.com/en/docs/previous-runs-api

Weather inputs are archived forecasts at a nominal 24-hour lead time, not realised weather observations.

## Current Research Dataset

Evaluation cutoff: 22 November 2026.

| Dataset | Coverage | Rows | Columns |
|---|---|---:|---:|
| Demand | Jan 2021 – Nov 2026 | 103,296 | 25 |
| Weather | Jan 2024 – Nov 2026 | 202,952 | 7 |
| Features | Jan 2021 – Nov 2026 | 103,296 | 81 |

Weather forecasts cover eight locations:

- London
- Birmingham
- Manchester
- Leeds
- Newcastle
- Cardiff
- Glasgow
- Edinburgh

### Modelling Coverage

Complete regional weather coverage is available
throughout the established modelling period.

| Period | Demand observations | Complete weather observations | Coverage |
|---|---:|---:|---:|
| Training: 7 March – 31 December 2024 | 14,400 | 14,400 | 100% |
| Validation: January – December 2025 | 17,520 | 17,520 | 100% |
| Evaluation: January – 22 November 2026 | 15,648 | 15,648 | 100% |
| Total | 47,568 | 47,568 | 100% |

Missing weather forecasts before the modelling start
date are preserved rather than imputed.

## Directory Structure

```text
data/
├── README.md
├── raw/
│   ├── historic_demand_2021.parquet
│   ├── historic_demand_2022.parquet
│   ├── historic_demand_2023.parquet
│   ├── historic_demand_2024.parquet
│   ├── historic_demand_2025.parquet
│   ├── historic_demand_2026.parquet
│   ├── weather_forecasts_2024_2025_by_location.parquet
│   └── weather_forecasts_2026_by_location.parquet
└── processed/
    ├── demand.parquet
    ├── weather.parquet
    └── features.parquet
```

Raw and processed datasets are excluded from Git version control.

## Reproducing the Data Pipeline

Run all commands from the repository root.

### 1. Install dependencies

```bash
uv sync --locked
```

### 2. Download historical electricity demand

```bash
uv run --locked python scripts/data/download_data.py demand --years 2021 2022 2023 2024 2025 2026
```

### 3. Download regional weather forecasts

Development period:

```bash
uv run --locked python scripts/data/download_data.py weather --start-date 2024-01-01 --end-date 2025-12-31 --label 2024_2025
```

Evaluation period:

```bash
uv run --locked python scripts/data/download_data.py weather --start-date 2026-01-01 --end-date 2026-11-22 --label 2026 --include-next-hour
```

The additional midnight forecast satisfies the current weather preparation boundary check.

### 4. Prepare electricity demand

```bash
uv run --locked python scripts/data/prepare_data.py --source demand --start-year 2021 --end-date 2026-11-22
```

### 5. Prepare regional weather

```bash
uv run --locked python scripts/data/prepare_data.py --source weather --end-date 2026-11-22
```

### 6. Build forecasting features

```bash
uv run --locked python scripts/data/build_features.py
```

## Data Quality

### Electricity Demand

- Validate continuous half-hourly settlement periods.
- Handle daylight-saving transitions using timezone-aware timestamps.
- Reject duplicate timestamps.
- Exclude forecast demand where actual/forecast indicators are available.
- Reject missing, non-finite or non-positive national demand.

### Weather Forecasts

- Validate hourly UTC timestamps across all eight locations.
- Reject duplicate location-timestamp observations.
- Validate cloud cover and wind speed.
- Replace solar radiation outside 0–1,500 W/m² with missing values.
- Retain radiation quality-control flags.
- Preserve unavailable forecasts without automatic imputation.

### Solar Radiation Source Validation

The original implementation used instantaneous solar
radiation forecasts.

Exploratory analysis identified systematic radiation
spikes around sunrise. A solar-position-dependent
plausibility audit identified 326 additional suspicious
forecasts beyond the 32 previously invalid forecasts
within the development period.

Direct API comparisons reproduced the three largest
investigated anomalies, confirming that these values
were present in the upstream API response.

Hourly averaged radiation forecasts were subsequently
evaluated as an alternative and exhibited substantially
more physically consistent behaviour.

The entire radiation series was replaced with
`shortwave_radiation_previous_day1`, preserving a
consistent measurement definition across all observations.

The migration recovered 60 previously incomplete
modelling observations without imputation.

All non-radiation weather values and forecasting
features were verified to remain identical.

The current dataset contains zero radiation values
flagged by the existing numerical quality-control rule.

Full regional weather modelling begins on 7 March 2024 because of limited forecast availability during early 2024.

## Feature Engineering

The forecasting task uses a nominal 24-hour prediction horizon.

The four original baseline configurations are retained
for controlled comparisons:

| Configuration | Features |
|---|---:|
| Conservative demand | 12 |
| Recent demand | 15 |
| Conservative demand + weather | 44 |
| Recent demand + weather | 47 |

Demand lags are aligned using exact UTC timestamps.

Calendar and holiday features use Europe/London local time.

Hourly weather forecasts are aligned to the preceding
hourly timestamp of each half-hourly target without
interpolation.

Temperature, cloud cover and wind speed correspond to
the forecast valid timestamp.

Solar radiation represents the forecast average over
the hour preceding that valid timestamp.

All weather features retain a nominal 24-hour forecast
lead time. Actual historical forecast publication
latency remains unverified.

### Weather Variables

| API variable | Description | Unit |
|---|---|---|
| `temperature_2m_previous_day1` | Forecast temperature at 2 metres | °C |
| `shortwave_radiation_previous_day1` | Forecast average shortwave radiation over the preceding hour | W/m² |
| `cloud_cover_previous_day1` | Forecast cloud cover | % |
| `wind_speed_10m_previous_day1` | Forecast wind speed at 10 metres | km/h |

All weather variables represent archived forecasts
rather than realised weather observations.

## Limitations

Historical source datasets may be revised by their providers. Re-downloading data may therefore produce different values from the original research snapshot.

Historical demand publication timestamps and weather forecast delivery latency are not independently verified.

Recent-demand features assume timely access to historical demand observations. Longer demand lags provide a more conservative research scenario.

The current implementation is a retrospective forecasting proof of concept rather than a verified operational forecasting system.

Pipeline scripts protect existing output files from accidental overwrites. Archive existing datasets before reconstructing them.

## Testing

```bash
uv run --locked python -m pytest -v
```

### Extended Feature Inventory

The forecasting pipeline defines 77 candidate predictors
across seven feature families:

- Calendar features (9)
- Historical demand lags (6)
- Historical demand transformations (12)
- Individual regional weather forecasts (32)
- Nonlinear temperature features (3)
- Spatial weather aggregation (7)
- Calendar and weather interactions (8)

The pipeline defines 22 experimental feature groups
for controlled forecasting comparisons.

See the [Feature Registry](FEATURE_REGISTRY.md)
for detailed definitions, temporal alignment,
missing-value policies and information availability
assumptions.