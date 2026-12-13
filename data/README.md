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
| Features | Jan 2021 – Nov 2026 | 103,296 | 51 |

Weather forecasts cover eight locations:

- London
- Birmingham
- Manchester
- Leeds
- Newcastle
- Cardiff
- Glasgow
- Edinburgh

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

The current dataset contains 33 flagged radiation observations.

Full regional weather modelling begins on 7 March 2024 because of limited forecast availability during early 2024.

## Feature Engineering

The forecasting task uses a nominal 24-hour prediction horizon.

Four feature configurations are available:

| Configuration | Features |
|---|---:|
| Conservative demand | 12 |
| Recent demand | 15 |
| Conservative demand + weather | 44 |
| Recent demand + weather | 47 |

Demand lags are aligned using exact UTC timestamps.

Calendar and holiday features use Europe/London local time.

Hourly weather forecasts are aligned to the preceding hour of each half-hourly target without interpolation.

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
