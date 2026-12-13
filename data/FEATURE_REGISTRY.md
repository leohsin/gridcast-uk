# Feature Registry

## 1. Forecasting Objective

Predict half-hourly national electricity demand in Great Britain
at a nominal forecasting horizon of 24 hours.

- Target: `national_demand_mw`
- Target timestamp: `settlement_start`
- Forecast origin: target timestamp minus 24 elapsed hours
- Calendar timezone: Europe/London
- Historical alignment timezone: UTC
- Target unit: MW
- Forecast frequency: 30 minutes

All predictors must be constructed using information assumed
to be available at the nominal forecast origin.

Actual historical demand and weather forecast publication
latencies remain unverified.

## 2. Dataset Schema

The canonical feature dataset contains 77 candidate predictors
and four metadata and target columns.

| Column | Description |
|---|---|
| settlement_start | Target settlement interval start |
| forecast_origin | Nominal forecast issue timestamp |
| weather_valid_time | Preceding hourly weather valid timestamp |
| national_demand_mw | Observed national electricity demand |

None of these four columns is directly included as a model
predictor.

The explicit predictor allowlists are maintained in:

`src/gridcast_uk/features/feature_config.py`

## 3. Calendar Features (9)

Calendar predictors are derived from the target settlement
timestamp expressed in GB local time.

| Feature | Definition |
|---|---|
| hour_sin | sin(2π × fractional hour / 24) |
| hour_cos | cos(2π × fractional hour / 24) |
| day_of_week_sin | sin(2π × weekday index / 7) |
| day_of_week_cos | cos(2π × weekday index / 7) |
| month_sin | sin(2π × (month - 1) / 12) |
| month_cos | cos(2π × (month - 1) / 12) |
| is_weekend | Saturday or Sunday indicator |
| is_england_wales_holiday | England and Wales bank holiday indicator |
| is_scotland_holiday | Scotland bank holiday indicator |

Weekday indices range from zero (Monday) to six (Sunday).

Holiday indicators retain official substitute bank holidays.

Calendar features are assumed to be known in advance.

## 4. Original Demand Lags (6)

Historical demand is retrieved using exact elapsed-time
differences in UTC.

| Feature | Target-relative lag | Scenario |
|---|---:|---|
| demand_lag_24_5h_mw | 24.5 hours | Recent |
| demand_lag_2d_mw | 48 hours | Recent |
| demand_lag_7d_mw | 168 hours | Recent |
| demand_lag_14d_mw | 336 hours | Conservative |
| demand_lag_21d_mw | 504 hours | Conservative |
| demand_lag_28d_mw | 672 hours | Conservative |

Each historical settlement interval must have ended no later
than the nominal forecast origin.

Two information availability scenarios are maintained:

- Conservative: uses demand lags of at least 14 days.
- Recent: additionally uses more recent demand observations.

The conservative scenario provides a larger allowance for
potential publication delays, but does not independently
guarantee historical data availability.

## 5. Historical Demand Transformations (12)

Rolling statistics are calculated from previously aligned
historical demand lag columns.

| Scenario | Latest source interval |
|---|---|
| Conservative | Target minus 14 days |
| Recent | Target minus 24.5 hours |

### 5.1 Rolling Statistics (8)

| Feature | Definition |
|---|---|
| demand_conservative_mean_24h_mw | Conservative 48-observation mean |
| demand_conservative_std_24h_mw | Conservative 48-observation population std |
| demand_conservative_mean_7d_mw | Conservative 336-observation mean |
| demand_conservative_std_7d_mw | Conservative 336-observation population std |
| demand_recent_mean_24h_mw | Recent 48-observation mean |
| demand_recent_std_24h_mw | Recent 48-observation population std |
| demand_recent_mean_7d_mw | Recent 336-observation mean |
| demand_recent_std_7d_mw | Recent 336-observation population std |

All rolling windows require complete historical observations.

Population standard deviation uses ddof=0.

### 5.2 Weekly Historical Averages (2)

| Feature | Definition |
|---|---|
| demand_conservative_weekly_mean_mw | Mean of 14d, 21d and 28d lags |
| demand_recent_weekly_mean_mw | Mean of 7d, 14d, 21d and 28d lags |

Partial historical averages are not permitted.

### 5.3 Historical Demand Changes (2)

| Feature | Definition |
|---|---|
| demand_conservative_change_14d_mw | 14d lag minus 28d lag |
| demand_recent_change_7d_mw | 7d lag minus 14d lag |

## 6. Individual Regional Weather Forecasts (32)

Weather predictors originate from archived Open-Meteo
previous-day forecasts.

Eight locations are used:

- Birmingham
- Cardiff
- Edinburgh
- Glasgow
- Leeds
- London
- Manchester
- Newcastle

Each location contributes four predictors.

| Feature suffix | Source variable | Unit |
|---|---|---|
| temperature_c | temperature_2m_previous_day1 | °C |
| shortwave_radiation | shortwave_radiation_previous_day1 | W/m² |
| cloud_cover_pct | cloud_cover_previous_day1 | % |
| wind_speed | wind_speed_10m_previous_day1 | km/h |

Feature names follow the convention:

`{location}_{feature_suffix}`

For example:

- london_temperature_c
- london_shortwave_radiation
- london_cloud_cover_pct
- london_wind_speed

The combination of eight locations and four weather variables
produces 32 individual regional predictors.

Solar radiation represents the forecast average over the
preceding hour rather than an instantaneous forecast.

Weather forecasts are aligned to the preceding hourly UTC
timestamp without interpolation.

Archived forecast lead times provide nominal availability
information, not verified historical delivery timestamps.

## 7. Nonlinear Temperature Features (3)

| Feature | Definition |
|---|---|
| temperature_mean_c | Equally weighted mean across eight locations |
| temperature_heating_deviation_c | max(15 - mean temperature, 0) |
| temperature_cooling_deviation_c | max(mean temperature - 21, 0) |

The thresholds of 15°C and 21°C are motivated by
development-period exploratory analysis.

They are candidate modelling assumptions rather than
optimised thresholds or established physical requirements.

## 8. Spatial Weather Features (7)

| Feature | Definition |
|---|---|
| temperature_spatial_std_c | Regional temperature population std |
| shortwave_radiation_mean_wm2 | Regional mean solar radiation |
| shortwave_radiation_spatial_std_wm2 | Regional solar radiation population std |
| cloud_cover_mean_pct | Regional mean cloud cover |
| cloud_cover_spatial_std_pct | Regional cloud cover population std |
| wind_speed_mean_kmh | Regional mean wind speed |
| wind_speed_spatial_std_kmh | Regional wind speed population std |

All regional aggregates require complete observations from
the eight selected locations for the corresponding variable.

Locations are equally weighted.

Spatial standard deviations describe geographical variation
at a single timestamp rather than temporal variability.

The selected locations are not a demand-weighted national
weather representation.

## 9. Interaction Features (8)

Interactions are constructed after aligning hourly weather
forecasts with half-hourly demand and calendar features.

| Feature | Definition |
|---|---|
| weekend_x_hour_sin | is_weekend × hour_sin |
| weekend_x_hour_cos | is_weekend × hour_cos |
| heating_x_hour_sin | heating deviation × hour_sin |
| heating_x_hour_cos | heating deviation × hour_cos |
| cooling_x_hour_sin | cooling deviation × hour_sin |
| cooling_x_hour_cos | cooling deviation × hour_cos |
| radiation_x_hour_sin | mean solar radiation × hour_sin |
| radiation_x_hour_cos | mean solar radiation × hour_cos |

These features allow calendar and weather effects to vary
throughout the daily demand cycle.

No interaction uses observed target demand.

## 10. Experimental Feature Groups

The following configurations enable controlled comparisons
between information availability assumptions and weather
representations.

| Configuration | Conservative | Recent demand |
|---|---:|---:|
| Original demand features | 12 | 15 |
| Original demand + regional weather | 44 | 47 |
| Extended demand features | 18 | 27 |
| Extended demand + regional weather | 50 | 59 |
| Regional weather + nonlinear temperature | 53 | 62 |
| Regional weather means | 22 | 31 |
| Weather means + dispersion | 26 | 35 |
| Weather means + nonlinear temperature | 24 | 33 |
| Weather means + dispersion + nonlinear temperature | 28 | 37 |
| Extended demand + calendar interactions | 20 | 29 |
| Compact weather representation + interactions | 36 | 45 |

There are 22 explicitly defined experimental feature groups.

Exact group names and predictor membership are maintained
in FEATURE_GROUPS within feature_config.py.

Individual models use explicitly assigned feature groups
rather than automatically using all 77 candidate predictors.

## 11. Missing-Value Policy

- Preserve missing historical demand during lag warm-up.
- Require complete rolling windows.
- Do not calculate partial regional averages.
- Preserve unavailable weather forecasts.
- Treat zero solar radiation as a valid forecast.
- Propagate missing values through derived features.
- Do not impute missing values during feature construction.

Model comparisons involving weather will use a common
complete-case modelling sample.

## 12. Validation and Temporal Integrity

Feature construction is validated through:

- Exact UTC historical demand alignment.
- Settlement interval completion checks.
- Nominal weather forecast timing checks.
- Explicit model predictor allowlists.
- Duplicate timestamp detection.
- Infinite-value detection.
- Mathematical correctness tests.
- Future observation perturbation tests.
- Missing-value propagation tests.
- Daylight saving time alignment tests.
- Target independence tests for weather interactions.

These checks establish nominal temporal integrity under
the documented information availability assumptions.

They do not establish verified real-time data availability.

## 13. Modelling Periods

| Period | Role | Complete observations |
|---|---|---:|
| 2024-03-07 to 2024-12-31 | Training | 14,400 |
| 2025-01-01 to 2025-12-31 | Validation | 17,520 |
| 2026-01-01 to 2026-11-22 | Evaluation | 15,648 |
| Total | | 47,568 |

Training and validation must respect label availability
at model fitting boundaries.

The 2026 period was examined during earlier versions of
the project and is not a strictly untouched holdout.

Feature selection and hyperparameter optimisation will
be conducted using the development periods.

## 14. Implementation

| Module | Responsibility |
|---|---|
| feature_config.py | Shared configuration and feature groups |
| demand_features.py | Calendar and historical demand features |
| weather_features.py | Regional and derived weather predictors |
| interaction_features.py | Calendar and weather interactions |
| scripts/data/build_features.py | Construction, alignment and validation |

Feature engineering is deterministic.

Any fitted preprocessing transformations, including scaling,
must be estimated exclusively from the appropriate training
sample during model development.