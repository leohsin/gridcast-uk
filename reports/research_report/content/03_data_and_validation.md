# Data Acquisition and Validation

## Data sources

GridCast UK integrates two primary data sources: historical national electricity demand and archived regional weather forecasts.

Historical electricity demand is obtained from the National Energy System Operator (NESO). The dataset contains half-hourly national demand observations for Great Britain, measured in megawatts (MW).

Archived weather forecasts are obtained from Open-Meteo's Previous Runs API. Four meteorological variables are considered: temperature, shortwave solar radiation, cloud cover and wind speed.

Archived forecasts are used instead of realised weather observations to approximate the meteorological information available at the forecast origin.

## Temporal and spatial coverage

The electricity demand dataset covers 1 January 2021 to 22 November 2026, comprising 103,296 half-hourly observations.

Weather forecasts are collected across eight locations representing different geographical areas of Great Britain: Birmingham, Cardiff, Edinburgh, Glasgow, Leeds, London, Manchester and Newcastle.

Regional forecasts provide a more detailed representation of spatial weather variation than a single national weather measurement.

The locations are equally weighted when constructing spatially aggregated weather features. Population-weighted or electricity-demand-weighted aggregation is not implemented.

The common modelling dataset begins on 7 March 2024 following weather coverage restrictions and feature availability requirements.

## Data preparation and integrity

A reproducible data processing pipeline standardises timestamps, validates observation uniqueness, examines temporal coverage and aligns historical demand with archived weather forecasts.

UTC timestamps are retained for chronological processing and forecast alignment. UK local time is used when constructing calendar features and investigating electricity consumption patterns.

Daylight saving time transitions are preserved rather than artificially forcing every local calendar day to contain 48 observations.

Hourly archived weather forecasts are aligned with half-hourly electricity demand intervals.

Missing observations and unavailable historical predictors are excluded from the relevant modelling samples rather than filled using future information.

## Solar radiation source investigation

Initial exploratory analysis identified unusually large instantaneous shortwave radiation values that required further investigation.

The affected source variable was examined against the corresponding hourly mean shortwave radiation forecasts.

The investigation motivated a migration from instantaneous radiation to hourly mean radiation, providing a more physically interpretable representation of solar conditions across the forecasting interval.

The remaining weather variables were retained without modification from this source investigation.

This demonstrates the importance of validating the physical meaning and statistical behaviour of external predictors before incorporating them into a forecasting model.

## Demand record provenance

The annual historical demand resources contain 103,296 observations across 2021–2026.

The 2021–2025 resources do not provide a forecast/actual classification field, consistent with their published source schemas. These resources are documented by NESO as historical outturn datasets.

The 2026 resource includes an explicit forecast/actual indicator. Inspection of the frozen raw dataset confirms that all 15,648 records are classified as actual observations, with no forecast-labelled records.

These checks establish record classification where available but do not independently verify the numerical accuracy of every observation.

## Information availability limitations

Historical demand publication timestamps and actual weather forecast delivery timestamps are not independently verified.

Consequently, the dataset supports historical forecasting experiments under explicitly defined information availability assumptions, rather than a fully verified reconstruction of real-time operational information.