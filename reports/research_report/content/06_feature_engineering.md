# Feature Engineering

The feature engineering framework transforms historical electricity demand, calendar information and archived regional weather forecasts into 77 candidate predictors.

Features are constructed according to the information availability assumptions established in the experimental design. Alternative feature representations are subsequently evaluated across Ridge regression and histogram gradient boosting.

## Calendar features

Nine calendar predictors represent recurring temporal patterns in electricity consumption.

Time of day, day of week and month are encoded using sine and cosine transformations. Cyclical encoding preserves continuity between adjacent observations at periodic boundaries, such as midnight and the transition between December and January.

Additional binary indicators represent weekends, public holidays in England and Wales, and public holidays in Scotland.

## Historical demand features

Six historical demand lags represent electricity consumption at different temporal distances from the target settlement interval.

The conservative scenario uses 14-day, 21-day and 28-day demand lags. The recent-demand scenario additionally considers 24.5-hour, two-day and seven-day lags.

Twelve historical summary predictors represent rolling demand means, rolling standard deviations, weekly historical averages and changes in historical consumption.

Separate historical feature definitions are maintained for the two information availability scenarios. Rolling statistics use complete historical windows anchored to the corresponding permissible demand lag.

These features capture recent or historical demand levels, recurring weekly behaviour and changes in electricity consumption without incorporating observations beyond the assumed information boundary.

## Regional weather features

Four archived weather forecast variables are retained across eight geographical locations, producing 32 regional weather predictors.

These predictors preserve geographical differences in temperature, solar radiation, cloud cover and wind speed.

Spatially aggregated representations are also constructed using equal-weighted regional means and population standard deviations. These features provide a more compact representation of national weather conditions and geographical dispersion.

## Nonlinear temperature transformations

Heating and cooling deviation features are constructed from the regional mean forecast temperature.

Heating deviation measures the magnitude by which temperature falls below 15°C, while cooling deviation measures the magnitude by which temperature exceeds 21°C.

These piecewise-linear transformations enable Ridge regression to represent different temperature-dependent forecasting relationships without requiring a nonlinear model architecture.

The selected thresholds are informed by exploratory analysis and are not interpreted as independently estimated physical temperature thresholds.

## Interaction features

Eight interaction predictors represent relationships between calendar information and other model inputs.

Weekend indicators, heating deviations, cooling deviations and mean solar radiation are multiplied by cyclical hour features.

These interactions allow the fitted relationship between a predictor and electricity demand to vary throughout the day.

For example, solar radiation may have different predictive relevance during morning and afternoon settlement intervals.

## Alternative feature representations

The 77 candidate predictors are organised into 22 registered feature configurations across the two information availability scenarios.

These configurations investigate alternative combinations of regional weather, spatial aggregation, historical demand statistics, nonlinear temperature transformations and explicit interaction features.

The objective is to identify effective predictor representations for each model architecture rather than assume that including every available feature produces the strongest forecasts.

## Model-specific preprocessing

Ridge regression uses standardised predictors, with scaling parameters estimated exclusively from eligible training observations.

Histogram gradient boosting uses the original feature scales because its tree-based splitting mechanism does not require predictor standardisation.

All preprocessing and feature selection decisions are incorporated into the chronological model development framework.