# Problem Formulation

## Research motivation

Electricity demand forecasting is a fundamental component of electricity system planning. Reliable forecasts support generation scheduling, reserve allocation and the management of supply-demand imbalances.

National electricity demand exhibits complex temporal behaviour driven by household consumption, commercial activity, seasonal variation, weather conditions and embedded electricity generation. These relationships create forecasting challenges that simple historical demand profiles may not adequately capture.

Machine learning provides an opportunity to model these relationships using multiple information sources. However, predictive accuracy alone is insufficient when the availability and reliability of those information sources cannot be guaranteed.

## Forecasting objective

GridCast UK investigates the prediction of half-hourly national electricity demand in Great Britain, measured in megawatts (MW), at a fixed forecast horizon of 24 hours.

For each target settlement interval, the forecasting model uses information assumed to be available 24 hours before the interval begins.

The objective is to minimise out-of-sample forecasting error while maintaining a transparent and temporally consistent experimental framework.

Forecasts are generated using a rolling forecast origin rather than a single daily issuance schedule.

## Information availability

Historical electricity demand observations can provide substantial predictive value. However, the availability of recent observations depends on data publication processes and operational infrastructure.

To investigate this uncertainty, two forecasting scenarios are considered:

- **Conservative scenario:** restricts historical demand predictors to older observations, representing a more cautious information availability assumption.
- **Recent-demand scenario:** incorporates more recent historical demand observations, assuming that these measurements are available at the forecast origin.

Both scenarios incorporate calendar information and archived regional weather forecasts.

The scenarios represent alternative information assumptions rather than independently verified operational data environments.

## Research questions

1. How much can machine learning improve upon historical demand forecasting benchmarks?
2. Which feature representations improve forecasting accuracy?
3. How does historical demand availability affect predictive performance?
4. Do validation-selected models generalise to a subsequent chronological evaluation period?
5. Under which operating conditions do forecasting models perform well or poorly?
6. Which information sources do the fitted models rely upon?

These questions establish a research framework that extends beyond aggregate predictive accuracy to examine feature engineering, temporal generalisation, forecasting robustness and model interpretation.