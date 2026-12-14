# Experimental Design

## Forecast horizon and temporal alignment

Each forecast predicts national electricity demand for a half-hourly settlement interval exactly 24 elapsed hours after its forecast origin.

Forecast origins advance at half-hourly intervals, producing a rolling-origin forecasting framework. Model parameters remain fixed throughout the final evaluation period.

Temporal alignment is performed using UTC timestamps to maintain a consistent forecast horizon across daylight saving time transitions. Calendar predictors are derived using UK local time to represent local consumption behaviour.

## Information availability scenarios

Two information availability scenarios are developed to investigate the predictive value of historical demand under different publication assumptions.

The conservative scenario restricts historical demand predictors to observations from 14, 21 and 28 days before the target settlement interval. Historical summary statistics are constructed from observations consistent with this restriction.

The recent-demand scenario additionally incorporates demand observations from 24.5 hours, two days and seven days before the target interval, together with corresponding historical summary statistics.

The 24.5-hour lag ensures that the associated half-hourly observation interval has ended by the forecast origin. However, immediate publication of that observation is assumed rather than independently verified.

Both scenarios incorporate calendar information and archived previous-day regional weather forecasts representing nominal 24-hour-ahead meteorological information.

## Chronological model development

The common modelling dataset begins on 7 March 2024.

Model development follows a chronological framework comprising an initial training period, a 2025 validation period and a subsequent 2026 evaluation period.

The validation period is used for benchmark selection, feature ablation, hyperparameter optimisation and model configuration selection.

Random train-test splitting is avoided because it would not preserve the temporal structure of the forecasting problem.

## Training label availability

A conservative 13-day publication buffer is applied after the end of each training target settlement interval.

Training observations are eligible only when their assumed label availability precedes or coincides with the first forecast origin of the relevant subsequent forecasting period.

The combination of the 24-hour forecast horizon and the publication buffer excludes the final 14 calendar days before each validation or evaluation boundary.

This restriction separates the availability assumptions for training labels from those governing historical demand predictors.

NESO's Historic Demand Data documentation specifies publication 21 days in arrears and acknowledges the possibility of retrospective corrections.

The 13-day training label buffer and historical demand lag restrictions adopted in this study therefore represent experimental information availability assumptions rather than verified operational publication constraints.

Neither forecasting scenario establishes that all historical demand inputs would have been accessible at the corresponding forecast origin through the original data publication process.

## Model selection and final evaluation

Mean absolute error is used as the primary validation selection metric.

For each information availability scenario, the strongest validation configuration is designated the primary model, while the strongest configuration from the alternative model architecture is retained as a challenger.

Feature configurations, hyperparameters, reference benchmarks and model roles are recorded in a frozen configuration manifest before final evaluation.

The selected configurations are subsequently fitted using all eligible development observations and evaluated across the common 2026 evaluation sample.

No model parameters, predictors or frozen model roles are changed in response to the final evaluation results.

## Evaluation metrics

Forecasting performance is assessed using mean absolute error, root mean squared error, weighted absolute percentage error and mean signed forecast error.

These metrics provide complementary information about typical forecasting errors, sensitivity to large errors, relative forecasting accuracy and systematic forecast bias.

All configurations are compared using identical evaluation observations.

## Experimental reproducibility

The frozen configuration manifest records feature definitions, model hyperparameters, evaluation boundaries, information availability assumptions and source artifact fingerprints.

Automated verification checks confirm temporal alignment, dataset consistency, feature coverage and agreement between stored predictions and reported evaluation metrics.

Although the current protocol preserves chronological separation and frozen model selection, the 2026 evaluation period was previously explored during an earlier project version. It is therefore not considered a completely untouched holdout.