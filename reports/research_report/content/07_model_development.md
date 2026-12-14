# Model Development

## Historical forecasting benchmarks

Eight naive forecasting configurations are evaluated across the two information availability scenarios to establish meaningful reference benchmarks.

These configurations use historical electricity demand observations and averages to represent recurring consumption patterns without requiring machine learning.

All benchmark configurations are compared using the same chronological validation sample and mean absolute error as the primary selection metric.

The three-week historical demand average achieves the strongest conservative benchmark performance, with a validation MAE of 2,324 MW.

Under the recent-demand scenario, 24.5-hour persistence achieves the strongest benchmark performance, with a validation MAE of 2,008 MW.

These configurations are retained as the scenario-specific reference benchmarks throughout subsequent model development and final evaluation.

## Ridge regression

Ridge regression provides a regularised linear forecasting model that balances predictive accuracy with interpretability.

The model introduces an L2 penalty on regression coefficients to reduce sensitivity to correlated predictors and limit excessive coefficient magnitudes.

All predictors are standardised using statistics estimated exclusively from eligible training observations.

Ridge regression is particularly relevant to this research because the feature space contains overlapping historical demand statistics, correlated regional weather forecasts and explicitly engineered interaction features.

Although Ridge is linear in its fitted coefficients, nonlinear predictor transformations enable it to represent more complex temperature-dependent and intraday demand relationships.

## Histogram gradient boosting

Histogram gradient boosting provides a flexible nonlinear alternative to Ridge regression.

The model constructs an additive ensemble of regression trees, with successive trees learning to correct errors made by the existing ensemble.

Continuous predictor values are grouped into histogram bins to improve the computational efficiency of tree construction.

The architecture can represent nonlinear relationships and interactions without requiring all such relationships to be explicitly specified during feature engineering.

Squared-error loss is used during model fitting, while MAE remains the primary criterion for validation-based configuration selection.

## Initial forecasting experiments

Initial experiments compare calendar and historical demand predictors against configurations that additionally incorporate regional weather forecasts.

Both predictor representations are evaluated using Ridge regression and histogram gradient boosting under each information availability scenario.

This matched experimental structure investigates whether archived weather forecasts provide predictive value beyond calendar information and historical demand alone.

Adding regional weather forecasts reduces validation MAE by approximately 18% to 31% across the four matched scenario-architecture comparisons.

These results establish the predictive relevance of weather information and motivate further investigation of alternative weather representations, historical demand statistics and nonlinear feature transformations.

## Model development strategy

Ridge regression and histogram gradient boosting provide complementary approaches to the forecasting problem.

Ridge evaluates the effectiveness of domain-informed feature engineering within a regularised linear framework, while gradient boosting investigates the predictive benefits of flexible nonlinear modelling.

Subsequent experiments jointly evaluate feature representation and model architecture rather than treating model selection and feature engineering as independent decisions.

All development experiments remain restricted to the designated chronological training and validation samples.