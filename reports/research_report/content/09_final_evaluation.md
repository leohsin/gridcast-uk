# Final Forecasting Evaluation

## Evaluation framework

The four frozen machine learning configurations are fitted using 31,248 eligible development observations and evaluated across 15,648 half-hourly settlement intervals between 1 January and 22 November 2026.

All configurations generate forecasts for identical target observations using a fixed 24-hour forecast horizon.

Model parameters remain fixed throughout the evaluation period. No additional feature selection, hyperparameter optimisation or model adaptation is performed.

## Conservative forecasting performance

Under the conservative information availability scenario, the three-week historical demand average achieves an evaluation MAE of 2,279.35 MW.

The validation-selected Ridge model reduces MAE to 1,380.77 MW, representing a 39.42% improvement against the reference benchmark.

The gradient boosting challenger achieves a lower MAE of 1,145.51 MW and a WAPE of 4.450%, corresponding to a 49.74% improvement against the benchmark.

Both machine learning configurations demonstrate substantial predictive improvements despite restrictions on historical demand availability.

## Recent-demand forecasting performance

Under the recent-demand scenario, the 24.5-hour persistence benchmark achieves an evaluation MAE of 2,119.34 MW.

Ridge regression reduces MAE to 1,170.06 MW, representing a 44.79% improvement.

The primary histogram gradient boosting model achieves the strongest observed forecasting performance across all evaluated configurations, with an MAE of 1,017.32 MW, RMSE of 1,376.81 MW and WAPE of 3.952%.

This represents a 52.00% reduction in MAE relative to the persistence benchmark.

## Temporal generalisation and architecture rankings

Both primary models outperform their corresponding historical benchmarks during the subsequent evaluation period.

However, the conservative architecture ranking changes between validation and final evaluation.

Although Ridge achieves slightly lower validation MAE, conservative gradient boosting achieves approximately 17.04% lower evaluation MAE than Ridge.

Under the recent-demand scenario, gradient boosting retains its validation advantage and achieves approximately 13.05% lower evaluation MAE than Ridge.

These findings illustrate that validation-based architecture rankings do not necessarily remain stable across different forecasting periods.

The original primary and challenger designations are retained to preserve the distinction between prospective model selection and retrospective performance assessment.

## Information availability and predictive accuracy

Both recent-demand machine learning configurations achieve lower evaluation MAE than their corresponding conservative configurations.

The recent-demand boosting model achieves approximately 11.19% lower MAE than conservative boosting, while recent-demand Ridge achieves approximately 15.26% lower MAE than conservative Ridge.

These comparisons demonstrate the observed performance advantage of the recent-demand configurations.

However, differences in selected feature representations and hyperparameters prevent the isolated effect of historical demand recency from being established.

## Forecast bias and residual errors

All four fitted models exhibit relatively small aggregate signed forecasting errors compared with their MAE.

The recent-demand boosting model exhibits a mean overprediction of approximately 25.88 MW across the complete evaluation sample.

However, small aggregate bias may conceal substantial positive and negative errors under different operating conditions.

The subsequent statistical and diagnostic analyses investigate the reliability, temporal variation and conditional limitations of these forecasting improvements.