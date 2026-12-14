# Executive Summary

Accurate electricity demand forecasting supports electricity system planning, resource allocation and operational decision-making. However, changing consumption patterns, weather conditions and uncertainty surrounding data availability make reliable short-term forecasting challenging.

GridCast UK investigates whether machine learning can improve 24-hour-ahead forecasts of half-hourly national electricity demand in Great Britain. The study combines historical electricity demand from the National Energy System Operator (NESO), archived weather forecasts from Open-Meteo and engineered calendar features.

Two information availability scenarios are developed to distinguish forecasting under restrictive historical demand availability from forecasting with more recent demand observations. Ridge regression and histogram gradient boosting are evaluated through a systematic research framework comprising 77 candidate predictors, 44 feature ablation experiments and 213 hyperparameter search experiments.

Four forecasting configurations are selected using chronological validation and subsequently evaluated across 15,648 half-hourly observations between 1 January and 22 November 2026.

## Principal findings

- All four selected machine learning configurations outperform their corresponding historical forecasting benchmarks, achieving MAE reductions of 39.42% to 52.00%.
- Recent-demand histogram gradient boosting achieves the strongest evaluation performance, with an MAE of 1,017 MW and a weighted absolute percentage error of 3.952%.
- Paired moving-block bootstrap comparisons support the observed benchmark improvements across all three tested block lengths.
- Adding regional weather forecasts reduces validation MAE by approximately 18% to 31% across matched initial model configurations.
- Forecasting accuracy deteriorates around midday, under strong solar radiation and during unusual holiday consumption patterns.

Model interpretation identifies recent historical demand as the dominant information family in the recent-demand configurations, while temperature and solar radiation emerge as the most influential weather information families under grouped permutation.

The findings demonstrate the importance of combining predictive accuracy with information availability, feature engineering and robustness analysis. Historical data publication and weather forecast delivery times are not independently verified, and the evaluation period was previously explored during an earlier project version. The results therefore demonstrate historical forecasting performance under explicit assumptions rather than verified live operational performance.

GridCast UK provides a reproducible research framework for investigating these trade-offs and developing more reliable electricity demand forecasting applications.