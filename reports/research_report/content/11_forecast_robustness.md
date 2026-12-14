# Forecast Robustness

Aggregate forecasting metrics can conceal systematic weaknesses under specific operating conditions. Forecasting performance is therefore examined across months, seasons, settlement intervals, calendar categories, realised demand levels and forecast weather conditions.

## Temporal forecasting stability

Gradient boosting achieves lower monthly MAE than Ridge regression in every evaluated month under both information availability scenarios.

However, machine learning does not consistently outperform historical benchmarks under all conditions. Conservative Ridge performs worse than its historical reference benchmark during July, while conservative gradient boosting achieves only a marginal improvement.

All four fitted models achieve their lowest seasonal WAPE during winter. Higher winter electricity demand contributes to this result through the denominator of WAPE, demonstrating the importance of considering absolute and relative forecasting errors together.

## Intraday forecasting performance

All four fitted models experience their highest time-slot MAE between 10:30 and 13:00 UK local time.

Forecasting accuracy is generally stronger overnight, while errors increase during late morning and early afternoon.

Signed forecasting errors reveal a broad tendency to underestimate overnight and evening demand while overestimating midday and afternoon demand.

These patterns indicate that small aggregate forecasting bias can conceal substantial systematic errors across the intraday demand profile.

## Calendar-related forecasting performance

Conservative Ridge exhibits substantially higher MAE during bank holidays than during ordinary weekdays.

Conservative gradient boosting achieves approximately 45.47% lower bank holiday MAE than conservative Ridge, demonstrating that relative architecture performance can vary across calendar categories.

However, the evaluation sample contains only nine bank holiday dates. These findings should therefore be interpreted as exploratory evidence rather than a general conclusion about holiday forecasting performance.

## Demand-dependent forecasting errors

All four fitted models exhibit their highest demand-band WAPE when realised electricity demand falls below 20 GW.

Forecasts also tend to overestimate low realised demand and underestimate high realised demand.

These patterns are consistent with predictions being less extreme than realised outcomes. However, conditioning on realised demand can produce such relationships even for well-calibrated conditional-mean forecasts.

The analysis identifies important forecasting behaviour without independently establishing model misspecification.

## Weather-dependent forecasting errors

Forecasting accuracy varies substantially across weather conditions.

Solar radiation produces one of the clearest conditional error patterns. The recent-demand gradient boosting model achieves an MAE of approximately 715 MW under zero-radiation conditions, compared with 1,646 MW when forecast regional mean radiation exceeds 500 W/m².

This represents an increase of approximately 130.22%.

All four fitted models exhibit positive mean forecast bias under the highest radiation condition, consistent with the broader tendency towards midday overprediction.

Embedded photovoltaic generation provides one possible explanation because it can reduce electricity demand measured by the national grid.

Although NESO provides estimated embedded solar generation and capacity data, these variables are not incorporated into the current forecasting models or diagnostic analysis.

The relationship between embedded generation, weather forecast uncertainty and the observed forecasting errors therefore remains unverified.

The observed relationships therefore remain descriptive rather than causal.

## Conditional model ranking reversals

Although gradient boosting achieves stronger aggregate evaluation performance, Ridge regression outperforms boosting under selected weather conditions.

When regional mean forecast solar radiation exceeds 500 W/m², Ridge achieves lower MAE in both information availability scenarios.

Under the recent-demand scenario, Ridge achieves approximately 14.89% lower MAE than gradient boosting within this radiation condition.

Recent-demand Ridge also achieves lower MAE when forecast regional mean temperature reaches 21°C or above.

These findings demonstrate that aggregate model rankings do not necessarily persist across all operating conditions.

## Implications for forecasting reliability

The conditional analysis identifies midday forecasting errors, extreme demand conditions, high solar radiation and unusual calendar-related consumption patterns as important areas for further research.

The results motivate investigation of embedded renewable generation, weather forecast uncertainty, holiday-specific predictors and forecast calibration.

No condition-specific model switching or retrospective model adjustments are implemented using these evaluation-period findings. Such extensions would require independent future evaluation.