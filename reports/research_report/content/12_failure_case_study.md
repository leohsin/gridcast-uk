# Forecast Failure Case Studies

## Case study selection

Individual forecasting failures are investigated to complement the aggregate and conditional evaluation results.

The ten largest absolute settlement-interval errors and five highest-MAE calendar days are identified for each fitted forecasting configuration.

Three case studies are selected retrospectively: winter demand conditions during 5–9 January, Easter weekend during 5–6 April and summer forecasting difficulties on 26 June 2026.

These cases provide diagnostic evidence of model limitations rather than independent validation experiments.

## Easter weekend: a shared forecasting failure

Easter Sunday, 5 April 2026, is identified as one of the five most difficult forecasting days by all four fitted machine learning configurations.

The forecast profiles reveal substantial afternoon overprediction across both information availability scenarios. Although the models capture the general daily demand pattern, they struggle to reproduce the magnitude of the observed afternoon reduction in electricity demand.

All ten of the recent-demand gradient boosting model's largest individual absolute forecasting errors occur during Easter Sunday or Easter Monday. Every one of these errors involves overprediction.

The largest individual error occurs at 14:30 UK local time on Easter Sunday, when actual electricity demand is approximately 16.29 GW and the model predicts 24.56 GW.

This represents an absolute forecasting error of approximately 8.27 GW and an overprediction of 50.76%.

## Deterioration in forecasting performance

The recent-demand gradient boosting model achieves an overall evaluation WAPE of 3.952%.

During Easter Sunday, its daily WAPE increases to 16.208%, while Easter Monday produces a daily WAPE of 13.053%.

On Easter Monday, the model also achieves approximately 7.38% higher MAE than its naive persistence benchmark.

These results demonstrate that substantial aggregate forecasting improvements do not guarantee stronger performance during unusual consumption conditions.

## Potential explanatory mechanisms

Several factors may contribute to the Easter forecasting failure:

- Holiday-specific consumption patterns that differ from ordinary weekends and weekdays.
- Limited historical examples of comparable holiday conditions.
- Weather-dependent changes in electricity consumption.
- Embedded photovoltaic generation reducing electricity demand measured by the national grid.

The available evidence does not establish the individual contributions of these mechanisms.

Although the forecasting errors are consistent with the broader midday and radiation-dependent bias patterns, additional data would be required to investigate their causes.

## Winter demand conditions

During 5–9 January, the fitted models generally underestimate electricity demand, particularly during periods of high daytime consumption.

Actual demand reaches 47.38 GW on 5 January, when the mean forecast temperature is approximately -1°C.

The conservative historical benchmark exhibits persistent underprediction throughout the period.

Conservative gradient boosting substantially reduces these errors, achieving MAE reductions exceeding 80% against its benchmark on both 8 and 9 January.

This case illustrates the limitations of relying exclusively on older historical demand observations during changing winter consumption conditions.

## Summer forecasting difficulties

On 26 June, mean forecast temperature reaches approximately 23.56°C, while maximum regional mean forecast solar radiation exceeds 750 W/m².

All four fitted models exhibit sustained underprediction throughout much of the day.

This contrasts with the average overprediction observed under high-radiation conditions in the conditional error analysis.

Both recent-demand machine learning configurations also perform worse than the persistence benchmark on this date.

The case demonstrates that aggregate conditional relationships do not necessarily describe individual forecasting events.

## Implications for forecasting reliability

The case studies highlight the importance of monitoring forecasting performance across individual settlement intervals, complete calendar days and unusual operating conditions.

Potential improvements include richer holiday representations, explicit embedded renewable generation predictors, weather forecast uncertainty modelling and probabilistic forecasting.

These extensions are reserved for future research and would require independent evaluation. No retrospective adjustments are made to the existing frozen models.