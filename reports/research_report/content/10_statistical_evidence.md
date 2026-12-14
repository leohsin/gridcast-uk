# Statistical Evidence

## Motivation for statistical comparison

Aggregate forecasting metrics provide point estimates of predictive performance but do not quantify uncertainty surrounding differences between competing models.

Electricity demand forecast errors exhibit temporal dependence because adjacent settlement intervals share similar weather conditions, consumption patterns and historical demand information.

Statistical procedures that assume independent observations may therefore underestimate uncertainty.

A paired moving-block bootstrap framework is implemented to approximate temporal dependence when comparing forecasting accuracy.

## Paired forecast comparisons

Six forecasting comparisons are conducted across the two information availability scenarios.

Within each scenario, the primary model and challenger are compared against their corresponding reference benchmark. Gradient boosting is also compared directly against Ridge regression.

Absolute forecasting loss differences are calculated for identical settlement intervals and aggregated into daily mean loss differences.

The paired structure ensures that competing configurations are assessed under the same realised electricity demand conditions.

Positive mean loss differences indicate that the candidate model achieves lower MAE than the reference model.

## Moving-block bootstrap methodology

Daily paired loss differences are resampled using a circular moving-block bootstrap.

Instead of independently resampling individual settlement intervals or calendar days, consecutive blocks of daily loss differences are sampled together to retain short-range temporal dependence.

The evaluation sample comprises 326 complete UTC days, corresponding to 15,648 half-hourly observations.

For each comparison, 10,000 bootstrap repetitions are performed using a fixed random seed of 42.

The primary analysis uses a seven-day block length to reflect the recurring weekly structure of electricity demand.

Percentile-based 95% confidence intervals are constructed from the resulting bootstrap distributions of mean loss differences.

## Statistical comparison results

All six primary comparisons produce confidence intervals entirely above zero.

The conservative primary Ridge model achieves an absolute MAE reduction of approximately 898.57 MW against its reference benchmark, with a seven-day bootstrap confidence interval of 627.51 to 1,188.62 MW.

The recent-demand primary gradient boosting model achieves an absolute MAE reduction of approximately 1,102.01 MW, with a corresponding confidence interval of 1,001.33 to 1,202.70 MW.

Gradient boosting also achieves positive MAE reductions relative to Ridge under both information availability scenarios.

These results support the observed forecasting improvements under the specified bootstrap procedure.

## Block-length sensitivity

Additional bootstrap experiments use 14-day and 28-day blocks to investigate sensitivity to longer periods of temporal dependence.

All 18 confidence intervals across the six comparisons and three block lengths remain entirely above zero.

The conservative benchmark comparisons exhibit substantially greater sensitivity to block length than the corresponding architecture comparisons.

The confidence interval for conservative Ridge against its reference benchmark becomes approximately 67% wider when the block length increases from seven to 28 days.

Despite this increased uncertainty, the direction of the observed forecasting improvement remains unchanged.

## Statistical limitations

The confidence intervals quantify uncertainty conditional on the fitted forecasting configurations and observed evaluation-period loss differences.

They do not incorporate uncertainty arising from model fitting, feature selection or the complete hyperparameter optimisation procedure.

Circular block resampling approximates temporal dependence but does not fully address seasonality, distributional changes or artificial boundaries introduced by wrapping the evaluation series.

The reported intervals are individual, unadjusted 95% confidence intervals rather than simultaneous confidence intervals across all comparisons.

Furthermore, the evaluation period was previously explored during an earlier project version and cannot be treated as a completely untouched holdout.

The statistical findings therefore provide supporting evidence of historical forecasting improvements under the defined evaluation protocol, rather than guarantees of future forecasting superiority.