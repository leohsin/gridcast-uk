# Conclusions and Future Research

## Research conclusions

GridCast UK investigates 24-hour-ahead electricity demand forecasting in Great Britain through a systematic framework combining historical demand, calendar information and archived regional weather forecasts.

All four frozen machine learning configurations outperform their respective historical forecasting benchmarks during the 2026 evaluation period, achieving MAE reductions ranging from 39.42% to 52.00%.

Recent-demand histogram gradient boosting achieves the strongest observed evaluation performance, with an MAE of approximately 1,017 MW and a WAPE of 3.952%.

Paired moving-block bootstrap comparisons support the observed forecasting improvements across all three tested block lengths.

Beyond aggregate forecasting accuracy, the research establishes several important findings.

Feature representation and model architecture should be evaluated jointly. Ridge regression benefits from explicitly engineered nonlinear and cyclical predictors, while gradient boosting exhibits substantial sensitivity to historical demand summaries and individual demand lags.

Historical demand availability is associated with meaningful differences in forecasting accuracy and fitted model information reliance. The recent-demand configurations achieve stronger evaluation performance, while the conservative configurations provide alternatives under more restrictive information availability assumptions.

Forecasting performance also varies substantially across operating conditions. Midday settlement intervals, strong solar radiation and unusual holiday consumption patterns represent important forecasting challenges.

The Easter forecasting failure demonstrates that substantial aggregate improvements do not guarantee stronger performance during individual events.

Together, these findings highlight the importance of balancing predictive accuracy, information availability, interpretability and forecasting robustness.

## Research limitations

### Information availability

Actual historical demand publication timestamps and weather forecast delivery timestamps are not independently verified. The two forecasting scenarios therefore represent assumed information availability conditions rather than confirmed operational environments.

The documented 21-day publication delay for Historic Demand Data exceeds some of the historical information availability assumptions adopted in this study.

Consequently, the reported forecasting results should be interpreted as retrospective predictive performance under hypothetical information availability conditions, rather than an operationally verified forecasting backtest.

### Source data uncertainty

NESO reports data quality issues affecting 3–13 October 2026 within its separate Demand Data Update publication.

The applicability of this notice to the frozen Historic Demand Data snapshot used in this research has not been independently established.

The original dataset is retained to preserve experimental reproducibility. Internal consistency and record classification checks do not eliminate the possibility of upstream source errors.

### Evaluation independence

The 2026 evaluation period was previously explored during an earlier version of this project. Although the current forecasting configurations are frozen before final evaluation, the period cannot be considered a completely untouched holdout.

Repeated feature selection and hyperparameter optimisation against a common validation period may also introduce validation-period overfitting.

### Temporal coverage and model adaptation

The evaluation covers January to November 2026 rather than a complete calendar year. Winter and autumn are therefore only partially represented.

Model parameters remain fixed throughout the evaluation period. Rolling retraining and adaptation to changing demand distributions are not investigated.

### Statistical and interpretative limitations

Moving-block bootstrap confidence intervals approximate temporal dependence but do not fully account for seasonality, nonstationarity or uncertainty arising from model selection.

Conditional forecasting errors, regression coefficients and permutation importance provide descriptive evidence of model behaviour rather than causal explanations.

The potential contributions of embedded renewable generation, weather forecast uncertainty and unusual consumption patterns remain unverified.

### Operational readiness

The research evaluates historical point forecasts under explicit information availability assumptions.

It does not establish production readiness, verified real-time data availability, operational reliability or the economic benefits of deploying the forecasting models.

## Future research

### Verified operational information availability

Collect historical publication timestamps and actual weather forecast delivery timestamps to construct a more realistic operational forecasting environment.

### Adaptive forecasting

Investigate rolling-window and expanding-window retraining strategies to assess whether model adaptation improves performance under changing electricity demand conditions.

### Embedded renewable generation

Incorporate embedded solar generation, installed photovoltaic capacity and additional distributed generation information to investigate midday forecasting errors.

### Holiday-specific demand representation

Develop richer calendar features representing holiday periods, adjacent working days and unusual consumption patterns.

### Probabilistic forecasting

Extend point forecasts to conditional demand quantiles or prediction intervals, evaluating uncertainty calibration, interval coverage and sharpness.

### Weather forecast uncertainty

Compare archived weather forecasts against realised meteorological observations to investigate how weather forecast errors propagate into electricity demand forecasting errors.

### Independent future evaluation

Evaluate the existing frozen configurations and subsequent research extensions using newly collected observations that have not contributed to exploratory analysis, feature engineering or model selection.

## Final perspective

GridCast UK demonstrates the value of a research-driven approach to applied machine learning, in which data validation, feature engineering, chronological evaluation, statistical uncertainty and model interpretation are integrated into a reproducible experimental framework.

The principal contribution is not simply the identification of a high-performing forecasting model, but the systematic investigation of the conditions under which forecasting improvements are achieved and the limitations that remain.

The resulting framework provides a foundation for developing more reliable, interpretable and operationally informed electricity demand forecasting systems.