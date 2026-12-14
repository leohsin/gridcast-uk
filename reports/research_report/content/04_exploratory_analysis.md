# Exploratory Data Analysis

Exploratory analysis is conducted using development-period observations, excluding the 2026 evaluation period from the current exploratory feature design process. The analysis investigates temporal demand patterns, calendar effects and relationships between archived weather forecasts and electricity demand.

## Long-term demand variation

Annual mean national electricity demand decreases from approximately 28.35 GW in 2021 to 26.16 GW in 2025, representing a reduction of 7.72%.

This variation illustrates that electricity demand distributions are not necessarily stable over time. Forecasting models must account for changing demand levels rather than relying exclusively on fixed historical averages.

These findings motivate the inclusion of historical demand lags, rolling demand statistics and chronological model evaluation.

## Seasonal and intraday demand patterns

Electricity demand exhibits substantial seasonal variation. Average winter demand reaches approximately 31.22 GW, compared with 22.92 GW during summer.

Intraday demand profiles also differ across seasons, reflecting changes in consumption behaviour, daylight duration and weather-dependent electricity demand.

These observations motivate cyclical representations of time of day and month, together with interactions between calendar and weather predictors.

## Calendar-related consumption behaviour

Average weekday demand is approximately 27.70 GW, compared with 24.47 GW during weekends and 25.09 GW during public holidays.

Differences are also evident in the shape of intraday demand profiles, rather than simply their average levels.

Calendar indicators and interactions are therefore introduced to represent recurring changes in electricity consumption associated with working days, weekends and public holidays.

## Temperature and electricity demand

Regional mean forecast temperature exhibits a negative marginal relationship with national electricity demand, with Pearson and Spearman correlations of approximately -0.41 and -0.37, respectively.

However, the relationship is nonlinear and varies across seasons and times of day.

Temperature deviations below 15°C and above 21°C are introduced as engineered heating and cooling predictors. These thresholds provide interpretable feature transformations rather than independently estimated physical demand thresholds.

## Solar radiation and other weather variables

The relationship between forecast solar radiation and national electricity demand varies across intraday periods.

This motivates the inclusion of regional radiation forecasts, spatially aggregated radiation features and radiation-calendar interactions.

Wind speed and cloud cover exhibit comparatively weaker marginal relationships with electricity demand. However, weak marginal correlation does not necessarily imply limited predictive value within a multivariate forecasting model.

All four weather variables are therefore retained for subsequent feature ablation and model development.

## Implications for model development

The exploratory findings motivate three complementary predictor families: calendar information, historical demand information and regional weather forecasts.

Both linear and nonlinear modelling architectures are investigated to assess whether explicit feature engineering or flexible nonlinear models provide stronger forecasting performance.

The exploratory relationships remain descriptive and are not interpreted as causal effects.