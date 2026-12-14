# Model Interpretation

## Interpretation framework

Three complementary methods are used to investigate the behaviour of the four frozen forecasting configurations: standardised Ridge regression coefficients, grouped permutation importance and individual permutation importance.

The analysis comprises 81 Ridge coefficient estimates, 32 grouped importance estimates and 193 individual importance estimates, supported by a total of 1,285 permutation experiments.

Model interpretation is performed without modifying the frozen forecasting configurations.

## Ridge regression coefficients

Standardised Ridge coefficients represent the change in predicted electricity demand associated with a one-training-standard-deviation increase in a predictor, holding other model inputs constant.

Cyclical hour features and heating deviation exhibit some of the largest absolute coefficients across both Ridge configurations.

In the recent-demand Ridge model, the 24.5-hour demand lag also emerges as one of the largest positive coefficients.

These findings complement the feature ablation experiments, demonstrating the relevance of domain-informed calendar representations and nonlinear temperature transformations within a regularised linear architecture.

However, correlated predictors and deterministic feature relationships complicate coefficient interpretation. The coefficients are not interpreted as causal effects.

## Grouped permutation importance

Grouped permutation importance measures the increase in evaluation MAE when related predictors are jointly shuffled using identical random row permutations.

Affected deterministic interaction features are recalculated to maintain consistency within the perturbed representation.

Ten repetitions are performed for each model-group combination.

Three broad information families are investigated: calendar information, historical demand information and weather information.

Under the conservative scenario, all three families exhibit substantial permutation importance.

When recent historical demand becomes available, historical demand emerges as the dominant information family for both model architectures, while sensitivity to calendar and weather information decreases.

These differences are consistent with overlapping predictive information across feature families, although comparisons between separately optimised configurations do not isolate the effect of information recency.

## Dependence on recent historical demand

The recent-demand gradient boosting model exhibits substantial sensitivity to the disruption of recent historical demand predictors.

Permuting the recent historical demand subfamily increases MAE by approximately 3,853 MW, compared with approximately 37 MW for older historical demand predictors.

The 24.5-hour demand lag, recent weekly demand average and seven-day demand lag also constitute its three highest individual permutation importance predictors.

These findings highlight the relevance of timely historical demand availability when considering potential forecasting applications.

However, permutation importance does not directly estimate forecasting performance during an operational data outage.

## Weather information

Temperature and solar radiation emerge as the two most important weather information subfamilies across all four forecasting configurations.

Wind speed also exhibits meaningful permutation importance despite its comparatively weak marginal relationship with electricity demand.

Cloud cover produces smaller importance estimates when the remaining predictors are retained.

These findings demonstrate that marginal correlation alone is insufficient for assessing predictive relevance within a multivariate forecasting model.

## Individual feature importance

Individual permutation experiments investigate the sensitivity of each fitted configuration to its specific predictors.

Five repetitions are performed for each model-feature combination.

Ridge regression exhibits substantial sensitivity to heating deviation and cyclical hour features, while gradient boosting relies more heavily on historical demand summaries and individual demand lags.

The conservative gradient boosting model is especially sensitive to the three-week historical demand average, which also serves as its reference forecasting benchmark.

Twenty-one of the 193 individual importance estimates are negative. Their magnitudes are relatively small compared with overall forecasting errors, and no predictors are removed retrospectively.

## Interpretation limitations

Permutation importance measures fitted model sensitivity under a defined perturbation procedure rather than causal effects or independent predictor contributions.

Random row permutations disrupt temporal dependence and may generate unrealistic combinations of historical demand, calendar and weather conditions.

Individual permutation can additionally disrupt deterministic relationships between related predictors.

Importance estimates are not additive, and low individual importance does not establish that a predictor is unnecessary.

The results should therefore be interpreted alongside the original feature ablation experiments rather than as substitutes for controlled feature removal and model retraining.

## Practical implications

The interpretation results reinforce the importance of balancing forecasting accuracy with information availability and data reliability.

Recent-demand gradient boosting achieves the strongest observed evaluation accuracy but exhibits substantial sensitivity to its recent historical demand predictors.

The conservative configurations provide alternatives under more restrictive information availability assumptions.

Together, these findings demonstrate the value of evaluating not only predictive performance but also the information dependencies underlying fitted forecasting models.