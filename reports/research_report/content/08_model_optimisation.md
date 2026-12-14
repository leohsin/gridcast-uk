# Model Optimisation

## Feature ablation experiments

Eleven alternative feature representations are evaluated under each information availability scenario using both Ridge regression and histogram gradient boosting, producing 44 feature ablation experiments.

The experiments investigate the predictive contributions of historical demand statistics, individual regional weather forecasts, spatial weather aggregation, nonlinear temperature transformations and explicit interaction features.

The results demonstrate that effective feature representations depend on the model architecture.

Ridge regression benefits from explicitly engineered nonlinear transformations and interactions, while histogram gradient boosting generally performs well when individual regional weather predictors are retained.

Increasing the number of predictors does not consistently reduce validation error. Feature representation is therefore treated as a model-specific design decision rather than a universal preprocessing step.

## Candidate shortlisting

Thirteen scenario-model-feature configurations are shortlisted for further optimisation based on the feature ablation results.

The shortlist retains promising alternative feature representations rather than selecting a single configuration before hyperparameter tuning.

This allows model complexity and feature representation to be investigated jointly.

## Hyperparameter optimisation

An initial search comprising 162 experiments evaluates alternative regularisation strengths for Ridge regression and alternative learning rates, boosting iteration counts and tree complexities for histogram gradient boosting.

All configurations are evaluated using the same chronological validation sample, with MAE as the primary selection criterion.

Ridge regression generally achieves its strongest validation performance at a regularisation strength of 100 among the shortlisted configurations.

Histogram gradient boosting continues to exhibit validation improvements near the upper boundary of the initial boosting iteration search.

## Extended boosting search

An additional 51 experiments investigate larger boosting iteration budgets.

All seven shortlisted gradient boosting configurations achieve further validation MAE reductions, ranging from approximately 0.30% to 2.18% relative to their initial search results.

However, the strongest configurations continue to occur at the upper tested iteration boundary of 1,600 iterations.

The final configurations therefore represent the strongest observed results within the defined search budget rather than established global optima.

The combined hyperparameter optimisation process comprises 213 experiments.

## Frozen model selection

Four machine learning configurations are retained for final evaluation: one Ridge model and one gradient boosting model under each information availability scenario.

The strongest validation architecture within each scenario is designated the primary model, while the alternative architecture is retained as a challenger.

Under the conservative scenario, Ridge achieves a validation MAE of 1,364.86 MW, narrowly outperforming gradient boosting by approximately 6.66 MW.

Under the recent-demand scenario, gradient boosting achieves a validation MAE of 1,117.71 MW, outperforming Ridge by approximately 26.66 MW.

These differences are relatively small, motivating the retention of both architectures for subsequent evaluation.

## Configuration freezing

The selected feature representations, ordered predictor definitions, hyperparameters, reference benchmarks and model roles are recorded in a frozen configuration manifest.

Source artifact fingerprints are retained to support research reproducibility and detect unintended changes to the selected configurations.

The frozen configurations are subsequently fitted using all eligible development observations.

No retrospective adjustments to predictors, hyperparameters or model roles are made in response to final evaluation performance.

Repeated optimisation against a shared validation period may introduce validation-period overfitting. The selected configurations should therefore be interpreted as the strongest observed candidates under the defined experimental protocol rather than universally optimal forecasting models.