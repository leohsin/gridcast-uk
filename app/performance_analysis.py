"""Read-only comparisons of frozen model results and stored bootstrap evidence."""
from __future__ import annotations

import numpy as np
import pandas as pd

from app.data_access import BASELINES, MODELS, SCENARIO_LABELS, require

BLOCK_LENGTHS = (7, 14, 28)
METRICS = {"mae_mw": "MAE", "rmse_mw": "RMSE", "wape_pct": "WAPE"}


def evaluation_scorecard(metrics: pd.DataFrame) -> pd.DataFrame:
    """Order validated metrics by the shared model registry, preserving roles."""
    require(metrics['model_id'].is_unique and set(metrics['model_id']) == set(MODELS),
            'Unexpected evaluation model IDs')
    result = metrics.set_index('model_id').loc[list(MODELS)].reset_index().copy()
    for row in result.itertuples():
        model = MODELS[row.model_id]
        require(row.role == model.role and row.scenario == model.scenario,
                'Evaluation role or scenario mismatch')
    result['model_label'] = result['model_id'].map(lambda key: MODELS[key].label)
    result['scenario_label'] = result['scenario'].map(SCENARIO_LABELS)
    return result


def generalisation_table(config: dict, metrics: pd.DataFrame) -> pd.DataFrame:
    """Compare validation-selected fitted models; do not relabel after evaluation."""
    evaluation = evaluation_scorecard(metrics).set_index('model_id')
    fitted = {key for key, model in MODELS.items() if model.role != 'baseline'}
    rows = config['models']
    require(len(rows) == len(fitted) and {r['model_id'] for r in rows} == fitted,
            'Unexpected frozen configurations')
    result = []
    for row in rows:
        key = row['model_id']
        model = MODELS[key]
        require(row['role'] == model.role, 'Frozen role mismatch')
        validation = float(row['validation_metrics']['mae_mw'])
        final = float(evaluation.loc[key, 'mae_mw'])
        require(np.isfinite([validation, final]).all() and validation > 0 and final >= 0,
                'Invalid validation or evaluation MAE')
        result.append(dict(model_id=key, scenario=model.scenario, model_label=model.label,
                           role=model.role, n_features=int(row['n_features']),
                           validation_mae_mw=validation, evaluation_mae_mw=final,
                           change_pct=100 * (final - validation) / validation))
    return pd.DataFrame(result).set_index('model_id').loc[[key for key in MODELS if key in fitted]].reset_index()


def expected_pairs() -> list[tuple[str, str]]:
    pairs = []
    for scenario, baseline in BASELINES.items():
        ridge = f'{scenario}__ridge'
        hgb = f'{scenario}__hist_gradient_boosting'
        pairs.extend([(baseline, ridge), (baseline, hgb), (ridge, hgb)])
    return pairs


def validate_bootstrap(frame: pd.DataFrame, metrics: pd.DataFrame) -> pd.DataFrame:
    """Check stored comparison coverage and point estimates against final MAE.

    Supplementary CSVs are not individually fingerprinted; these checks do not
    independently reproduce or authenticate the bootstrap confidence intervals.
    """
    columns = ['reference', 'candidate', 'block_length_days', 'mae_reduction_mw',
               'ci_lower_mw', 'ci_upper_mw']
    require(set(columns).issubset(frame.columns), 'Missing bootstrap columns')
    result = frame[columns].copy()
    keys = columns[:3]
    expected = {(a, b, d) for a, b in expected_pairs() for d in BLOCK_LENGTHS}
    require(not result.duplicated(keys).any() and
            set(result[keys].itertuples(index=False, name=None)) == expected,
            'Unexpected bootstrap comparison coverage')
    for col in columns[3:]:
        result[col] = pd.to_numeric(result[col], errors='raise')
    require(np.isfinite(result[columns[3:]].to_numpy()).all(), 'Non-finite bootstrap results')
    require(result['ci_lower_mw'].le(result['ci_upper_mw']).all(), 'Invalid confidence interval')
    maes = evaluation_scorecard(metrics).set_index('model_id')['mae_mw']
    differences = result['reference'].map(maes) - result['candidate'].map(maes)
    require(np.allclose(result['mae_reduction_mw'], differences, atol=.005, rtol=0),
            'Bootstrap point estimates disagree with final MAE')
    result['scenario'] = result['candidate'].map(lambda key: MODELS[key].scenario)
    result['comparison'] = [f'{MODELS[b].label} vs {MODELS[a].label}' for a,b in zip(result.reference,result.candidate)]
    result['width_mw'] = result['ci_upper_mw'] - result['ci_lower_mw']
    result['positive_interval'] = result['ci_lower_mw'] > 0
    return result
