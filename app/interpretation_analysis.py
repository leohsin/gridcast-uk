"""Validate stored interpretation results without reconstructing or fitting models."""
from __future__ import annotations
import numpy as np
import pandas as pd
from app.data_access import MODELS, require

FITTED = tuple(k for k, m in MODELS.items() if m.role != 'baseline')
RIDGE = tuple(k for k in FITTED if k.endswith('__ridge'))
GROUPS = {
    'Information families': ('calendar', 'historical_demand', 'weather'),
    'Weather subfamilies': ('temperature', 'solar_radiation', 'cloud_cover', 'wind_speed'),
    'Demand history subfamilies': ('conservative_history', 'recent_history'),
}


def _numeric(frame, columns):
    for col in columns:
        require(pd.api.types.is_numeric_dtype(frame[col]), f'Non-numeric interpretation field: {col}')
        require(np.isfinite(frame[col].to_numpy(dtype=float)).all(), f'Non-finite interpretation field: {col}')


def _close(actual, expected, message, atol=0.005):
    require(np.allclose(actual, expected, atol=atol, rtol=0), message)


def _coverage(frame, ids, key):
    require(set(frame.model_id) == set(ids), 'Unexpected interpretation model coverage')
    require(not frame.duplicated(['model_id', key]).any(), 'Duplicate interpretation rows')
    require(not frame[key].isna().any(), 'Missing interpretation identifier')
    for model_id in ids:
        rows = frame.loc[frame.model_id.eq(model_id)]
        model = MODELS[model_id]
        require(rows.scenario.eq(model.scenario).all() and rows.role.eq(model.role).all(), 'Interpretation metadata mismatch')


def _features(config):
    result = {m['model_id']: set(m['feature_columns']) for m in config['models']}
    require(set(result) == set(FITTED), 'Frozen model configuration mismatch')
    return result


def validate_coefficients(frame, config):
    """Check membership, finite estimates and the scaling relationship."""
    _coverage(frame, RIDGE, 'feature')
    features = _features(config)
    _numeric(frame, ['training_std', 'standardised_coefficient_mw', 'raw_coefficient_mw', 'absolute_standardised_coefficient_mw'])
    for model_id in RIDGE:
        require(set(frame.loc[frame.model_id.eq(model_id), 'feature']) == features[model_id], 'Coefficient feature coverage mismatch')
    require(frame.training_std.ge(0).all(), 'Negative training standard deviation')
    _close(frame.absolute_standardised_coefficient_mw, frame.standardised_coefficient_mw.abs(), 'Absolute coefficient mismatch')
    # StandardScaler uses a scale of one for constant columns.
    scale = frame.training_std.where(frame.training_std.ne(0), 1)
    # Stored coefficients and scales may be rounded to three decimals.
    require((np.abs(frame.raw_coefficient_mw - frame.standardised_coefficient_mw / scale) <= 0.005 + np.abs(frame.standardised_coefficient_mw)*0.00051 / (scale * np.maximum(scale-0.0005, 0.000001))).all(), 'Coefficient scaling mismatch')
    return frame.copy()


def validate_importance(frame, config, final_metrics, *, grouped):
    """Check complete coverage and arithmetic against verified final MAE."""
    key = 'group' if grouped else 'feature'
    _coverage(frame, FITTED, key)
    features = _features(config)
    fields = ['n_repeats', 'original_mae_mw', 'mean_permuted_mae_mw', 'mean_importance_mw', 'std_importance_mw', 'min_importance_mw', 'max_importance_mw', 'mean_importance_pct']
    _numeric(frame, fields)
    require(frame.n_repeats.eq(10 if grouped else 5).all(), 'Unexpected repeat count')
    require(frame.std_importance_mw.ge(0).all(), 'Negative permutation dispersion')
    require(frame.mean_permuted_mae_mw.ge(0).all() and frame.original_mae_mw.gt(0).all(), 'Invalid MAE')
    _close(frame.mean_permuted_mae_mw-frame.original_mae_mw, frame.mean_importance_mw, 'Permutation difference mismatch')
    _close(100*frame.mean_importance_mw/frame.original_mae_mw, frame.mean_importance_pct, 'Permutation percentage mismatch')
    require((frame.min_importance_mw <= frame.mean_importance_mw+0.005).all() and (frame.max_importance_mw >= frame.mean_importance_mw-0.005).all(), 'Importance range mismatch')
    reference = final_metrics.set_index('model_id').mae_mw
    _close(frame.original_mae_mw, frame.model_id.map(reference), 'Original MAE mismatch')
    for model_id in FITTED:
        expected = features[model_id]
        if grouped:
            expected = set(GROUPS['Information families']) | set(GROUPS['Weather subfamilies'])
            if MODELS[model_id].scenario == 'recent_demand':
                expected |= set(GROUPS['Demand history subfamilies'])
        require(set(frame.loc[frame.model_id.eq(model_id),key]) == expected, f'Importance coverage mismatch: {model_id}')
    return frame.copy()


def top_rows(frame, model_id, value, n=15, *, absolute=False):
    """Stable ranking, preserving negative values in returned rows."""
    require(n > 0, 'Top count must be positive')
    rows = frame.loc[frame.model_id.eq(model_id)].copy()
    require(not rows.empty, 'No rows for selected model')
    rows['_order'] = rows[value].abs() if absolute else rows[value]
    return rows.sort_values('_order', ascending=False, kind='stable').head(n).drop(columns='_order')
