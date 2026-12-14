"""Read-only diagnostics: validate stored partitions against frozen overall metrics."""
from __future__ import annotations
import numpy as np
import pandas as pd
from app.data_access import MODELS, MODEL_IDS, BASELINES, TIME, TARGET, DISPLAY_TZ, calculate_metrics, require

METRICS = {'mae_mw':'MAE (MW)', 'rmse_mw':'RMSE (MW)', 'wape_pct':'WAPE (%)', 'bias_mw':'Signed bias (MW)', 'mae_improvement_pct':'MAE reduction (%)'}
GROUPS = {
    'Month': ('monthly_metrics.csv', 'month'),
    'Season': ('seasonal_metrics.csv', 'season'),
    'Time of day': ('intraday_metrics.csv', 'time_of_day'),
    'Day type': ('day_type_metrics.csv', 'day_type'),
}
BANDS = {
    'demand_band': ('Realised demand', ['<20 GW','20-25 GW','25-30 GW','30-35 GW','35+ GW']),
    'temperature_band': ('Forecast temperature', ['<5 C','5-10 C','10-15 C','15-21 C','21+ C']),
    'radiation_band': ('Forecast solar radiation', ['Zero','>0-100 W/m2','>100-300 W/m2','>300-500 W/m2','>500 W/m2']),
    'cloud_band': ('Forecast cloud cover', ['0-25%','>25-50%','>50-75%','>75-100%']),
    'wind_band': ('Forecast wind speed', ['<5 km/h','5-10 km/h','10-20 km/h','20+ km/h']),
}
REQUIRED = ['model_id','n_observations','mean_demand_mw','baseline_mae_mw',*METRICS]


def validate_partition(frame: pd.DataFrame, group: str, final: pd.DataFrame) -> pd.DataFrame:
    """Check group coverage, common sample, and aggregation identities.

    These checks do not independently reconstruct weather or holiday membership.
    Tolerances allow CSV rounding, not changes in observation counts.
    """
    require(set([group,*REQUIRED]).issubset(frame), f'Missing columns in {group}')
    view=frame.copy()
    require(not view.empty and not view[group].isna().any(), f'Empty or missing {group}')
    view[group]=view[group].astype(str)
    require(set(view.model_id)==set(MODEL_IDS), f'Unexpected models in {group}')
    require(not view.duplicated([group,'model_id']).any(), f'Duplicate {group} rows')
    cols=REQUIRED[1:]
    for c in cols:
        view[c]=pd.to_numeric(view[c],errors='raise')
    require(np.isfinite(view[cols].to_numpy(dtype=float)).all(), f'Nonfinite {group} metrics')
    n=view.n_observations
    require((n.gt(0)&n.eq(n.round())).all() and view.mean_demand_mw.gt(0).all(), 'Invalid group counts or demand')
    require(view[['mae_mw','rmse_mw','wape_pct','baseline_mae_mw']].ge(0).all().all(), 'Negative error magnitude')
    require(view.groupby(group).size().eq(len(MODEL_IDS)).all(), 'Missing group-model rows')
    require(view.groupby(group).n_observations.nunique().eq(1).all(), 'Models use different group counts')
    require(view.groupby(group).mean_demand_mw.nunique().eq(1).all(), 'Models use different group demand')
    reference=final.set_index('model_id')
    for key, rows in view.groupby('model_id'):
        ref=reference.loc[key]; weights=rows.n_observations.to_numpy(dtype=float)
        demand=rows.mean_demand_mw.to_numpy(dtype=float)*weights
        require(weights.sum()==ref.n_observations, f'{group}: count mismatch for {key}')
        reconstructed={
            'mae_mw':np.average(rows.mae_mw,weights=weights),
            'rmse_mw':np.sqrt(np.average(rows.rmse_mw**2,weights=weights)),
            'bias_mw':np.average(rows.bias_mw,weights=weights),
            'wape_pct':np.average(rows.wape_pct,weights=demand),
        }
        for metric,value in reconstructed.items():
            require(np.isclose(value,ref[metric],atol=.02 if metric!='wape_pct' else .005,rtol=0), f'{group}: {metric} mismatch for {key}')
        baseline=view.loc[view.model_id.eq(BASELINES[MODELS[key].scenario])].set_index(group).loc[rows[group],'mae_mw'].to_numpy()
        require(np.allclose(rows.baseline_mae_mw,baseline,atol=.02,rtol=0), 'Group baseline mismatch')
        require((baseline>0).all(), 'Zero group baseline MAE')
        require(np.allclose(rows.mae_improvement_pct,100*(1-rows.mae_mw.to_numpy()/baseline),atol=.02,rtol=0), 'Group improvement mismatch')
    return view


def ordered_groups(frame: pd.DataFrame, group: str, preferred: list[str] | None = None) -> list[str]:
    """Prefer meaningful domain ordering; retain unknown labels rather than drop data."""
    values=set(frame[group].astype(str))
    known=[v for v in (preferred or []) if v in values]
    return known+sorted(values-set(known))


def daily_diagnostics(predictions: pd.DataFrame, scenario: str) -> pd.DataFrame:
    """Recompute each UK calendar day's metrics directly from frozen intervals."""
    ids=[k for k,v in MODELS.items() if v.scenario==scenario]
    require(bool(ids) and not predictions.empty,'Unknown scenario or empty data')
    dates=predictions[TIME].dt.tz_convert(DISPLAY_TZ).dt.date
    rows=[]
    for day,frame in predictions.groupby(dates,sort=True):
        for key in ids:
            rows.append({'local_date':day.isoformat(),'model_id':key,
                         'mean_demand_mw':float(frame[TARGET].mean()),**calculate_metrics(frame,key)})
    return pd.DataFrame(rows)
