"""Regression checks for the read-only performance analysis layer."""
import pandas as pd
import pytest

from app.data_access import MODELS
from app.performance_analysis import (BLOCK_LENGTHS, evaluation_scorecard, expected_pairs,
                                      generalisation_table, validate_bootstrap)

@pytest.fixture
def inputs():
    maes = [2279.347, 1380.775, 1145.508, 2119.338, 1170.056, 1017.324]
    final = pd.DataFrame([dict(model_id=key, role=model.role, scenario=model.scenario, mae_mw=mae)
                          for (key, model), mae in zip(MODELS.items(), maes)])
    val = dict(zip([key for key in MODELS if MODELS[key].role!='baseline'],
                   [1364.856, 1371.511, 1144.365, 1117.709]))
    config = {'models':[dict(model_id=key,role=MODELS[key].role,n_features=36,
                             validation_metrics={'mae_mw':mae}) for key,mae in val.items()]}
    indexed=final.set_index('model_id').mae_mw
    rows=[]
    for a,b in expected_pairs():
        diff=indexed[a]-indexed[b]
        for days in BLOCK_LENGTHS:
            rows.append(dict(reference=a,candidate=b,block_length_days=days,mae_reduction_mw=diff,
                             ci_lower_mw=diff-50,ci_upper_mw=diff+50))
    return final,config,pd.DataFrame(rows)


def test_scorecard_registry_order(inputs):
    final,_,_=inputs
    assert evaluation_scorecard(final.iloc[::-1]).model_id.tolist()==list(MODELS)


def test_frozen_role_validation(inputs):
    final,_,_=inputs
    final.loc[1,'role']='challenger'
    with pytest.raises(ValueError,match='role'):
        evaluation_scorecard(final)


def test_generalisation_ranking_reversal(inputs):
    final,config,_=inputs
    rows=generalisation_table(config,final).query("scenario == 'conservative'")
    assert rows.loc[rows.validation_mae_mw.idxmin(),'role']=='primary'
    assert rows.loc[rows.evaluation_mae_mw.idxmin(),'role']=='challenger'
    assert rows.loc[rows.evaluation_mae_mw.idxmin(),'change_pct']==pytest.approx(-16.48,abs=.01)


def test_bootstrap_expected_coverage(inputs):
    final,_,bootstrap=inputs
    checked=validate_bootstrap(bootstrap,final)
    assert len(checked)==18 and checked.positive_interval.all()
    assert checked.width_mw.to_numpy()==pytest.approx([100]*18)


def test_bootstrap_duplicate_or_missing(inputs):
    final,_,bootstrap=inputs
    with pytest.raises(ValueError,match='coverage'):
        validate_bootstrap(pd.concat([bootstrap.iloc[:-1],bootstrap.iloc[:1]]),final)


def test_bootstrap_wrong_point_estimate(inputs):
    final,_,bootstrap=inputs
    bootstrap.loc[0,'mae_reduction_mw']+=1
    with pytest.raises(ValueError,match='point estimates'):
        validate_bootstrap(bootstrap,final)


def test_bootstrap_invalid_bounds(inputs):
    final,_,bootstrap=inputs
    bootstrap.loc[0,'ci_lower_mw']=bootstrap.loc[0,'ci_upper_mw']+1
    with pytest.raises(ValueError,match='Invalid confidence interval'):
        validate_bootstrap(bootstrap,final)
