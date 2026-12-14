"""Independent tests for read-only interpretation data validation."""
import pandas as pd
import pytest
from app.data_access import MODELS
from app.interpretation_analysis import FITTED, RIDGE, GROUPS, validate_coefficients, validate_importance, top_rows

@pytest.fixture
def example():
    config = {'models':[{'model_id':k,'feature_columns':['a','b']} for k in FITTED]}
    metrics = pd.DataFrame({'model_id':FITTED,'mae_mw':[100.]*len(FITTED)})
    coefs, groups, individual = [], [], []
    for k in FITTED:
        meta = dict(model_id=k,scenario=MODELS[k].scenario,role=MODELS[k].role)
        common = dict(original_mae_mw=100.,mean_permuted_mae_mw=120.,mean_importance_mw=20.,std_importance_mw=2.,min_importance_mw=18.,max_importance_mw=22.,mean_importance_pct=20.)
        if k in RIDGE:
            for f,c in [('a',-4.),('b',2.)]:
                coefs.append(dict(**meta,feature=f,training_std=2.,standardised_coefficient_mw=c,raw_coefficient_mw=c/2,absolute_standardised_coefficient_mw=abs(c)))
        for f in ('a','b'):
            individual.append(dict(**meta,**common,feature=f,n_repeats=5))
        names = GROUPS['Information families']+GROUPS['Weather subfamilies']
        if MODELS[k].scenario=='recent_demand': names += GROUPS['Demand history subfamilies']
        for g in names:
            groups.append(dict(**meta,**common,group=g,n_repeats=10))
    return config,metrics,pd.DataFrame(coefs),pd.DataFrame(groups),pd.DataFrame(individual)

def test_valid_coefficients(example):
    c,_,r,_,_=example
    assert len(validate_coefficients(r,c))==4

def test_missing_coefficient(example):
    c,_,r,_,_=example
    with pytest.raises(ValueError,match='feature coverage'):
        validate_coefficients(r.iloc[1:],c)

def test_valid_importance(example):
    c,m,_,g,i=example
    assert len(validate_importance(g,c,m,grouped=True))==32
    assert len(validate_importance(i,c,m,grouped=False))==8

def test_duplicate_group(example):
    c,m,_,g,_=example
    with pytest.raises(ValueError,match='Duplicate'):
        validate_importance(pd.concat([g,g.iloc[:1]]),c,m,grouped=True)

def test_bad_original_mae(example):
    c,m,_,g,_=example
    m.loc[0,'mae_mw']=200.
    with pytest.raises(ValueError,match='Original MAE'):
        validate_importance(g,c,m,grouped=True)

def test_bad_repeat_count(example):
    c,m,_,_,i=example
    i.loc[0,'n_repeats']=10
    with pytest.raises(ValueError,match='repeat count'):
        validate_importance(i,c,m,grouped=False)

def test_signed_ranking(example):
    _,_,r,_,_=example
    selected=top_rows(r,RIDGE[0],'standardised_coefficient_mw',1,absolute=True)
    assert selected.iloc[0].standardised_coefficient_mw==-4.
