"""Regression tests for diagnostic partition validation and local-day aggregation."""
import pandas as pd
import pytest
from app.data_access import MODEL_IDS, TIME, TARGET, calculate_metrics
from app.error_analysis import validate_partition, daily_diagnostics, ordered_groups

@pytest.fixture
def snapshot():
    frame=pd.DataFrame({TIME:pd.date_range('2026-03-28', '2026-03-30 22:30',freq='30min',tz='UTC')})
    frame[TARGET]=[20000+i*10 for i in range(len(frame))]
    for i,key in enumerate(MODEL_IDS):
        frame[key]=frame[TARGET]+(i+1)*100
    final=pd.DataFrame([{'model_id':key,**calculate_metrics(frame,key)} for key in MODEL_IDS])
    groups=pd.DataFrame([{'band':str(band),'model_id':key,'mean_demand_mw':part[TARGET].mean(),**calculate_metrics(part,key)} for band,part in frame.groupby(frame.index%2) for key in MODEL_IDS])
    return frame,final,groups


def test_partition_matches_frozen_metrics(snapshot):
    _,final,groups=snapshot
    assert len(validate_partition(groups,'band',final))==12


def test_partition_rejects_missing_model_group(snapshot):
    _,final,groups=snapshot
    with pytest.raises(ValueError):
        validate_partition(groups.iloc[:-1],'band',final)


def test_partition_rejects_duplicate(snapshot):
    _,final,groups=snapshot
    with pytest.raises(ValueError):
        validate_partition(pd.concat([groups,groups.iloc[:1]]),'band',final)


def test_partition_rejects_changed_metric(snapshot):
    _,final,groups=snapshot
    groups.loc[0,'mae_mw']+=100
    with pytest.raises(ValueError):
        validate_partition(groups,'band',final)


def test_partition_rejects_mismatched_group_count(snapshot):
    _,final,groups=snapshot
    groups.loc[0,'n_observations']+=1
    with pytest.raises(ValueError):
        validate_partition(groups,'band',final)


def test_daily_diagnostics_preserves_spring_day(snapshot):
    frame,_,_=snapshot
    rows=daily_diagnostics(frame,'recent_demand')
    assert rows.loc[rows.local_date.eq('2026-03-29'),'n_observations'].tolist()==[46]*3
    assert rows.loc[rows.local_date.eq('2026-03-29'),'bias_mw'].tolist()==[400,500,600]


def test_ordered_groups_keeps_unknown_values():
    frame=pd.DataFrame({'condition':['Unknown','High','Low']})
    assert ordered_groups(frame,'condition',['Low','High'])==['Low','High','Unknown']
