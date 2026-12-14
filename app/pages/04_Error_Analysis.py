"""Explore temporal, conditional and extreme errors without fitting models."""
from __future__ import annotations
import logging
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import sys
from pathlib import Path

# Ensure local modules are importable on Streamlit Community Cloud.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
    
from app import components as ui, theme
from app.data_access import MODELS, SCENARIO_LABELS, DISPLAY_TZ, TIME, ORIGIN, filter_dates, load_result
from app.error_analysis import METRICS, GROUPS, BANDS, validate_partition, ordered_groups, daily_diagnostics
from app.forecast_analysis import worst_intervals, PRESETS


def diagnostic_chart(frame, group, metric, order, *, bars=False):
    fig=go.Figure()
    for key, model in MODELS.items():
        rows=frame.loc[frame.model_id.eq(key)].set_index(group).reindex(order)
        if rows.empty or rows[metric].isna().all():
            continue
        args=dict(x=order,y=rows[metric],name=model.label,
                  customdata=rows[['n_observations','mean_demand_mw']].to_numpy(),
                  hovertemplate='%{fullData.name}<br>%{x}<br>'+METRICS[metric]+': %{y:,.2f}<br>Intervals: %{customdata[0]:,.0f}<br>Mean demand: %{customdata[1]:,.0f} MW<extra></extra>')
        if bars:
            fig.add_trace(go.Bar(**args,marker_color=model.color))
        else:
            fig.add_trace(go.Scatter(**args,mode='lines+markers',line=dict(color=model.color,dash='dash' if model.role=='baseline' else 'solid')))
    theme.style_chart(fig,height=355,y_title=METRICS[metric])
    fig.update_layout(barmode='group')
    fig.update_xaxes(type='category',categoryorder='array',categoryarray=order)
    if group=='time_of_day':
        fig.update_xaxes(tickmode='array',tickvals=order[::8]+[order[-1]])
    if metric in {'bias_mw','mae_improvement_pct'}:
        fig.add_hline(y=0,line_color=theme.MUTED,line_dash='dash')
    else:
        fig.update_yaxes(rangemode='tozero')
    return fig


def show_table(frame, group):
    cols={group:'Group','model_id':'Model','n_observations':'Intervals','mean_demand_mw':'Mean demand (MW)',**METRICS}
    if 'n_days' in frame:
        cols['n_days']='Distinct days'
    view=frame[list(cols)].copy()
    view['model_id']=view.model_id.map(lambda key:MODELS[key].label)
    ui.render_table(view.rename(columns=cols))


def main():
    ui.configure_page('Error Analysis')
    ui.page_header('Error Analysis','Investigate when frozen forecasting models succeed or fail across time, demand and weather conditions.',section='FORECAST ROBUSTNESS')
    data=ui.dashboard_or_stop(); ui.research_notice()
    scenario=st.radio('Information availability',list(SCENARIO_LABELS),index=1,format_func=SCENARIO_LABELS.__getitem__,horizontal=True,key='errors_scenario')
    ids=[key for key,model in MODELS.items() if model.scenario==scenario]
    fitted=[key for key in ids if MODELS[key].role!='baseline']
    try:
        ui.section_header('Temporal performance','All groups refer to the full frozen evaluation sample, grouped in UK local time.')
        a,b=st.columns(2)
        with a:
            period=st.selectbox('Group by',list(GROUPS),key='errors_period')
        with b:
            metric=st.selectbox('Error metric',list(METRICS),format_func=METRICS.__getitem__,key='errors_temporal_metric')
        filename,group=GROUPS[period]
        table=validate_partition(load_result('evaluation',filename),group,data.final_metrics)
        selected=table.loc[table.model_id.isin(ids)]
        ordering={'season':['Winter','Spring','Summer','Autumn'],'day_type':['Weekday','Weekend','Bank holiday']}.get(group)
        order=ordered_groups(selected,group,ordering)
        ui.render_chart(diagnostic_chart(selected,group,metric,order,bars=group in {'season','day_type'}),key='errors_temporal')
        if group in {'season','month'}:
            st.caption('November covers only 1–22 November. Winter and autumn are incomplete in this snapshot. Higher demand can lower WAPE for a given MAE.')
        if group=='day_type':
            st.caption('Bank holidays cover only nine dates. Results are descriptive and should not be generalised to all holidays.')
        if group=='time_of_day':
            st.caption('Repeated autumn clock slots are retained; missing spring clock slots are not filled. Positive bias means overprediction.')
        with st.expander('Temporal metrics and observation counts'):
            show_table(selected,group)
        ui.section_header('Conditional performance','Stored research bands on the full evaluation period; these are not date-filtered or recomputed from weather data.')
        a,b=st.columns(2)
        with a:
            band=st.selectbox('Condition',list(BANDS),index=2,format_func=lambda k:BANDS[k][0],key='errors_band')
        with b:
            cond_metric=st.selectbox('Conditional metric',list(METRICS),format_func=METRICS.__getitem__,key='errors_cond_metric')
        raw=load_result('evaluation','conditional_metrics.csv')
        require_analysis=set(BANDS).issubset(set(raw['analysis']))
        if not require_analysis:
            raise ValueError('Missing conditional analyses')
        cond=validate_partition(raw.loc[raw.analysis.eq(band)],'condition',data.final_metrics)
        selected=cond.loc[cond.model_id.isin(ids)]
        order=ordered_groups(selected,'condition',BANDS[band][1])
        ui.render_chart(diagnostic_chart(selected,'condition',cond_metric,order,bars=True),key='errors_conditional')
        show_table(selected,'condition')
        if band=='demand_band':
            st.caption('Bands use realised demand, unavailable at forecast time. Conditioning on realised outcomes can create regression-to-the-mean patterns even in calibrated forecasts.')
        else:
            st.caption('Bands use archived forecast weather, not realised meteorology or embedded generation. Conditional associations do not establish causal effects or justify retrospective model switching.')
    except (ValueError,KeyError,TypeError,OSError):
        logging.getLogger(__name__).exception('Diagnostic artifact validation failed')
        st.error('A diagnostic result could not be validated. Check the research result files and terminal logs.')
        return
    ui.section_header('Largest forecasting failures','Recomputed from the verified half-hourly prediction export, using UK calendar days.')
    model=st.selectbox('Fitted model to inspect',fitted,index=1,format_func=lambda k:f'{MODELS[k].label} ({MODELS[k].role})',key='errors_model')
    daily=daily_diagnostics(data.predictions,scenario)
    selected=daily.loc[daily.model_id.eq(model)].sort_values('local_date')
    fig=go.Figure(go.Scatter(x=selected.local_date,y=selected.mae_mw,mode='lines',name=MODELS[model].label,line=dict(color=MODELS[model].color)))
    fig.add_trace(go.Scatter(x=selected.local_date,y=selected.baseline_mae_mw,mode='lines',name='Reference benchmark',line=dict(color=theme.SLATE,dash='dash')))
    theme.style_chart(fig,height=330,y_title='Daily MAE (MW)',x_title='UK calendar date'); fig.update_yaxes(rangemode='tozero')
    ui.render_chart(fig,key='errors_daily')
    worst=selected.sort_values(['mae_mw','local_date'],ascending=[False,True]).head(5)
    cols={'local_date':'Date','n_observations':'Intervals','mae_mw':'MAE (MW)','baseline_mae_mw':'Benchmark MAE (MW)','wape_pct':'WAPE (%)','bias_mw':'Bias (MW)','mae_improvement_pct':'MAE reduction (%)'}
    st.markdown('**Five worst days by daily MAE**')
    ui.render_table(worst[list(cols)].rename(columns=cols))
    ui.section_header('Retrospective case studies','Compare the original frozen models in selected diagnostic windows. These are not independent validation tests.')
    options=list(PRESETS)[1:]
    case=st.selectbox('Case study',options,index=1,key='errors_case')
    start,end=PRESETS[case]; subset=filter_dates(data.predictions,start,end)
    case_daily=daily.loc[daily.local_date.between(start.isoformat(),end.isoformat())]
    show_table(case_daily,'local_date')
    worst=worst_intervals(subset,model,n=10)
    top=worst.iloc[0]
    ui.kpi_row([ui.KPI('Largest absolute error',f'{top.absolute_error_mw/1000:,.2f} GW'),ui.KPI('Actual demand',f'{top.actual_mw/1000:,.2f} GW'),ui.KPI('Predicted demand',f'{top.prediction_mw/1000:,.2f} GW')])
    st.caption(f"Largest error for {MODELS[model].label}: {top[TIME].tz_convert(DISPLAY_TZ):%d %b %Y %H:%M %Z}; signed error {top.signed_error_mw:+,.2f} MW.")
    for col in (TIME,ORIGIN):
        worst[col]=worst[col].dt.tz_convert(DISPLAY_TZ).dt.strftime('%Y-%m-%d %H:%M %Z (%z)')
    ui.render_table(worst.rename(columns={TIME:'Target (UK)',ORIGIN:'Forecast origin (UK)','actual_mw':'Actual (MW)','prediction_mw':'Predicted (MW)','signed_error_mw':'Signed error (MW)','absolute_error_mw':'Absolute error (MW)'}))
    with st.expander('Interpretation and limitations'):
        st.write('The stored diagnostic partitions are checked for complete group coverage, matching counts and aggregate consistency with verified final metrics. The weather and holiday memberships are not independently reconstructed here. Daily metrics and worst intervals are recomputed directly from verified predictions. All findings are retrospective; no models are selected or adjusted using these diagnostics.')
        st.write('Embedded solar generation, unusual holiday behaviour and weather forecast error are possible explanations, not established causes. No live forecast is generated.')
    ui.source_footer()

if __name__=='__main__':
    main()
