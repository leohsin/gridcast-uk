"""Interactive evaluation, temporal generalisation and statistical evidence."""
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
from app.data_access import MODELS, SCENARIO_LABELS, load_result
from app.performance_analysis import (BLOCK_LENGTHS, METRICS, evaluation_scorecard,
                                      generalisation_table, validate_bootstrap)


def metric_chart(table: pd.DataFrame, metric: str, axis_max: float) -> go.Figure:
    unit = '%' if metric == 'wape_pct' else 'MW'
    labels = table['model_label']
    fig = go.Figure(go.Bar(x=table[metric], y=labels, orientation='h',
        marker_color=[MODELS[k].color for k in table.model_id],
        customdata=table['role'],
        text=[f'{v:.3f}%' if unit == '%' else f'{v:,.2f} MW' for v in table[metric]],
        textposition='outside', cliponaxis=False,
        hovertemplate='%{y} (%{customdata})<br>'+('%{x:.3f}%' if unit=='%' else '%{x:,.2f} MW')+'<extra></extra>'))
    theme.style_chart(fig, height=310, x_title=f'{METRICS[metric]} ({unit})', legend=False)
    fig.update_xaxes(range=[0, axis_max*1.25], showgrid=True, gridcolor=theme.GRID)
    fig.update_yaxes(autorange='reversed', showgrid=False)
    return fig


def generalisation_chart(table: pd.DataFrame, *, axis_range=None) -> go.Figure:
    fig = go.Figure()
    for row in table.itertuples():
        model = MODELS[row.model_id]
        fig.add_trace(go.Scatter(x=['2025 validation', '2026 evaluation'],
            y=[row.validation_mae_mw, row.evaluation_mae_mw], name=model.label,
            mode='lines+markers', line=dict(color=model.color, width=3),
            marker=dict(size=9), customdata=[model.role]*2,
            hovertemplate='%{fullData.name} (%{customdata})<br>%{x}: %{y:,.2f} MW<extra></extra>'))
    theme.style_chart(fig, height=330, y_title='MAE (MW)')
    if axis_range is None:
        axis_range = theme.padded_axis(table[['validation_mae_mw', 'evaluation_mae_mw']].to_numpy().ravel())
    fig.update_yaxes(range=list(axis_range), tickformat=',.0f')
    return fig


def bootstrap_chart(table: pd.DataFrame, *, axis_range=None) -> go.Figure:
    """Draw interval endpoints directly; percentile intervals need not contain the point."""
    fig = go.Figure()
    colors = {7: theme.TEAL, 14: theme.BLUE, 28: theme.AMBER}
    labels = table['comparison'].drop_duplicates().tolist()
    offsets = {7: -.20, 14: 0, 28: .20} if table.block_length_days.nunique() > 1 else dict.fromkeys(BLOCK_LENGTHS, 0)
    for days in BLOCK_LENGTHS:
        rows = table.loc[table.block_length_days.eq(days)]
        if rows.empty:
            continue
        xs, ys = [], []
        positions = [labels.index(label)+offsets[days] for label in rows.comparison]
        for row, y in zip(rows.itertuples(), positions):
            xs.extend([row.ci_lower_mw, row.ci_upper_mw, None]); ys.extend([y,y,None])
        fig.add_trace(go.Scatter(x=xs,y=ys,mode='lines',line=dict(color=colors[days],width=2),
                                 hoverinfo='skip',showlegend=False))
        fig.add_trace(go.Scatter(x=rows.mae_reduction_mw,y=positions,mode='markers',
            marker=dict(color=colors[days],size=8),name=f'{days}-day blocks',
            customdata=list(zip(rows.comparison,rows.ci_lower_mw,rows.ci_upper_mw)),
            hovertemplate='%{customdata[0]}<br>Reduction: %{x:,.2f} MW<br>95% CI: [%{customdata[1]:,.2f}, %{customdata[2]:,.2f}] MW<extra></extra>'))
    theme.style_chart(fig, height=370, x_title='MAE reduction (MW)')
    fig.update_yaxes(tickmode='array',tickvals=list(range(len(labels))),ticktext=labels,
                     range=[len(labels)-.5,-.5],showgrid=False)
    if axis_range is None:
        axis_range = theme.padded_axis(table[['ci_lower_mw', 'ci_upper_mw', 'mae_reduction_mw']].to_numpy().ravel(), include_zero=True)
    fig.update_xaxes(showgrid=True, gridcolor=theme.GRID, range=list(axis_range), tickformat=',.0f')
    fig.add_vline(x=0,line_dash='dash',line_color=theme.MUTED)
    return fig


def main() -> None:
    ui.configure_page('Model Performance')
    ui.page_header('Model Performance','Compare frozen models, examine validation-to-evaluation changes and assess uncertainty in MAE improvements.',section='STATISTICAL EVALUATION')
    data = ui.dashboard_or_stop()
    ui.research_notice()
    try:
        final = evaluation_scorecard(data.final_metrics)
        general = generalisation_table(data.model_config, data.final_metrics)
        bootstrap = validate_bootstrap(load_result('evaluation','statistical_comparisons.csv'),data.final_metrics)
    except (ValueError, KeyError, TypeError, OSError):
        logging.getLogger(__name__).exception('Performance artifact validation failed')
        st.error('The performance artifacts could not be validated. No comparison will be displayed.')
        return
    left,right = st.columns(2)
    with left:
        scenario = st.radio('Information availability',list(SCENARIO_LABELS),index=1,format_func=SCENARIO_LABELS.__getitem__,horizontal=True,key='performance_scenario')
    with right:
        metric = st.radio('Evaluation metric',list(METRICS),format_func=METRICS.__getitem__,horizontal=True,key='performance_metric')
    subset = final.loc[final.scenario.eq(scenario)]
    fitted = subset.loc[subset.role.ne('baseline')]
    best = fitted.loc[fitted.mae_mw.idxmin()]
    ui.kpi_row([ui.KPI('Best-MAE model',best.model_label if best.model_label=='Ridge' else 'HGB'),
                ui.KPI('MAE',f'{best.mae_mw:,.2f} MW'),ui.KPI('MAE reduction',f'{best.mae_improvement_pct:.2f}%'),
                ui.KPI('Evaluation intervals',f'{int(best.n_observations):,}')])
    st.caption(f'Best fitted model by evaluation MAE: {best.model_label} · frozen role: {best.role}. KPIs remain MAE-based when the chart metric changes.')
    ui.section_header('Final evaluation','Identical half-hourly observations; lower error is better.')
    ui.render_chart(metric_chart(subset,metric,float(final[metric].max())),key='performance_final',caption='Common zero-based axis across both scenarios for the selected metric.')
    cols={'model_label':'Model','role':'Frozen role','mae_mw':'MAE (MW)','rmse_mw':'RMSE (MW)','wape_pct':'WAPE (%)','bias_mw':'Bias (MW)','mae_improvement_pct':'MAE reduction (%)'}
    ui.render_table(subset[list(cols)].rename(columns=cols))
    ui.section_header('Validation to evaluation','Compare fitted configurations before and after final refitting. The samples differ, so changes are descriptive, not paired test results.')
    selected = general.loc[general.scenario.eq(scenario)]
    slope_range = theme.padded_axis(general[['validation_mae_mw', 'evaluation_mae_mw']].to_numpy().ravel())
    ui.render_chart(generalisation_chart(selected, axis_range=slope_range), key='performance_generalisation',
                    caption='Zoomed, non-zero MAE axis shared across both scenarios to make changes visible.')
    cols={'model_label':'Model','role':'Frozen role','n_features':'Predictors','validation_mae_mw':'Validation MAE (MW)','evaluation_mae_mw':'Evaluation MAE (MW)','change_pct':'MAE change (%)'}
    ui.render_table(selected[list(cols)].rename(columns=cols))
    val_best=selected.loc[selected.validation_mae_mw.idxmin()]; eval_best=selected.loc[selected.evaluation_mae_mw.idxmin()]
    st.write(f"Validation winner: {val_best.model_label}. Evaluation winner: {eval_best.model_label}. " + ('The architecture ranking reverses, but frozen roles do not change.' if val_best.model_id!=eval_best.model_id else 'The validation architecture ranking is retained.'))
    ui.section_header('Statistical evidence','Stored paired circular moving-block bootstrap intervals on daily absolute-loss differences.')
    block = st.radio('Block length', ['All block lengths',*BLOCK_LENGTHS],format_func=lambda v: v if isinstance(v,str) else f'{v} days'+(' (primary)' if v==7 else ''),horizontal=True,key='performance_blocks')
    intervals=bootstrap.loc[bootstrap.scenario.eq(scenario)]
    shown=intervals if isinstance(block,str) else intervals.loc[intervals.block_length_days.eq(block)]
    ci_range = theme.padded_axis(bootstrap[['ci_lower_mw', 'ci_upper_mw', 'mae_reduction_mw']].to_numpy().ravel(), include_zero=True)
    ui.render_chart(bootstrap_chart(shown, axis_range=ci_range),key='performance_bootstrap',caption='Positive reductions favour the candidate; the vertical dashed line denotes zero. Intervals are individual, unadjusted 95% confidence intervals.')
    cols={'comparison':'Candidate vs reference','block_length_days':'Block days','mae_reduction_mw':'MAE reduction (MW)','ci_lower_mw':'95% lower (MW)','ci_upper_mw':'95% upper (MW)','width_mw':'CI width (MW)'}
    ui.render_table(shown[list(cols)].sort_values(['comparison','block_length_days']).rename(columns=cols))
    st.caption(f"{int(bootstrap.positive_interval.sum())} of {len(bootstrap)} stored intervals lie entirely above zero across both scenarios. Seven-day blocks are primary; 14 and 28 days assess sensitivity.")
    with st.expander('Methodology and limitations'):
        st.write('The research uses 326 complete UTC days, 10,000 bootstrap draws per comparison and block length, and seed 42. Resampling preserves dependence within blocks, but does not fully address nonstationarity, seasonality or circular wrap boundaries. These intervals condition on fitted models and observed losses; they exclude model-selection and fitting uncertainty. They are not simultaneous intervals or a guarantee of future superiority.')
        st.write('The bootstrap table is a stored research result, checked for comparison coverage and agreement of point estimates with verified final MAEs; the confidence intervals are not independently recomputed or individually fingerprinted in the application.')
    ui.source_footer()


if __name__=='__main__':
    main()
