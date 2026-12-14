"""Explore stored Ridge coefficients and permutation-importance results."""
from __future__ import annotations
import logging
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
from app.interpretation_analysis import GROUPS, FITTED, validate_coefficients, validate_importance, top_rows


def label(key):
    return key.replace('_', ' ').capitalize()


def model_label(key):
    m = MODELS[key]
    return f'{SCENARIO_LABELS[m.scenario]} · {m.label} ({m.role})'


def signed_chart(rows, key, value, title, color, *, dispersion=False):
    """Use a zero reference and retain signs rather than plotting magnitudes."""
    vals = rows[value]
    fig = go.Figure(go.Bar(y=rows[key], x=vals, orientation='h',
        marker_color=[color if v >= 0 else theme.AMBER for v in vals],
        error_x=dict(type='data', array=rows.std_importance_mw, visible=True, color=theme.MUTED) if dispersion else None,
        hovertemplate='%{y}<br>%{x:,.2f} MW<extra></extra>'))
    theme.style_chart(fig, height=max(320, 32*len(rows)+85), x_title=title, legend=False)
    fig.update_yaxes(autorange='reversed', showgrid=False, type='category')
    fig.update_xaxes(showgrid=True, gridcolor=theme.GRID, zeroline=True, zerolinecolor=theme.MUTED, rangemode='tozero')
    return fig


def group_chart(rows, names, ids, dispersion):
    fig = go.Figure()
    for model_id in ids:
        part = rows.loc[rows.model_id.eq(model_id)].set_index('group').loc[list(names)]
        m = MODELS[model_id]
        fig.add_trace(go.Bar(y=[label(n) for n in names], x=part.mean_importance_mw, orientation='h', name=m.label,
            marker_color=m.color, error_x=dict(type='data', array=part.std_importance_mw, visible=True) if dispersion else None,
            hovertemplate='%{y}<br>MAE increase: %{x:,.2f} MW<extra>%{fullData.name}</extra>'))
    theme.style_chart(fig, height=370, x_title='Mean MAE increase (MW)')
    fig.update_layout(barmode='group')
    fig.update_yaxes(autorange='reversed', showgrid=False)
    fig.update_xaxes(showgrid=True, gridcolor=theme.GRID, zeroline=True, rangemode='tozero')
    return fig


def show_table(rows, columns):
    ui.render_table(rows[list(columns)].rename(columns=columns))


def main():
    ui.configure_page('Model Interpretation')
    ui.page_header('Model Interpretation', 'Investigate what the frozen forecasting models rely on and how fitted linear coefficients behave.', section='MODEL BEHAVIOUR')
    data = ui.dashboard_or_stop(); ui.research_notice()
    try:
        coefficients = validate_coefficients(load_result('evaluation','ridge_coefficients.csv'), data.model_config)
        grouped = validate_importance(load_result('evaluation','grouped_importance.csv'), data.model_config, data.final_metrics, grouped=True)
        individual = validate_importance(load_result('evaluation','individual_importance.csv'), data.model_config, data.final_metrics, grouped=False)
    except (ValueError, KeyError, TypeError, OSError):
        logging.getLogger(__name__).exception('Interpretation artifact validation failed')
        st.error('Interpretation results could not be validated. Check the research result files and terminal logs.'); return
    repeats = int(grouped.n_repeats.sum()+individual.n_repeats.sum())
    ui.kpi_row([ui.KPI('Ridge coefficients',str(len(coefficients))), ui.KPI('Group estimates',str(len(grouped))), ui.KPI('Individual estimates',str(len(individual))), ui.KPI('Permutation runs',f'{repeats:,}')])
    scenario = st.radio('Information availability', list(SCENARIO_LABELS), index=1, format_func=SCENARIO_LABELS.__getitem__, horizontal=True, key='interp_scenario')
    ids = [k for k in FITTED if MODELS[k].scenario == scenario]
    ridge = next(k for k in ids if k.endswith('__ridge'))
    ui.section_header('Grouped permutation importance','Mean change in evaluation MAE after jointly shuffling related predictors; affected interactions are recalculated.')
    levels = list(GROUPS) if scenario=='recent_demand' else list(GROUPS)[:2]
    a,b = st.columns(2)
    with a:
        level = st.selectbox('Information grouping',levels,key='interp_group')
    with b:
        dispersion = st.checkbox('Show repeat standard deviation', value=True,key='interp_sd')
    names = GROUPS[level]
    rows = grouped.loc[grouped.model_id.isin(ids)&grouped.group.isin(names)].copy()
    ui.render_chart(group_chart(rows,names,ids,dispersion),key='interp_groups_chart')
    rows['model_label'] = rows.model_id.map(model_label)
    show_table(rows,{'model_label':'Model','group':'Group','n_permuted_features':'Permuted features','n_recalculated_interactions':'Recalculated interactions','mean_importance_mw':'Mean MAE increase (MW)','std_importance_mw':'Repeat SD (MW)','mean_importance_pct':'MAE increase (%)'})
    st.caption('Group estimates use ten repeats. Error bars show repeat standard deviation, not confidence intervals. Groups and subgroups overlap and must not be summed.')
    ui.section_header('Individual predictor importance','One predictor shuffled at a time, using five repeats. Larger positive values mean greater fitted-model sensitivity.')
    a,b = st.columns(2)
    with a:
        model_id = st.selectbox('Fitted model',ids,format_func=model_label,key='interp_ind_model')
    with b:
        count = st.slider('Number of predictors',5, min(30,int(individual.model_id.eq(model_id).sum())),15,key='interp_ind_count')
    selected = top_rows(individual,model_id,'mean_importance_mw',count)
    ui.render_chart(signed_chart(selected,'feature','mean_importance_mw','Mean MAE increase (MW)',MODELS[model_id].color,dispersion=dispersion),key='interp_ind_chart')
    all_rows = individual.loc[individual.model_id.eq(model_id)]
    st.caption(f'{int(all_rows.mean_importance_mw.lt(0).sum())} of {len(all_rows)} individual estimates are negative for this model. No predictors were removed based on these results.')
    with st.expander('All individual predictor results'):
        show_table(all_rows.sort_values('mean_importance_mw',ascending=False),{'feature':'Predictor','mean_importance_mw':'Mean MAE increase (MW)','std_importance_mw':'Repeat SD (MW)','mean_importance_pct':'MAE increase (%)'})
    ui.section_header('Ridge regression coefficients','Signed prediction change per one training-standard-deviation increase in a predictor, with other model inputs fixed.')
    n = st.slider('Number of coefficients',5, min(30,int(coefficients.model_id.eq(ridge).sum())),15,key='interp_coef_count')
    selected = top_rows(coefficients,ridge,'standardised_coefficient_mw',n,absolute=True)
    ui.render_chart(signed_chart(selected,'feature','standardised_coefficient_mw','Standardised coefficient (MW)',MODELS[ridge].color),key='interp_coef_chart')
    st.caption('Blue: positive coefficient; amber: negative coefficient. Ranked by absolute magnitude. Correlated predictors and interactions complicate interpretation.')
    with st.expander('All Ridge coefficient estimates'):
        show_table(top_rows(coefficients,ridge,'standardised_coefficient_mw',len(coefficients),absolute=True),{'feature':'Predictor','training_std':'Training SD','standardised_coefficient_mw':'Standardised coefficient (MW)','raw_coefficient_mw':'Raw coefficient (MW per input unit)'})
    with st.expander('Methodology and limitations'):
        st.write('Permutation importance measures sensitivity to artificial perturbations, not causal effects or operational data outages. Random row permutations disrupt temporal dependence. Individual permutations can break deterministic feature relationships; group permutations recalculate affected interactions. Neither importance estimates nor coefficient magnitudes establish independent feature contributions.')
        st.write('Stored interpretation tables are checked for feature coverage, model roles, repeat counts and numerical consistency with verified final MAE. They are not independently fingerprinted or recomputed by this dashboard. The original interpretation experiments are documented in the technical report.')
    ui.source_footer()

if __name__=='__main__':
    main()
