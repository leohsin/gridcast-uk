"""Build technical and portfolio editions from frozen GridCast UK artifacts.

Place in scripts/reports/ and run with uv run --locked python.
Dependencies: reportlab (no model fitting, notebook execution or network calls).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from html import escape
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    BaseDocTemplate, Frame, Image, KeepTogether, NextPageTemplate,
    PageBreak, PageTemplate, Paragraph, Spacer, Table, TableStyle,
)
from reportlab.platypus.tableofcontents import TableOfContents

ROOT = Path(__file__).resolve().parents[2]
NAVY = colors.HexColor('#102A43')
TEAL = colors.HexColor('#0F766E')
INK = colors.HexColor('#1E293B')
SLATE = colors.HexColor('#526477')
RULE = colors.HexColor('#D8E2E9')
PALE = colors.HexColor('#F0F5F7')
WHITE = colors.white
PAGE_W, PAGE_H = A4
MARGIN = 19 * mm
WIDTH = PAGE_W - 2 * MARGIN

# Explicit ordering prevents silently omitting a missing chapter.
SECTIONS = [
    '01_executive_summary.md', '02_problem_formulation.md',
    '03_data_and_validation.md', '04_exploratory_analysis.md',
    '05_experimental_design.md', '06_feature_engineering.md',
    '07_model_development.md', '08_model_optimisation.md',
    '09_final_evaluation.md', '10_statistical_evidence.md',
    '11_forecast_robustness.md', '12_failure_case_study.md',
    '13_model_interpretation.md', '14_conclusions.md', '15_references.md',
]
SCENARIOS = ('conservative', 'recent_demand')
LABELS = {
    'conservative__weekly_average_3': 'Conservative benchmark',
    'conservative__ridge': 'Conservative Ridge',
    'conservative__hist_gradient_boosting': 'Conservative HGB',
    'recent_demand__persistence_24_5h': 'Recent-demand benchmark',
    'recent_demand__ridge': 'Recent-demand Ridge',
    'recent_demand__hist_gradient_boosting': 'Recent-demand HGB',
}
# Each entry: subsection heading, genuine notebook PNG, caption.
# 15 of the 18 verified exports are included in this first edition.
FIGURES = {
    3: [('Solar radiation source investigation', 'solar_radiation_validation.png',
         'Source investigation: instantaneous versus hourly mean radiation forecasts for Manchester.')],
    4: [('Seasonal and intraday demand patterns', 'seasonal_intraday_demand.png',
         'Seasonal intraday profiles of Great Britain electricity demand, 2021–2025.'),
        ('Temperature and electricity demand', 'temperature_demand.png',
         'Development-period relationship between forecast temperature and electricity demand. Relationships are descriptive.')],
    5: [('Information availability scenarios', 'information_availability.png',
         'Historical demand information permitted under each scenario; availability is assumed.'),
        ('Chronological model development', 'chronological_splits.png',
         'Chronological model selection and final evaluation, including label-availability exclusions.')],
    7: [('Initial forecasting experiments', 'initial_model_comparison.png',
         'Matched validation experiments with and without archived regional weather forecasts.')],
    8: [('Feature ablation experiments', 'feature_ablation.png',
         'Validation performance across alternative feature representations and model architectures.')],
    9: [('Recent-demand forecasting performance', 'final_performance.png',
         'Final evaluation of all six forecasting configurations on a common sample.'),
        ('Forecast bias and residual errors', 'actual_vs_predicted.png',
         'Actual demand and frozen primary-model forecasts during the evaluation period.')],
    10: [('Block-length sensitivity', 'bootstrap_confidence_intervals.png',
          'Paired MAE reductions and individual 95% circular moving-block bootstrap intervals. Seven-day blocks are primary; 14 and 28 days are sensitivity specifications.')],
    11: [('Intraday forecasting performance', 'intraday_errors.png',
          'Intraday accuracy and signed bias using UK local settlement times.'),
         ('Weather-dependent forecasting errors', 'conditional_accuracy.png',
          'MAE across realised demand and forecast weather conditions.'),
         ('Conditional model ranking reversals', 'conditional_bias.png',
          'Signed forecast errors conditional on realised demand and forecast radiation. These relationships are descriptive.')],
    12: [('Easter weekend: a shared forecasting failure', 'easter_case_study.png',
          'Easter Sunday and Monday: actual demand, frozen forecasts and signed errors in both scenarios.')],
    13: [('Grouped permutation importance', 'grouped_importance.png',
          'Mean increase in evaluation MAE after joint permutation of information families. Importance is not a causal effect.')],
}


def require(condition, message):
    """Use explicit validation, including when Python is run with -O."""
    if not condition:
        raise ValueError(message)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def number(value):
    value = float(value)
    require(math.isfinite(value), f'Non-finite numeric value: {value}')
    return value


def fmt(value, digits=2):
    return f'{number(value):,.{digits}f}'


def pct(value, digits=2):
    return fmt(value, digits) + '%'


def unique_index(rows, key):
    result = {key(row): row for row in rows}
    require(len(result) == len(rows), 'Duplicate artifact keys')
    return result


def load_inputs(root):
    report = root / 'reports' / 'research_report'
    content_dir = report / 'content'
    figure_dir = report / 'figures'
    results_dir = root / 'reports' / 'results'
    evaluation = results_dir / 'evaluation'

    content = {}
    for index, name in enumerate(SECTIONS, 1):
        path = content_dir / name
        text = path.read_text(encoding='utf-8-sig').strip()
        require(text.startswith('# '), f'{name}: expected a Markdown H1 title')
        require(len(text) > 100, f'{name}: missing substantive content')
        content[index] = text

    figure_records = read_json(figure_dir / 'figure_manifest.json')
    figures = unique_index(figure_records, lambda row: row['filename'])
    require(len(figures) == 18, 'Expected 18 entries in figure_manifest.json')
    for filename, record in figures.items():
        require(Path(filename).name == filename, f'Unsafe figure filename: {filename}')
        path = figure_dir / filename
        raw = path.read_bytes()
        require(raw.startswith(b'\x89PNG\r\n\x1a\n'), f'Invalid PNG: {filename}')
        require(len(raw) == record['size_bytes'], f'Figure size mismatch: {filename}')
        require(sha256(path) == record['sha256'], f'Figure hash mismatch: {filename}')
        require(int.from_bytes(raw[16:20], 'big') == record['width_px'], f'Figure width mismatch: {filename}')
        require(int.from_bytes(raw[20:24], 'big') == record['height_px'], f'Figure height mismatch: {filename}')
    for entries in FIGURES.values():
        for _, filename, _ in entries:
            require(filename in figures, f'Unregistered report figure: {filename}')

    manifest_path = results_dir / 'final_model_config.json'
    manifest = read_json(manifest_path)
    protocol = manifest['evaluation_protocol']
    model_configs = unique_index(manifest['models'], lambda r: r['model_id'])
    final = unique_index(read_csv(evaluation / 'final_metrics.csv'), lambda r: r['model_id'])
    require(set(final) == set(LABELS), 'Unexpected final forecasting configurations')
    require(set(model_configs) == {k for k, v in final.items() if v['role'] != 'baseline'}, 'Frozen model coverage mismatch')
    manifest_hash = sha256(manifest_path)
    for model_id, row in final.items():
        require(row['manifest_sha256'] == manifest_hash, f'Manifest fingerprint mismatch: {model_id}')
        require(row['dataset_sha256'] == manifest['dataset']['sha256'], f'Dataset fingerprint mismatch: {model_id}')
        require(int(row['n_observations']) == int(protocol['n_final_evaluation']), f'Evaluation count mismatch: {model_id}')
        if model_id in model_configs:
            config = model_configs[model_id]
            require(row['role'] == config['role'], f'Frozen role mismatch: {model_id}')
            require(int(number(row['n_features'])) == int(config['n_features']), f'Feature count mismatch: {model_id}')
            require(len(config['feature_columns']) == int(config['n_features']), f'Frozen feature definition mismatch: {model_id}')

    statistical = read_csv(evaluation / 'statistical_comparisons.csv')
    require(len(statistical) == 18, 'Expected 18 bootstrap comparison rows')
    comparisons = unique_index(statistical, lambda r: (r['reference'], r['candidate'], int(number(r['block_length_days']))))
    expected_pairs = set()
    for scenario in SCENARIOS:
        members = [k for k, v in final.items() if v['scenario'] == scenario]
        base = next(k for k in members if final[k]['role'] == 'baseline')
        ridge = f'{scenario}__ridge'
        hgb = f'{scenario}__hist_gradient_boosting'
        expected_pairs.update((a, b, days) for a, b in [(base, ridge), (base, hgb), (ridge, hgb)] for days in (7, 14, 28))
    require(set(comparisons) == expected_pairs, 'Unexpected bootstrap reference/candidate pairs')
    for (reference, candidate, _), row in comparisons.items():
        expected = number(final[reference]['mae_mw']) - number(final[candidate]['mae_mw'])
        require(math.isclose(number(row['mae_reduction_mw']), expected, abs_tol=0.005), 'Bootstrap point estimate mismatch')
        require(number(row['ci_lower_mw']) <= number(row['ci_upper_mw']), 'Invalid confidence interval')

    grouped = read_csv(evaluation / 'grouped_importance.csv')
    require(len(grouped) == 32, 'Expected 32 grouped importance rows')
    grouped_index = unique_index(grouped, lambda r: (r['model_id'], r['group']))
    for row in grouped:
        require(math.isclose(number(row['original_mae_mw']), number(final[row['model_id']]['mae_mw']), abs_tol=0.005), 'Grouped importance original MAE mismatch')
        require(math.isclose(number(row['mean_importance_mw']), number(row['mean_permuted_mae_mw']) - number(row['original_mae_mw']), abs_tol=0.005), 'Grouped importance arithmetic mismatch')
    conditional = unique_index(read_csv(evaluation / 'conditional_metrics.csv'), lambda r: (r['analysis'], r['condition'], r['model_id']))
    daily = unique_index(read_csv(evaluation / 'daily_metrics.csv'), lambda r: (r['local_date'], r['model_id']))
    require(len(conditional) == 138, 'Expected 138 conditional metric rows')
    require(len(daily) == 1956, 'Expected 1,956 daily metric rows')

    return dict(report=report, figure_dir=figure_dir, figures=figures, content=content,
                manifest=manifest, protocol=protocol, configs=model_configs,
                final=final, comparisons=comparisons, grouped=grouped_index,
                conditional=conditional, daily=daily)


# Fonts are ReportLab's built-in, portable PDF fonts. No OS-specific font paths.
STYLES = {
    'title': ParagraphStyle('SectionTitle', fontName='Helvetica-Bold', fontSize=22, leading=26, textColor=NAVY, spaceAfter=13, keepWithNext=True),
    'h2': ParagraphStyle('H2', fontName='Helvetica-Bold', fontSize=13.1, leading=16, textColor=NAVY, spaceBefore=8, spaceAfter=4, keepWithNext=True),
    'h3': ParagraphStyle('H3', fontName='Helvetica-Bold', fontSize=11.2, leading=14.5, textColor=TEAL, spaceBefore=7, spaceAfter=4, keepWithNext=True),
    'body': ParagraphStyle('Body', fontName='Helvetica', fontSize=10.5, leading=13.5, textColor=INK, spaceAfter=5, allowWidows=0, allowOrphans=0, splitLongWords=1),
    'bullet': ParagraphStyle('Bullet', fontName='Helvetica', fontSize=10.5, leading=13.5, textColor=INK, leftIndent=14, firstLineIndent=0, bulletIndent=1, spaceAfter=3, allowWidows=0, allowOrphans=0),
    'caption': ParagraphStyle('Caption', fontName='Helvetica', fontSize=9, leading=12, textColor=SLATE, spaceBefore=5, spaceAfter=4),
    'source': ParagraphStyle('Source', fontName='Helvetica', fontSize=8, leading=10, textColor=SLATE, spaceAfter=8),
    'table': ParagraphStyle('TableBody', fontName='Helvetica', fontSize=9, leading=11.7, textColor=INK),
    'tablehead': ParagraphStyle('TableHead', fontName='Helvetica-Bold', fontSize=9, leading=11.7, textColor=WHITE),
    'tabletitle': ParagraphStyle('TableTitle', fontName='Helvetica-Bold', fontSize=10.4, leading=13, textColor=NAVY, spaceBefore=9, spaceAfter=5, keepWithNext=True),
    'deck': ParagraphStyle('Deck', fontName='Helvetica', fontSize=12, leading=16, textColor=TEAL, spaceAfter=12),
    'kpi': ParagraphStyle('KPI', fontName='Helvetica-Bold', fontSize=23, leading=26, textColor=TEAL),
    'kpidesc': ParagraphStyle('KPIDesc', fontName='Helvetica', fontSize=9, leading=12, textColor=SLATE),
}


def portable(text):
    """Replace common glyphs not reliably present in the PDF base fonts."""
    return str(text).translate(str.maketrans({'−': '-', '‑': '-', '→': ' to ', '≤': '<=', '≥': '>=', 'α': 'alpha', 'β': 'beta', '×': '×', '\u00a0': ' '}))


INLINE = re.compile(r'(`[^`]+`|\*\*[^*]+\*\*|\[[^\]]+\]\(https?://[^\s)]+\)|https?://[^\s<>]+|(?<!\*)\*[^*\n]+\*(?!\*))')


def inline(text):
    """Render the small Markdown subset used in the report, escaping XML."""
    text = portable(text)
    chunks = []
    end = 0
    for match in INLINE.finditer(text):
        chunks.append(escape(text[end:match.start()]))
        token = match.group()
        if token.startswith('`'):
            chunks.append('<font name="Courier">' + escape(token[1:-1]) + '</font>')
        elif token.startswith('**'):
            chunks.append('<b>' + escape(token[2:-2]) + '</b>')
        elif token.startswith('*'):
            chunks.append('<i>' + escape(token[1:-1]) + '</i>')
        elif token.startswith('['):
            label, url = token[1:-1].split('](', 1)
            chunks.append(f'<link href="{escape(url, quote=True)}" color="#0F766E">{escape(label)}</link>')
        else:
            url = token.rstrip('.,;')
            tail = token[len(url):]
            chunks.append(f'<link href="{escape(url, quote=True)}" color="#0F766E">{escape(url)}</link>{escape(tail)}')
        end = match.end()
    chunks.append(escape(text[end:]))
    return ''.join(chunks)


def para(text, style='body'):
    return Paragraph(inline(text), STYLES[style])


def table_block(title, headers, rows, widths=None, note=None):
    """Keep compact tables together; allow explicit wrapping inside cells."""
    widths = widths or [1 / len(headers)] * len(headers)
    matrix = [[para(h, 'tablehead') for h in headers]]
    matrix += [[para(str(v), 'table') for v in row] for row in rows]
    table = Table(matrix, colWidths=[WIDTH * x / sum(widths) for x in widths], repeatRows=1, hAlign='LEFT')
    table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), NAVY),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [WHITE, PALE]),
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('LEFTPADDING', (0, 0), (-1, -1), 7),
        ('RIGHTPADDING', (0, 0), (-1, -1), 7),
        ('TOPPADDING', (0, 0), (-1, -1), 6),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
        ('LINEBELOW', (0, -1), (-1, -1), 0.5, RULE),
    ]))
    items = [para(title, 'tabletitle'), table]
    if note:
        items.append(para(note, 'caption'))
    items.append(Spacer(1, 7))
    return KeepTogether(items)


def kpi_panel(data):
    final = data['final']['recent_demand__hist_gradient_boosting']
    entries = [(pct(final['mae_improvement_pct']), 'MAE reduction vs persistence'),
               (pct(final['wape_pct'], 3), 'Evaluation WAPE'),
               (fmt(final['mae_mw'], 0) + ' MW', 'Mean absolute error'),
               (fmt(final['n_observations'], 0), 'Evaluation intervals')]
    cells = [[para(v, 'kpi'), para(label, 'kpidesc')] for v, label in entries]
    t = Table([cells[:2], cells[2:]], colWidths=[WIDTH / 2] * 2)
    t.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, -1), PALE), ('VALIGN', (0, 0), (-1, -1), 'TOP'),
                           ('LEFTPADDING', (0, 0), (-1, -1), 12), ('RIGHTPADDING', (0, 0), (-1, -1), 12),
                           ('TOPPADDING', (0, 0), (-1, -1), 10), ('BOTTOMPADDING', (0, 0), (-1, -1), 10),
                           ('INNERGRID', (0, 0), (-1, -1), 3, WHITE)]))
    return KeepTogether([t, para('Recent-demand HGB; historical evaluation under assumed information availability.', 'caption')])


def artifact_tables(data):
    p, final, configs = data['protocol'], data['final'], data['configs']
    tables = {}
    tables[(5, 'Chronological model development')] = lambda: table_block(
        'Chronological sample allocation', ['Stage', 'Eligible observations'],
        [[label, fmt(p[key], 0)] for label, key in [
            ('Initial training', 'n_initial_training'), ('Validation selection', 'n_validation_selection'),
            ('Final training', 'n_final_training'), ('Final evaluation', 'n_final_evaluation')]], [0.65, 0.35])
    tables[(6, 'Alternative feature representations')] = lambda: table_block(
        'Candidate predictor inventory', ['Feature family', 'Count'],
        [('Calendar', 9), ('Historical demand lags', 6), ('Historical demand statistics', 12),
         ('Regional weather', 32), ('Spatial weather means and deviations', 8),
         ('Nonlinear temperature deviations', 2), ('Interactions', 8), ('Total', 77)], [0.8, 0.2])

    def frozen_table():
        rows = []
        for key in LABELS:
            if key not in configs:
                continue
            c = configs[key]
            p = c['parameters']
            parameters = ('alpha=' + str(p['alpha'])) if c['model'] == 'ridge' else (
                f"rate={p['learning_rate']}; iterations={p['max_iter']}; leaves={p['max_leaf_nodes']}")
            rows.append([LABELS[key], c['role'].title(), c['n_features'], parameters, fmt(c['validation_metrics']['mae_mw'])])
        return table_block('Frozen model configurations', ['Model', 'Role', 'Features', 'Parameters', 'Val. MAE (MW)'], rows,
                           [0.25, 0.14, 0.12, 0.30, 0.19])
    tables[(8, 'Frozen model selection')] = frozen_table

    def final_table():
        rows = [[LABELS[k], v['role'].title(), fmt(v['mae_mw']), fmt(v['rmse_mw']), pct(v['wape_pct'], 3),
                 '—' if v['role'] == 'baseline' else pct(v['mae_improvement_pct'])] for k, v in final.items()]
        rows = sorted(rows, key=lambda r: list(LABELS.values()).index(r[0]))
        return table_block('Evaluation scorecard', ['Model', 'Role', 'MAE (MW)', 'RMSE (MW)', 'WAPE', 'MAE reduction'], rows,
                           [0.26, 0.16, 0.15, 0.15, 0.13, 0.15],
                           'MAE improvement is measured against the scenario-specific benchmark. Roles are preserved from validation.')
    tables[(9, 'Recent-demand forecasting performance')] = final_table

    def bootstrap_table():
        rows = []
        for (a, b, days), v in data['comparisons'].items():
            if days == 7:
                rows.append([LABELS[b] + ' vs ' + LABELS[a], fmt(v['mae_reduction_mw']),
                             f"[{fmt(v['ci_lower_mw'])}, {fmt(v['ci_upper_mw'])}]"])
        return table_block('Primary seven-day bootstrap comparisons', ['Candidate vs reference', 'MAE reduction (MW)', '95% CI (MW)'], rows,
                           [0.49, 0.23, 0.28], 'Individual, unadjusted intervals; positive values favour the candidate.')
    tables[(10, 'Statistical comparison results')] = bootstrap_table

    def radiation_table():
        rows = []
        for k in LABELS:
            if final[k]['role'] != 'baseline':
                zero = data['conditional'][('radiation_band', 'Zero', k)]
                high = data['conditional'][('radiation_band', '>500 W/m2', k)]
                rows.append([LABELS[k], fmt(zero['mae_mw']), fmt(high['mae_mw']), fmt(high['bias_mw'])])
        return table_block('Forecast radiation and error', ['Model', 'Zero rad. MAE', '>500 W/m² MAE', '>500 W/m² bias'], rows,
                           [0.36, 0.21, 0.22, 0.21], 'Errors in MW. Bands are based on forecast radiation, not realised generation.')
    tables[(11, 'Weather-dependent forecasting errors')] = radiation_table

    def easter_table():
        key = 'recent_demand__hist_gradient_boosting'
        rows = []
        for date in ('2026-04-05', '2026-04-06'):
            v = data['daily'][(date, key)]
            rows.append([date, fmt(v['baseline_mae_mw']), fmt(v['mae_mw']), pct(v['wape_pct'], 3), pct(v['mae_improvement_pct'])])
        return table_block('Recent-demand HGB during Easter', ['Local date', 'Baseline MAE', 'HGB MAE', 'WAPE', 'MAE reduction'], rows,
                           [0.22, 0.21, 0.20, 0.17, 0.20], 'MAE in MW. Cases selected retrospectively for diagnosis.')
    tables[(12, 'Deterioration in forecasting performance')] = easter_table

    def weather_table():
        keys = [k for k in LABELS if k in configs]
        rows = [[group.replace('_', ' ').title()] + [fmt(data['grouped'][(k, group)]['mean_importance_mw'], 1) for k in keys]
                for group in ('temperature', 'solar_radiation', 'wind_speed', 'cloud_cover')]
        return table_block('Weather subfamily permutation importance', ['Group', 'C. Ridge', 'C. HGB', 'R. Ridge', 'R. HGB'], rows,
                           [0.32, 0.17, 0.17, 0.17, 0.17], 'Mean MAE increase (MW); C. = conservative, R. = recent demand.')
    tables[(13, 'Weather information')] = weather_table
    return tables


class ReportDocument(BaseDocTemplate):
    """Page templates and PDF bookmarks for chapter navigation."""
    def __init__(self, filename, data, edition='technical'):
        super().__init__(str(filename), pagesize=A4, leftMargin=MARGIN, rightMargin=MARGIN,
                         topMargin=23 * mm, bottomMargin=20 * mm,
                         title='GridCast UK | ' + ('Portfolio Report' if edition == 'portfolio' else 'Research Report'), author='Ruo-Hao Hsin',
                         subject='24-hour-ahead electricity demand forecasting',
                         allowSplitting=True)
        self.data = data
        self.edition = edition
        cover_frame = Frame(MARGIN, MARGIN, WIDTH, PAGE_H - 2 * MARGIN, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
        body_frame = Frame(MARGIN, 20 * mm, WIDTH, PAGE_H - 43 * mm, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
        self.addPageTemplates([PageTemplate(id='Cover', frames=[cover_frame], onPage=self.draw_cover),
                               PageTemplate(id='Body', frames=[body_frame], onPage=self.draw_body)])

    def draw_cover(self, c, doc):
        c.saveState()
        c.setFillColor(NAVY)
        c.rect(0, 0, PAGE_W, PAGE_H, fill=1, stroke=0)
        c.setFillColor(colors.HexColor('#5EEAD4'))
        c.rect(MARGIN, PAGE_H - 59 * mm, 24 * mm, 2 * mm, fill=1, stroke=0)
        c.setFillColor(colors.HexColor('#B9D3DF'))
        c.setFont('Helvetica-Bold', 10)
        c.drawString(MARGIN, PAGE_H - 39 * mm, 'APPLIED DATA SCIENCE / ENERGY SYSTEMS')
        c.setFillColor(WHITE)
        c.setFont('Helvetica-Bold', 43)
        c.drawString(MARGIN, PAGE_H - 83 * mm, 'GridCast UK')
        title_style = ParagraphStyle('CoverTitle', fontName='Helvetica-Bold', fontSize=24, leading=29, textColor=WHITE)
        title = Paragraph('24-Hour-Ahead Electricity<br/>Demand Forecasting', title_style)
        _, height = title.wrap(WIDTH, 200)
        title.drawOn(c, MARGIN, PAGE_H - 94 * mm - height)
        sub = Paragraph('Machine learning, information availability<br/>and forecast robustness', ParagraphStyle('CoverSub', fontName='Helvetica', fontSize=14, leading=19, textColor=colors.HexColor('#B9D3DF')))
        _, height = sub.wrap(WIDTH, 120)
        sub.drawOn(c, MARGIN, PAGE_H - 126 * mm - height)
        final = self.data['final']['recent_demand__hist_gradient_boosting']
        metrics = [(pct(final['mae_improvement_pct']), 'MAE reduction'), (pct(final['wape_pct'], 3), 'Evaluation WAPE'), (fmt(final['n_observations'], 0), 'Evaluation intervals')]
        y = PAGE_H - 193 * mm
        for i, (value, label) in enumerate(metrics):
            x = MARGIN + WIDTH * i / 3
            c.setFillColor(colors.HexColor('#5EEAD4'))
            c.setFont('Helvetica-Bold', 26)
            c.drawString(x, y, value)
            c.setFillColor(colors.HexColor('#B9D3DF'))
            c.setFont('Helvetica', 10)
            c.drawString(x, y - 17, label)
        detail = Paragraph('Recent-demand histogram gradient boosting. Historical evaluation under assumed information availability; improvement measured against 24.5-hour persistence.', ParagraphStyle('CoverDetail', fontName='Helvetica', fontSize=10, leading=14, textColor=colors.HexColor('#B9D3DF')))
        _, h = detail.wrap(WIDTH, 100)
        detail.drawOn(c, MARGIN, y - 33 - h)
        c.setStrokeColor(colors.HexColor('#365264'))
        c.line(MARGIN, 45 * mm, PAGE_W - MARGIN, 45 * mm)
        c.setFont('Helvetica-Bold', 13)
        c.setFillColor(WHITE)
        c.drawString(MARGIN, 36 * mm, 'Ruo-Hao Hsin')
        c.setFont('Helvetica', 10)
        c.setFillColor(colors.HexColor('#B9D3DF'))
        c.drawString(MARGIN, 29 * mm, 'December 2026  /  ' + ('Portfolio edition' if self.edition == 'portfolio' else 'Technical edition'))
        c.restoreState()

    def draw_body(self, c, doc):
        c.saveState()
        c.setFont('Helvetica-Bold', 8.5)
        c.setFillColor(NAVY)
        c.drawString(MARGIN, PAGE_H - 13 * mm, 'GRIDCAST UK')
        c.setFont('Helvetica', 8.5)
        c.setFillColor(SLATE)
        c.drawRightString(PAGE_W - MARGIN, PAGE_H - 13 * mm, 'PORTFOLIO REPORT' if self.edition == 'portfolio' else 'RESEARCH REPORT')
        c.setStrokeColor(RULE)
        c.line(MARGIN, PAGE_H - 16 * mm, PAGE_W - MARGIN, PAGE_H - 16 * mm)
        c.line(MARGIN, 15 * mm, PAGE_W - MARGIN, 15 * mm)
        c.setFont('Helvetica', 8.5)
        c.drawString(MARGIN, 10 * mm, '24-hour-ahead electricity demand forecasting')
        c.drawRightString(PAGE_W - MARGIN, 10 * mm, f'{doc.page:02d}')
        c.restoreState()

    def afterFlowable(self, flowable):
        if hasattr(flowable, 'chapter_key'):
            key = flowable.chapter_key
            title = flowable.getPlainText()
            self.canv.bookmarkPage(key)
            self.canv.addOutlineEntry(title, key, level=0, closed=False)
            self.notify('TOCEntry', (0, title, self.page, key))


def markdown_blocks(text):
    """Parse headings, paragraphs, list items and ordinary Markdown tables."""
    lines = text.splitlines()
    paragraph = []
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        heading = re.match(r'^(#{1,6})\s+(.+)$', line)
        bullet = re.match(r'^([-*+] |\d+\. )(.+)$', line)
        if not line or heading or bullet or line.startswith('|'):
            if paragraph:
                yield 'body', ' '.join(paragraph)
                paragraph = []
        if heading:
            yield f'h{len(heading.group(1))}', heading.group(2)
        elif bullet:
            item = [bullet.group(2)]
            # Handle wrapped lines within a list item.
            while i + 1 < len(lines) and lines[i+1].startswith(('  ', '\t')) and lines[i+1].strip():
                i += 1
                item.append(lines[i].strip())
            marker = bullet.group(1).strip()
            yield 'bullet', ('•' if marker in ('-', '*', '+') else marker, ' '.join(item))
        elif line.startswith('|'):
            table_lines = [line]
            while i + 1 < len(lines) and lines[i+1].strip().startswith('|'):
                i += 1
                table_lines.append(lines[i].strip())
            cells = [[v.strip() for v in row.strip('|').split('|')] for row in table_lines]
            cells = [r for r in cells if not all(re.fullmatch(r':?-{3,}:?', v) for v in r)]
            yield 'table', cells
        elif line and line != '---':
            paragraph.append(line)
        i += 1
    if paragraph:
        yield 'body', ' '.join(paragraph)


def build_story(data):
    story = [Spacer(1, 1), NextPageTemplate('Body'), PageBreak()]
    # Table of contents with working internal links and page numbers.
    story.append(para('Contents', 'title'))
    story.append(para('Research methodology, evaluation evidence and model diagnostics.', 'body'))
    toc = TableOfContents()
    toc.levelStyles = [ParagraphStyle('TOCLevel', fontName='Helvetica', fontSize=11, leading=20, textColor=INK, leftIndent=0, firstLineIndent=0)]
    toc.dotsMinLevel = 0
    story.append(toc)
    story.append(Spacer(1, 16))
    story.append(para('Source: GridCast UK research artifacts and executed notebooks. HGB denotes histogram gradient boosting.', 'caption'))
    story.append(PageBreak())

    dynamic = artifact_tables(data)
    figure_count = 0
    used_figures = set()
    used_tables = set()

    def append_attachments(section, heading):
        nonlocal figure_count
        if (section, heading) in dynamic and (section, heading) not in used_tables:
            story.append(dynamic[(section, heading)]())
            used_tables.add((section, heading))
        for anchor, filename, caption in FIGURES.get(section, []):
            if anchor != heading or filename in used_figures:
                continue
            record = data['figures'][filename]
            w, h = record['width_px'], record['height_px']
            # Preserve aspect ratio and avoid over-tall image/caption blocks.
            scale = min(WIDTH / w, 360 / h)
            image = Image(str(data['figure_dir'] / filename), width=w * scale, height=h * scale)
            image.hAlign = 'CENTER'
            figure_count += 1
            story.append(KeepTogether([Spacer(1, 6), image,
                para(f'**Figure {figure_count}.** {caption}', 'caption'),
                para(f"Source: {record['source_notebook']} (cell {record['cell_index']}).", 'source')]))
            used_figures.add(filename)

    for section, content in data['content'].items():
        # Continuous section flow avoids stranding a short ending on a page
        # before a forced chapter break; the TOC still locates each section.
        if section > 1:
            story.append(Spacer(1, 16))
        current_heading = None
        pending_bullets = []
        for kind, value in markdown_blocks(content):
            if kind != 'bullet' and pending_bullets:
                story.append(KeepTogether(pending_bullets))
                pending_bullets = []
            if kind == 'h1':
                title = para(f'{section:02d}  {value}', 'title')
                title.chapter_key = f'chapter-{section:02d}'
                story.append(title)
                if section == 1:
                    story.append(kpi_panel(data))
            elif kind in ('h2', 'h3', 'h4', 'h5', 'h6'):
                append_attachments(section, current_heading)
                current_heading = value
                story.append(para(value, 'h2' if kind == 'h2' else 'h3'))
            elif kind == 'bullet':
                marker, text = value
                pending_bullets.append(Paragraph(inline(text), STYLES['bullet'], bulletText=marker))
            elif kind == 'table':
                require(len(value) >= 2 and all(len(row) == len(value[0]) for row in value), f'Malformed Markdown table in section {section}')
                story.append(table_block('Supporting table', value[0], value[1:]))
            else:
                story.append(para(value))
        if pending_bullets:
            story.append(KeepTogether(pending_bullets))
        append_attachments(section, current_heading)
        # If a heading has been edited, retain the asset instead of silently
        # dropping it. A warning makes the placement change visible.
        for anchor, filename, _ in FIGURES.get(section, []):
            if filename not in used_figures:
                print(f'WARNING: heading not found: {anchor!r}; appending {filename} to section {section}.')
                append_attachments(section, anchor)
        for key in dynamic:
            if key[0] == section and key not in used_tables:
                print(f'WARNING: table anchor not found: {key[1]!r}; appending table to section {section}.')
                append_attachments(section, key[1])
    expected = sum(len(v) for v in FIGURES.values())
    require(figure_count == expected, 'Report figure count mismatch')
    require(len(used_tables) == len(dynamic), 'Report table count mismatch')
    print(f'Figures selected for PDF: {figure_count}/{len(data["figures"])}')
    print(f'Supplementary tables: {len(used_tables)} (plus executive KPI panel)')
    return story


def build_portfolio_story(data):
    """Editorial portfolio edition; shared figures, configuration and CSV tables.

    Each page has one research message. Explicit breaks are intentional here;
    the technical edition instead flows continuously. No model is re-fitted.
    """
    story = [Spacer(1, 1), NextPageTemplate('Body'), PageBreak()]
    tables = artifact_tables(data)
    final = data['final']
    p = data['protocol']
    rh = 'recent_demand__hist_gradient_boosting'
    rr = 'recent_demand__ridge'
    ch = 'conservative__hist_gradient_boosting'
    cr = 'conservative__ridge'
    rb = 'recent_demand__persistence_24_5h'
    n = 0
    fig_no = 0

    def page(title, deck):
        nonlocal n
        if n:
            story.append(PageBreak())
        n += 1
        heading = para(title, 'title')
        heading.chapter_key = f'portfolio-{n:02d}'
        story.extend([heading, para(deck, 'deck')])

    def body(text):
        story.append(para(text))

    def sub(title, text):
        story.extend([para(title, 'h2'), para(text)])

    def table(section, anchor):
        story.append(tables[(section, anchor)]())

    def fig(filename, max_height=300):
        nonlocal fig_no
        record = data['figures'][filename]
        caption = next(c for entries in FIGURES.values() for _, f, c in entries if f == filename)
        w, h = record['width_px'], record['height_px']
        scale = min(WIDTH / w, max_height / h)
        picture = Image(str(data['figure_dir'] / filename), width=w*scale, height=h*scale)
        picture.hAlign = 'CENTER'
        fig_no += 1
        story.append(KeepTogether([Spacer(1, 5), picture,
            para(f'**Figure {fig_no}.** {caption}', 'caption'),
            para(f"Source: {record['source_notebook']} (cell {record['cell_index']}).", 'source')]))

    def improvement(a, b):
        return pct(100 * (1 - number(final[b]['mae_mw']) / number(final[a]['mae_mw'])))

    page('Electricity demand, 24 hours ahead', 'Executive summary / research case study')
    story.append(kpi_panel(data))
    body('GridCast UK investigates half-hourly national electricity demand in Great Britain using historical demand, archived regional weather forecasts and calendar information. Two information scenarios distinguish restricted historical demand from more recent observations.')
    sub('What worked', f"All four fitted configurations outperform their respective historical benchmarks. Recent-demand histogram gradient boosting (HGB) records {fmt(final[rh]['mae_mw'])} MW MAE and {pct(final[rh]['wape_pct'], 3)} WAPE on {fmt(p['n_final_evaluation'], 0)} evaluation intervals (January-November 2026).")
    sub('What the headline conceals', 'The conservative architecture ranking changes after validation. Errors concentrate around midday and unusual holidays; a model that wins overall can lose under specific weather conditions.')
    sub('What the evidence supports', 'Paired block-bootstrap comparisons and model diagnostics support the observed historical improvements, conditional on the fitted models and information assumptions. This is not an untouched holdout or a verified operational backtest.')
    body('The complete technical report and executed notebooks document the research in detail. [Repository and code](https://github.com/leohsin/gridcast-uk).')

    page('Data quality before modelling', 'Two primary data sources / one reproducible pipeline')
    story.append(table_block('Research data', ['Source', 'Coverage and role'], [
        ('NESO Historic Demand Data [1]', '103,296 half-hourly records, 2021-Nov 2026; national demand target and historical lags.'),
        ('Open-Meteo Previous Runs [3, 4]', 'Hourly archived forecasts across eight locations; temperature, radiation, cloud and wind.')], [0.35, 0.65]))
    body('Weather locations: Birmingham, Cardiff, Edinburgh, Glasgow, Leeds, London, Manchester and Newcastle. UTC timestamps preserve elapsed-time alignment; calendar features use UK local time. The common modelling sample starts on 7 March 2024.')
    fig('solar_radiation_validation.png', 215)
    sub('A concrete data-quality decision', 'Suspicious instantaneous radiation values motivated a comparison with hourly mean radiation. The pipeline adopts hourly mean radiation for modelling. The source investigation is not a verification of every forecast value.')
    body('All 15,648 raw 2026 demand records are labelled actual (A). The earlier annual resources do not expose this indicator. Record classification does not prove numerical accuracy or historical availability.')

    page('Exploration informs features', 'Demand levels vary across time, calendar and weather conditions.')
    fig('seasonal_intraday_demand.png', 210)
    body('Average winter demand (31.22 GW) exceeds summer demand (22.92 GW). Annual mean demand falls from 28.35 GW in 2021 to 26.16 GW in 2025. Calendar and historical statistics represent these recurring and changing patterns.')
    fig('temperature_demand.png', 210)
    body('The development-period temperature-demand relationship is nonlinear. Heating and cooling deviations provide interpretable predictor transformations, not causal or physically estimated thresholds. Weekends and holidays motivate additional calendar indicators.')

    page('Respect the forecast origin', 'A rolling 24-hour horizon, not a single daily issuance.')
    fig('information_availability.png', 170)
    body('Conservative lags: 14, 21 and 28 days before the target. Recent-demand adds 24.5 hours, two days and seven days. The shortest lag refers to a completed interval; immediate publication is assumed. Both scenarios use nominal previous-day weather forecasts [3].')
    fig('chronological_splits.png', 155)
    table(5, 'Chronological model development')
    body('Training labels use an assumed 13-day buffer after settlement ends; the horizon plus buffer excludes 14 calendar days before the relevant boundary. NESO documentation describes publication 21 days in arrears [1]. Neither scenario verifies operational information availability. Model parameters remain fixed during evaluation.')

    page('Engineer information, not just columns', '77 candidate predictors across 22 registered feature configurations.')
    table(6, 'Alternative feature representations')
    sub('Calendar', 'For a periodic variable x with period P, encode sin(2 pi x/P) and cos(2 pi x/P). This preserves continuity at midnight and other periodic boundaries.')
    sub('Historical demand', 'Rolling means and population standard deviations use complete historical windows ending at a permissible lag. Weekly averages and changes capture recurring consumption and shifting demand levels.')
    sub('Weather and interactions', 'Eight regional locations provide 32 raw weather predictors. Equal-weighted means and spatial dispersion summarise regional forecasts. Heating = max(15 - T, 0); cooling = max(T - 21, 0). Four predictors are multiplied by hour sine and cosine, yielding eight interactions.')
    body('Ridge scaling is fitted on training data only. HGB uses the original feature scales. The final models use subsets of the candidate space rather than all 77 predictors.')

    page('Compare, optimise, freeze', 'A controlled model-development process using 2025 validation.')
    fig('initial_model_comparison.png', 195)
    body('Adding regional weather lowers validation MAE by approximately 18-31% across four matched initial configurations. Ridge uses L2 regularisation [5, 10]; HGB learns successive tree corrections under squared-error loss [6, 11]. MAE selects configurations.')
    story.append(table_block('Search progression', ['Stage', 'Scope'], [('Feature ablation', '44 experiments / 22 representations across both architectures'), ('Shortlist', '6 Ridge + 7 HGB candidates'), ('Hyperparameter search', '162 initial + 51 extended experiments'), ('Frozen selection', 'One primary and one challenger per scenario')], [0.38, 0.62]))
    body('All seven boosting candidates improve in the extended search, but their best results occur at the upper 1,600-iteration boundary. These are best observed configurations, not proven optima. Roles are frozen before evaluation.')

    page('Machine learning beats both benchmarks', 'Common 2026 evaluation sample / lower errors are better.')
    table(9, 'Recent-demand forecasting performance')
    fig('final_performance.png', 255)
    body(f"Conservative HGB is {improvement(cr, ch)} lower in MAE than conservative Ridge, reversing the validation ranking. Recent-demand HGB is {improvement(rr, rh)} lower than recent-demand Ridge. Original validation-selected roles remain unchanged.")
    body('Recent-demand models have lower observed MAE than their conservative counterparts, but the configurations also differ in feature representation and hyperparameters. This is not an isolated effect of demand recency.')

    page('Forecast profiles and remaining errors', 'Model parameters are fixed; the forecast origin advances every half hour.')
    fig('actual_vs_predicted.png', 355)
    sub('How to read the profiles', 'The upper panel shows daily mean demand across the evaluation period; the lower panel shows half-hourly demand in the first seven days. Both primary configurations capture recurring demand variation, but can underestimate high winter demand.')
    body('MAE measures typical absolute error, RMSE emphasises large errors, and WAPE divides total absolute error by total absolute demand. Small mean signed errors can hide large errors of opposing signs.')

    page('Quantify uncertainty in improvements', 'Paired daily absolute loss differences / circular moving-block bootstrap [7, 8].')
    fig('bootstrap_confidence_intervals.png', 310)
    ci = data['comparisons'][(rb, rh, 7)]
    sub('Primary comparison', f"Recent-demand HGB reduces MAE versus persistence by {fmt(ci['mae_reduction_mw'])} MW (individual 95% CI: {fmt(ci['ci_lower_mw'])} to {fmt(ci['ci_upper_mw'])} MW).")
    positive = sum(number(v['ci_lower_mw']) > 0 for v in data['comparisons'].values())
    body(f'{positive} of {len(data["comparisons"])} intervals exclude zero on the positive side across six comparisons and three block lengths (7, 14 and 28 days). The 10,000 repetitions per comparison and block length preserve dependence within resampled blocks.')
    body('Intervals are unadjusted and conditional on the fitted models and evaluation losses. They do not include model-selection uncertainty or establish future forecasting superiority.')

    page('Accuracy changes with operating conditions', 'Intraday error and high-radiation ranking reversals.')
    fig('intraday_errors.png', 260)
    table(11, 'Weather-dependent forecasting errors')
    zero = data['conditional'][('radiation_band', 'Zero', rh)]
    high = data['conditional'][('radiation_band', '>500 W/m2', rh)]
    high_ridge = data['conditional'][('radiation_band', '>500 W/m2', rr)]
    body(f"Recent-demand HGB MAE increases from {fmt(zero['mae_mw'])} to {fmt(high['mae_mw'])} MW between zero and high forecast radiation. In the highest band, Ridge has {pct(100*(1-number(high_ridge['mae_mw'])/number(high['mae_mw'])))} lower MAE than HGB.")
    body('All four fitted models have their highest time-slot MAE between 10:30 and 13:00. Embedded solar generation is a plausible hypothesis, but it is not incorporated into the diagnostic analysis; weather forecast errors are not independently measured.')

    page('Easter exposes a shared failure', '5-6 April 2026 / retrospectively selected diagnostic case.')
    fig('easter_case_study.png', 300)
    table(12, 'Deterioration in forecasting performance')
    sub('8.27 GW overprediction', 'At 14:30 UK local time on Easter Sunday, recent-demand HGB predicts 24.56 GW against actual demand of 16.29 GW. All ten of its largest interval errors occur over these two days and involve overprediction.')
    body('The recent-demand HGB model underperforms persistence on Easter Monday. Unusual holiday consumption and embedded generation are possible explanations, not established causes. No condition-specific switching is selected from these results.')

    page('What information do models rely on?', 'Grouped permutation measures fitted model sensitivity, not causal effects [12].')
    fig('grouped_importance.png', 235)
    require(all((rh, group) in data['grouped'] for group in ('conservative_history', 'recent_history')),
            'Portfolio requires recent-demand HGB historical demand subfamily importance rows')
    older = data['grouped'][(rh, 'conservative_history')]['mean_importance_mw']
    recent = data['grouped'][(rh, 'recent_history')]['mean_importance_mw']
    sub('Historical demand dominates when recent information is permitted', f"For recent-demand HGB, permuting recent demand predictors increases MAE by {fmt(recent, 0)} MW, versus {fmt(older, 0)} MW for older historical predictors. This is a perturbation experiment, not a simulation of a real outage.")
    table(13, 'Weather information')
    body('Temperature and radiation are the most influential weather subfamilies. Correlated predictors, disrupted temporal structure and unrealistic combinations limit permutation interpretation. Importance estimates are not additive.')

    page('Conclusions and next research steps', 'Predictive performance is only one dimension of reliability.')
    sub('Research contribution', 'The strongest observed configuration combines recent historical demand with nonlinear boosting. Meaningful benchmarks, chronology, uncertainty and failure diagnostics give context to the performance result.')
    sub('Limitations that matter', 'Historic Demand Data is documented as published 21 days in arrears [1], longer than some experimental assumptions. Weather delivery and actual publication timestamps are unverified. The 2026 evaluation period was explored in an earlier project version. A data-quality notice for 3-13 October 2026 concerns the separate Demand Data Update publication [2]; its applicability to the frozen snapshot is unknown.')
    sub('Next experiments', 'Prioritise independent future evaluation and verified data availability. Then investigate embedded renewable generation, weather forecast errors, holiday representation and adaptive or probabilistic forecasts.')
    sub('Research artifacts and references', 'Full methodology, numbered bibliography and reproducibility details: companion technical report, `GridCast_UK_Research_Report.pdf`. The executed notebooks, frozen configuration and numerical results are available in the [GridCast UK repository](https://github.com/leohsin/gridcast-uk).')
    body('[1] [NESO Historic Demand Data](https://www.neso.energy/data-portal/historic-demand-data) · [2] [Demand Data Update](https://www.neso.energy/data-portal/daily-demand-update) · [3] [Previous Runs API](https://open-meteo.com/en/docs/previous-runs-api) · [4] [Weather variables](https://open-meteo.com/en/docs)')
    body('[5] [Hoerl and Kennard (1970)](https://doi.org/10.1080/00401706.1970.10488634) · [6] [Friedman (2001)](https://doi.org/10.1214/aos/1013203451) · [7] [Künsch (1989)](https://doi.org/10.1214/aos/1176347265) · [8] Politis and Romano (1992), Circular Block-Resampling.')
    body('[10] [Ridge](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html) · [11] [HGB](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html) · [12] [Permutation importance](https://scikit-learn.org/stable/modules/permutation_importance.html). Reference numbering follows the technical edition.')
    print(f'Portfolio sections: {n}; figures: {fig_no}; planned pages including cover: {n+1}')
    return story


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT, help='Repository root (normally inferred from script location).')
    parser.add_argument('--edition', choices=('technical', 'portfolio'), default='technical', help='Select the full research report or concise visual case study.')
    parser.add_argument('--output', type=Path, help='Optional PDF output path.')
    parser.add_argument('--check-only', action='store_true', help='Validate inputs and story without writing a PDF.')
    args = parser.parse_args()
    data = load_inputs(args.root.resolve())
    print('Content files: 15/15')
    print('Figure fingerprints and dimensions: 18/18 PASS')
    print('Frozen model provenance and evaluation counts: PASS')
    print('Bootstrap comparison and grouped importance checks: PASS')
    print('Edition:', args.edition)
    story = build_portfolio_story(data) if args.edition == 'portfolio' else build_story(data)
    if args.check_only:
        print('Input and report assembly checks: PASS')
        return
    output = args.output or data['report'] / ('GridCast_UK_Portfolio_Report.pdf' if args.edition == 'portfolio' else 'GridCast_UK_Research_Report.pdf')
    output = output.resolve()
    require(output.suffix.lower() == '.pdf', 'Output must have a .pdf extension')
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.stem + '.building.pdf')
    try:
        doc = ReportDocument(temporary, data, args.edition)
        doc.multiBuild(story)  # Repeat layout until contents page numbers settle.
        require(temporary.read_bytes().startswith(b'%PDF-'), 'Invalid PDF output')
        if args.edition == 'portfolio':
            require(doc.page == 14, f'Portfolio layout overflow: expected 14 pages, got {doc.page}. Review page composition before publishing.')
        temporary.replace(output)
    finally:
        if temporary.exists():
            temporary.unlink()
    print(f'PDF generated: {output}')
    print(f'Pages: {doc.page}')
    print(f'File size: {output.stat().st_size / 1024:,.1f} KB')
    print('Notebooks executed: NO')
    print('Models trained: NO')
    print('Visual quality assurance: inspect rendered PDF before committing.')


if __name__ == '__main__':
    main()
