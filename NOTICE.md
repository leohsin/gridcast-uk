# GridCast UK — Licensing and attribution

## Original software

Copyright (c) 2026 Ruo-Hao Hsin.

The MIT licence in `LICENSE` applies to original software in this repository for which the copyright holder has authority to grant that licence, including Python source, scripts, tests, Streamlit application code and original notebook code. It does not relicense third-party material.

Original research reports, written analysis, figures and notebook outputs are not granted an MIT licence by this notice. Copyright in original non-software materials is retained; applicable third-party licences and statutory exceptions are unaffected.

## Electricity demand data

**Supported by National Energy SO Open Data**

Source: National Energy System Operator (NESO), Historic Demand Data.

- Dataset: https://www.neso.energy/data-portal/historic-demand-data
- Licence: National Energy SO Open Data Licence v1.0, https://www.neso.energy/data-portal/neso-open-licence

GridCast UK selects historical national demand observations, standardises timestamps, validates coverage, and produces aligned Parquet exports and research summaries. The historical demand export and observed demand in the evaluation predictions retain applicable source-data rights. NESO's licence governs reuse of its licensed information; the software licence does not supersede it.

## Archived weather forecasts

Weather data provided by Open-Meteo via its Previous Runs API.

- Source: https://open-meteo.com/en/docs/previous-runs-api
- Provider licensing information: https://open-meteo.com/en/license
- Data licence: Creative Commons Attribution 4.0 International (CC BY 4.0), https://creativecommons.org/licenses/by/4.0/

The research selects regional archived forecasts, aligns them to demand intervals, and constructs aggregates, nonlinear transformations and interaction features. Original weather downloads and processed feature datasets are not committed. Weather-derived analyses and model outputs acknowledge this source and preserve applicable third-party rights. See the provider documentation for upstream weather model credits. The terms for accessing the API service are separate from the licence of the data returned by it; consult https://open-meteo.com/en/pricing before commercial API access.

## Published research artifacts

The dashboard data, numerical results, reports and figures are historical research artifacts. Source-data rights remain with their respective holders; no blanket MIT licence is granted over these artifacts. See `data/dashboard/README.md` for the dashboard dataset description and provenance.

## Dependencies and non-endorsement

Third-party packages remain subject to their own licences. GridCast UK is an independent research project and is not endorsed by NESO, Open-Meteo or their upstream providers. It does not provide verified operational forecasts.

Source licensing pages reviewed 14 December 2026.
