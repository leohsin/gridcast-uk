# GridCast UK dashboard data

These compact datasets are generated from the existing historical research snapshot.
They are not live data or newly generated forecasts. The full modelling feature
matrix is deliberately excluded. Timestamps are UTC; display them in Europe/London
for local calendar analysis. Demand and predictions are measured in MW.

- `historical_demand.parquet`: timestamp and national demand, selected from processed demand.
- `evaluation_predictions.parquet`: timestamp, forecast origin, observed demand and six frozen prediction series.
- `data_manifest.json`: source fingerprints, exported file fingerprints and coverage.

## Source attribution

Supported by National Energy SO Open Data

NESO Historic Demand Data: https://www.neso.energy/data-portal/historic-demand-data

NESO Open Data Licence: https://www.neso.energy/data-portal/neso-open-licence

Weather forecast inputs used to train/evaluate the models: Open-Meteo
(https://open-meteo.com/), licensed under CC BY 4.0
(https://creativecommons.org/licenses/by/4.0/).
Archived forecast source: https://open-meteo.com/en/docs/previous-runs-api

GridCast UK selects and standardises historical demand columns and produces model
predictions from engineered demand, calendar and weather features. Predictions and
research metrics are GridCast UK research outputs, not forecasts issued by NESO
or Open-Meteo. No endorsement is implied.

## Research limitations

The information availability scenarios are hypothetical: source publication and
weather delivery times are unverified. The evaluation period was explored in an
earlier project version. The October 2026 Demand Data Update notice has not been
linked conclusively to this historical snapshot. See the technical report for details.

Regenerate with `uv run --locked python scripts/dashboard/prepare_dashboard_data.py`.
The original local research snapshot is required to reproduce these files exactly.
