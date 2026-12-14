"""Export selected research figures from executed GridCast notebooks."""

import base64
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

NOTEBOOK_DIR = ROOT / "notebooks"

OUTPUT_DIR = (
    ROOT
    / "reports"
    / "research_report"
    / "figures"
)

MODEL_NOTEBOOK = (
    NOTEBOOK_DIR / "03_model_development.ipynb"
)

DEMAND_NOTEBOOK = (
    NOTEBOOK_DIR / "01_demand_eda.ipynb"
)

WEATHER_NOTEBOOK = (
    NOTEBOOK_DIR / "02_weather_eda.ipynb"
)

# Identify plotting cells using distinctive source-code text
# rather than relying on notebook execution numbers.
FIGURE_SPECS = [
    (
        "information_availability.png",
        "Historical demand information available to each forecasting scenario",
        0,
        1,
    ),
    (
        "chronological_splits.png",
        "Chronological model development and evaluation protocol",
        0,
        1,
    ),
    (
        "initial_model_comparison.png",
        "Initial machine learning performance with and without weather",
        0,
        1,
    ),
    (
        "feature_ablation.png",
        "Feature representation and model architecture",
        0,
        1,
    ),
    (
        "final_performance.png",
        "Final electricity demand forecasting performance",
        0,
        1,
    ),
    (
        "actual_vs_predicted.png",
        "Actual and predicted electricity demand",
        0,
        1,
    ),
    (
        "bootstrap_confidence_intervals.png",
        "Paired forecast comparisons with 95% bootstrap confidence intervals",
        0,
        1,
    ),
    (
        "intraday_errors.png",
        "Intraday forecasting accuracy and systematic bias",
        0,
        1,
    ),
    (
        "conditional_bias.png",
        "Systematic forecasting bias across demand and radiation conditions",
        0,
        1,
    ),
    (
        "easter_case_study.png",
        "def plot_failure_case(",
        1,
        3,
    ),
    (
        "grouped_importance.png",
        "Forecasting model reliance on information families",
        0,
        1,
    ),
    (
    "conditional_accuracy.png",
    "Forecasting accuracy across demand and weather conditions",
    0,
    1,
    ),
]

DEMAND_FIGURE_SPECS = [
    (
        "historical_demand.png",
        "Historical Electricity Demand in Great Britain",
        0,
        1,
    ),
    (
        "seasonal_intraday_demand.png",
        "Seasonal Intraday Electricity Demand Profiles",
        0,
        1,
    ),
    (
        "calendar_demand_profiles.png",
        "Intraday Electricity Demand by Calendar Category",
        0,
        1,
    ),
]


WEATHER_FIGURE_SPECS = [
    (
        "solar_radiation_validation.png",
        "Solar Radiation Source Validation",
        0,
        1,
    ),
    (
        "temperature_demand.png",
        '"Temperature and Electricity Demand"',
        0,
        1,
    ),
    (
        "radiation_demand.png",
        '"Solar Radiation and Electricity Demand"',
        0,
        1,
    ),
]

def load_notebook(path):
    """Read a notebook without executing its cells."""

    with path.open(encoding="utf-8") as file:
        return json.load(file)


def get_source(cell):
    """Return notebook cell source as a single string."""

    return "".join(cell.get("source", ""))


def get_png_outputs(cell):
    """Extract embedded PNG images from a code cell."""

    images = []

    for output in cell.get("outputs", []):

        encoded = output.get("data", {}).get("image/png")

        if encoded is None:
            continue

        # Notebook JSON may store encoded data as
        # either one string or a list of strings.
        image_bytes = base64.b64decode(
            "".join(encoded)
        )

        images.append(image_bytes)

    return images


def export_figures(notebook_path, figure_specs):
    """Extract selected research figures from any executed notebook."""

    notebook = load_notebook(notebook_path)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    records = []

    print(f"\n=== {notebook_path.name} ===")

    for (
        filename,
        source_marker,
        image_index,
        expected_count,
    ) in figure_specs:

        # Identify the source cell using distinctive
        # plotting text rather than execution numbers.
        matches = [
            (index, cell)
            for index, cell in enumerate(notebook["cells"])
            if cell.get("cell_type") == "code"
            and source_marker in get_source(cell)
        ]

        if len(matches) != 1:

            raise ValueError(
                f"{notebook_path.name}: "
                f"expected one matching cell for {filename}, "
                f"found {len(matches)}."
            )

        cell_index, cell = matches[0]

        images = get_png_outputs(cell)

        if len(images) != expected_count:

            raise ValueError(
                f"{filename}: expected {expected_count} "
                f"image outputs, found {len(images)}."
            )

        image_bytes = images[image_index]

        # Verify the PNG signature.
        if not image_bytes.startswith(
            b"\x89PNG\r\n\x1a\n"
        ):

            raise ValueError(
                f"Invalid PNG image: {filename}"
            )

        # Read image dimensions from the PNG header.
        # These will be useful when laying out the PDF.
        width = int.from_bytes(
            image_bytes[16:20],
            byteorder="big",
        )

        height = int.from_bytes(
            image_bytes[20:24],
            byteorder="big",
        )

        assert width > 0
        assert height > 0

        output_path = OUTPUT_DIR / filename

        output_path.write_bytes(image_bytes)

        records.append({
            "filename": filename,
            "source_notebook": notebook_path.name,
            "cell_index": cell_index,
            "image_index": image_index,
            "width_px": width,
            "height_px": height,
            "size_bytes": len(image_bytes),
            "sha256": hashlib.sha256(
                image_bytes
            ).hexdigest(),
        })

        print(
            f"Exported: {filename:<40} "
            f"{width} × {height} px | "
            f"{len(image_bytes) / 1024:,.1f} KB"
        )

    return records


def main():

    records = []

    notebook_specs = [
        (DEMAND_NOTEBOOK, DEMAND_FIGURE_SPECS),
        (WEATHER_NOTEBOOK, WEATHER_FIGURE_SPECS),
        (MODEL_NOTEBOOK, FIGURE_SPECS),
    ]

    for notebook_path, figure_specs in notebook_specs:

        records.extend(
            export_figures(
                notebook_path,
                figure_specs,
            )
        )

    expected_count = sum(
        len(specs)
        for _, specs in notebook_specs
    )

    assert expected_count == 18
    assert len(records) == expected_count

    filenames = [
        record["filename"]
        for record in records
    ]

    assert len(filenames) == len(set(filenames))

    # Independently verify every exported file against
    # its recorded fingerprint.
    for record in records:

        path = OUTPUT_DIR / record["filename"]

        assert path.is_file()

        image_bytes = path.read_bytes()

        assert len(image_bytes) == record["size_bytes"]

        assert hashlib.sha256(
            image_bytes
        ).hexdigest() == record["sha256"]

    # Write one consolidated provenance manifest.
    manifest_path = OUTPUT_DIR / "figure_manifest.json"

    manifest_path.write_text(
        json.dumps(records, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\n=== REPORT FIGURE VERIFICATION ===")

    for notebook_path, specs in notebook_specs:

        print(
            f"{notebook_path.name}: "
            f"{len(specs)} figures"
        )

    print("Total figures exported:", len(records))
    print("PNG signature and dimensions: PASS")
    print("Exported file fingerprints: PASS")
    print("Unique filenames: PASS")
    print("Source provenance recorded: PASS")
    print("Notebooks executed: NO")
    print("Models trained: NO")
    print("Output directory:", OUTPUT_DIR)


if __name__ == "__main__":
    main()