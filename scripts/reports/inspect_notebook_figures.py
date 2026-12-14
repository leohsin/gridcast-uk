"""Identify available figures in executed EDA notebooks."""

import base64
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

NOTEBOOK_DIR = ROOT / "notebooks"

NOTEBOOKS = [
    "01_demand_eda.ipynb",
    "02_weather_eda.ipynb",
]


def inspect_notebook(path):
    """Inspect embedded figures without executing the notebook."""

    with path.open(encoding="utf-8") as file:
        notebook = json.load(file)

    print("\n" + "=" * 80)
    print(path.name)
    print("=" * 80)

    total_figures = 0

    for cell_index, cell in enumerate(notebook["cells"]):

        if cell.get("cell_type") != "code":
            continue

        images = [
            output["data"]["image/png"]
            for output in cell.get("outputs", [])
            if "image/png" in output.get("data", {})
        ]

        if not images:
            continue

        total_figures += len(images)

        source = "".join(cell.get("source", ""))

        lines = source.splitlines()

        print(f"\nCell index: {cell_index}")
        print(f"Figure outputs: {len(images)}")

        # Identify plotting titles, including titles
        # written across multiple lines.
        title_indices = [
            i for i, line in enumerate(lines)
            if any(
                marker in line
                for marker in [
                    "set_title(",
                    "suptitle(",
                    "plt.title(",
                ]
            )
        ]

        for i in title_indices:

            snippet = "\n".join(lines[i:i + 4])

            print(f"  Title source:\n{snippet}")

        # Provide context when titles are assigned
        # through variables or helper functions.
        if not title_indices:

            print("  Source preview:")
            print("\n".join(lines[:12]))

        for image_index, encoded in enumerate(images):

            image_bytes = base64.b64decode(
                "".join(encoded)
            )

            print(
                f"  Image {image_index}: "
                f"{len(image_bytes) / 1024:,.1f} KB"
            )

    print(f"\nTotal embedded figures: {total_figures}")


def main():

    for filename in NOTEBOOKS:

        inspect_notebook(NOTEBOOK_DIR / filename)

    print("\nNotebooks executed: NO")
    print("Models trained: NO")


if __name__ == "__main__":
    main()