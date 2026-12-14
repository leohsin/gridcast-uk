"""Shortlist forecasting candidates using validation results."""

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

RESULTS_DIR = (
    ROOT / "reports" / "results" / "validation"
)

TOP_K = 3

# Retain a compact alternative if its MAE is
# no more than 5% higher than the scenario winner.
PAR_SIMONY_TOLERANCE = 0.05


def main():

    ridge = pd.read_csv(
        RESULTS_DIR / "ridge_ablation.csv"
    )

    boosting = pd.read_csv(
        RESULTS_DIR / "gradient_boosting_ablation.csv"
    )

    results = pd.concat(
        [ridge, boosting],
        ignore_index=True,
    )

    # Verify the complete experimental inventory.
    assert len(results) == 44

    assert not results.duplicated(
        ["model", "scenario", "feature_group"]
    ).any()

    assert (results["n_training"] == 13728).all()
    assert (results["n_observations"] == 16848).all()

    records = []

    for (model, scenario), group in results.groupby(
        ["model", "scenario"]
    ):

        assert len(group) == 11

        # Deterministic ranking with explicit tie-breakers.
        ranked = group.sort_values(
            ["mae_mw", "n_features", "feature_group"]
        ).reset_index(drop=True)

        ranked["mae_rank"] = ranked.index + 1

        best_mae = ranked.iloc[0]["mae_mw"]

        ranked["relative_mae_gap_pct"] = (
            ranked["mae_mw"] / best_mae - 1
        ) * 100

        top_candidates = set(
            ranked.head(TOP_K)["feature_group"]
        )

        # Identify compact alternatives within
        # the permitted performance tolerance.
        eligible = ranked.loc[
            ranked["mae_mw"]
            <= best_mae * (1 + PAR_SIMONY_TOLERANCE)
        ]

        compact = eligible.sort_values(
            ["n_features", "mae_mw", "feature_group"]
        ).iloc[0]["feature_group"]

        selected = top_candidates | {compact}

        for _, row in ranked.iterrows():

            feature_group = row["feature_group"]

            if feature_group not in selected:
                continue

            reasons = []

            if feature_group in top_candidates:
                reasons.append("top_3_mae")

            if feature_group == compact:
                reasons.append("compact_within_5pct")

            records.append({
                "model": model,
                "scenario": scenario,
                "feature_group": feature_group,
                "n_features": row["n_features"],
                "mae_rank": row["mae_rank"],
                "initial_mae_mw": row["mae_mw"],
                "initial_rmse_mw": row["rmse_mw"],
                "relative_mae_gap_pct":
                    row["relative_mae_gap_pct"],
                "selection_reason": ";".join(reasons),
            })

    shortlist = pd.DataFrame(records)

    shortlist = shortlist.sort_values(
        ["model", "scenario", "mae_rank"]
    ).reset_index(drop=True)

    assert not shortlist.duplicated(
        ["model", "scenario", "feature_group"]
    ).any()

    output_path = (
        RESULTS_DIR / "candidate_shortlist.csv"
    )

    shortlist.to_csv(
        output_path,
        index=False,
    )

    print("=== CANDIDATE SHORTLIST ===")
    print(
        shortlist.round(3).to_string(index=False)
    )

    print("\n=== CANDIDATE COUNTS ===")
    print(
        shortlist.groupby(
            ["model", "scenario"]
        ).size().to_string()
    )

    print(f"\nTotal candidates: {len(shortlist)}")
    print(f"Results saved to: {output_path}")
    print("2026 forecasting performance evaluated: NO")


if __name__ == "__main__":
    main()