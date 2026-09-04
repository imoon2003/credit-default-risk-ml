import pandas as pd
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

REPORTS_DIR = PROJECT_ROOT / "reports"

INPUT_PATH = (
    REPORTS_DIR /
    "threshold_analysis_v2.csv"
)

OUTPUT_PATH = (
    REPORTS_DIR /
    "business_cost_analysis_v2.csv"
)


# Relative cost assumptions.
#
# False Positive cost is fixed at 1 unit.
# False Negative cost varies by scenario.
#
# These are NOT dollar amounts.
COST_SCENARIOS = {
    "equal_cost": 1,
    "fn_2x_fp": 2,
    "fn_5x_fp": 5,
    "fn_10x_fp": 10
}


def calculate_costs(df):
    """
    Calculate relative classification cost for each threshold
    under several false-negative cost assumptions.
    """

    results = []

    for scenario_name, fn_cost in COST_SCENARIOS.items():

        scenario_df = df.copy()

        scenario_df["scenario"] = scenario_name
        scenario_df["false_positive_cost"] = 1
        scenario_df["false_negative_cost"] = fn_cost

        scenario_df["total_relative_cost"] = (
            scenario_df["false_positives"]
            * scenario_df["false_positive_cost"]
            +
            scenario_df["false_negatives"]
            * scenario_df["false_negative_cost"]
        )

        results.append(scenario_df)

    return pd.concat(
        results,
        ignore_index=True
    )


def find_best_thresholds(cost_df):
    """
    Identify the threshold with the lowest relative cost
    for each business-cost scenario.
    """

    best_rows = []

    for scenario in cost_df["scenario"].unique():

        subset = cost_df[
            cost_df["scenario"] == scenario
        ]

        best_index = subset[
            "total_relative_cost"
        ].idxmin()

        best_rows.append(
            cost_df.loc[best_index]
        )

    return pd.DataFrame(best_rows)


def main():

    print("Loading threshold analysis results...")

    df = pd.read_csv(INPUT_PATH)

    print(
        f"Loaded {len(df)} candidate thresholds."
    )

    cost_df = calculate_costs(df)

    cost_df.to_csv(
        OUTPUT_PATH,
        index=False
    )

    best_thresholds = find_best_thresholds(
        cost_df
    )

    summary_columns = [
        "scenario",
        "threshold",
        "precision",
        "recall",
        "f1",
        "balanced_accuracy",
        "false_positives",
        "false_negatives",
        "total_relative_cost"
    ]

    print("\nLowest-Cost Threshold by Scenario")
    print("---------------------------------")

    print(
        best_thresholds[
            summary_columns
        ]
        .round(4)
        .to_string(index=False)
    )

    summary_path = (
        REPORTS_DIR /
        "business_cost_optimal_thresholds_v2.csv"
    )

    best_thresholds[
        summary_columns
    ].to_csv(
        summary_path,
        index=False
    )

    print(
        f"\nSaved full results to: "
        f"{OUTPUT_PATH}"
    )

    print(
        f"Saved optimal thresholds to: "
        f"{summary_path}"
    )

    print(
        "\nNOTE: Costs are relative analytical scenarios, "
        "not actual dollar estimates."
    )


if __name__ == "__main__":
    main()