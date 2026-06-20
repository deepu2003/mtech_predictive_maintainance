import pandas as pd

datasets = {
    "FD001": "results/fd001/uncertainty_results.csv",
    "FD002": "results/fd002/uncertainty_results.csv",
    "FD003": "results/fd003/uncertainty_results.csv",
    "FD004": "results/fd004/uncertainty_results.csv",
}

for dataset_name, file_path in datasets.items():

    print("\n" + "=" * 50)
    print(dataset_name)
    print("=" * 50)

    df = pd.read_csv(file_path)

    low = df["Uncertainty"].quantile(0.33)
    high = df["Uncertainty"].quantile(0.66)

    def confidence(u):
        if u <= low:
            return "HIGH"
        elif u <= high:
            return "MEDIUM"
        else:
            return "LOW"

    df["Confidence"] = df["Uncertainty"].apply(confidence)

    summary = (
        df.groupby("Confidence")
        .agg(
            Mean_Error=("Absolute_Error", "mean"),
            Mean_Uncertainty=("Uncertainty", "mean"),
            Count=("Confidence", "count")
        )
    )

    print(summary)