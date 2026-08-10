"""Quick exploratory data analysis."""

from data_loader import load_data


def main() -> None:
    df = load_data()

    print("=" * 60)
    print("DATASET OVERVIEW")
    print("=" * 60)

    print(f"Rows: {len(df):,}")
    print(f"Columns: {len(df.columns)}")
    print(f"Missing values: {df.isna().sum().sum()}")
    print(f"Duplicates: {df.duplicated().sum()}")

    print("\nTarget statistics:")
    print(df["target"].describe().round(3))

    print("\nTop 3 correlations with target:")
    corr = (
        df.corr()["target"]
        .drop("target")
        .abs()
        .sort_values(ascending=False)
    )
    print(corr.head(3).round(3))


if __name__ == "__main__":
    main()