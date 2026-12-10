import pandas as pd


# AI-assisted (ChatGPT), checked by me
def load_raw(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


# AI-assisted (ChatGPT), checked by me
def clean_customers(raw):
    df = raw.copy()

    # R1: Remove extra spaces
    for col in df.columns:
        df[col] = df[col].str.strip()

    # R2: Standardize plan and area type
    df["plan"] = df["plan"].str.title()
    df["area_type"] = df["area_type"].str.title()

    # R3: Clean monthly fees
    df["monthly_fee"] = (
        df["monthly_fee"]
        .str.replace("Rs", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
        .astype(int)
    )

    # R4: Clean churn labels
    df["churned"] = df["churned"].str.lower()
    df["churned"] = df["churned"].map({"yes": 1, "no": 0})
    df = df.dropna(subset=["churned"])
    df["churned"] = df["churned"].astype(int)

    # R5: Remove duplicate customers
    df = df.drop_duplicates(subset=["customer_id"], keep="first")

    # R6: Clean tenure months
    tenure = pd.to_numeric(df["tenure_months"], errors="coerce")
    valid = tenure.notna() & (tenure >= 1) & (tenure % 1 == 0)
    df = df.loc[valid].copy()
    df["tenure_months"] = tenure.loc[valid].astype(int)

    # R7: Convert average internet speed
    df["avg_speed_mbps"] = pd.to_numeric(
        df["avg_speed_mbps"], errors="coerce"
    )

    # R8: Convert numerical columns
    columns = [
        "outages_last_3m",
        "support_calls_last_3m",
        "late_payments_last_6m"
    ]

    for col in columns:
        df[col] = df[col].astype(int)

    return df.reset_index(drop=True)


# AI-assisted (ChatGPT), checked by me
def churn_rate_by(df, column):
    return (df.groupby(column)["churned"].mean() * 100).round(1).sort_index()


# AI-assisted (ChatGPT), checked by me
def generate_eda(df):
    import matplotlib.pyplot as plt
    from pathlib import Path

    Path("out").mkdir(exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    churn_rate_by(df, "payment_mode").plot(
        kind="bar", ax=axes[0], color="steelblue"
    )
    axes[0].set_title("Churn Rate by Payment Mode")
    axes[0].set_xlabel("Payment Mode")
    axes[0].set_ylabel("Churn Rate (%)")

    churn_rate_by(df, "support_calls_last_3m").plot(
        kind="bar", ax=axes[1], color="orange"
    )
    axes[1].set_title("Churn Rate by Support Calls")
    axes[1].set_xlabel("Number of Support Calls")
    axes[1].set_ylabel("Churn Rate (%)")

    fig.tight_layout()
    fig.savefig("out/eda.png")
    plt.close(fig)


# AI-assisted (ChatGPT), checked by me
def main(argv=None):
    import sys
    from pathlib import Path

    if argv is None:
        argv = sys.argv[1:]

    path = argv[0] if argv else "data/customers.csv"

    raw = load_raw(path)
    df = clean_customers(raw)

    Path("out").mkdir(exist_ok=True)

    df.to_csv("out/customers_clean.csv", index=False)
    generate_eda(df)

    print(f"Raw rows: {len(raw)}")
    print(f"Clean rows: {len(df)}")
    print(f"Churn rate: {df['churned'].mean() * 100:.1f}%")
    print(f"Missing avg_speed_mbps: {df['avg_speed_mbps'].isna().sum()}")

    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
