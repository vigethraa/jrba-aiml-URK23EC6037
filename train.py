NUMERIC = [
    "tenure_months",
    "monthly_fee",
    "avg_speed_mbps",
    "outages_last_3m",
    "support_calls_last_3m",
    "late_payments_last_6m"
]

CATEGORICAL = [
    "plan",
    "payment_mode"
]

FEATURES = NUMERIC + CATEGORICAL

TARGET = "churned"


import pandas as pd
import json

from pathlib import Path

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score
)

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from prep import load_raw, clean_customers


# AI-assisted (ChatGPT), checked by me
def split_data(df, features=FEATURES):
    X = df[features]
    y = df[TARGET]

    return train_test_split(
        X,
        y,
        test_size=0.25,
        stratify=y,
        random_state=42
    )


# AI-assisted (ChatGPT), checked by me
def build_pipeline(model, numeric=NUMERIC, categorical=CATEGORICAL):

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_pipeline, numeric),
        ("cat", categorical_pipeline, categorical)
    ])

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])


# AI-assisted (ChatGPT), checked by me
def evaluate(pipe, X_test, y_test):
    y_pred = pipe.predict(X_test)

    return {
        "accuracy": round(
            accuracy_score(y_test, y_pred), 3
        ),
        "precision": round(
            precision_score(y_test, y_pred, zero_division=0), 3
        ),
        "recall": round(
            recall_score(y_test, y_pred, zero_division=0), 3
        ),
        "f1": round(
            f1_score(y_test, y_pred, zero_division=0), 3
        ),
        "confusion": confusion_matrix(
            y_test, y_pred, labels=[0, 1]
        ).tolist()
    }


# AI-assisted (ChatGPT), checked by me
def group_report(y_true, y_pred, groups):
    data = pd.DataFrame({
        "actual": list(y_true),
        "predicted": list(y_pred),
        "group": list(groups)
    })

    results = []

    for group, rows in data.groupby("group"):
        results.append({
            "group": group,
            "customers": len(rows),
            "actual_churn_pct": round(
                rows["actual"].mean() * 100, 1
            ),
            "predicted_churn_pct": round(
                rows["predicted"].mean() * 100, 1
            ),
            "recall": round(
                recall_score(
                    rows["actual"],
                    rows["predicted"],
                    zero_division=0
                ), 3
            )
        })

    return pd.DataFrame(results).set_index("group").sort_index()


# AI-assisted (ChatGPT), checked by me
def run_models(X_train, X_test, y_train, y_test):

    models = {
        "baseline": DummyClassifier(
            strategy="most_frequent"
        ),
        "logistic": LogisticRegression(
            max_iter=1000
        ),
        "logistic_balanced": LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        ),
        "tree": DecisionTreeClassifier(
            max_depth=4,
            random_state=42
        )
    }

    results = {}
    trained_models = {}

    for name, model in models.items():
        pipe = build_pipeline(model)
        pipe.fit(X_train, y_train)

        results[name] = evaluate(
            pipe, X_test, y_test
        )

        trained_models[name] = pipe

        print(f"{name}: {results[name]}")

    return results, trained_models


# AI-assisted (ChatGPT), checked by me
def run_cross_validation(X_train, y_train):

    pipe = build_pipeline(
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        )
    )

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    scores = cross_val_score(
        pipe,
        X_train,
        y_train,
        cv=cv,
        scoring="f1"
    )

    print(
        f"5-fold CV F1: "
        f"{scores.mean():.3f} ± {scores.std():.3f}"
    )

    return scores


# AI-assisted (ChatGPT), checked by me
def run_leakage_experiment(df):

    leakage_features = FEATURES + ["final_bill_raised"]

    leakage_categorical = CATEGORICAL + ["final_bill_raised"]

    X_train, X_test, y_train, y_test = split_data(
        df, features=leakage_features
    )

    pipe = build_pipeline(
        LogisticRegression(max_iter=1000),
        numeric=NUMERIC,
        categorical=leakage_categorical
    )

    pipe.fit(X_train, y_train)

    results = evaluate(pipe, X_test, y_test)

    print(f"leakage: {results}")

    return results


# AI-assisted (ChatGPT), checked by me
def run_fairness_analysis(df, pipe, X_test, y_test):

    y_pred = pipe.predict(X_test)

    groups = df.loc[X_test.index, "area_type"]

    report = group_report(y_test, y_pred, groups)

    print("\nFairness Analysis:")
    print(report.to_string())

    return report


# AI-assisted (ChatGPT), checked by me
def save_metrics(results):

    Path("out").mkdir(exist_ok=True)

    with open("out/metrics.json", "w") as file:
        json.dump(results, file, indent=4)

    print("\nMetrics saved to out/metrics.json")


# AI-assisted (ChatGPT), checked by me
def main(argv=None):
    import sys

    if argv is None:
        argv = sys.argv[1:]

    path = argv[0] if argv else "data/customers.csv"

    df = clean_customers(load_raw(path))

    X_train, X_test, y_train, y_test = split_data(df)

    results, trained_models = run_models(
        X_train, X_test, y_train, y_test
    )

    run_cross_validation(X_train, y_train)

    results["leakage"] = run_leakage_experiment(df)

    run_fairness_analysis(
        df,
        trained_models["logistic_balanced"],
        X_test,
        y_test
    )

    save_metrics(results)

    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
