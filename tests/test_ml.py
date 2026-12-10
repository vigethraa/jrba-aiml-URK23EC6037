import pandas as pd
import pytest
import ml_utils
import prep
import tickets
import train


@pytest.fixture(scope="module")
def customers():
    return prep.clean_customers(
        prep.load_raw("data/customers.csv")
    )


def test_clean_customers_row_count(customers):
    assert len(customers) == 600


def test_threshold_equal_counts_as_churn():
    assert ml_utils.apply_threshold([0.5]) == [1]


def test_clean_text():
    assert tickets.clean_text("Net NOT working!!") == "net not working"


def test_baseline_model(customers):
    X_train, X_test, y_train, y_test = train.split_data(customers)

    model = train.DummyClassifier(strategy="most_frequent")

    pipe = train.build_pipeline(model).fit(X_train, y_train)

    assert train.evaluate(pipe, X_test, y_test)["accuracy"] == 0.733


# ---- my own tests below ----


# AI-assisted (ChatGPT)
def test_encode_labels_case_and_spaces():
    values = ["Yes", " no ", "YES", "No"]
    assert ml_utils.encode_labels(values) == [1, 0, 1, 0]


# AI-assisted (ChatGPT)
def test_split_and_scale_training_only():
    X = [[float(i), float(i*i)] for i in range(40)]
    y = [0] * 28 + [1] * 12

    X_train, X_test, y_train, y_test, scaler = (
        ml_utils.split_and_scale(X, y)
    )

    assert len(X_train) == 30
    assert len(X_test) == 10
    assert sum(y_test) == 3
    assert X_train.mean(axis=0).tolist() == pytest.approx(
        [0.0, 0.0], abs=1e-10
    )


# AI-assisted (ChatGPT)
def test_apply_threshold_multiple_values():
    assert ml_utils.apply_threshold(
        [0.2, 0.5, 0.71]
    ) == [0, 1, 1]

    assert ml_utils.apply_threshold(
        [0.3, 0.29], threshold=0.3
    ) == [1, 0]


# AI-assisted (ChatGPT)
def test_confusion_counts():
    y_true = [1, 0, 1, 1, 0, 0, 1, 0]
    y_pred = [1, 0, 0, 1, 1, 0, 0, 0]

    assert ml_utils.confusion_counts(
        y_true, y_pred
    ) == (3, 1, 2, 2)


# AI-assisted (ChatGPT)
def test_precision_recall_zero_division():
    precision, recall = ml_utils.precision_recall(
        [0, 0, 0],
        [0, 0, 0]
    )

    assert precision == 0.0
    assert recall == 0.0


# AI-assisted (ChatGPT)
def test_f1_harmonic_mean():
    assert ml_utils.f1(0.75, 0.50) == 0.6
    assert ml_utils.f1(0.0, 0.0) == 0.0


# AI-assisted (ChatGPT)
def test_encode_labels_invalid():
    with pytest.raises(KeyError):
        ml_utils.encode_labels(["maybe"])


# AI-assisted (ChatGPT)
def test_load_raw_preserves_strings(tmp_path):
    path = tmp_path / "sample.csv"
    path.write_text("customer_id,plan\n001,Basic\n002,\n")

    df = prep.load_raw(path)

    assert df["customer_id"].tolist() == ["001", "002"]
    assert df["plan"].tolist() == ["Basic", ""]


# AI-assisted (ChatGPT)
def test_churn_rate_by_payment_mode(customers):
    rates = prep.churn_rate_by(customers, "payment_mode")

    assert rates["AutoPay"] == 15.9
    assert rates["Cash"] == 37.9
    assert rates["UPI"] == 23.8


# AI-assisted (ChatGPT)
def test_precision_recall_normal_values():
    y_true = [1, 0, 1, 1, 0, 0, 1, 0]
    y_pred = [1, 0, 0, 1, 1, 0, 0, 0]

    assert ml_utils.precision_recall(
        y_true, y_pred
    ) == (0.667, 0.5)


# AI-assisted (ChatGPT)
def test_ticket_model_performance():
    df = pd.read_csv("data/tickets.csv")
    model, metrics, X_test, y_test = (
        tickets.train_and_evaluate(df)
    )

    assert len(X_test) == 60
    assert metrics["accuracy"] >= 0.95
    assert metrics["macro_f1"] >= 0.95
