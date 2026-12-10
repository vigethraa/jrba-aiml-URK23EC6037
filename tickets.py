import re
import sys
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, f1_score

CATEGORIES = [
    "billing",
    "installation",
    "no_connection",
    "slow_speed"
]


# AI-assisted (ChatGPT), checked by me
def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9 ]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# AI-assisted (ChatGPT), checked by me
def build_text_model():
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            preprocessor=clean_text,
            ngram_range=(1, 2)
        )),
        ("nb", MultinomialNB(alpha=0.1))
    ])


# AI-assisted (ChatGPT), checked by me
def train_and_evaluate(df):

    X = df["text"]
    y = df["category"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        stratify=y,
        random_state=42
    )

    model = build_text_model()

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    metrics = {
        "accuracy": round(
            accuracy_score(y_test, y_pred), 3
        ),
        "macro_f1": round(
            f1_score(y_test, y_pred, average="macro"), 3
        )
    }

    return model, metrics, X_test, y_test


# AI-assisted (ChatGPT), checked by me
def top_words(model, category, n=5):

    vectorizer = model.named_steps["tfidf"]
    classifier = model.named_steps["nb"]

    feature_names = vectorizer.get_feature_names_out()

    class_index = list(classifier.classes_).index(category)

    scores = classifier.feature_log_prob_[class_index]

    ranked = sorted(
        zip(feature_names, scores),
        key=lambda item: (-item[1], item[0])
    )

    return [str(word) for word, score in ranked[:n]]


# AI-assisted (ChatGPT), checked by me
def predict_ticket(model, text, min_confidence=0.5):

    probabilities = model.predict_proba([text])[0]

    best_index = probabilities.argmax()

    confidence = float(probabilities[best_index])

    category = str(model.classes_[best_index])

    if confidence < min_confidence:
        category = "needs_human"

    return category, round(confidence, 2)


# AI-assisted (ChatGPT), checked by me
def main(argv=None):

    if argv is None:
        argv = sys.argv[1:]

    if not argv:
        print(
            'Usage: python tickets.py "<ticket text>"',
            file=sys.stderr
        )
        return 1

    text = " ".join(argv)

    df = pd.read_csv("data/tickets.csv")

    model = build_text_model()

    model.fit(df["text"], df["category"])

    category, confidence = predict_ticket(model, text)

    if category == "needs_human":
        print(
            f"needs_human ({confidence:.2f}) - send to a support agent"
        )
    else:
        print(f"{category} ({confidence:.2f})")

    return 0


if __name__ == "__main__":
    sys.exit(main())
