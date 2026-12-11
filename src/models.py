"""One shared preprocessing recipe, three classifiers. Everything is fitted inside the Pipeline."""
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


def build(clf, vectorizer=None, metadata=True):
    steps = [("text", vectorizer or TfidfVectorizer(ngram_range=(1, 2), min_df=2), "text")]
    if metadata:
        steps.append(("meta", Pipeline([
            ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), ["channel", "priority"]))
    return Pipeline([("pre", ColumnTransformer(steps)), ("clf", clf)])


def logreg():
    return LogisticRegression(max_iter=1000, class_weight="balanced")


# Factories, so every fit starts from a fresh, untrained model. Settings are fixed, never tuned.
MODELS = {
    "majority": lambda: DummyClassifier(strategy="most_frequent"),  # naive reference
    "logreg": lambda: build(logreg()),                              # Task A baseline
    "cnb": lambda: build(ComplementNB()),                           # Task B comparison
}
