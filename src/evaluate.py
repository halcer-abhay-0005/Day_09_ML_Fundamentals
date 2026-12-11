"""Cross-validate on dev, choose a model by a fixed rule, then score the test set once."""
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             confusion_matrix, f1_score, roc_auc_score)
from sklearn.model_selection import TimeSeriesSplit

from data import FEATURES, LABELS, TARGET, clean, split_dev_test
from models import MODELS, build, logreg

ROOT = pathlib.Path(__file__).parent.parent
RESULTS = ROOT / "results"
BASELINE = "logreg"


def folds(dev):
    """Expanding-window folds: train on the past, validate on the next block."""
    return list(TimeSeriesSplit(n_splits=5).split(dev))


def cross_validate_model(factory, dev):
    """Return per-fold metrics and out-of-fold predictions with probabilities."""
    scores, oof = {"macro_f1": [], "accuracy": [], "roc_auc_ovr": []}, []
    for k, (tr, va) in enumerate(folds(dev)):
        train, val = dev.iloc[tr], dev.iloc[va]
        model = factory().fit(train[FEATURES], train[TARGET])
        proba = model.predict_proba(val[FEATURES])
        pred = model.classes_[proba.argmax(axis=1)]
        scores["macro_f1"].append(f1_score(val[TARGET], pred, average="macro", zero_division=0))
        scores["accuracy"].append(accuracy_score(val[TARGET], pred))
        scores["roc_auc_ovr"].append(roc_auc_score(val[TARGET], proba, multi_class="ovr",
                                                   average="macro", labels=model.classes_))
        oof.append(pd.DataFrame({"fold": k, "pred": pred, "confidence": proba.max(axis=1)},
                                index=val.index))
    return scores, pd.concat(oof)


def select_model(macro_f1_by_model):
    """Replace the baseline only if the challenger's mean paired gain exceeds its std across folds."""
    base = np.array(macro_f1_by_model[BASELINE])
    best, best_gain = BASELINE, 0.0
    for name, values in macro_f1_by_model.items():
        diff = np.array(values) - base
        if diff.mean() > max(diff.std(ddof=1), best_gain):
            best, best_gain = name, diff.mean()
    return best


def summarise(scores):
    return {m: {"mean": round(float(np.mean(v)), 4), "std": round(float(np.std(v, ddof=1)), 4),
                "folds": [round(float(x), 4) for x in v]} for m, v in scores.items()}


def per_class(y, pred):
    return classification_report(y, pred, labels=LABELS, output_dict=True, zero_division=0)


def save_confusion(y, pred, title, filename):
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ConfusionMatrixDisplay.from_predictions(y, pred, labels=LABELS, cmap="Blues", ax=ax, colorbar=False)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(RESULTS / filename, dpi=150)
    plt.close(fig)


def transformation_study(dev):
    """Change one transformation at a time (logistic regression, dev folds only)."""
    tfidf = lambda **kw: TfidfVectorizer(**{"ngram_range": (1, 2), "min_df": 2, **kw})
    variants = {
        "reference: tf-idf, 1-2 grams, metadata": {},
        "raw counts instead of tf-idf": {"vectorizer": CountVectorizer(ngram_range=(1, 2), min_df=2)},
        "unigrams only": {"vectorizer": tfidf(ngram_range=(1, 1))},
        "character 3-5 grams": {"vectorizer": tfidf(analyzer="char_wb", ngram_range=(3, 5))},
        "text only (no channel/priority)": {"metadata": False},
    }
    out = {}
    for name, kw in variants.items():
        scores, _ = cross_validate_model(lambda: build(logreg(), **kw), dev)
        out[name] = {"macro_f1_mean": round(float(np.mean(scores["macro_f1"])), 4),
                     "macro_f1_std": round(float(np.std(scores["macro_f1"], ddof=1)), 4)}
    return out


def main():
    RESULTS.mkdir(exist_ok=True)
    df = clean(pd.read_csv(ROOT / "data" / "tickets.csv", parse_dates=["created_at"]))
    dev, test = split_dev_test(df)
    print(f"clean={len(df)} dev={len(dev)} test={len(test)}")
    print(f"dev  {dev.created_at.min().date()} -> {dev.created_at.max().date()}")
    print(f"test {test.created_at.min().date()} -> {test.created_at.max().date()}")

    cv, oofs = {}, {}
    for name, factory in MODELS.items():
        cv[name], oofs[name] = cross_validate_model(factory, dev)

    chosen = select_model({n: s["macro_f1"] for n, s in cv.items() if n != "majority"})
    results = {"split": {"dev": len(dev), "test": len(test)},
               "cv": {n: summarise(s) for n, s in cv.items()},
               "cv_per_class": {}, "chosen": chosen}

    for name, oof in oofs.items():
        y = dev.loc[oof.index, TARGET]
        results["cv_per_class"][name] = per_class(y, oof.pred)
        print(f"\n=== {name}: out-of-fold (dev) ===")
        print(classification_report(y, oof.pred, labels=LABELS, digits=3, zero_division=0))
        print(pd.DataFrame(confusion_matrix(y, oof.pred, labels=LABELS), index=LABELS, columns=LABELS))
        if name != "majority":
            save_confusion(y, oof.pred, f"{name}: out-of-fold (dev)", f"confusion_cv_{name}.png")
            wrong = dev.loc[oof.index].join(oof)
            wrong = wrong[wrong[TARGET] != wrong.pred]
            wrong[["ticket_id", "kind", TARGET, "pred", "confidence", "text"]].sort_values(
                "confidence", ascending=False).to_csv(RESULTS / f"errors_cv_{name}.csv", index=False)

    # How error rate depends on the way the ticket was written
    kinds = {}
    for name in ["logreg", "cnb"]:
        d = dev.loc[oofs[name].index]
        kinds[name] = (d[TARGET] != oofs[name].pred).groupby(d.kind).agg(["sum", "count", "mean"])
        print(f"\n{name} errors by ticket kind\n{kinds[name].round(3)}")
    results["errors_by_kind"] = {n: k.round(4).to_dict("index") for n, k in kinds.items()}

    a, b = oofs["logreg"], oofs["cnb"]
    y = dev.loc[a.index, TARGET]
    results["agreement"] = {
        "both_wrong": int(((a.pred != y) & (b.pred != y)).sum()),
        "only_logreg_wrong": int(((a.pred != y) & (b.pred == y)).sum()),
        "only_cnb_wrong": int(((a.pred == y) & (b.pred != y)).sum()),
    }
    results["transformations"] = transformation_study(dev)
    print("\nagreement:", results["agreement"])
    print("transformations:", json.dumps(results["transformations"], indent=2))
    print("\nCV summary:", json.dumps({n: {m: (v["mean"], v["std"]) for m, v in s.items()}
                                       for n, s in results["cv"].items()}, indent=2))
    print("chosen by rule:", chosen)

    # Test set: scored once, after the choice above. Nothing below feeds back into the models.
    results["test"] = {}
    for name in ["majority", chosen]:
        pred = MODELS[name]().fit(dev[FEATURES], dev[TARGET]).predict(test[FEATURES])
        results["test"][name] = {
            "accuracy": round(accuracy_score(test[TARGET], pred), 4),
            "macro_f1": round(f1_score(test[TARGET], pred, average="macro", zero_division=0), 4),
            "per_class": per_class(test[TARGET], pred),
            "confusion": confusion_matrix(test[TARGET], pred, labels=LABELS).tolist()}
        print(f"\n=== TEST {name} ===")
        print(classification_report(test[TARGET], pred, labels=LABELS, digits=3, zero_division=0))
        if name == chosen:
            save_confusion(test[TARGET], pred, f"{name}: test", "confusion_test.png")

    (RESULTS / "results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
