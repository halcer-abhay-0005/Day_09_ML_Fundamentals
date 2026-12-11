import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))

import pandas as pd
import pytest
from sklearn.metrics import f1_score

from data import FEATURES, TARGET, clean, make_tickets, split_dev_test
from evaluate import cross_validate_model, folds, select_model
from models import MODELS


@pytest.fixture(scope="module")
def parts():
    return split_dev_test(clean(make_tickets()))


def test_data_is_reproducible():
    pd.testing.assert_frame_equal(make_tickets(), make_tickets())


def test_clean_removes_duplicates_and_missing_labels():
    c = clean(make_tickets())
    assert c[TARGET].notna().all()
    assert not c.text.duplicated().any()


def test_test_set_is_later_and_shares_no_text(parts):
    dev, test = parts
    assert dev.created_at.max() <= test.created_at.min()
    assert not set(dev.text) & set(test.text)


def test_diagnostic_and_id_columns_are_not_features():
    assert not {"kind", "ticket_id", "created_at", TARGET} & set(FEATURES)


def test_folds_are_identical_for_every_model_and_never_train_on_the_future(parts):
    dev, _ = parts
    a, b = folds(dev), folds(dev)
    for (tr1, va1), (tr2, va2) in zip(a, b):
        assert (tr1 == tr2).all() and (va1 == va2).all()
        assert tr1.max() < va1.min()


def test_out_of_fold_predictions_cover_each_validation_row_once(parts):
    dev, _ = parts
    _, oof = cross_validate_model(MODELS["logreg"], dev)
    assert oof.index.is_unique
    assert len(oof) == sum(len(va) for _, va in folds(dev))


def test_selection_prefers_clear_winner_else_the_baseline():
    base = [0.80, 0.81, 0.82, 0.80, 0.81]
    clear = [x + 0.05 for x in base]
    noise = [x + d for x, d in zip(base, [0.01, -0.01, 0.01, -0.01, 0.005])]
    assert select_model({"logreg": base, "cnb": clear}) == "cnb"
    assert select_model({"logreg": base, "cnb": noise}) == "logreg"


@pytest.mark.parametrize("name", ["logreg", "cnb"])
def test_model_clearly_beats_majority(parts, name):
    dev, _ = parts
    score = lambda m: sum(cross_validate_model(MODELS[m], dev)[0]["macro_f1"]) / 5
    assert score(name) > score("majority") + 0.3
