# Day 09: Ticket-category baseline models

Predict a support ticket's `category` (account / billing / shipping / technical) when it is created, so it can be routed.

## Setup and run
```
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python src/data.py       # data/tickets.csv (synthetic, seed 42)
.venv/bin/pytest -q                # 9 tests
.venv/bin/python src/evaluate.py   # CV, model choice, test score -> results/
```
Developed on Python 3.15.2.

## Method
- **Split:** the newest 15% of tickets (339) are the test set. The other 1,920 are the development set, with 5 expanding-window folds (`TimeSeriesSplit`) shared by all models.
- **Features:** `text` (TF-IDF, 1-2 grams), `channel`, `priority`. All fitting happens inside one `Pipeline`.
- **Models:** majority class (naive), logistic regression with balanced weights (baseline), Complement Naive Bayes (comparison; designed for imbalanced text).
- **No tuning:** settings are fixed. The model is chosen from development folds only.
- **Selection rule** (in `select_model`): the challenger replaces the baseline only if its mean per-fold gain in macro-F1 exceeds the standard deviation of that gain.

## Metrics and error costs
A misrouted ticket costs a manual re-route and a slower reply. A low recall means that team's tickets sit in the wrong queue; a low precision means a team receives other teams' work. Every queue matters, and classes are imbalanced, so the primary metric is **macro-F1**. Per-class precision and recall show where the cost falls. Accuracy and one-vs-rest ROC-AUC are secondary: AUC measures ranking, not the routing decision.

## Results
Cross-validation on the development set (mean ± std over 5 folds):

| Model | Macro-F1 | Accuracy | ROC-AUC (OvR) |
|---|---|---|---|
| Majority class | 0.139 ± 0.011 | 0.385 | 0.500 |
| Logistic regression | 0.746 ± 0.020 | 0.767 | 0.943 |
| **Complement NB** | **0.774 ± 0.033** | **0.801** | **0.946** |

Per class, out-of-fold (precision / recall / F1):

| Class | Logistic regression | Complement NB |
|---|---|---|
| account | 0.72 / 0.79 / 0.75 | 0.75 / 0.76 / 0.75 |
| billing | 0.81 / 0.81 / 0.81 | 0.81 / 0.85 / 0.83 |
| shipping | 0.56 / 0.75 / 0.64 | 0.67 / 0.69 / 0.68 |
| technical | 0.86 / 0.73 / 0.79 | 0.86 / 0.81 / 0.84 |

Test set, scored once for the chosen model and the naive reference:

| Model | Accuracy | Macro-F1 |
|---|---|---|
| Majority class | 0.342 | 0.127 |
| Complement NB | 0.776 | 0.757 |

| Class (Complement NB, test) | Precision | Recall | F1 | Tickets |
|---|---|---|---|---|
| account | 0.62 | 0.70 | 0.66 | 54 |
| billing | 0.79 | 0.82 | 0.81 | 111 |
| shipping | 0.90 | 0.64 | 0.75 | 58 |
| technical | 0.80 | 0.84 | 0.82 | 116 |

![Test confusion matrix](results/confusion_test.png)

## Model choice: Complement NB
- It beat logistic regression on all 5 folds. Mean gain 0.028, std of the gain 0.021, so it passes the rule, though not by a wide margin. Gains on the two earliest folds were under 0.01.
- It made 319 out-of-fold errors against 373 (275 shared, 98 only logistic regression, 44 only NB).
- **Trade-off:** logistic regression has better `shipping` recall (0.75 vs 0.69). If a missed shipping ticket were much costlier than other errors, revisit this choice.

## Misclassification analysis
Inspected on out-of-fold development predictions, never on test. Full lists: `results/errors_cv_*.csv`.
`kind` records how the generator built each ticket. It is never a model feature.

| Kind | Tickets | LogReg error rate | NB error rate |
|---|---|---|---|
| single topic | 991 | 0.8% | 1.2% |
| two topics | 426 | 51% | 39% |
| vague | 140 | 74% | 72% |
| mislabeled | 43 | 98% | 95% |

| Failure | Example (true → predicted by NB) | Cause | Possible response |
|---|---|---|---|
| Wrong label | "i get an error on the checkout page" (shipping → technical) | The label is wrong; the model is right | Audit labels, starting with confident errors |
| Two topics | "the delivery is a week late since the page keeps loading forever" (shipping → technical) | Two valid categories, one label | Multi-label, or send to human triage |
| Vague | "this keeps happening" (billing → technical) | No information about the category | Ask for detail, or triage below a confidence threshold |
| Typo on key word | "my account is lokced" (account → billing) | The misspelled word does not match the vocabulary | Spelling normalisation or character n-grams |

## Effect of transformations
Logistic regression, same folds, one change at a time:

| Variant | Macro-F1 |
|---|---|
| TF-IDF, 1-2 grams, channel and priority (reference) | 0.746 ± 0.020 |
| Raw counts instead of TF-IDF | 0.755 ± 0.026 |
| Unigrams only | 0.736 ± 0.027 |
| Character 3-5 grams | 0.742 ± 0.021 |
| Text only | 0.756 ± 0.029 |

All differences are within one standard deviation, so none is shown to matter here. `channel` and `priority` are random in this data, so no gain from them is expected. These results were not used to change the models.

## Assumptions and limitations
- **The data is synthetic.** The scores say nothing about real tickets.
- Text comes from a small set of phrases, so the same phrases appear in development and test. Only exact duplicate texts are removed (741 of 3,000 rows).
- In two-topic tickets, phrase order and linking words are random, so the text often cannot show which topic is primary. Much of that error is unavoidable by construction.
- The data is new for Day 9: Day 8's tickets gave 0.976 macro-F1, leaving little to inspect. Scores are not comparable between the two days.
- There is no concept drift. The class mix differs in test (17% shipping), by chance.
- The ROC-AUC and fold std come from only 5 folds; the selection rule is a heuristic, not a significance test.
- Predicted probabilities are not calibrated, so a triage threshold would need its own check.
