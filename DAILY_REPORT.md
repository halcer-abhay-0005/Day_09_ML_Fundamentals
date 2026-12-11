# Daily report: Day 09

- **Developer:** Abhay Gour
- **Assignment:** Day 09 - ML - Fundamentals
- **Date:** 2026-12-11
- **Repository URL:** https://github.com/halcer-abhay-0005/Day_09_ML_Fundamentals.git
- **Latest commit hash:** `7a65f5c`
- **Pull Request:** N/A — no pull request created

- **Topics learned:** problem types, text features, time-series cross-validation, per-class metrics, error analysis.
- **What I can explain without notes:** precision vs recall for a ticket queue; why time-ordered cross-validation is used here; why a majority-class baseline gets 38% accuracy but only 0.14 macro-F1 (it predicts one class only); and how to read a confusion matrix.
- **Implementation completed:** data generator, majority / logistic regression / Complement NB pipelines, evaluation, error analysis, 9 tests.
- **Tests/experiment results:** 9 passed (`results/pytest.log`). Complement NB: CV macro-F1 0.774, test 0.757 (`results/run.log`).
- **One bug or challenge and its root cause:** fitting failed with `Input contains NaN`. pandas 3 stores missing text values as `NaN`, even when created as `None`, so `SimpleImputer(missing_values=None)` matched nothing. Removing that argument fixed it.
- **One design decision and why:** choose the model on time-ordered folds and score test once, so the test score stays an honest estimate.
- **Blocker and what I tried:** none.
- **Tomorrow's plan:** will continue day 10
