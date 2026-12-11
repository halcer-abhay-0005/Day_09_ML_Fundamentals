# Study notes (rewrite in your own words before the viva)

## Problem types and algorithms
| Problem | Type | Algorithms | Ticket example |
|---|---|---|---|
| Pick one category | Supervised, classification | Logistic regression, Naive Bayes, linear SVM, random forest | Route a ticket |
| Predict a number | Supervised, regression | Linear regression, gradient boosting | Predict resolution hours |
| Find groups without labels | Unsupervised, clustering | k-means, hierarchical | Discover new issue types |
| Compress features | Unsupervised, dimensionality reduction | PCA, truncated SVD | Plot ticket text in 2D |

## Transformations
- **One-hot encoding:** turns each category value into a 0/1 column, so no false order is implied.
- **Scaling:** puts numeric features on a similar range. It matters for distance and regularised linear models, not for trees. These models use no raw numeric features.
- **TF-IDF:** counts words, down-weights those common to many tickets, and normalises for length.
- **n-grams:** pairs keep some word order. Character n-grams tolerate typos.
- **Feature engineering:** adding inputs derived from what is known at prediction time, such as text length.
Measured effects are in the README.

## Viva
1. **Precision vs recall:** for the shipping queue, precision is the share of tickets sent there that really are shipping. Recall is the share of all shipping tickets that got there. On test, 0.90 and 0.64: the queue is clean, but about a third of shipping tickets go elsewhere.
2. **Cross-validation** estimates how well the *training procedure* performs on unseen data, and how much that varies by data slice. With time folds, it estimates performance on the next period. It does not score one particular fitted model.
3. **Naive baseline:** it shows what a score is worth with no learning. Here it gets 38% accuracy but 0.14 macro-F1 on the development folds.
4. **Confusion matrix:** which classes are mistaken for which, and in which direction. Accuracy hides, for example, that the majority model never predicts three of the four classes.
