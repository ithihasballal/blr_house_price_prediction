# Notes: how each model works

All models learn **log(price)** and the prediction is converted back with `exp(x) - 1`.
Metrics: **RMSE** (average error in lakhs, big errors count more) and **R²** (how much of the price variation is explained).

---

## 1. Linear models (`src/linear_models.py`)

### Simple Linear Regression
- Uses one feature: `log_sqft`
- `log(price) = w * log(sqft) + b`
- Finds the line with the smallest sum of squared errors (Ordinary Least Squares):
  - `w = Σ(x - x̄)(y - ȳ) / Σ(x - x̄)²`
  - `b = ȳ - w * x̄`
- Both sides are in log, so `w` means: 1% bigger house -> about w% higher price.
- Result: `log(price) = 1.334 * log(sqft) - 5.277` -> 1% more sqft = 1.33% higher price.

### Multiple Linear Regression
- `log(price) = w1*x1 + w2*x2 + ... + wn*xn + b` (180 features after encoding)
- Matrix solution: `w = (XᵀX)⁻¹ Xᵀ y`
- Number features are scaled, so a weight = change in log(price) when the feature goes up by 1 standard deviation.
- One-hot columns (location, area_type) are 0/1, so a weight = difference from the baseline category (the dropped first column).
- A weight of 0.10 on log price ≈ 10% higher price.
- Each weight is the effect of that feature **when the other features are fixed**
  (e.g. bhk ≈ 0 because sqft and bath already carry that information).

### Ridge (L2)
- `loss = Σ(error²) + alpha * Σ(w²)`
- Shrinks all weights, never exactly 0. Good when features are correlated (bhk and bath).
- `w = (XᵀX + alpha*I)⁻¹ Xᵀ y`

### Lasso (L1)
- `loss = Σ(error²) + alpha * Σ|w|`
- Can make weights exactly 0 -> automatic feature selection.
- No direct formula, solved by coordinate descent.

### ElasticNet
- `loss = Σ(error²) + alpha * (l1_ratio * Σ|w| + (1 - l1_ratio)/2 * Σw²)`
- l1_ratio = 1 -> Lasso, l1_ratio = 0 -> Ridge.

**Finding:** Ridge/Lasso/ElasticNet did not beat plain linear regression. GridSearch picked the smallest penalty.
Penalties fix overfitting, but the linear model was underfitting (straight lines can't learn "it depends").

---

## 2. Tree models (`src/tree_models.py`)

### Decision Tree
- Asks yes/no questions like `log_sqft <= 0.36`.
- At each step it picks the split that reduces the squared error the most:
  `error after split = (n_left * MSE_left + n_right * MSE_right) / n`
- Prediction = average log(price) of the training houses in the leaf.
- No limits -> depth 43, 6561 leaves, train R² 0.998 vs test 0.697 (memorising = overfitting).
- Tuned with `max_depth` and `min_samples_leaf`.

### Random Forest
- Many trees, each on a bootstrap sample (random rows with replacement).
- At every split only a random subset of features is allowed (`max_features`).
- Prediction = average of all trees. Single trees vary a lot, the average is stable.

### Extra Trees
- Like Random Forest, but the split threshold is picked **randomly** instead of searching for the best one.
- No bootstrap by default. More randomness -> trees are more different -> averaging cancels more errors.

---

## 3. Ensemble models (`src/ensemble_models.py`)

### Bagging (Bootstrap AGGregatING)
- Many trees, each trained on a bootstrap sample, averaged.
- Difference from Random Forest: features are not randomly chosen at every split,
  so the trees are more similar to each other.

### AdaBoost (Adaptive Boosting)
- Trees are trained **one after another**.
- Houses with big errors get a higher weight, so the next tree focuses on them.
- Each tree gets a "say" (estimator weight), better trees get more say.
- Final prediction = weighted median of all trees.
- Weakness: keeps focusing on noisy/outlier houses.

---

## 4. Boosting models (`src/boosting_models.py`)

### Gradient Boosting
- Each new tree learns the **errors (residuals)** of the model so far:
  - `F0 = average log(price)`
  - `residual = actual - F(m-1)`
  - train a small tree h(m) on the residual
  - `F(m) = F(m-1) + learning_rate * h(m)`
- For squared error the residual is the negative gradient -> each tree is one step of gradient descent.

### XGBoost
- Gradient boosting + uses the second derivative (hessian) for better splits.
- Regularization inside the objective:
  `objective = loss + gamma * (number of leaves) + 0.5 * lambda * Σ(leaf value²)`
- `leaf value = -Σ gradients / (Σ hessians + lambda)`
- `gamma`: minimum loss reduction to make a split, `lambda`: shrinks leaf values.

### LightGBM
- Histogram based: values are put into bins -> fast split search.
- Leaf-wise growth: always splits the leaf with the biggest error reduction (XGBoost goes level by level).
- Accurate but can overfit -> main setting is `num_leaves`.

---

## 5. Explaining models (`src/explain.py`)

| Method | Models | What it shows |
|---|---|---|
| Coefficients + intercept | Linear | One fixed weight per feature for every house, with direction |
| Built-in feature importance | Trees | How much each feature reduced the error during training (train data), no direction |
| Permutation importance | Trees | How much test R² drops when a column is shuffled (test data), more reliable |
| SHAP values | Boosting | Contribution of each feature for **each house**, with direction |

SHAP: `prediction = base value + shap(feature 1) + ... + shap(feature n)` (adds up exactly).

---

## 6. Evaluation

- **Train/test split:** 80/20, `random_state = 42`, same split for every model.
- **Cross validation (CV):** train data is split into 5 parts; train on 4, test on 1, repeat 5 times, average.
  Less affected by luck than one test set, so it is used to compare and tune models.
- **GridSearchCV:** tries all parameter combinations with CV.
- **RandomizedSearchCV:** tries only some random combinations (faster for big models).
- **Overfitting:** train score much higher than test score.
  **Underfitting:** even the train score is low.
- **No data leakage:** preprocessing (median, scaling, rare locations) is inside the Pipeline,
  so it is learned only from the training rows, even inside each CV fold.
