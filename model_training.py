# model_training.py
# In this file we train different regression models and compare them.
# We start with simple models and slowly move to advanced ones.
#
# PART 1: Simple Linear Regression, Multiple Linear Regression
# PART 2: Ridge, Lasso, ElasticNet (with GridSearchCV tuning)
# PART 3: Decision Tree, Random Forest (feature importance instead of coefficients)
#
# How every model is trained here:
#   1. Load the train/test files made by feature_engineering.py
#   2. Join the preprocessor + model in one Pipeline
#   3. The model learns log(price), and predictions are converted back to price
#   4. Tune hyperparameters with GridSearchCV (5-fold CV on train data) if needed
#   5. Check RMSE and R2 on train and test data
#   6. Save the model in the models folder

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold, cross_val_score, GridSearchCV, RandomizedSearchCV
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.tree import DecisionTreeRegressor, plot_tree, export_text
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance

from feature_engineering import build_preprocessor

import warnings
warnings.filterwarnings("ignore")

RANDOM_STATE = 42
MODEL_FOLDER = "models"
PLOT_FOLDER = "outputs/model_plots"
RESULT_FOLDER = "outputs/results"

os.makedirs(MODEL_FOLDER, exist_ok=True)
os.makedirs(PLOT_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

sns.set_style("whitegrid")

# all model results will be added to this list
results = []


# ------------------------------------------------------------
# Helper functions (used by every model)
# ------------------------------------------------------------
def load_data():
    X_train = pd.read_csv("data/processed/X_train.csv")
    X_test = pd.read_csv("data/processed/X_test.csv")
    y_train = pd.read_csv("data/processed/y_train.csv")["price"]
    y_test = pd.read_csv("data/processed/y_test.csv")["price"]
    print("X_train:", X_train.shape, "| X_test:", X_test.shape)
    return X_train, X_test, y_train, y_test


def make_model(preprocessor, model):
    # Pipeline -> first preprocess the data, then give it to the model
    pipe = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model),
    ])
    # TransformedTargetRegressor -> model learns log(1 + price)
    # and when we call predict() it automatically converts back to price
    # using exp(x) - 1. So the saved model gives price in lakhs directly.
    final_model = TransformedTargetRegressor(regressor=pipe,
                                             func=np.log1p,
                                             inverse_func=np.expm1)
    return final_model


def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))


def evaluate_model(name, model, X_train, X_test, y_train, y_test):
    # predictions on train and test
    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)

    train_rmse = rmse(y_train, train_pred)
    test_rmse = rmse(y_test, test_pred)
    train_r2 = r2_score(y_train, train_pred)
    test_r2 = r2_score(y_test, test_pred)

    print("\n---", name, "results ---")
    print("Train RMSE: {:.2f} lakhs | Test RMSE: {:.2f} lakhs".format(train_rmse, test_rmse))
    print("Train R2  : {:.3f}       | Test R2  : {:.3f}".format(train_r2, test_r2))

    check_fit(train_r2, test_r2)

    results.append({
        "Model": name,
        "Train RMSE": round(train_rmse, 2),
        "Test RMSE": round(test_rmse, 2),
        "Train R2": round(train_r2, 3),
        "Test R2": round(test_r2, 3),
    })

    plot_actual_vs_predicted(name, y_test, test_pred)
    return test_pred


def check_fit(train_r2, test_r2):
    # simple rules to find overfitting / underfitting
    gap = train_r2 - test_r2
    if train_r2 < 0.5:
        print("Fit check: UNDERFITTING - model is too simple, even train score is low")
    elif gap > 0.15:
        print("Fit check: OVERFITTING - train score is much higher than test (gap = {:.2f})".format(gap))
    else:
        print("Fit check: OK - train and test scores are close (gap = {:.2f})".format(gap))


def cross_validate(name, model, X_train, y_train):
    # 5-fold cross validation on the TRAIN data only
    # train data is divided into 5 parts, model is trained on 4 parts and
    # tested on the 5th part, this is repeated 5 times.
    # The preprocessor is inside the model, so it is fitted again in every fold
    # -> no data leakage
    kfold = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_val_score(model, X_train, y_train, cv=kfold,
                             scoring="neg_root_mean_squared_error")
    scores = -scores   # sklearn gives negative values, so we make them positive
    print("5-fold CV RMSE: {:.2f} (+/- {:.2f}) lakhs".format(scores.mean(), scores.std()))
    results[-1]["CV RMSE"] = round(scores.mean(), 2)


def tune_model(name, model, param_grid, X_train, y_train):
    # GridSearchCV tries every combination in param_grid.
    # For each combination it does 5-fold cross validation on the TRAIN data
    # and picks the one with the lowest RMSE.
    # At the end it trains the best combination again on the full train data.
    # (The test data is NOT used here, it is kept only for the final check.)
    kfold = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    grid = GridSearchCV(model, param_grid, cv=kfold,
                        scoring="neg_root_mean_squared_error", n_jobs=-1)
    grid.fit(X_train, y_train)

    total = len(grid.cv_results_["params"])
    print("Tried", total, "combinations x 5 folds =", total * 5, "fits")
    print("Best parameters:", grid.best_params_)
    print("Best CV RMSE: {:.2f} lakhs".format(-grid.best_score_))
    return grid


def tune_model_random(name, model, param_grid, X_train, y_train, n_iter=20):
    # RandomizedSearchCV -> same idea as GridSearchCV, but instead of trying
    # ALL combinations, it tries only n_iter random combinations.
    # Used for bigger models where trying everything takes too long.
    kfold = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    search = RandomizedSearchCV(model, param_grid, n_iter=n_iter, cv=kfold,
                                scoring="neg_root_mean_squared_error",
                                random_state=RANDOM_STATE, n_jobs=-1)
    search.fit(X_train, y_train)

    print("Tried", n_iter, "random combinations x 5 folds =", n_iter * 5, "fits")
    print("Best parameters:", search.best_params_)
    print("Best CV RMSE: {:.2f} lakhs".format(-search.best_score_))
    return search


def save_cv_score(grid):
    # adds the CV RMSE of the best parameters to the last row of results
    results[-1]["CV RMSE"] = round(-grid.best_score_, 2)


def plot_alpha_vs_error(name, grid, param_name):
    # shows how the CV error changes when alpha changes
    cv = pd.DataFrame(grid.cv_results_)
    cv["alpha"] = cv["param_" + param_name].astype(float)
    cv["cv_rmse"] = -cv["mean_test_score"]
    cv = cv.groupby("alpha")["cv_rmse"].min().reset_index()

    plt.figure(figsize=(7, 4))
    plt.plot(cv["alpha"], cv["cv_rmse"], marker="o")
    plt.xscale("log")
    plt.xlabel("alpha (penalty strength)")
    plt.ylabel("CV RMSE (lakhs)")
    plt.title(name + ": alpha vs error")
    plt.tight_layout()
    file_name = name.lower().replace(" ", "_") + "_alpha_vs_error.png"
    plt.savefig(os.path.join(PLOT_FOLDER, file_name))
    plt.close()


def save_model(model, file_name):
    path = os.path.join(MODEL_FOLDER, file_name)
    joblib.dump(model, path)
    print("Model saved:", path)


def plot_actual_vs_predicted(name, y_test, test_pred):
    plt.figure(figsize=(6, 6))
    plt.scatter(y_test, test_pred, alpha=0.3, s=12)
    max_value = max(y_test.max(), test_pred.max())
    plt.plot([0, max_value], [0, max_value], color="red", label="perfect prediction")
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("Actual price (lakhs)")
    plt.ylabel("Predicted price (lakhs)")
    plt.title(name + ": Actual vs Predicted")
    plt.legend()
    plt.tight_layout()
    file_name = name.lower().replace(" ", "_") + "_actual_vs_pred.png"
    plt.savefig(os.path.join(PLOT_FOLDER, file_name))
    plt.close()


def get_feature_names(model):
    # feature names after one-hot encoding
    pipe = model.regressor_
    return pipe.named_steps["preprocessor"].get_feature_names_out()


def show_linear_equation(model, top_n=15):
    # prints the coefficients (weights) and intercept (bias) of a linear model
    pipe = model.regressor_
    linear = pipe.named_steps["model"]
    names = get_feature_names(model)

    coef = pd.DataFrame({"feature": names, "weight": linear.coef_})
    coef["abs_weight"] = coef["weight"].abs()
    coef = coef.sort_values("abs_weight", ascending=False)

    print("\nIntercept (bias) b = {:.4f}".format(linear.intercept_))
    print("Number of weights:", len(coef))
    print("Number of weights which are exactly 0:", (coef["weight"] == 0).sum())

    print("\nTop", top_n, "weights (biggest effect on price):")
    print(coef.head(top_n)[["feature", "weight"]].to_string(index=False))

    # build the equation with the top 5 features
    equation = "log(price) = "
    for i, row in coef.head(5).iterrows():
        equation += "({:.3f} x {}) + ".format(row["weight"], row["feature"])
    equation += "... + {:.3f}".format(linear.intercept_)
    print("\nEquation (top 5 terms):")
    print(equation)

    return coef


def plot_coefficients(name, coef, top_n=15):
    top = coef.head(top_n).sort_values("weight")
    colors = ["green" if w > 0 else "red" for w in top["weight"]]
    plt.figure(figsize=(8, 6))
    plt.barh(top["feature"], top["weight"], color=colors)
    plt.title(name + ": top " + str(top_n) + " coefficients")
    plt.xlabel("weight (effect on log price)")
    plt.tight_layout()
    file_name = name.lower().replace(" ", "_") + "_coefficients.png"
    plt.savefig(os.path.join(PLOT_FOLDER, file_name))
    plt.close()


# ------------------------------------------------------------
# MODEL 1: Simple Linear Regression
# ------------------------------------------------------------
# Uses only ONE feature: log_sqft (size of the house).
# Formula:  log(price) = w x log(sqft) + b
#
# How it learns w and b:
#   It finds the straight line which gives the smallest
#   sum of squared errors:  sum( (actual - predicted)^2 )
#   Formulas:
#     w = sum( (x - x_mean) * (y - y_mean) ) / sum( (x - x_mean)^2 )
#     b = y_mean - w * x_mean
#
# Since both price and sqft are in log, w means:
#   if sqft increases by 1%, price increases by about w%
def train_simple_linear_regression(X_train, X_test, y_train, y_test):
    print("\n" + "=" * 60)
    print("MODEL 1: SIMPLE LINEAR REGRESSION (only log_sqft)")
    print("=" * 60)

    # only one column, no scaling, so that w is easy to understand
    preprocessor = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), ["log_sqft"]),
    ])
    model = make_model(preprocessor, LinearRegression())
    model.fit(X_train, y_train)

    linear = model.regressor_.named_steps["model"]
    w = linear.coef_[0]
    b = linear.intercept_
    print("Weight w  = {:.4f}".format(w))
    print("Intercept b = {:.4f}".format(b))
    print("Equation: log(price) = {:.4f} x log(sqft) + ({:.4f})".format(w, b))
    print("Meaning: 1% bigger house -> about {:.2f}% higher price".format(w))

    # example: what does the model say for a 1200 sqft house?
    example = np.expm1(w * np.log(1200) + b)
    print("Example: 1200 sqft house -> predicted price = {:.1f} lakhs".format(example))

    evaluate_model("Simple Linear Regression", model, X_train, X_test, y_train, y_test)
    cross_validate("Simple Linear Regression", model, X_train, y_train)

    # plot the fitted line
    plt.figure(figsize=(8, 5))
    plt.scatter(X_train["log_sqft"], np.log1p(y_train), alpha=0.2, s=10, label="train data")
    x_line = np.linspace(X_train["log_sqft"].min(), X_train["log_sqft"].max(), 100)
    plt.plot(x_line, w * x_line + b, color="red", label="fitted line")
    plt.xlabel("log(sqft)")
    plt.ylabel("log(price)")
    plt.title("Simple Linear Regression")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_FOLDER, "simple_linear_regression_line.png"))
    plt.close()

    save_model(model, "simple_linear_regression.pkl")
    return model


# ------------------------------------------------------------
# MODEL 2: Multiple Linear Regression
# ------------------------------------------------------------
# Uses ALL features (182 after encoding).
# Formula:  log(price) = w1*x1 + w2*x2 + ... + wn*xn + b
#
# How it learns: same idea (Ordinary Least Squares), find the weights
# which give the smallest squared error. In matrix form:
#   w = (X^T X)^-1 X^T y
#
# How to read the weights:
#   - Number features are scaled (mean 0, std 1), so the weight means:
#     "change in log(price) when the feature goes up by 1 standard deviation"
#   - One-hot columns (location, area_type) are 0 or 1, so the weight means:
#     "change in log(price) compared to the baseline category"
#   - Because target is log, a weight of 0.10 means about 10% higher price
def train_multiple_linear_regression(X_train, X_test, y_train, y_test):
    print("\n" + "=" * 60)
    print("MODEL 2: MULTIPLE LINEAR REGRESSION (all features)")
    print("=" * 60)

    model = make_model(build_preprocessor(), LinearRegression())
    model.fit(X_train, y_train)

    coef = show_linear_equation(model)
    plot_coefficients("Multiple Linear Regression", coef)

    # weights for the number features only (easy to read)
    print("\nWeights of number features:")
    num_coef = coef[coef["feature"].str.startswith("num__")]
    for i, row in num_coef.iterrows():
        effect = (np.exp(row["weight"]) - 1) * 100
        print("  {:<22} weight = {:>7.4f}  -> 1 std increase = {:>6.1f}% change in price".format(
            row["feature"].replace("num__", ""), row["weight"], effect))

    evaluate_model("Multiple Linear Regression", model, X_train, X_test, y_train, y_test)
    cross_validate("Multiple Linear Regression", model, X_train, y_train)

    save_model(model, "multiple_linear_regression.pkl")
    return model


# ------------------------------------------------------------
# Why Ridge, Lasso and ElasticNet?
# ------------------------------------------------------------
# Normal linear regression only tries to reduce the error.
# With 180 features, some weights can become too big just to fit the
# training data (especially for locations with few houses).
# These 3 models add a PENALTY for big weights:
#
#   Ridge      : error + alpha * sum(w^2)          (L2 penalty)
#   Lasso      : error + alpha * sum(|w|)          (L1 penalty)
#   ElasticNet : error + alpha * (l1_ratio * sum(|w|) + (1 - l1_ratio)/2 * sum(w^2))
#
# alpha = how strong the penalty is
#   alpha = 0     -> same as normal linear regression
#   alpha too big -> all weights become small, model is too simple (underfitting)
# We find the best alpha using GridSearchCV.
#
# Note: the parameter names look like "regressor__model__alpha" because the model is
# inside Pipeline (step "model") which is inside TransformedTargetRegressor ("regressor").


# ------------------------------------------------------------
# MODEL 3: Ridge Regression (L2)
# ------------------------------------------------------------
# Ridge makes all weights smaller but never exactly 0.
# Good when many features are related to each other (like bhk and bath).
# Closed form solution: w = (X^T X + alpha * I)^-1 X^T y
def train_ridge(X_train, X_test, y_train, y_test, mlr_model):
    print("\n" + "=" * 60)
    print("MODEL 3: RIDGE REGRESSION")
    print("=" * 60)

    model = make_model(build_preprocessor(), Ridge())
    param_grid = {"regressor__model__alpha": [0.01, 0.1, 0.3, 1, 3, 10, 30, 100]}

    grid = tune_model("Ridge", model, param_grid, X_train, y_train)
    best_model = grid.best_estimator_
    plot_alpha_vs_error("Ridge Regression", grid, "regressor__model__alpha")

    coef = show_linear_equation(best_model)
    plot_coefficients("Ridge Regression", coef)
    compare_weights_with_mlr(best_model, mlr_model)

    evaluate_model("Ridge Regression", best_model, X_train, X_test, y_train, y_test)
    save_cv_score(grid)
    save_model(best_model, "ridge.pkl")
    return best_model


# ------------------------------------------------------------
# MODEL 4: Lasso Regression (L1)
# ------------------------------------------------------------
# Lasso can make some weights EXACTLY 0, which means that feature is removed.
# So it does feature selection automatically.
# There is no direct formula, it is solved step by step (coordinate descent).
# Our target is log(price) (small numbers), so alpha values are also small.
def train_lasso(X_train, X_test, y_train, y_test):
    print("\n" + "=" * 60)
    print("MODEL 4: LASSO REGRESSION")
    print("=" * 60)

    model = make_model(build_preprocessor(), Lasso(max_iter=10000))
    param_grid = {"regressor__model__alpha": [0.00003, 0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03]}

    grid = tune_model("Lasso", model, param_grid, X_train, y_train)
    best_model = grid.best_estimator_
    plot_alpha_vs_error("Lasso Regression", grid, "regressor__model__alpha")

    coef = show_linear_equation(best_model)
    plot_coefficients("Lasso Regression", coef)
    show_removed_features(coef)

    evaluate_model("Lasso Regression", best_model, X_train, X_test, y_train, y_test)
    save_cv_score(grid)
    save_model(best_model, "lasso.pkl")
    return best_model


# ------------------------------------------------------------
# MODEL 5: ElasticNet Regression (L1 + L2)
# ------------------------------------------------------------
# Mix of Ridge and Lasso.
# l1_ratio = 1   -> same as Lasso
# l1_ratio = 0   -> same as Ridge
# Useful when features are related (Lasso alone may randomly keep one and drop the other)
def train_elastic_net(X_train, X_test, y_train, y_test):
    print("\n" + "=" * 60)
    print("MODEL 5: ELASTICNET REGRESSION")
    print("=" * 60)

    model = make_model(build_preprocessor(), ElasticNet(max_iter=10000))
    param_grid = {
        "regressor__model__alpha": [0.0001, 0.0003, 0.001, 0.003, 0.01],
        "regressor__model__l1_ratio": [0.1, 0.3, 0.5, 0.7, 0.9],
    }

    grid = tune_model("ElasticNet", model, param_grid, X_train, y_train)
    best_model = grid.best_estimator_
    plot_alpha_vs_error("ElasticNet Regression", grid, "regressor__model__alpha")

    coef = show_linear_equation(best_model)
    plot_coefficients("ElasticNet Regression", coef)
    show_removed_features(coef)

    evaluate_model("ElasticNet Regression", best_model, X_train, X_test, y_train, y_test)
    save_cv_score(grid)
    save_model(best_model, "elastic_net.pkl")
    return best_model


def compare_weights_with_mlr(ridge_model, mlr_model):
    # shows how Ridge made the weights smaller compared to normal linear regression
    ridge_w = ridge_model.regressor_.named_steps["model"].coef_
    mlr_w = mlr_model.regressor_.named_steps["model"].coef_
    print("\nSum of |weights|  -> Linear Regression: {:.2f} | Ridge: {:.2f}".format(
        np.abs(mlr_w).sum(), np.abs(ridge_w).sum()))
    print("Biggest |weight|  -> Linear Regression: {:.3f} | Ridge: {:.3f}".format(
        np.abs(mlr_w).max(), np.abs(ridge_w).max()))
    print("Ridge made the weights smaller (shrinkage), but none of them is 0")


# ------------------------------------------------------------
# Feature importance (for tree models)
# ------------------------------------------------------------
# Tree models don't have weights and bias like linear models.
# Instead we can see which features the model used the most.
#
# 1. Feature importance (built-in, "impurity based"):
#    Every time a tree splits on a feature, the error goes down a bit.
#    Feature importance = total error reduction by that feature / total reduction of all.
#    All importances add up to 1. It is calculated from the TRAIN data.
#    It does NOT tell the direction (higher sqft -> higher or lower price?),
#    only how much the model used it.
#
# 2. Permutation importance:
#    Take the TEST data, shuffle one column randomly, and check how much the
#    R2 score drops. If the score drops a lot, the model really needs that column.
#    This is more reliable than built-in importance.
def short_name(feature):
    # "num__log_sqft" -> "log_sqft"
    # "cat__location_whitefield" -> "location" (all location columns added together)
    if feature.startswith("num__"):
        return feature.replace("num__", "")
    if feature.startswith("cat__location"):
        return "location"
    if feature.startswith("cat__area_type"):
        return "area_type"
    return feature


def show_feature_importance(name, model):
    tree_model = model.regressor_.named_steps["model"]
    names = get_feature_names(model)

    imp = pd.DataFrame({"feature": names, "importance": tree_model.feature_importances_})

    # one-hot columns are added back together, so we see 1 value for "location"
    imp["group"] = imp["feature"].apply(short_name)
    grouped = imp.groupby("group")["importance"].sum().sort_values(ascending=False)

    print("\nBuilt-in feature importance (adds up to 1):")
    for feature, value in grouped.items():
        print("  {:<16} {:.3f}  {}".format(feature, value, "#" * int(value * 50)))

    print("\nTop 5 single locations:")
    loc = imp[imp["feature"].str.startswith("cat__location")].sort_values("importance", ascending=False)
    for i, row in loc.head(5).iterrows():
        print("  {:<30} {:.4f}".format(row["feature"].replace("cat__location_", ""), row["importance"]))

    plt.figure(figsize=(7, 4))
    sns.barplot(x=grouped.values, y=grouped.index)
    plt.title(name + ": feature importance")
    plt.xlabel("importance")
    plt.tight_layout()
    file_name = name.lower().replace(" ", "_") + "_feature_importance.png"
    plt.savefig(os.path.join(PLOT_FOLDER, file_name))
    plt.close()
    return grouped


def show_permutation_importance(name, model, X_test, y_test):
    # the full model (with preprocessing) is used, so we shuffle the
    # original columns like "location" and "log_sqft" directly
    result = permutation_importance(model, X_test, y_test, scoring="r2",
                                    n_repeats=5, random_state=RANDOM_STATE, n_jobs=-1)
    perm = pd.DataFrame({
        "feature": X_test.columns,
        "drop_in_r2": result.importances_mean,
        "std": result.importances_std,
    }).sort_values("drop_in_r2", ascending=False)

    print("\nPermutation importance (drop in test R2 when column is shuffled):")
    print(perm.round(4).to_string(index=False))

    plt.figure(figsize=(7, 4))
    plt.barh(perm["feature"], perm["drop_in_r2"], xerr=perm["std"])
    plt.gca().invert_yaxis()
    plt.title(name + ": permutation importance (test data)")
    plt.xlabel("drop in R2")
    plt.tight_layout()
    file_name = name.lower().replace(" ", "_") + "_permutation_importance.png"
    plt.savefig(os.path.join(PLOT_FOLDER, file_name))
    plt.close()
    return perm


# ------------------------------------------------------------
# MODEL 6: Decision Tree Regressor
# ------------------------------------------------------------
# How it works:
#   The tree asks yes/no questions like "is log_sqft <= 7.2 ?"
#   At every step it tries all features and all split points and picks the
#   split which reduces the squared error (MSE) the most:
#       error after split = (n_left * MSE_left + n_right * MSE_right) / n
#   It keeps splitting until it reaches max_depth or a leaf has too few houses.
#   Prediction = AVERAGE log(price) of the training houses in that leaf.
#
# Problem: a deep tree can memorise the train data (overfitting).
# So we tune max_depth and min_samples_leaf.
# Trees don't need scaling, but scaled data doesn't change the result.
def train_decision_tree(X_train, X_test, y_train, y_test):
    print("\n" + "=" * 60)
    print("MODEL 6: DECISION TREE REGRESSOR")
    print("=" * 60)

    # first: a tree with no limits, to see overfitting
    full_tree = make_model(build_preprocessor(), DecisionTreeRegressor(random_state=RANDOM_STATE))
    full_tree.fit(X_train, y_train)
    tree = full_tree.regressor_.named_steps["model"]
    print("Tree with NO limits -> depth:", tree.get_depth(), "| leaves:", tree.get_n_leaves())
    print("Train R2: {:.3f} | Test R2: {:.3f}".format(
        r2_score(y_train, full_tree.predict(X_train)), r2_score(y_test, full_tree.predict(X_test))))
    print("-> it almost memorises the train data, this is overfitting\n")

    # now tune it
    model = make_model(build_preprocessor(), DecisionTreeRegressor(random_state=RANDOM_STATE))
    param_grid = {
        "regressor__model__max_depth": [5, 8, 10, 12, 15, 20],
        "regressor__model__min_samples_leaf": [1, 3, 5, 10, 20],
    }
    grid = tune_model("Decision Tree", model, param_grid, X_train, y_train)
    best_model = grid.best_estimator_

    tree = best_model.regressor_.named_steps["model"]
    print("Tuned tree -> depth:", tree.get_depth(), "| leaves:", tree.get_n_leaves())

    # the first 3 levels of the tree as text rules
    names = list(get_feature_names(best_model))
    print("\nFirst 3 levels of the tree (value = predicted log(price)):")
    print(export_text(tree, feature_names=names, max_depth=2, decimals=2))
    print("Note: numbers are scaled values, e.g. log_sqft <= 0.5 means 'above average size' or not")

    # picture of the first 3 levels
    plt.figure(figsize=(20, 8))
    plot_tree(tree, feature_names=names, max_depth=2, filled=True, fontsize=9, impurity=False)
    plt.title("Decision Tree (first 3 levels)")
    plt.savefig(os.path.join(PLOT_FOLDER, "decision_tree_structure.png"))
    plt.close()

    show_feature_importance("Decision Tree", best_model)

    evaluate_model("Decision Tree", best_model, X_train, X_test, y_train, y_test)
    save_cv_score(grid)
    show_permutation_importance("Decision Tree", best_model, X_test, y_test)
    save_model(best_model, "decision_tree.pkl")
    return best_model


# ------------------------------------------------------------
# MODEL 7: Random Forest Regressor
# ------------------------------------------------------------
# How it works (Bagging + random features):
#   1. Make many trees (n_estimators)
#   2. Each tree is trained on a random sample of the train data, taken
#      WITH replacement (bootstrap) -> every tree sees slightly different data
#   3. At every split, each tree can only use a random subset of features
#      (max_features) -> trees become different from each other
#   4. Prediction = AVERAGE of all trees
#
# One tree makes big mistakes (high variance). Many different trees make
# different mistakes, and averaging cancels many of them.
def train_random_forest(X_train, X_test, y_train, y_test):
    print("\n" + "=" * 60)
    print("MODEL 7: RANDOM FOREST REGRESSOR")
    print("=" * 60)

    model = make_model(build_preprocessor(), RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1))
    param_grid = {
        "regressor__model__n_estimators": [100, 200, 300],
        "regressor__model__max_depth": [None, 10, 20, 30],
        "regressor__model__min_samples_leaf": [1, 2, 4],
        "regressor__model__max_features": [0.3, 0.5, 1.0],
    }
    # 3 x 4 x 3 x 3 = 108 combinations, too many -> try 15 random ones
    search = tune_model_random("Random Forest", model, param_grid, X_train, y_train, n_iter=15)
    best_model = search.best_estimator_

    forest = best_model.regressor_.named_steps["model"]
    depths = [t.get_depth() for t in forest.estimators_]
    print("Number of trees:", len(forest.estimators_), "| average depth: {:.1f}".format(np.mean(depths)))

    # show how averaging works for one test house
    one_house = X_test.iloc[[0]]
    one_house_ready = best_model.regressor_.named_steps["preprocessor"].transform(one_house)
    tree_preds = np.expm1([t.predict(one_house_ready)[0] for t in forest.estimators_])
    print("\nExample - first test house (actual price: {:.1f} lakhs)".format(y_test.iloc[0]))
    print("  First 5 trees predict:", np.round(tree_preds[:5], 1))
    print("  Lowest tree: {:.1f} | Highest tree: {:.1f}".format(tree_preds.min(), tree_preds.max()))
    print("  Forest prediction (average of all trees): {:.1f} lakhs".format(best_model.predict(one_house)[0]))

    show_feature_importance("Random Forest", best_model)

    evaluate_model("Random Forest", best_model, X_train, X_test, y_train, y_test)
    save_cv_score(search)
    show_permutation_importance("Random Forest", best_model, X_test, y_test)
    save_model(best_model, "random_forest.pkl")
    return best_model


def show_removed_features(coef):
    removed = coef[coef["weight"] == 0]["feature"].tolist()
    print("\nFeatures removed (weight = 0):", len(removed), "out of", len(coef))
    number_features = [f.replace("num__", "") for f in removed if f.startswith("num__")]
    print("Number features removed:", number_features if number_features else "none")
    location_features = [f for f in removed if "location" in f]
    print("Location columns removed:", len(location_features))
    print("Examples:", [f.replace("cat__location_", "") for f in location_features[:8]])


# ------------------------------------------------------------
# Comparison table
# ------------------------------------------------------------
def show_results():
    print("\n" + "=" * 60)
    print("MODEL COMPARISON")
    print("=" * 60)
    df = pd.DataFrame(results)
    print(df.to_string(index=False))
    df.to_csv(os.path.join(RESULT_FOLDER, "model_comparison.csv"), index=False)
    print("\nSaved:", os.path.join(RESULT_FOLDER, "model_comparison.csv"))


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------
if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_data()

    train_simple_linear_regression(X_train, X_test, y_train, y_test)
    mlr_model = train_multiple_linear_regression(X_train, X_test, y_train, y_test)

    # Part 2
    train_ridge(X_train, X_test, y_train, y_test, mlr_model)
    train_lasso(X_train, X_test, y_train, y_test)
    train_elastic_net(X_train, X_test, y_train, y_test)

    # Part 3
    train_decision_tree(X_train, X_test, y_train, y_test)
    train_random_forest(X_train, X_test, y_train, y_test)

    show_results()
