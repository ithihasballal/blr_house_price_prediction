# boosting_models.py
# Gradient Boosting, XGBoost, LightGBM (explained with SHAP values)
# The search sizes (n_iter, n_estimators) are kept small so it runs on a normal laptop.
# Increase n_iter if you have more time / a faster machine.

import matplotlib.pyplot as plt
import numpy as np
import os
from lightgbm import LGBMRegressor
from sklearn.ensemble import GradientBoostingRegressor
from xgboost import XGBRegressor
from feature_engineering import build_preprocessor
from src.explain import show_feature_importance, show_shap
from src.utils import PLOT_FOLDER, RANDOM_STATE, evaluate_model, make_model, rmse, save_cv_score, save_model, tune_model_random

# Gradient Boosting: each new tree learns the errors (residuals) of the trees before it
def train_gradient_boosting(X_train, X_test, y_train, y_test):
    print("\n" + "=" * 60)
    print("MODEL 11: GRADIENT BOOSTING REGRESSOR")
    print("=" * 60)

    model = make_model(build_preprocessor(), GradientBoostingRegressor(random_state=RANDOM_STATE))
    param_grid = {
        "regressor__model__n_estimators": [200, 300],
        "regressor__model__learning_rate": [0.05, 0.1],
        "regressor__model__max_depth": [4, 5, 6],
        "regressor__model__subsample": [0.8, 1.0],      # % of rows for each tree
        "regressor__model__min_samples_leaf": [1, 5, 10],
    }
    search = tune_model_random("Gradient Boosting", model, param_grid, X_train, y_train, n_iter=6)
    best_model = search.best_estimator_

    gb = best_model.regressor_.named_steps["model"]
    print("Starting value F0 = {:.3f} (log price) -> {:.1f} lakhs".format(
        gb.init_.constant_[0][0], np.expm1(gb.init_.constant_[0][0])))

    # error after each tree (only for understanding)
    X_train_ready = best_model.regressor_.named_steps["preprocessor"].transform(X_train)
    X_test_ready = best_model.regressor_.named_steps["preprocessor"].transform(X_test)
    train_errors = [rmse(y_train, np.expm1(p)) for p in gb.staged_predict(X_train_ready)]
    test_errors = [rmse(y_test, np.expm1(p)) for p in gb.staged_predict(X_test_ready)]
    for n in [1, 10, 50, 100, len(test_errors)]:
        print("  After {:>3} trees -> train RMSE {:6.2f} | test RMSE {:6.2f}".format(
            n, train_errors[n - 1], test_errors[n - 1]))

    plt.figure(figsize=(7, 4))
    plt.plot(range(1, len(train_errors) + 1), train_errors, label="train")
    plt.plot(range(1, len(test_errors) + 1), test_errors, label="test")
    plt.xlabel("number of trees")
    plt.ylabel("RMSE (lakhs)")
    plt.title("Gradient Boosting: error vs number of trees")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_FOLDER, "gradient_boosting_error_vs_trees.png"))
    plt.close()

    show_feature_importance("Gradient Boosting", best_model)
    evaluate_model("Gradient Boosting", best_model, X_train, X_test, y_train, y_test)
    save_cv_score(search)
    show_shap("Gradient Boosting", best_model, X_test)
    save_model(best_model, "gradient_boosting.pkl")
    return best_model


# XGBoost: gradient boosting + second derivative + regularization (lambda, gamma)
def train_xgboost(X_train, X_test, y_train, y_test):
    print("\n" + "=" * 60)
    print("MODEL 12: XGBOOST REGRESSOR")
    print("=" * 60)

    model = make_model(build_preprocessor(),
                       XGBRegressor(random_state=RANDOM_STATE, n_jobs=1, tree_method="hist"))
    param_grid = {
        "regressor__model__n_estimators": [300, 600],
        "regressor__model__learning_rate": [0.05, 0.1],
        "regressor__model__max_depth": [4, 6, 8],
        "regressor__model__subsample": [0.7, 0.85, 1.0],
        "regressor__model__colsample_bytree": [0.5, 0.7, 1.0],
        "regressor__model__min_child_weight": [1, 3, 5],
        "regressor__model__reg_lambda": [0.5, 1, 3],      # L2 on leaf values
        "regressor__model__gamma": [0, 0.01, 0.05],      # minimum loss reduction to split
    }
    search = tune_model_random("XGBoost", model, param_grid, X_train, y_train, n_iter=8)
    best_model = search.best_estimator_

    show_feature_importance("XGBoost", best_model)
    evaluate_model("XGBoost", best_model, X_train, X_test, y_train, y_test)
    save_cv_score(search)
    show_shap("XGBoost", best_model, X_test)
    save_model(best_model, "xgboost.pkl")
    return best_model


# LightGBM: gradient boosting with histograms and leaf-wise tree growth (fast)
def train_lightgbm(X_train, X_test, y_train, y_test):
    print("\n" + "=" * 60)
    print("MODEL 13: LIGHTGBM REGRESSOR")
    print("=" * 60)

    model = make_model(build_preprocessor(),
                       LGBMRegressor(random_state=RANDOM_STATE, n_jobs=1, verbose=-1))
    param_grid = {
        "regressor__model__n_estimators": [300, 600],
        "regressor__model__learning_rate": [0.05, 0.1],
        "regressor__model__num_leaves": [15, 31, 63],
        "regressor__model__min_child_samples": [5, 10, 20, 40],
        "regressor__model__subsample": [0.7, 0.85, 1.0],
        "regressor__model__subsample_freq": [1],
        "regressor__model__colsample_bytree": [0.5, 0.7, 1.0],
        "regressor__model__reg_lambda": [0, 1, 3],
    }
    search = tune_model_random("LightGBM", model, param_grid, X_train, y_train, n_iter=8)
    best_model = search.best_estimator_

    show_feature_importance("LightGBM", best_model)
    print("(LightGBM's built-in importance counts how many times a feature is used for a split,")
    print(" so features with many split points like sqft look bigger. SHAP below is more fair.)")
    evaluate_model("LightGBM", best_model, X_train, X_test, y_train, y_test)
    save_cv_score(search)
    show_shap("LightGBM", best_model, X_test)
    save_model(best_model, "lightgbm.pkl")
    return best_model
