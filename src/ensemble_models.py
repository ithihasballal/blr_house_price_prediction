# ensemble_models.py
# Bagging and AdaBoost

import matplotlib.pyplot as plt
import numpy as np
import os
from sklearn.ensemble import AdaBoostRegressor, BaggingRegressor
from sklearn.tree import DecisionTreeRegressor
from feature_engineering import build_preprocessor
from src.explain import show_feature_importance, show_permutation_importance
from src.utils import PLOT_FOLDER, RANDOM_STATE, evaluate_model, get_feature_names, make_model, rmse, save_cv_score, save_model, tune_model_random

def bagging_feature_importance(model):
    # BaggingRegressor has no feature_importances_, so we take the average
    # of the importances of all its trees (each tree may use different columns)
    bag = model.regressor_.named_steps["model"]
    n_features = len(get_feature_names(model))
    total = np.zeros(n_features)
    for tree, cols in zip(bag.estimators_, bag.estimators_features_):
        total[cols] += tree.feature_importances_
    return total / len(bag.estimators_)


# Bagging: many trees, each on a bootstrap sample of the rows, averaged
def train_bagging(X_train, X_test, y_train, y_test):
    print("\n" + "=" * 60)
    print("MODEL 8: BAGGING REGRESSOR")
    print("=" * 60)

    model = make_model(build_preprocessor(),
                       BaggingRegressor(estimator=DecisionTreeRegressor(),
                                        random_state=RANDOM_STATE, n_jobs=-1))
    param_grid = {
        "regressor__model__n_estimators": [50, 100, 200],
        "regressor__model__max_samples": [0.5, 0.7, 1.0],    # % of rows for each tree
        "regressor__model__max_features": [0.5, 0.7, 1.0],   # % of columns for each tree
    }
    search = tune_model_random("Bagging", model, param_grid, X_train, y_train, n_iter=10)
    best_model = search.best_estimator_

    bag = best_model.regressor_.named_steps["model"]
    print("Number of trees:", len(bag.estimators_))
    print("Each tree uses", len(bag.estimators_features_[0]), "out of",
          len(get_feature_names(best_model)), "columns")

    # Bagging has no built-in importance, so we calculate it ourselves
    # and put it into the tree so show_feature_importance() can use it
    bag.feature_importances_ = bagging_feature_importance(best_model)
    show_feature_importance("Bagging", best_model)

    evaluate_model("Bagging", best_model, X_train, X_test, y_train, y_test)
    save_cv_score(search)
    show_permutation_importance("Bagging", best_model, X_test, y_test)
    save_model(best_model, "bagging.pkl")
    return best_model


# AdaBoost: trees one after another, badly predicted houses get more weight
def train_adaboost(X_train, X_test, y_train, y_test):
    print("\n" + "=" * 60)
    print("MODEL 10: ADABOOST REGRESSOR")
    print("=" * 60)

    model = make_model(build_preprocessor(),
                       AdaBoostRegressor(estimator=DecisionTreeRegressor(),
                                         random_state=RANDOM_STATE))
    param_grid = {
        "regressor__model__n_estimators": [50, 100, 200],
        "regressor__model__learning_rate": [0.01, 0.05, 0.1, 0.5],
        "regressor__model__estimator__max_depth": [3, 5, 8],
        "regressor__model__loss": ["linear", "square"],
    }
    search = tune_model_random("AdaBoost", model, param_grid, X_train, y_train, n_iter=12)
    best_model = search.best_estimator_

    ada = best_model.regressor_.named_steps["model"]
    print("Number of trees:", len(ada.estimators_))
    print("Say (weight) of first 5 trees:", np.round(ada.estimator_weights_[:5], 3))
    print("Say (weight) of last 5 trees: ", np.round(ada.estimator_weights_[len(ada.estimators_) - 5:len(ada.estimators_)], 3))

    # how the error changes as more trees are added (only for understanding,
    # we did NOT use the test data to pick the number of trees)
    preprocessor = best_model.regressor_.named_steps["preprocessor"]
    X_train_ready = preprocessor.transform(X_train)
    X_test_ready = preprocessor.transform(X_test)
    train_errors = [rmse(y_train, np.expm1(p)) for p in ada.staged_predict(X_train_ready)]
    test_errors = [rmse(y_test, np.expm1(p)) for p in ada.staged_predict(X_test_ready)]
    print("Test RMSE after 1 tree: {:.2f} | after {} trees: {:.2f}".format(
        test_errors[0], len(test_errors), test_errors[-1]))

    plt.figure(figsize=(7, 4))
    plt.plot(range(1, len(train_errors) + 1), train_errors, label="train")
    plt.plot(range(1, len(test_errors) + 1), test_errors, label="test")
    plt.xlabel("number of trees")
    plt.ylabel("RMSE (lakhs)")
    plt.title("AdaBoost: error vs number of trees")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_FOLDER, "adaboost_error_vs_trees.png"))
    plt.close()

    show_feature_importance("AdaBoost", best_model)

    evaluate_model("AdaBoost", best_model, X_train, X_test, y_train, y_test)
    save_cv_score(search)
    show_permutation_importance("AdaBoost", best_model, X_test, y_test)
    save_model(best_model, "adaboost.pkl")
    return best_model
