# model_training.py
# Main file to train and compare all the regression models.
# The code for each model group is in the src folder:
#   src/linear_models.py    -> Simple LR, Multiple LR, Ridge, Lasso, ElasticNet
#   src/tree_models.py      -> Decision Tree, Random Forest, Extra Trees
#   src/ensemble_models.py  -> Bagging, AdaBoost
#   src/boosting_models.py  -> Gradient Boosting, XGBoost, LightGBM
#   src/final_comparison.py -> picks the best model (no training)
#
# How to run:
#   python model_training.py                -> all models (slow, 15+ minutes)
#   python model_training.py linear         -> only linear models
#   python model_training.py tree boosting  -> tree and boosting models
#   python model_training.py final          -> only the final comparison (after all models are trained)
#
# Results of models trained earlier are kept in outputs/results/model_comparison.csv

import sys

from src.utils import load_data, show_results
from src.linear_models import (train_simple_linear_regression, train_multiple_linear_regression,
                               train_ridge, train_lasso, train_elastic_net)
from src.tree_models import train_decision_tree, train_random_forest, train_extra_trees
from src.ensemble_models import train_bagging, train_adaboost
from src.boosting_models import train_gradient_boosting, train_xgboost, train_lightgbm
from src.final_comparison import run_final_comparison

ALL_GROUPS = ["linear", "tree", "ensemble", "boosting", "final"]


def get_groups_to_run():
    # read the group names from the command line, e.g. "python model_training.py tree"
    groups = sys.argv[1:]
    if len(groups) == 0:
        return ALL_GROUPS
    for g in groups:
        if g not in ALL_GROUPS:
            print("Unknown group:", g, "| choose from:", ALL_GROUPS)
            sys.exit(1)
    return groups


if __name__ == "__main__":
    groups = get_groups_to_run()
    print("Training groups:", groups)

    X_train, X_test, y_train, y_test = load_data()
    trained_something = False

    if "linear" in groups:
        trained_something = True
        train_simple_linear_regression(X_train, X_test, y_train, y_test)
        mlr_model = train_multiple_linear_regression(X_train, X_test, y_train, y_test)
        train_ridge(X_train, X_test, y_train, y_test, mlr_model)
        train_lasso(X_train, X_test, y_train, y_test)
        train_elastic_net(X_train, X_test, y_train, y_test)

    if "tree" in groups:
        trained_something = True
        train_decision_tree(X_train, X_test, y_train, y_test)
        train_random_forest(X_train, X_test, y_train, y_test)
        train_extra_trees(X_train, X_test, y_train, y_test)

    if "ensemble" in groups:
        trained_something = True
        train_bagging(X_train, X_test, y_train, y_test)
        train_adaboost(X_train, X_test, y_train, y_test)

    if "boosting" in groups:
        trained_something = True
        train_gradient_boosting(X_train, X_test, y_train, y_test)
        train_xgboost(X_train, X_test, y_train, y_test)
        train_lightgbm(X_train, X_test, y_train, y_test)

    if trained_something:
        show_results()

    if "final" in groups:
        run_final_comparison()
