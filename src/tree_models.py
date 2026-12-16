# tree_models.py
# Decision Tree, Random Forest, Extra Trees
# Tree models have no weights/bias, so we use feature importance instead

import matplotlib.pyplot as plt
import numpy as np
import os
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.metrics import r2_score
from sklearn.tree import DecisionTreeRegressor, export_text, plot_tree
from feature_engineering import build_preprocessor
from src.explain import show_feature_importance, show_permutation_importance
from src.utils import PLOT_FOLDER, RANDOM_STATE, evaluate_model, get_feature_names, make_model, save_cv_score, save_model, tune_model, tune_model_random

# Decision Tree: yes/no splits that reduce squared error, prediction = average of the leaf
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


# Random Forest: many trees on bootstrap samples + random features at each split, averaged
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


# Extra Trees: like Random Forest but split thresholds are picked randomly
def train_extra_trees(X_train, X_test, y_train, y_test):
    print("\n" + "=" * 60)
    print("MODEL 9: EXTRA TREES REGRESSOR")
    print("=" * 60)

    model = make_model(build_preprocessor(),
                       ExtraTreesRegressor(random_state=RANDOM_STATE, n_jobs=-1))
    param_grid = {
        "regressor__model__n_estimators": [100, 200, 300],
        "regressor__model__max_depth": [None, 15, 25],
        "regressor__model__min_samples_leaf": [1, 2, 4],
        "regressor__model__max_features": [0.3, 0.5, 1.0],
    }
    search = tune_model_random("Extra Trees", model, param_grid, X_train, y_train, n_iter=12)
    best_model = search.best_estimator_

    show_feature_importance("Extra Trees", best_model)

    evaluate_model("Extra Trees", best_model, X_train, X_test, y_train, y_test)
    save_cv_score(search)
    show_permutation_importance("Extra Trees", best_model, X_test, y_test)
    save_model(best_model, "extra_trees.pkl")
    return best_model
