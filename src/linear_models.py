# linear_models.py
# Simple Linear Regression, Multiple Linear Regression, Ridge, Lasso, ElasticNet
# All models learn log(price). The maths of each model is in NOTES.md

import matplotlib.pyplot as plt
import numpy as np
import os
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from feature_engineering import build_preprocessor
from src.explain import compare_weights_with_mlr, plot_coefficients, show_linear_equation, show_removed_features
from src.utils import PLOT_FOLDER, cross_validate, evaluate_model, make_model, plot_alpha_vs_error, save_cv_score, save_model, tune_model

# Simple Linear Regression: only one feature (log_sqft)
# log(price) = w * log(sqft) + b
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


# Multiple Linear Regression: all features
# log(price) = w1*x1 + w2*x2 + ... + wn*xn + b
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


# Ridge: linear regression + L2 penalty (alpha * sum(w^2)), shrinks weights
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


# Lasso: linear regression + L1 penalty (alpha * sum(|w|)), can make weights exactly 0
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


# ElasticNet: mix of L1 and L2 penalty (l1_ratio decides the mix)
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
