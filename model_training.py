# model_training.py
# In this file we train different regression models and compare them.
# We start with simple models and slowly move to advanced ones.
#
# PART 1: Simple Linear Regression, Multiple Linear Regression
#
# How every model is trained here:
#   1. Load the train/test files made by feature_engineering.py
#   2. Join the preprocessor + model in one Pipeline
#   3. The model learns log(price), and predictions are converted back to price
#   4. Check RMSE and R2 on train and test data
#   5. Check with 5-fold cross validation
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
from sklearn.model_selection import KFold, cross_val_score
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression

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
    train_multiple_linear_regression(X_train, X_test, y_train, y_test)

    show_results()
