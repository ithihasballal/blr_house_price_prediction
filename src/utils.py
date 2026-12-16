# utils.py
# Common functions used by all models: load data, build the pipeline,
# evaluate, cross validation, tuning, saving and comparison table.

import joblib
import matplotlib.pyplot as plt
import numpy as np
import os
import pandas as pd
import seaborn as sns
from sklearn.compose import TransformedTargetRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV, cross_val_score
from sklearn.pipeline import Pipeline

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

# results of every model are added to this list (used for the comparison table)
results = []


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


def show_results():
    print("\n" + "=" * 60)
    print("MODEL COMPARISON")
    print("=" * 60)
    new_df = pd.DataFrame(results)
    path = os.path.join(RESULT_FOLDER, "model_comparison.csv")

    # keep results of models which were not trained in this run
    if os.path.exists(path):
        old_df = pd.read_csv(path)
        old_df = old_df[~old_df["Model"].isin(new_df["Model"])]
        df = pd.concat([old_df, new_df], ignore_index=True)
    else:
        df = new_df

    # keep the same order as the models in this file
    order = ["Simple Linear Regression", "Multiple Linear Regression", "Ridge Regression",
             "Lasso Regression", "ElasticNet Regression", "Decision Tree", "Random Forest",
             "Bagging", "Extra Trees", "AdaBoost", "Gradient Boosting", "XGBoost",
             "LightGBM"]
    df["order"] = df["Model"].apply(lambda m: order.index(m) if m in order else 99)
    df = df.sort_values("order").drop(columns="order")

    print(df.to_string(index=False))
    df.to_csv(path, index=False)
    print("\nSaved:", path)

    plot_comparison(df)


def plot_comparison(df):
    # bar chart of test R2 and test RMSE for all models
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    df_r2 = df.sort_values("Test R2")
    axes[0].barh(df_r2["Model"], df_r2["Train R2"], color="lightgray", label="Train")
    axes[0].barh(df_r2["Model"], df_r2["Test R2"], height=0.5, label="Test")
    axes[0].set_title("R2 score (higher is better)")
    axes[0].legend()

    df_rmse = df.sort_values("Test RMSE", ascending=False)
    axes[1].barh(df_rmse["Model"], df_rmse["Test RMSE"], label="Test RMSE")
    axes[1].plot(df_rmse["CV RMSE"], df_rmse["Model"], "ro", label="CV RMSE")
    axes[1].set_title("RMSE in lakhs (lower is better)")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_FOLDER, "model_comparison.png"))
    plt.close()
