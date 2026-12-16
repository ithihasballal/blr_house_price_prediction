# final_comparison.py
# Compares all trained models, picks the best one and saves a final report.
# Nothing is trained here, it only reads the results and the saved models.

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.utils import load_data, rmse, MODEL_FOLDER, PLOT_FOLDER, RESULT_FOLDER

# file name of every saved model
MODEL_FILES = {
    "Simple Linear Regression": "simple_linear_regression.pkl",
    "Multiple Linear Regression": "multiple_linear_regression.pkl",
    "Ridge Regression": "ridge.pkl",
    "Lasso Regression": "lasso.pkl",
    "ElasticNet Regression": "elastic_net.pkl",
    "Decision Tree": "decision_tree.pkl",
    "Random Forest": "random_forest.pkl",
    "Bagging": "bagging.pkl",
    "Extra Trees": "extra_trees.pkl",
    "AdaBoost": "adaboost.pkl",
    "Gradient Boosting": "gradient_boosting.pkl",
    "XGBoost": "xgboost.pkl",
    "LightGBM": "lightgbm.pkl",
}

# advantages and disadvantages of each algorithm
PROS_CONS = {
    "Simple Linear Regression": ("Very easy to explain (one weight)", "Uses only sqft, misses location and other features"),
    "Multiple Linear Regression": ("Easy to explain, fast, no tuning", "Only straight-line effects, can't learn 'it depends'"),
    "Ridge Regression": ("Stable weights when features are correlated", "Still linear, no gain here because there was no overfitting"),
    "Lasso Regression": ("Removes useless features (weight = 0)", "Still linear, may drop one of two related features randomly"),
    "ElasticNet Regression": ("Mix of Ridge and Lasso", "Still linear, two parameters to tune"),
    "Decision Tree": ("Easy to visualise, learns non-linear rules", "Unstable, overfits easily, needs depth limits"),
    "Random Forest": ("Strong and stable, little tuning", "Big model, slow, deep trees memorise train data"),
    "Bagging": ("Reduces variance of single trees", "Trees are similar to each other, so less gain than Random Forest"),
    "Extra Trees": ("Fast, more randomness = less overfitting", "Random splits can miss the best split points"),
    "AdaBoost": ("Simple boosting idea", "Sensitive to noisy/outlier houses, weakest tree ensemble here"),
    "Gradient Boosting": ("High accuracy, learns from errors step by step", "Slow to train (one core), many parameters"),
    "XGBoost": ("High accuracy, built-in regularization, fast", "Many parameters, less easy to explain without SHAP"),
    "LightGBM": ("Very fast, high accuracy", "Leaf-wise growth overfits easily on small data"),
}


def choose_best_model(df):
    # Rule:
    # 1. Sort by CV RMSE (average of 5 folds, more reliable than one test set)
    # 2. If another model's CV RMSE is within 1% of the best, it is basically a tie,
    #    so we pick the one with the lower Test RMSE among them
    df = df.sort_values("CV RMSE").reset_index(drop=True)
    best_cv = df.loc[0, "CV RMSE"]
    close = df[df["CV RMSE"] <= best_cv * 1.01]

    print("Models within 1% of the best CV RMSE ({:.2f}):".format(best_cv))
    print(close[["Model", "CV RMSE", "Test RMSE", "Test R2"]].to_string(index=False))

    best = close.sort_values("Test RMSE").iloc[0]
    return best["Model"]


def percent_errors(model, X_test, y_test):
    # RMSE in lakhs is hard to feel, so also check the error in %
    pred = model.predict(X_test)
    error = np.abs(pred - y_test) / y_test * 100
    return {
        "median % error": round(np.median(error), 1),
        "within 10%": round((error <= 10).mean() * 100, 1),
        "within 20%": round((error <= 20).mean() * 100, 1),
    }


def compare_groups(df):
    # best model from each family
    groups = {
        "Linear": ["Simple Linear Regression", "Multiple Linear Regression", "Ridge Regression",
                   "Lasso Regression", "ElasticNet Regression"],
        "Single tree": ["Decision Tree"],
        "Bagging type": ["Random Forest", "Bagging", "Extra Trees"],
        "Boosting": ["AdaBoost", "Gradient Boosting", "XGBoost", "LightGBM"],
    }
    rows = []
    for group, models in groups.items():
        part = df[df["Model"].isin(models)].sort_values("CV RMSE")
        if len(part) > 0:
            best = part.iloc[0]
            rows.append({"Group": group, "Best model": best["Model"],
                         "CV RMSE": best["CV RMSE"], "Test R2": best["Test R2"]})
    return pd.DataFrame(rows)


def run_final_comparison():
    print("\n" + "=" * 60)
    print("FINAL MODEL COMPARISON")
    print("=" * 60)

    df = pd.read_csv(os.path.join(RESULT_FOLDER, "model_comparison.csv"))
    df["Gap (Train-Test R2)"] = (df["Train R2"] - df["Test R2"]).round(3)
    print(df.sort_values("CV RMSE").to_string(index=False))

    print("\nBest model of each group:")
    print(compare_groups(df).to_string(index=False))

    print()
    best_name = choose_best_model(df)
    best_row = df[df["Model"] == best_name].iloc[0]
    print("\nBEST MODEL:", best_name)
    print("  CV RMSE  : {:.2f} lakhs".format(best_row["CV RMSE"]))
    print("  Test RMSE: {:.2f} lakhs".format(best_row["Test RMSE"]))
    print("  Test R2  : {:.3f}".format(best_row["Test R2"]))

    # compare best model with the linear baseline in %
    X_train, X_test, y_train, y_test = load_data()
    best_model = joblib.load(os.path.join(MODEL_FOLDER, MODEL_FILES[best_name]))
    baseline = joblib.load(os.path.join(MODEL_FOLDER, MODEL_FILES["Multiple Linear Regression"]))

    print("\nError in % on the test houses:")
    pct = pd.DataFrame([
        {"Model": "Multiple Linear Regression", **percent_errors(baseline, X_test, y_test)},
        {"Model": best_name, **percent_errors(best_model, X_test, y_test)},
    ])
    print(pct.to_string(index=False))

    print("\nWhy", best_name, "is better than the others:")
    print(" - Linear models can only give one fixed weight per feature. Boosting models learn")
    print("   combinations like 'big house AND close to the city' -> much higher price.")
    print(" - Each new tree fixes the errors of the trees before it, instead of averaging")
    print("   independent trees like Random Forest / Bagging.")
    print(" - Regularization and tuned settings (learning rate, depth, subsample) keep the")
    print("   overfitting under control, so CV and test scores stay good.")

    print("\nAdvantages and disadvantages:")
    pc = pd.DataFrame([{"Model": m, "Advantage": PROS_CONS[m][0], "Disadvantage": PROS_CONS[m][1]}
                       for m in df["Model"] if m in PROS_CONS])
    pd.set_option("display.max_colwidth", 80)
    print(pc.to_string(index=False))

    # save everything
    pc.to_csv(os.path.join(RESULT_FOLDER, "pros_and_cons.csv"), index=False)
    with open(os.path.join(RESULT_FOLDER, "best_model.txt"), "w") as f:
        f.write(best_name + "\n" + MODEL_FILES[best_name] + "\n")
    print("\nSaved best model name in", os.path.join(RESULT_FOLDER, "best_model.txt"))

    plot_best_vs_baseline(best_name, best_model, baseline, X_test, y_test)
    return best_name


def plot_best_vs_baseline(best_name, best_model, baseline, X_test, y_test):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True, sharey=True)
    for ax, name, model in [(axes[0], "Multiple Linear Regression", baseline),
                            (axes[1], best_name, best_model)]:
        pred = model.predict(X_test)
        ax.scatter(y_test, pred, alpha=0.3, s=10)
        ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], color="red")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title("{} (RMSE {:.1f})".format(name, rmse(y_test, pred)))
        ax.set_xlabel("Actual price (lakhs)")
    axes[0].set_ylabel("Predicted price (lakhs)")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_FOLDER, "best_model_vs_baseline.png"))
    plt.close()
