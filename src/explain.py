# explain.py
# Functions to explain how models make predictions:
#   linear models -> coefficients (weights) and intercept (bias)
#   tree models   -> feature importance, permutation importance, SHAP values

import matplotlib.pyplot as plt
import numpy as np
import os
import pandas as pd
import seaborn as sns
import shap
from sklearn.inspection import permutation_importance
from feature_engineering import NUMERIC_COLS
from src.utils import PLOT_FOLDER, RANDOM_STATE, get_feature_names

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


def compare_weights_with_mlr(ridge_model, mlr_model):
    # shows how Ridge made the weights smaller compared to normal linear regression
    ridge_w = ridge_model.regressor_.named_steps["model"].coef_
    mlr_w = mlr_model.regressor_.named_steps["model"].coef_
    print("\nSum of |weights|  -> Linear Regression: {:.2f} | Ridge: {:.2f}".format(
        np.abs(mlr_w).sum(), np.abs(ridge_w).sum()))
    print("Biggest |weight|  -> Linear Regression: {:.3f} | Ridge: {:.3f}".format(
        np.abs(mlr_w).max(), np.abs(ridge_w).max()))
    print("Ridge made the weights smaller (shrinkage), but none of them is 0")


def show_removed_features(coef):
    removed = coef[coef["weight"] == 0]["feature"].tolist()
    print("\nFeatures removed (weight = 0):", len(removed), "out of", len(coef))
    number_features = [f.replace("num__", "") for f in removed if f.startswith("num__")]
    print("Number features removed:", number_features if number_features else "none")
    location_features = [f for f in removed if "location" in f]
    print("Location columns removed:", len(location_features))
    print("Examples:", [f.replace("cat__location_", "") for f in location_features[:8]])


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


# Built-in feature importance of tree models (one-hot columns are added together)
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


# Permutation importance: shuffle one column of the test data and see how much R2 drops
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


def group_shap(shap_values, names):
    # add up the SHAP values of one-hot columns, e.g. all location columns -> "location"
    df = pd.DataFrame(shap_values, columns=[short_name(n) for n in names])
    return df.T.groupby(level=0).sum().T


# SHAP: splits each prediction into the contribution of each feature
# prediction = base value + shap(feature 1) + ... + shap(feature n)
def show_shap(name, model, X_test, sample_size=500):
    sample = X_test.sample(min(sample_size, len(X_test)), random_state=RANDOM_STATE)
    pipe = model.regressor_
    booster = pipe.named_steps["model"]
    sample_ready = pipe.named_steps["preprocessor"].transform(sample)
    names = list(pipe.named_steps["preprocessor"].get_feature_names_out())

    explainer = shap.TreeExplainer(booster)
    shap_values = explainer.shap_values(sample_ready)
    base_value = float(np.ravel(explainer.expected_value)[0])

    shap_df = group_shap(shap_values, names)

    # 1. overall importance = average of |shap| for each feature
    mean_abs = shap_df.abs().mean().sort_values(ascending=False)
    print("\nSHAP importance (average |effect| on log(price), {} test houses):".format(len(sample)))
    for feature, value in mean_abs.items():
        print("  {:<16} {:.4f}".format(feature, value))

    # 2. direction: is a high value of the feature good or bad for price?
    print("\nDirection (correlation between feature value and its SHAP value):")
    for col in NUMERIC_COLS:
        if col in shap_df.columns:
            corr = np.corrcoef(sample[col].fillna(sample[col].median()), shap_df[col])[0, 1]
            direction = "higher value -> higher price" if corr > 0 else "higher value -> lower price"
            print("  {:<16} {:>6.2f}  ({})".format(col, corr, direction))

    # 3. explain ONE house
    contributions = shap_df.iloc[0].sort_values(key=abs, ascending=False)
    print("\nExplaining one house:")
    print(sample.iloc[[0]].round(2).to_string(index=False))
    print("  Base value (average log price): {:.3f} -> {:.1f} lakhs".format(base_value, np.expm1(base_value)))
    total = base_value
    for feature, value in contributions.items():
        total += value
        print("   {:<16} {:+.3f}".format(feature, value))
    print("  Sum = {:.3f} -> predicted price {:.1f} lakhs".format(total, np.expm1(total)))
    print("  Model predict(): {:.1f} lakhs (same, SHAP adds up exactly)".format(
        model.predict(sample.iloc[[0]])[0]))

    # plots
    plt.figure(figsize=(7, 4))
    sns.barplot(x=mean_abs.values, y=mean_abs.index)
    plt.title(name + ": SHAP importance")
    plt.xlabel("mean |SHAP value| (log price)")
    plt.tight_layout()
    file_name = name.lower().replace(" ", "_") + "_shap_importance.png"
    plt.savefig(os.path.join(PLOT_FOLDER, file_name))
    plt.close()

    # beeswarm plot: every dot is one house, colour = feature value
    num_names = [n for n in names if n.startswith("num__")]
    num_index = [names.index(n) for n in num_names]
    plot_values = np.array(sample_ready, dtype=object)[:, num_index].astype(float)
    shap.summary_plot(np.array(shap_values)[:, num_index], plot_values,
                      feature_names=[n.replace("num__", "") for n in num_names], show=False)
    plt.title(name + ": SHAP values for each house")
    plt.tight_layout()
    file_name = name.lower().replace(" ", "_") + "_shap_beeswarm.png"
    plt.savefig(os.path.join(PLOT_FOLDER, file_name))
    plt.close()
