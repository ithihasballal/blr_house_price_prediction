# predict.py
# Predicts the price of new houses using the best saved model.
# Run "python model_training.py final" first, it saves the best model name.
#
# How to run:
#   python predict.py          -> predicts sample houses + test.csv
#
# The saved model already contains the preprocessing (imputer, encoder, scaler),
# so we only need to clean the raw columns with clean_data() from feature_engineering.py

import os
import joblib
import numpy as np
import pandas as pd
import shap

from feature_engineering import clean_data, NUMERIC_COLS, CATEGORY_COLS

import warnings
warnings.filterwarnings("ignore")


def load_best_model():
    with open("outputs/results/best_model.txt") as f:
        lines = f.read().splitlines()
    name, file_name = lines[0], lines[1]
    model = joblib.load(os.path.join("models", file_name))
    print("Using best model:", name)
    return name, model


def prepare(raw_df):
    # same cleaning as training (sqft text -> number, "2 BHK" -> 2, distance, ...)
    data = clean_data(raw_df)
    return data[NUMERIC_COLS + CATEGORY_COLS]


def explain_house(model, X_one):
    # shows why the model gave this price (only for tree based models)
    pipe = model.regressor_
    booster = pipe.named_steps["model"]
    X_ready = pipe.named_steps["preprocessor"].transform(X_one)
    names = pipe.named_steps["preprocessor"].get_feature_names_out()

    try:
        explainer = shap.TreeExplainer(booster)
    except Exception:
        print("  (SHAP explanation is only for tree models)")
        return

    values = explainer.shap_values(X_ready)[0]
    base = float(np.ravel(explainer.expected_value)[0])

    # add all location / area_type columns together
    contrib = {}
    for n, v in zip(names, values):
        n = n.replace("num__", "")
        if n.startswith("cat__location"):
            n = "location"
        elif n.startswith("cat__area_type"):
            n = "area_type"
        contrib[n] = contrib.get(n, 0) + v

    print("  Average house: {:.1f} lakhs".format(np.expm1(base)))
    for feature, value in sorted(contrib.items(), key=lambda x: -abs(x[1]))[:5]:
        print("   {:<15} {:+.1f}%".format(feature, (np.exp(value) - 1) * 100))


if __name__ == "__main__":
    name, model = load_best_model()

    # ------------------------------------------------------------
    # 1. Sample houses, written in the same format as the raw data
    # ------------------------------------------------------------
    new_houses = pd.DataFrame([
        {"area_type": "Super built-up  Area", "availability": "Ready To Move",
         "location": "Whitefield", "size": "2 BHK", "society": "Prestige",
         "total_sqft": "1200", "bath": 2, "balcony": 1},
        {"area_type": "Super built-up  Area", "availability": "Ready To Move",
         "location": "Indira Nagar", "size": "2 BHK", "society": "Prestige",
         "total_sqft": "1200", "bath": 2, "balcony": 1},
        {"area_type": "Plot  Area", "availability": "Ready To Move",
         "location": "Electronic City", "size": "4 Bedroom", "society": None,
         "total_sqft": "2400", "bath": 4, "balcony": 2},
        {"area_type": "Built-up  Area", "availability": "19-Dec",
         "location": "Some New Layout", "size": "3 BHK", "society": None,
         "total_sqft": "1500 - 1700", "bath": 3, "balcony": None},
    ])

    X_new = prepare(new_houses)
    prices = model.predict(X_new)

    print("\n========== SAMPLE PREDICTIONS ==========")
    for i in range(len(new_houses)):
        house = new_houses.iloc[i]
        print("\nHouse {}: {} | {} | {} sqft | {}".format(
            i + 1, house["size"], house["location"], house["total_sqft"], house["area_type"].replace("  ", " ")))
        print("  Predicted price: {:.1f} lakhs (Rs {:,.0f})".format(prices[i], prices[i] * 100000))
        explain_house(model, X_new.iloc[[i]])

    print("\nNote: house 1 and 2 are the same flat in different locations,")
    print("      house 4 has a location the model has never seen (handled as 'infrequent').")

    # ------------------------------------------------------------
    # 2. Predict all houses in test.csv (the Kaggle file without price)
    # ------------------------------------------------------------
    test = pd.read_csv("data/test.csv")
    test_pred = model.predict(prepare(test))
    output = pd.DataFrame({"ID": test["ID"], "predicted_price_lakhs": np.round(test_pred.astype(float), 2)})
    output.to_csv("outputs/results/test_predictions.csv", index=False)
    print("\n========== TEST.CSV ==========")
    print("Predicted", len(output), "houses -> outputs/results/test_predictions.csv")
    print(output.head())
