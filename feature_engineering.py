# feature_engineering.py
# In this file we clean the data, create new features, split into train and test,
# and build the preprocessing steps (fill missing values, encoding, scaling).
#
# Order of steps:
#   1. load data
#   2. clean each row (sqft, bhk, location name, etc.)
#   3. add distance from city centre
#   4. remove wrong rows (data entry mistakes) and duplicates
#   5. split into train and test
#   6. remove price outliers (limits learned from train data only)
#   7. build preprocessor (imputer + encoder + scaler)
#   8. save train and test files
#
# IMPORTANT (data leakage):
# Anything that "learns" from data (median, mean, scaling, which locations are rare)
# must be learned only from the training data. If we use test data for this,
# the model indirectly sees the test data and our scores will look better than reality.

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
TEST_SIZE = 0.2
OUTPUT_FOLDER = "data/processed"

# final columns which go into the model
NUMERIC_COLS = ["log_sqft", "bhk", "bath", "balcony", "sqft_per_bhk",
                "dist_from_city", "ready_to_move", "has_society"]
CATEGORY_COLS = ["area_type", "location"]
TARGET = "price"


# ------------------------------------------------------------
# Helper functions to clean the columns
# ------------------------------------------------------------
def convert_sqft(value):
    # "1200" -> 1200
    # "2100 - 2850" -> 2475 (average of the range)
    # "34.46Sq. Meter" -> converted to sqft
    value = str(value)

    if " - " in value:
        parts = value.split(" - ")
        return (float(parts[0]) + float(parts[1])) / 2

    try:
        return float(value)
    except:
        pass

    units = {
        "Sq. Meter": 10.7639,
        "Sq. Yards": 9,
        "Acres": 43560,
        "Cents": 435.6,
        "Guntha": 1089,
        "Grounds": 2400,
        "Perch": 272.25,
    }
    for unit in units:
        if unit in value:
            return float(value.replace(unit, "")) * units[unit]

    return np.nan


def clean_location_name(col):
    # remove extra spaces and commas and make lowercase
    # so that "Sarjapur  Road" and "Sarjapur Road, " become same
    col = col.fillna("").str.strip().str.strip(",").str.strip()
    col = col.str.replace(r"\s+", " ", regex=True)
    return col.str.lower()


def load_distance_data():
    dist = pd.read_csv("data/dist_from_city_centre.csv")
    dist["location"] = clean_location_name(dist["location"])
    dist = dist.drop_duplicates("location")
    return dist


# ------------------------------------------------------------
# Step 2 and 3: clean one dataframe and add new features
# This function is also used later for predicting on new data,
# so it should NOT use price or any statistics from the data.
# ------------------------------------------------------------
def clean_data(df):
    df = df.copy()

    # total_sqft -> number
    df["sqft"] = df["total_sqft"].apply(convert_sqft)

    # "2 BHK" / "4 Bedroom" -> 2 / 4
    df["bhk"] = df["size"].str.split(" ").str[0].astype(float)

    # availability has ~80 values like "18-Dec", "Ready To Move"
    # we only keep whether the house is ready or not
    df["ready_to_move"] = np.where(df["availability"] == "Ready To Move", 1, 0)

    # society is 42% missing and has 2000+ names, so we only keep
    # a flag whether the house belongs to a society/apartment complex
    df["has_society"] = np.where(df["society"].isnull(), 0, 1)

    # area_type has double spaces like "Plot  Area"
    df["area_type"] = df["area_type"].str.replace(r"\s+", " ", regex=True).str.strip()

    # clean location name
    df["location"] = clean_location_name(df["location"])
    df["location"] = df["location"].replace("", "other")

    # add distance from city centre (missing if location not in the file)
    dist = load_distance_data()
    df = df.merge(dist, on="location", how="left")

    # new features
    # sqft per bedroom tells if rooms are big or small
    df["sqft_per_bhk"] = df["sqft"] / df["bhk"]
    # price grows with sqft but not in a straight line, log helps linear models
    df["log_sqft"] = np.log(df["sqft"])

    # drop columns we don't need anymore
    # ID -> just a row number, no meaning
    # size, total_sqft, availability, society -> replaced by new columns above
    # sqft -> replaced by log_sqft (keeping both is redundant)
    df = df.drop(columns=["ID", "size", "total_sqft", "availability", "society", "sqft"],
                 errors="ignore")
    return df


# ------------------------------------------------------------
# Step 4: remove wrong rows
# These are simple rules for each row (no statistics), so it is safe
# to apply them before the split.
# ------------------------------------------------------------
def remove_wrong_rows(df):
    print("\nRows before removing wrong rows:", len(df))

    # bhk missing (size was empty) -> we can't know the house size
    df = df[df["bhk"].notnull()]

    # sqft could not be converted
    df = df[df["sqft_per_bhk"].notnull()]

    # less than 300 sqft per bedroom is not realistic
    df = df[df["sqft_per_bhk"] >= 300]

    # more than 3000 sqft per bedroom are mostly land listings in acres
    # (e.g. 1 bedroom with 87120 sqft), not normal houses
    df = df[df["sqft_per_bhk"] <= 3000]

    # more than (bedrooms + 2) bathrooms is not realistic
    df = df[~(df["bath"] > df["bhk"] + 2)]

    print("Rows after removing wrong rows:", len(df))
    return df


# ------------------------------------------------------------
# Step 6: remove price outliers (train data only)
# ------------------------------------------------------------
def get_price_per_sqft(X, y):
    # price per sqft in rupees (price is in lakhs)
    sqft = np.exp(X["log_sqft"])
    return y * 100000 / sqft


def remove_price_outliers(X_train, X_test, y_train, y_test):
    # limits are calculated ONLY from training data
    pps_train = get_price_per_sqft(X_train, y_train)
    lower = pps_train.quantile(0.01)
    upper = pps_train.quantile(0.99)
    print("\nPrice per sqft limits from train data: {:.0f} to {:.0f}".format(lower, upper))

    # same limits are used for train and test, so both are cleaned with the same rule
    # (we don't calculate new limits from test -> no leakage)
    # Without this, a few extreme test rows (like Rs 100 per sqft or Rs 50,000 per sqft)
    # take most of the test error and the comparison is not fair.
    keep_train = (pps_train >= lower) & (pps_train <= upper)
    pps_test = get_price_per_sqft(X_test, y_test)
    keep_test = (pps_test >= lower) & (pps_test <= upper)

    print("Removed", (~keep_train).sum(), "outlier rows from train")
    print("Removed", (~keep_test).sum(), "outlier rows from test (using train limits)")

    return X_train[keep_train], X_test[keep_test], y_train[keep_train], y_test[keep_test]


# ------------------------------------------------------------
# Step 7: preprocessor
# We create the steps here but they are fitted on train data only
# (inside model_training.py the preprocessor is joined with each model
# in a Pipeline, so it is always fitted only on training data, even in
# cross validation).
# ------------------------------------------------------------
def build_preprocessor():
    # numbers: fill missing with median, then scale
    # scaling is needed for Linear/Ridge/Lasso/ElasticNet because
    # they are affected by the size of the numbers. Trees don't need it
    # but it doesn't harm them either.
    numeric_steps = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    # text: fill missing with "other", then one hot encoding
    # min_frequency=10 -> locations with less than 10 houses in TRAIN
    #                     are put together in one group "infrequent"
    # handle_unknown   -> a new location which was not in train is also
    #                     treated as "infrequent" instead of giving an error
    # drop="first"     -> removes one column from each category to avoid the
    #                     "dummy variable trap" (all one-hot columns add up to 1,
    #                     which confuses linear regression coefficients).
    #                     The dropped one becomes the baseline.
    category_steps = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="other")),
        ("encoder", OneHotEncoder(min_frequency=10,
                                  handle_unknown="infrequent_if_exist",
                                  drop="first",
                                  sparse_output=False)),
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_steps, NUMERIC_COLS),
        ("cat", category_steps, CATEGORY_COLS),
    ])
    return preprocessor


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------
def main():
    print("========== STEP 1: LOAD DATA ==========")
    train = pd.read_csv("data/train.csv")
    print("Train shape:", train.shape)

    print("\n========== STEP 2 & 3: CLEAN DATA AND ADD FEATURES ==========")
    data = clean_data(train)
    print(data.head())
    print("\nMissing values after cleaning:")
    print(data.isnull().sum()[data.isnull().sum() > 0])

    print("\n========== STEP 4: REMOVE WRONG ROWS AND DUPLICATES ==========")
    data = remove_wrong_rows(data)
    before = len(data)
    data = data.drop_duplicates()
    print("Duplicates removed:", before - len(data))
    # duplicates are removed BEFORE splitting, otherwise the same house
    # can be in both train and test, and the model will "remember" it

    print("\n========== STEP 5: TRAIN TEST SPLIT ==========")
    X = data[NUMERIC_COLS + CATEGORY_COLS]
    y = data[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    print("X_train:", X_train.shape, "| X_test:", X_test.shape)

    print("\n========== STEP 6: REMOVE PRICE OUTLIERS (LIMITS FROM TRAIN) ==========")
    X_train, X_test, y_train, y_test = remove_price_outliers(X_train, X_test, y_train, y_test)
    print("X_train:", X_train.shape, "| X_test:", X_test.shape)

    print("\n========== STEP 7: PREPROCESSOR ==========")
    preprocessor = build_preprocessor()
    # fitting here only to show what it does, model_training.py fits it again with each model
    X_train_ready = preprocessor.fit_transform(X_train)
    X_test_ready = preprocessor.transform(X_test)
    feature_names = preprocessor.get_feature_names_out()
    print("Number of features after encoding:", len(feature_names))
    print("First 15 features:", list(feature_names[:15]))

    loc_encoder = preprocessor.named_transformers_["cat"].named_steps["encoder"]
    print("Locations kept as separate columns:", len(loc_encoder.categories_[1]) - len(loc_encoder.infrequent_categories_[1]))
    print("Locations grouped as infrequent:", len(loc_encoder.infrequent_categories_[1]))

    # medians learned from train (used to fill missing values)
    medians = preprocessor.named_transformers_["num"].named_steps["imputer"].statistics_
    print("\nMedians learned from train data:")
    for col, val in zip(NUMERIC_COLS, medians):
        print("  ", col, "=", round(val, 2))

    print("\nCheck: mean of scaled train features (should be ~0):",
          round(X_train_ready[:, :len(NUMERIC_COLS)].mean(), 4))
    print("Check: mean of scaled test features (close to 0 but not exactly):",
          round(X_test_ready[:, :len(NUMERIC_COLS)].mean(), 4))

    print("\n========== TARGET ==========")
    print("Price skew:", round(y_train.skew(), 2), "| log price skew:", round(np.log1p(y_train).skew(), 2))
    print("In model_training.py the models will learn log(price) and we convert back with exp")

    print("\n========== STEP 8: SAVE FILES ==========")
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    X_train.to_csv(OUTPUT_FOLDER + "/X_train.csv", index=False)
    X_test.to_csv(OUTPUT_FOLDER + "/X_test.csv", index=False)
    y_train.to_csv(OUTPUT_FOLDER + "/y_train.csv", index=False)
    y_test.to_csv(OUTPUT_FOLDER + "/y_test.csv", index=False)
    print("Saved X_train, X_test, y_train, y_test in", OUTPUT_FOLDER)
    print("\nFeature engineering done.")


if __name__ == "__main__":
    main()
