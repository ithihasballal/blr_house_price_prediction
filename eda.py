# eda.py
# Exploratory Data Analysis for Bangalore House Price Prediction
# In this file we only look at the data and try to understand it.
# We are NOT cleaning or changing the data here, that will be done in feature_engineering.py

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

import warnings
warnings.filterwarnings("ignore")

# folder to save all the plots
PLOT_FOLDER = "outputs/eda_plots"
os.makedirs(PLOT_FOLDER, exist_ok=True)

sns.set_style("whitegrid")


def save_plot(file_name):
    # saves the current plot into the plots folder
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_FOLDER, file_name))
    plt.close()
    print("Plot saved:", file_name)


# ------------------------------------------------------------
# 1. Load the data
# ------------------------------------------------------------
def load_data():
    train = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")
    rent = pd.read_csv("data/avg_rent.csv")
    dist = pd.read_csv("data/dist_from_city_centre.csv")
    return train, test, rent, dist


# ------------------------------------------------------------
# 2. Basic info about the data
# ------------------------------------------------------------
def basic_info(train, test, rent):
    print("\n========== BASIC INFO ==========")
    print("Train shape:", train.shape)
    print("Test shape:", test.shape)
    print("Rent shape:", rent.shape)

    print("\nColumns in train:")
    print(train.columns.tolist())

    print("\nData types:")
    print(train.dtypes)

    print("\nFirst 5 rows:")
    print(train.head())

    # test data does not have price column
    print("\nColumns missing in test:", set(train.columns) - set(test.columns))
    print("Test data has no price, so we will split train.csv for checking model accuracy")

    # total_sqft should be a number but it is coming as text
    # lets see which values are not numbers
    sqft_numbers = pd.to_numeric(train["total_sqft"], errors="coerce")
    wrong_values = train[sqft_numbers.isna()]["total_sqft"]
    print("\ntotal_sqft values which are not numbers:", len(wrong_values))
    print(wrong_values.head(10).tolist())


# ------------------------------------------------------------
# 3. Convert some columns to numbers (only for doing EDA)
# ------------------------------------------------------------
def convert_sqft(value):
    # some values are like "2100 - 2850", so we take the average
    # some values have units like "34.46Sq. Meter", we convert them to sqft
    value = str(value)

    if " - " in value:
        parts = value.split(" - ")
        return (float(parts[0]) + float(parts[1])) / 2

    try:
        return float(value)
    except:
        pass

    # unit conversions to sqft
    if "Sq. Meter" in value:
        return float(value.replace("Sq. Meter", "")) * 10.7639
    if "Sq. Yards" in value:
        return float(value.replace("Sq. Yards", "")) * 9
    if "Acres" in value:
        return float(value.replace("Acres", "")) * 43560
    if "Cents" in value:
        return float(value.replace("Cents", "")) * 435.6
    if "Guntha" in value:
        return float(value.replace("Guntha", "")) * 1089
    if "Grounds" in value:
        return float(value.replace("Grounds", "")) * 2400
    if "Perch" in value:
        return float(value.replace("Perch", "")) * 272.25

    return np.nan


def add_extra_columns(df):
    df = df.copy()

    # total_sqft as number
    df["sqft"] = df["total_sqft"].apply(convert_sqft)

    # "2 BHK" -> 2, "4 Bedroom" -> 4
    df["bhk"] = df["size"].str.split(" ").str[0].astype(float)

    # 1 if ready to move, else 0
    df["ready_to_move"] = np.where(df["availability"] == "Ready To Move", 1, 0)

    # price is in lakhs, so multiply by 100000 to get rupees
    if "price" in df.columns:
        df["price_per_sqft"] = df["price"] * 100000 / df["sqft"]

    return df


# ------------------------------------------------------------
# 4. Missing values and duplicates
# ------------------------------------------------------------
def check_missing_values(train, test):
    print("\n========== MISSING VALUES ==========")

    print("\nTrain missing values:")
    missing = train.isnull().sum()
    missing_percent = (missing / len(train)) * 100
    missing_df = pd.DataFrame({"count": missing, "percent": missing_percent.round(2)})
    print(missing_df[missing_df["count"] > 0])

    print("\nTest missing values:")
    print(test.isnull().sum()[test.isnull().sum() > 0])

    # plot
    missing_percent = missing_percent[missing_percent > 0].sort_values(ascending=False)
    plt.figure(figsize=(7, 4))
    sns.barplot(x=missing_percent.values, y=missing_percent.index)
    plt.title("Missing values in train (%)")
    plt.xlabel("Percent missing")
    save_plot("01_missing_values.png")

    print("\n========== DUPLICATES ==========")
    print("Duplicate rows:", train.duplicated().sum())
    # ID is different for every row, so remove it and check again
    print("Duplicate rows without ID column:", train.drop("ID", axis=1).duplicated().sum())


# ------------------------------------------------------------
# 5. Statistics
# ------------------------------------------------------------
def check_statistics(df):
    print("\n========== STATISTICS ==========")
    num_cols = ["sqft", "bhk", "bath", "balcony", "price", "price_per_sqft"]
    print(df[num_cols].describe().round(2))

    print("\nSkewness:")
    print(df[num_cols].skew().round(2))

    print("\nUnique values in text columns:")
    for col in ["area_type", "availability", "location", "size", "society"]:
        print(col, ":", df[col].nunique())

    print("\narea_type counts:")
    print(df["area_type"].value_counts())

    print("\nPrice mean:", round(df["price"].mean(), 2), "| Price median:", df["price"].median())
    print("Mean is much higher than median, so price is right skewed")


# ------------------------------------------------------------
# 6. Outliers
# ------------------------------------------------------------
def check_outliers(df):
    print("\n========== OUTLIERS ==========")

    # IQR method
    for col in ["sqft", "bath", "bhk", "price", "price_per_sqft"]:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        count = df[(df[col] < lower) | (df[col] > upper)].shape[0]
        print(col, "-> outliers:", count)

    # some common sense checks
    # normally 1 bedroom needs at least around 300 sqft
    small_rooms = df[df["sqft"] / df["bhk"] < 300]
    print("\nHouses with less than 300 sqft per bedroom:", len(small_rooms))

    # bathrooms should not be much more than bedrooms
    extra_bath = df[df["bath"] > df["bhk"] + 2]
    print("Houses where bathrooms > bedrooms + 2:", len(extra_bath))

    print("Max bhk:", df["bhk"].max(), "| Max bath:", df["bath"].max())

    # boxplots (log scale because values are very spread out)
    fig, axes = plt.subplots(1, 4, figsize=(15, 4))
    cols = ["sqft", "bath", "price", "price_per_sqft"]
    for i in range(len(cols)):
        sns.boxplot(y=df[cols[i]], ax=axes[i])
        axes[i].set_yscale("log")
        axes[i].set_title(cols[i])
    save_plot("02_outliers_boxplot.png")


# ------------------------------------------------------------
# 7. Distributions
# ------------------------------------------------------------
def check_distributions(df):
    print("\n========== DISTRIBUTIONS ==========")

    # price vs log price
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    sns.histplot(df["price"], bins=80, ax=axes[0])
    axes[0].set_title("Price")
    sns.histplot(np.log1p(df["price"]), bins=80, ax=axes[1])
    axes[1].set_title("Log of Price")
    save_plot("03_price_distribution.png")

    print("Skew of price:", round(df["price"].skew(), 2))
    print("Skew of log price:", round(np.log1p(df["price"]).skew(), 2))
    print("Log makes the price more normal, we can use this in model training")

    # numeric columns (removing top 1% so we can see the shape)
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    cols = ["sqft", "bhk", "bath", "balcony"]
    for i in range(len(cols)):
        data = df[cols[i]].dropna()
        data = data[data <= data.quantile(0.99)]
        sns.histplot(data, bins=30, ax=axes[i])
        axes[i].set_title(cols[i])
    save_plot("04_numeric_distributions.png")

    # text columns
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    sns.countplot(y=df["area_type"], ax=axes[0])
    axes[0].set_title("area_type")

    top_size = df["size"].value_counts().head(10)
    sns.barplot(x=top_size.values, y=top_size.index, ax=axes[1])
    axes[1].set_title("Top 10 size")

    top_location = df["location"].value_counts().head(15)
    sns.barplot(x=top_location.values, y=top_location.index, ax=axes[2])
    axes[2].set_title("Top 15 locations")
    save_plot("05_category_distributions.png")

    location_counts = df["location"].value_counts()
    print("\nTotal locations:", len(location_counts))
    print("Locations with 10 or less houses:", (location_counts <= 10).sum())

    # BHK and Bedroom both mean same thing
    print("\nBHK vs Bedroom by area_type:")
    df["size_word"] = df["size"].str.split(" ").str[1]
    print(pd.crosstab(df["area_type"], df["size_word"]))
    print("Plot Area uses 'Bedroom', apartments use 'BHK'")


# ------------------------------------------------------------
# 8. Correlation
# ------------------------------------------------------------
def check_correlation(df):
    print("\n========== CORRELATION ==========")
    cols = ["sqft", "bhk", "bath", "balcony", "ready_to_move", "price"]

    pearson = df[cols].corr()
    spearman = df[cols].corr(method="spearman")

    print("Correlation with price:")
    result = pd.DataFrame({"pearson": pearson["price"], "spearman": spearman["price"]})
    print(result.round(3))

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.heatmap(pearson, annot=True, fmt=".2f", cmap="coolwarm", ax=axes[0])
    axes[0].set_title("Pearson Correlation")
    sns.heatmap(spearman, annot=True, fmt=".2f", cmap="coolwarm", ax=axes[1])
    axes[1].set_title("Spearman Correlation")
    save_plot("06_correlation.png")

    print("\nbhk and bath correlation:", round(spearman.loc["bhk", "bath"], 2))
    print("sqft pearson is low because of outliers, spearman is high")


# ------------------------------------------------------------
# 9. Features vs Price
# ------------------------------------------------------------
def features_vs_price(df):
    print("\n========== FEATURES VS PRICE ==========")

    # remove top 1% so plots are readable
    data = df[(df["sqft"] < df["sqft"].quantile(0.99)) & (df["price"] < df["price"].quantile(0.99))]

    plt.figure(figsize=(9, 6))
    sns.scatterplot(data=data, x="sqft", y="price", hue="area_type", alpha=0.4, s=15)
    plt.title("Sqft vs Price")
    save_plot("07_sqft_vs_price.png")

    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    sns.boxplot(data=data[data["bhk"] <= 6], x="bhk", y="price", ax=axes[0])
    axes[0].set_title("Price by BHK")
    sns.boxplot(data=data, x="area_type", y="price", ax=axes[1])
    axes[1].set_title("Price by area_type")
    axes[1].tick_params(axis="x", rotation=15)
    sns.boxplot(data=data, x="ready_to_move", y="price", ax=axes[2])
    axes[2].set_title("Price by ready_to_move (0 = No, 1 = Yes)")
    save_plot("08_price_by_category.png")

    print("Median price by area_type:")
    print(df.groupby("area_type")["price"].median())

    print("\nMedian price by bhk:")
    print(df[df["bhk"] <= 6].groupby("bhk")["price"].median())

    print("\nMedian price by ready_to_move:")
    print(df.groupby("ready_to_move")["price"].median())

    # location vs price per sqft (only locations with at least 30 houses)
    loc = df.groupby("location").agg(count=("price", "count"), median_pps=("price_per_sqft", "median"))
    loc = loc[loc["count"] >= 30].sort_values("median_pps")

    cheap_and_costly = pd.concat([loc.head(10), loc.tail(10)])
    plt.figure(figsize=(9, 7))
    sns.barplot(x=cheap_and_costly["median_pps"], y=cheap_and_costly.index)
    plt.title("10 cheapest and 10 costliest locations (price per sqft)")
    save_plot("09_location_price_per_sqft.png")

    print("\nCheapest location:", loc.index[0], "-", round(loc["median_pps"].iloc[0]), "Rs/sqft")
    print("Costliest location:", loc.index[-1], "-", round(loc["median_pps"].iloc[-1]), "Rs/sqft")
    print("Location makes a big difference in price")


# ------------------------------------------------------------
# 10. Rent data
# ------------------------------------------------------------
def check_rent_data(train, test, rent):
    print("\n========== RENT DATA ==========")
    print(rent["avg_2bhk_rent"].describe())

    print("\nVery low and very high rents (looks wrong):")
    print(rent.sort_values("avg_2bhk_rent").head(4))
    print(rent.sort_values("avg_2bhk_rent").tail(4))

    matched = train["location"].isin(rent["location"])
    print("\nTrain rows which have rent info:", round(matched.mean() * 100, 1), "%")

    merged = train.merge(rent, on="location", how="inner")
    merged = merged[merged["avg_2bhk_rent"] < 100000]   # remove the 8 lakh rent value
    corr = merged["avg_2bhk_rent"].corr(merged["price_per_sqft"], method="spearman")
    print("Correlation between rent and price per sqft:", round(corr, 2))

    plt.figure(figsize=(7, 5))
    sns.scatterplot(data=merged, x="avg_2bhk_rent", y="price_per_sqft", alpha=0.3)
    plt.ylim(0, merged["price_per_sqft"].quantile(0.99))
    plt.title("Rent vs Price per sqft")
    save_plot("10_rent_vs_price.png")

    new_locations = ~test["location"].isin(train["location"])
    print("\nTest rows with locations not present in train:", new_locations.sum())


# ------------------------------------------------------------
# 11. Distance from city centre data
# ------------------------------------------------------------
def clean_location_name(col):
    # some names have extra spaces or a comma at the end
    # e.g. "Sarjapur  Road" and "Sarjapur Road, " -> "sarjapur road"
    col = col.fillna("").str.strip().str.strip(",").str.strip()
    col = col.str.replace(r"\s+", " ", regex=True)
    return col.str.lower()


def check_distance_data(train, test, dist):
    print("\n========== DISTANCE FROM CITY CENTRE ==========")
    print("Shape:", dist.shape)
    print("Missing values:", dist.isnull().sum().sum())
    print(dist["dist_from_city"].describe())

    # find location names with extra spaces or commas
    messy = dist[dist["location"] != dist["location"].str.strip().str.strip(",").str.strip()]
    messy = pd.concat([messy, dist[dist["location"].str.contains("  ")]])
    print("\nLocation names with extra spaces or commas:")
    print(messy["location"].tolist())

    dist = dist.copy()
    dist["loc_key"] = clean_location_name(dist["location"])
    print("Duplicate names after cleaning:", dist["loc_key"].duplicated().sum())
    dist = dist.drop_duplicates("loc_key")

    train = train.copy()
    test = test.copy()
    train["loc_key"] = clean_location_name(train["location"])
    test["loc_key"] = clean_location_name(test["location"])

    print("\nTrain rows which have distance:", round(train["loc_key"].isin(dist["loc_key"]).mean() * 100, 1), "%")
    print("Test rows which have distance:", round(test["loc_key"].isin(dist["loc_key"]).mean() * 100, 1), "%")

    merged = train.merge(dist[["loc_key", "dist_from_city"]], on="loc_key", how="inner")
    corr_pps = merged["dist_from_city"].corr(merged["price_per_sqft"], method="spearman")
    corr_price = merged["dist_from_city"].corr(merged["price"], method="spearman")
    print("Correlation of distance with price per sqft:", round(corr_pps, 2))
    print("Correlation of distance with price:", round(corr_price, 2))
    print("Negative means: farther from city centre -> cheaper per sqft")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.histplot(dist["dist_from_city"], bins=30, ax=axes[0])
    axes[0].set_title("Distance from city centre (km)")
    sns.scatterplot(data=merged, x="dist_from_city", y="price_per_sqft", alpha=0.3, ax=axes[1])
    axes[1].set_ylim(0, merged["price_per_sqft"].quantile(0.99))
    axes[1].set_title("Distance vs Price per sqft")
    save_plot("11_distance_vs_price.png")

    # average price per sqft for distance groups
    merged["dist_group"] = pd.cut(merged["dist_from_city"], bins=[0, 5, 10, 15, 20, 30, 50])
    print("\nMedian price per sqft by distance (km):")
    print(merged.groupby("dist_group")["price_per_sqft"].median().round(0))


# ------------------------------------------------------------
# 12. Summary
# ------------------------------------------------------------
def print_summary():
    print("\n========== SUMMARY ==========")
    print("1. test.csv has no price, so we split train.csv into train and test")
    print("2. total_sqft has ranges and units, need to convert to number")
    print("3. size has 'BHK' and 'Bedroom', take only the number")
    print("4. price is right skewed, we can use log(price) for training")
    print("5. Outliers: sqft per bhk < 300, bath > bhk + 2, very high price per sqft")
    print("6. location has around 1200 values, group the rare ones as 'other'")
    print("7. location affects price a lot")
    print("8. sqft, bath and bhk are most related to price, bhk and bath are similar")
    print("9. Plot Area houses are costlier than apartments")
    print("10. society is ~42% missing, we can drop it")
    print("11. availability can be changed to ready_to_move (1 or 0)")
    print("12. 345 duplicate rows, remove them before splitting")
    print("13. rent data covers only ~34% rows and has some wrong values, low priority")
    print("14. distance data covers ~90% rows and is related to price (farther = cheaper)")
    print("    -> good new feature. Need to clean location names before joining,")
    print("       and fill missing distances (e.g. with median) using train data only")


# ------------------------------------------------------------
# main
# ------------------------------------------------------------
if __name__ == "__main__":
    train, test, rent, dist = load_data()

    basic_info(train, test, rent)

    train_eda = add_extra_columns(train)

    check_missing_values(train, test)
    check_statistics(train_eda)
    check_outliers(train_eda)
    check_distributions(train_eda)
    check_correlation(train_eda)
    features_vs_price(train_eda)
    check_rent_data(train_eda, test, rent)
    check_distance_data(train_eda, test, dist)
    print_summary()

    print("\nEDA done. Check the plots in", PLOT_FOLDER)
