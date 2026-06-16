import pandas as pd
import numpy as np

df = pd.read_csv("D:\Arena\Week 10\Customer-Churn-Prediction\customer_churn.csv")

print("Dataset Shape:", df.shape)
print(df.head())
print(df.info())

from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()

df["PaperlessBilling_LE"] = le.fit_transform(df["PaperlessBilling"])

from sklearn.preprocessing import OrdinalEncoder

oe = OrdinalEncoder()

df["Contract_OE"] = oe.fit_transform(df[["Contract"]])

df = pd.get_dummies(
    df,
    columns=["PaymentMethod"],
    drop_first=True
)

from sklearn.preprocessing import MinMaxScaler

minmax = MinMaxScaler()

df["Tenure_MinMax"] = minmax.fit_transform(
    df[["Tenure"]]
)

from sklearn.preprocessing import StandardScaler

std = StandardScaler()

df["MonthlyCharges_Std"] = std.fit_transform(
    df[["MonthlyCharges"]]
)

Q1 = df["MonthlyCharges"].quantile(0.25)
Q3 = df["MonthlyCharges"].quantile(0.75)

IQR = Q3 - Q1

lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR

outliers = df[
    (df["MonthlyCharges"] < lower) |
    (df["MonthlyCharges"] > upper)
]

print("IQR Outliers:", len(outliers))

from scipy.stats import zscore

z = zscore(df["MonthlyCharges"])

outliers_z = df[abs(z) > 3]

print("Z-score Outliers:", len(outliers_z))

df["AvgMonthlyValue"] = (
    df["TotalCharges"] /
    (df["Tenure"] + 1)
)

df["ChargePerTenure"] = (
    df["MonthlyCharges"] /
    (df["Tenure"] + 1)
)

df["IsLongTerm"] = (
    df["Tenure"] > 24
).astype(int)

df["PaperlessSenior"] = (
    (df["PaperlessBilling"] == "Yes") &
    (df["SeniorCitizen"] == 1)
).astype(int)

df["ContractValueScore"] = (
    df["Tenure"] *
    df["MonthlyCharges"]
)

corr = df.corr(numeric_only=True)

print(
    corr["Churn"]
    .sort_values(ascending=False)
)

from sklearn.ensemble import RandomForestClassifier

X = df.drop(
    columns=["CustomerID", "Churn"]
)

X = pd.get_dummies(X)

y = df["Churn"]

rf = RandomForestClassifier(
    random_state=42
)

rf.fit(X, y)

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": rf.feature_importances_
})

print(
    importance.sort_values(
        by="Importance",
        ascending=False
    ).head(10)
)

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import OneHotEncoder

X = df.drop(
    columns=["CustomerID", "Churn"]
)

y = df["Churn"]

cat_cols = X.select_dtypes(
    include=["object", "string"]
).columns

num_cols = X.select_dtypes(
    exclude="object"
).columns

preprocessor = ColumnTransformer([
    (
        "num",
        Pipeline([
            ("imputer",
             SimpleImputer(
                 strategy="median"
             )),
            ("scaler",
             StandardScaler())
        ]),
        num_cols
    ),
    (
        "cat",
        Pipeline([
            ("imputer",
             SimpleImputer(
                 strategy="most_frequent"
             )),
            ("onehot",
             OneHotEncoder(
                 handle_unknown="ignore"
             ))
        ]),
        cat_cols
    )
])

model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier",
     RandomForestClassifier(
         random_state=42
     ))
])

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model.fit(X_train, y_train)

print("Pipeline executed successfully!")

from sklearn.metrics import accuracy_score, classification_report

predictions = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, predictions))
print(classification_report(y_test, predictions))