import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report

# Mock dataset (small demo — replace later with real Telco data)
df = pd.DataFrame({
    "gender":["Male","Female","Male","Female","Male","Female"],
    "SeniorCitizen":[0,1,0,0,1,1],
    "Contract":["Month-to-month","Two year","One year","Month-to-month","Two year","One year"],
    "Tenure":[1,24,12,3,30,18],
    "MonthlyCharges":[70,60,80,65,55,75],
    "Churn":[1,0,0,1,0,0]
})

X = df.drop("Churn", axis=1)
y = df["Churn"]

cat_cols = X.select_dtypes(include=["object"]).columns

pre = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)
], remainder="passthrough")

clf = Pipeline([
    ("pre", pre),
    ("lr", LogisticRegression(max_iter=1000))
])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
clf.fit(X_train, y_train)
pred = clf.predict(X_test)

print("✅ Model trained successfully!")
print("Accuracy:", round(accuracy_score(y_test, pred)*100, 2), "%")
print(classification_report(y_test, pred))
