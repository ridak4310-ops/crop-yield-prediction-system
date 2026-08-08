from flask import Flask, render_template, request
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ==========================================
# Flask Application
# ==========================================

app = Flask(__name__)


# ==========================================
# Load Dataset
# ==========================================

df = pd.read_csv("yield_df.csv")


# Remove unnecessary column
if "Unnamed: 0" in df.columns:
    df.drop("Unnamed: 0", axis=1, inplace=True)


# ==========================================
# Encode Categorical Columns
# ==========================================

le_area = LabelEncoder()
le_item = LabelEncoder()

df["Area"] = le_area.fit_transform(df["Area"])
df["Item"] = le_item.fit_transform(df["Item"])


# ==========================================
# Features and Target
# ==========================================

X = df[
    [
        "Area",
        "Item",
        "Year",
        "average_rain_fall_mm_per_year",
        "pesticides_tonnes",
        "avg_temp"
    ]
]

y = df["hg/ha_yield"]


# ==========================================
# Train Test Split
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# ==========================================
# Random Forest Model
# ==========================================

model = RandomForestRegressor(
    n_estimators=200,
    random_state=42
)

model.fit(X_train, y_train)


# ==========================================
# Model Evaluation
# ==========================================

y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)


# ==========================================
# Feature Importance
# ==========================================

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)


# ==========================================
# Home Page
# ==========================================

@app.route("/", methods=["GET", "POST"])
def home():

    prediction = None
    error = None

    if request.method == "POST":

        try:

            # Get values from form
            area_name = request.form["area"]
            crop_name = request.form["crop"]

            year = int(request.form["year"])
            rain = float(request.form["rain"])
            pesticides = float(request.form["pesticides"])
            temp = float(request.form["temp"])


            # Convert Area and Crop to encoded values
            area_encoded = le_area.transform([area_name])[0]
            crop_encoded = le_item.transform([crop_name])[0]


            # Create input dataframe
            user_data = pd.DataFrame(
                [[
                    area_encoded,
                    crop_encoded,
                    year,
                    rain,
                    pesticides,
                    temp
                ]],
                columns=X.columns
            )


            # Make prediction
            prediction = model.predict(user_data)[0]


        except Exception as e:

            error = "Please enter valid information."


    return render_template(
        "index.html",
        prediction=prediction,
        error=error,
        areas=sorted(le_area.classes_),
        crops=sorted(le_item.classes_),
        mae=mae,
        rmse=rmse,
        r2=r2,
        importance=importance.to_dict("records")
    )


# ==========================================
# Run Flask
# ==========================================

if __name__ == "__main__":
    app.run(debug=True)