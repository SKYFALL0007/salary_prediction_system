import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error
import joblib
import os

# Load dataset
df = pd.read_csv("data/salary_data.csv")
print("✅ Dataset loaded successfully.")
print(df.head())

# Features and labels
X = df[["YearsExperience"]]
y = df["Salary"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
print(f"R² Score: {r2_score(y_test, y_pred):.2f}")
print(f"Mean Absolute Error: {mean_absolute_error(y_test, y_pred):.2f}")

# Save model
os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/salary_model.pkl")
print("💾 Model saved successfully as salary_model.pkl")
