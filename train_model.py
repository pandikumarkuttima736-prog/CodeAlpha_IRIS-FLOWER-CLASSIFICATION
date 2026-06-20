import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
import joblib
import os

# Create models folder automatically
os.makedirs("models", exist_ok=True)

# Load dataset
df = pd.read_csv("dataset/iris.csv")

# Features (Input)
X = df.drop(["Id", "Species"], axis=1)

# Target (Output)
y = df["Species"]

# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Create KNN model
model = KNeighborsClassifier()

# Train model
model.fit(X_train, y_train)

# Predict on test data
y_pred = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

# Save model
joblib.dump(model, "models/iris_model.pkl")

print("Model Saved Successfully!")
print("Accuracy:", accuracy)