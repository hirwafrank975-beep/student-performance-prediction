
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Load student dataset
data = pd.read_csv("data/student_data.csv")

# Select input features and target
X = data[["study_hours", "attendance", "previous_score"]]
y = data["final_result"]

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train machine learning model
model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)

# Make predictions
predictions = model.predict(X_test)

# Evaluate model
accuracy = accuracy_score(y_test, predictions)

print("STUDENT PERFORMANCE PREDICTION")
print("--------------------------------")
print("Model Accuracy:", accuracy)

# Predict a new student's result
new_student = pd.DataFrame([{
    "study_hours": 5,
    "attendance": 80,
    "previous_score": 65
}])

result = model.predict(new_student)
print("Predicted Result:", result[0])
