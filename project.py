import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# Load dataset
data = pd.read_csv("data.csv")

# Split data
X = data[['Hours']]
y = data['Marks']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Create model
model = LinearRegression()

# Train model
model.fit(X_train, y_train)

# Predict on test data
y_pred = model.predict(X_test)

# Accuracy
print("Model Accuracy (R2 Score):", r2_score(y_test, y_pred))

# User input
hours = float(input("Enter study hours: "))
pred = model.predict([[hours]])
print("Predicted Marks:", pred[0])

# Plot graph
plt.scatter(X, y)
plt.plot(X, model.predict(X))
plt.xlabel("Hours Studied")
plt.ylabel("Marks")
plt.title("Hours vs Marks")

# Save graph
plt.savefig("output.png")

# Show graph
plt.show()