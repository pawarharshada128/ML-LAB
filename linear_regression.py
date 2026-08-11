import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Load dataset (first 100 rows)
data = pd.read_csv("sales_data.csv").head(100)

# Display dataset
print(data.head())
print(data.info())
print(data.describe())

# Independent variable (X)
X = data[["Sales_Amount"]]

# Dependent variable (y)
y = data["Discount"]

# Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Create Linear Regression model
model = LinearRegression()

# Train the model
model.fit(X_train, y_train)

# Predict values
y_pred = model.predict(X_test)

# Compare Actual vs Predicted
result = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": y_pred
})

print(result)

# Model parameters
print("\nSlope (Coefficient):", model.coef_[0])
print("Intercept:", model.intercept_)

# Evaluation Metrics
print("\nMean Absolute Error (MAE):", mean_absolute_error(y_test, y_pred))
print("Mean Squared Error (MSE):", mean_squared_error(y_test, y_pred))
print("Root Mean Squared Error (RMSE):", np.sqrt(mean_squared_error(y_test, y_pred)))
print("R2 Score:", r2_score(y_test, y_pred))

# Scatter Plot
plt.scatter(X_test, y_test, color="blue", label="Actual Data")

# Regression Line
plt.plot(X_test, y_pred, color="red", linewidth=2, label="Regression Line")

plt.xlabel("Sales Amount")
plt.ylabel("Discount")
plt.title("Linear Regression")
plt.legend()

plt.show()