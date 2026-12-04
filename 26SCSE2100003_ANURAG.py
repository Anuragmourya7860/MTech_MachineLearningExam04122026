
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

print("Libraries imported successfully!")

data = {
    'Study Hours': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'Marks': [20, 25, 35, 40, 50, 60, 65, 75, 85, 95]
}

df = pd.DataFrame(data)

print("\nStudent Dataset:")
print(df)

print("\nFirst Five Rows:")
print(df.head())

print("\nDataset Information:")
df.info()

print("\nStatistical Summary:")
print(df.describe())

X = df[['Study Hours']]
y = df['Marks']

print("\nInput Data (Study Hours):")
print(X)

print("\nOutput Data (Marks):")
print(y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTraining Data:", len(X_train))
print("Testing Data:", len(X_test))

model = LinearRegression()

model.fit(X_train, y_train)

print("\nModel trained successfully!")

print("Slope:", model.coef_[0])
print("Intercept:", model.intercept_)

y_pred = model.predict(X_test)

print("\nActual Marks:")
print(y_test.values)

print("\nPredicted Marks:")
print(y_pred)

new_hours = pd.DataFrame({
    'Study Hours': [2, 4, 6, 8, 10]
})

predicted_marks = model.predict(new_hours)

print("\nMarks Prediction:")

for hours, marks in zip(new_hours['Study Hours'], predicted_marks):
    print(hours, "Hours =", round(marks, 2), "Marks")

plt.figure(figsize=(8, 5))

plt.scatter(X, y, color='blue', label='Actual Marks')

plt.plot(X, model.predict(X), color='red', label='Regression Line')

plt.xlabel('Study Hours')
plt.ylabel('Marks Obtained')
plt.title('Student Marks Prediction Using Linear Regression')

plt.legend()
plt.grid(True)
plt.show()

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation Results:")

print("MAE (Mean Absolute Error):", round(mae, 2))
print("MSE (Mean Squared Error):", round(mse, 2))
print("RMSE (Root Mean Squared Error):", round(rmse, 2))
print("R2 Score:", round(r2, 4))

print("\nInterpretation:")

if model.coef_[0] > 0:
    print("There is a positive relationship between study hours and marks.")
    print("As study hours increase, marks generally increase.")

elif model.coef_[0] < 0:
    print("There is a negative relationship between study hours and marks.")
    print("As study hours increase, marks generally decrease.")

else:
    print("There is no linear relationship between study hours and marks.")

print("\nPractical Completed Successfully!")