import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_squared_error, r2_score

data = pd.read_csv("/Users/mac/Downloads/МІндМ/Lab2_data_4.csv")

print("Перші рядки файлу:")
print(data.head())

X = data.iloc[:, 0].values.reshape(-1, 1)
y = data.iloc[:, 1].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

degrees = [1, 2, 3, 6, 12]
results = []

plt.figure(figsize=(12, 8))

for degree in degrees:
    poly = PolynomialFeatures(degree=degree)
    X_train_poly = poly.fit_transform(X_train)
    X_test_poly = poly.transform(X_test)

    model = LinearRegression()
    model.fit(X_train_poly, y_train)

    y_train_pred = model.predict(X_train_poly)
    y_test_pred = model.predict(X_test_poly)

    train_mse = mean_squared_error(y_train, y_train_pred)
    test_mse = mean_squared_error(y_test, y_test_pred)
    train_r2 = r2_score(y_train, y_train_pred)
    test_r2 = r2_score(y_test, y_test_pred)

    results.append([degree, train_mse, test_mse, train_r2, test_r2])

    X_range = np.linspace(min(X), max(X), 200).reshape(-1, 1)
    X_range_poly = poly.transform(X_range)
    y_range_pred = model.predict(X_range_poly)

    plt.plot(X_range, y_range_pred, label=f"degree {degree}")

plt.scatter(X, y, color='black', s=20, label="Data")
plt.title("Polynomial Regression (Different Degrees)")
plt.xlabel("X")
plt.ylabel("Y")
plt.legend()
plt.grid(True)
plt.show()

results_df = pd.DataFrame(results, columns=["Degree", "Train MSE", "Test MSE", "Train R²", "Test R²"])
print("\nПорівняння моделей:")
print(results_df)

best_degree = results_df.loc[results_df["Test MSE"].idxmin(), "Degree"]
print(f"\n Оптимальний ступінь полінома: {best_degree}")
