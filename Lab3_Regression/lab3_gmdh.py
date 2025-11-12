import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from gmdh import Regressor

data = pd.read_csv("/Users/mac/Downloads/МІндМ/Lab2_data_4.csv")
print("Перші рядки даних:")
print(data.head())

x = data.iloc[:, 0].values.reshape(-1, 1)
y = data.iloc[:, 1].values

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=42)

poly = PolynomialFeatures(degree=3)
x_poly_train = poly.fit_transform(x_train)
x_poly_test = poly.transform(x_test)

poly_model = LinearRegression()
poly_model.fit(x_poly_train, y_train)

y_poly_pred = poly_model.predict(x_poly_test)

print("\nПоліноміальна регресія (ступінь 3):")
print(f"MSE = {mean_squared_error(y_test, y_poly_pred):.4f}")
print(f"R²  = {r2_score(y_test, y_poly_pred):.4f}")

gmdh_model = Regressor(ref_functions=('linear', 'quadratic'), criterion_type='validate')
gmdh_model.fit(x_train, y_train)
y_gmdh_pred = gmdh_model.predict(x_test)

print("\nМГУА модель:")
print(f"MSE = {mean_squared_error(y_test, y_gmdh_pred):.4f}")
print(f"R²  = {r2_score(y_test, y_gmdh_pred):.4f}")

plt.figure(figsize=(10, 6))
plt.scatter(x, y, color='gray', label='Дані')
plt.plot(np.sort(x_train, axis=0), gmdh_model.predict(np.sort(x_train, axis=0)), color='red', label='МГУА модель')
plt.plot(np.sort(x_test, axis=0), poly_model.predict(poly.transform(np.sort(x_test, axis=0))), color='blue', label='Поліноміальна модель (3 ст.)')
plt.title("Порівняння МГУА та поліноміальної регресії")
plt.xlabel("x")
plt.ylabel("y")
plt.legend()
plt.grid(True)
plt.show()

if r2_score(y_test, y_gmdh_pred) > r2_score(y_test, y_poly_pred):
    print("\nВисновок: Модель МГУА показала кращу узагальнюючу здатність.")
else:
    print("\nВисновок: Поліноміальна модель описує дані точніше або рівнозначно МГУА.")
