import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

# 1. Створення синтетичних даних 
np.random.seed(42)  
n = 4
x = np.linspace(0, 20, 100)   
noise = np.random.normal(0, 0.5, size=x.shape)  
y = n * x + np.sin(x / n) + noise

X = x.reshape(-1, 1)

# 2. Поділ даних на train/test 
X_train, X_test, y_train, y_test = train_test_split(
    
    X, y, test_size=0.3, random_state=42
)

# 3. Побудова лінійної регресії 
model = LinearRegression()
model.fit(X_train, y_train)

a = model.coef_[0]  # коефіцієнт нахилу
b = model.intercept_  # точка перетину

print(f"Коефіцієнти моделі: a = {a:.4f}, b = {b:.4f}")

# 4. Оцінка якості моделі 
y_pred = model.predict(X_test)

mse = mean_squared_error(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Середньоквадратична похибка (MSE): {mse:.4f}")
print(f"Середня абсолютна похибка (MAE): {mae:.4f}")
print(f"Коефіцієнт детермінації (R²): {r2:.4f}")

# 5. Графік 
plt.figure(figsize=(8, 6))
plt.scatter(X, y, color="blue", label="Дані")
plt.plot(X, model.predict(X), color="red", linewidth=2, label="Лінійна регресія")
plt.xlabel("x")
plt.ylabel("y")
plt.title("Лінійна регресія")
plt.legend()
plt.grid(True)
plt.show()

# 6. Висновок 
if r2 > 0.9:
    conclusion = "Модель добре апроксимує дані."
elif r2 > 0.7:
    conclusion = "Модель описує дані, але є нелінійності."
else:
    conclusion = "Модель погано підходить для цих даних, потрібна складніша модель."

print("Висновок:", conclusion)
