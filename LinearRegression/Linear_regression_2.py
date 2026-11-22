import matplotlib.pyplot as plt
from math import sqrt

w = 0
b = 0
eta = 0.03
w_history = []
b_history = []
MSE_train_history = []
MAE_train_history = []

x_values = [1, 2, 3, 4, 5]
y_values = [27, 35, 46, 50, 62]

n_train = len(x_values)
for i in range(1, 401):
    MSE_train = 0
    MAE_train = 0
    sum_w = 0
    sum_b = 0

    for x, y in zip(x_values, y_values):
        y_hat = w * x + b
        error = y_hat - y
        MSE_train += error ** 2
        MAE_train += abs(error)
        sum_w += error * x
        sum_b += error
    w_history.append(w)
    b_history.append(b)
    grad = (sum_w * 2 / n_train, sum_b * 2 / n_train)
    w, b = w - eta * grad[0], b - eta * grad[1]
    MSE_train /= n_train
    MAE_train /= n_train
    MAE_train_history.append(MAE_train)
    MSE_train_history.append(MSE_train)

MSE_train = 0
MAE_train = 0

for x, y in zip(x_values, y_values):
    y_hat_train = w * x + b
    error = y_hat_train - y
    MSE_train += error ** 2
    MAE_train += abs(error)
MSE_train /= n_train
MAE_train /= n_train

x_test = [1.5, 2.5, 3.5, 4.5]
y_test = [32, 41, 46, 59]
n_test = len(x_test)
MSE_test = 0
MAE_test = 0

for x, y in zip(x_test, y_test):
    y_hat_test = w * x + b
    error = y_hat_test - y
    MAE_test += abs(error)
    MSE_test += error ** 2
MSE_test /= n_test
MAE_test /= n_test
RMSE_train = sqrt(MSE_train)
RMSE_test = sqrt(MSE_test)

print(f'MSE_test: {MSE_test:.3f}\nMSE_train: {MSE_train:.3f}\nMAE_test: {MAE_test:.3f}\nMAE_train: {MAE_train:.3f}\nRMSE_test: {RMSE_test:.3f}\nRMSE_train: {RMSE_train:.3f}')

plt.plot(range(2, len(MSE_train_history)), MSE_train_history[2:], color='red', linewidth=3)
plt.title('Обучение модели')
plt.xlabel('i')
plt.ylabel('MSE')
plt.grid(True)

y_pred = [w * x + b for x in x_values]

plt.figure()
plt.scatter(x_values, y_values, label='Входные данные')
plt.plot(x_values, y_pred, label='Предсказанные данные')
plt.title("Линейная регрессия")
plt.xlabel("x")
plt.ylabel("y")
plt.legend()
plt.grid(True)

plt.figure()
plt.plot(w_history, b_history)
plt.scatter(0, 0, color="yellow", s=80, label='Начало')
plt.scatter(w, b, color="green", s=80, label='Конец')
plt.title('Градиентный спуск')
plt.xlabel("w")
plt.ylabel("b")
plt.legend()
plt.grid(True)

plt.show()

import sys
print(sys.executable)


