import matplotlib.pyplot as plt

# Модель на 3 точках

w = 5
b = 10
x_values = [1, 2, 3]
y_values = [30, 40, 50]
eta = 0.1
mse_history = []
w_history = [w]
b_history = [b]

n = len(x_values)
for i in range(1, 400):
    mse = 0
    sum_w = 0
    sum_b = 0
    for x, y in zip(x_values, y_values):
        y_hat = w * x + b
        error = y_hat - y
        mse += error ** 2
        sum_w += x * error
        sum_b += error

    grad_w = 2 * (sum_w) / n
    grad_b = 2 * (sum_b) / n
    mse /= n
    mse_history.append(mse)
    w = w - eta * grad_w
    b = b - eta * grad_b
    w_history.append(w)
    b_history.append(b)
    print(f'i = {i}')
    print(f'{mse:.3f}')
    print(f'{w:.3f}')
    print(f'{b:.3f}')
plt.plot(range(50, len(mse_history)),
    mse_history[50:],
    color="red",
    linewidth=2
)
y_pred_values = [w * x + b for x in x_values]

plt.title('Обучение модели')
plt.xlabel('i')
plt.ylabel('MSE')
plt.grid(True)

plt.figure()
plt.scatter(x_values, y_values, label="Реальные данные")
plt.plot(x_values, y_pred_values, label='Предсказания модели')

plt.title("Линейная регрессия")
plt.xlabel("x")
plt.ylabel("y")
plt.legend()
plt.grid(True)

plt.figure()
plt.plot(w_history, b_history)
plt.scatter(5, 10, color="red", s=80, label='Начало')
plt.scatter(w, b, color="green", s=80, label='Конец')
plt.title('Градиентный спуск')
plt.xlabel("w")
plt.ylabel("b")
plt.legend()
plt.grid(True)
plt.show()