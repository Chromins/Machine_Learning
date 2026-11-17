import numpy as np
x = np.array([1, 2, 3])
y = np.array([30, 40, 50])

w = 5
b = 10
eta = 0.1
for i in range(1, 401):
    y_hat = w * x + b
    error = y_hat - y
    db = 2 * np.mean(error)
    dw = 2 * np.mean(x * error)
    w = w - eta * dw
    b = b - eta * db
    mse = np.mean(error ** 2)
    print(f'i = {i}, mse: {mse:.10f}')
print(w, b)

