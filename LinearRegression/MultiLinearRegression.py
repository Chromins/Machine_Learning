import numpy as np


w = np.array([0.3, -0.2])
b = 5

rng = np.random.default_rng(42)
rng_split = np.random.default_rng(43)

noise = rng.normal(0, 2, size=100)
areas = rng.integers(30, 101, size=100)
distances = rng.integers(1, 31, size=100)
X = np.column_stack((areas, distances))

indices = rng_split.permutation(len(X))
X_train = X[indices[:80]]
X_test = X[indices[80:]]

X_min_train = np.min(X_train, axis=0)
X_max_train = np.max(X_train, axis=0)
X_train_scaled = (X_train - X_min_train) / (X_max_train - X_min_train)

y = X @ w +b + noise
y_train = y[indices[:80]]
y_test = y[indices[80:]]

w_train = np.zeros(2)
b_train = 0.0

y_hat = X_train_scaled @ w_train + b_train
error = y_hat - y_train
eta = 0.05
epochs = 1000

dw = 2 * (X_train_scaled.T @ error) / len(y_train)
db = 2 * np.mean(error)
mse_train = np.mean(error ** 2)

for i in range(epochs):
    (w_train, b_train) = (w_train - eta * dw, b_train - eta * db)
    y_hat_train = X_train_scaled @ w_train + b_train
    error = y_hat_train - y_train
    dw = 2 * (X_train_scaled.T @ error) / len(y_train)
    db = 2 * np.mean(error)
    mse_train = np.mean(error ** 2)

X_test_scaled = (X_test - X_min_train) / (X_max_train - X_min_train)
y_hat_test = X_test_scaled @ w_train + b_train
error_test = y_hat_test - y_test
mse_test = np.mean(error_test ** 2)
print(mse_train)
print(mse_test)




