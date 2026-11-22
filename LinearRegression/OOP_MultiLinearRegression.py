import pandas as pd
import numpy as np


w = np.array([0.3, -0.2, -0.15, 1.5])
b = 5


def generate_data(n_samples, noise_std, seed=42):
    rng = np.random.default_rng(seed)

    noise = rng.normal(0, noise_std, size=n_samples)
    areas = rng.integers(30, 121, size=n_samples)
    distances = rng.integers(1, 31, size=n_samples)
    age = rng.integers(0, 61, size=n_samples)
    rooms = rng.integers(1, 6, size=n_samples)

    X = np.column_stack((areas, distances, age, rooms))

    y = X @ w + b + noise

    return X, y

def split_data(X, y, test_size=0.2, seed=43):
    rng_split = np.random.default_rng(seed)
    indices = rng_split.permutation(len(X))
    if 0 < test_size < 1:

        n_train = int(len(X) * (1 - test_size))
        train_indices = indices[:n_train]
        test_indices = indices[n_train:]

    else:

        raise ValueError('test_size must be between 0 and 1!')

    X_train, y_train = X[train_indices], y[train_indices]
    X_test, y_test = X[test_indices], y[test_indices]

    return X_train, y_train, X_test, y_test

def scale_features(X_train, X_test, method):
    if method == 'minmax':
        return minmax_scale(X_train, X_test)
    elif method == 'standart':
        return standard_scale(X_train, X_test)
    else:
        raise ValueError('Unknown scaling method!')


def minmax_scale(X_train, X_test):
    x_min = np.min(X_train, axis=0)
    x_max = np.max(X_train, axis=0)
    X_train_scaled = (X_train - x_min) / (x_max - x_min)
    X_test_scaled = (X_test - x_min) / (x_max - x_min)

    return X_train_scaled, X_test_scaled, x_min, x_max


def standard_scale(X_train, X_test):
    mean_train = np.mean(X_train, axis=0)
    std_train = np.std(X_train, axis=0)
    X_train_scaled = (X_train - mean_train) / std_train
    X_test_scaled = (X_test - mean_train) / std_train

    return X_train_scaled, X_test_scaled, mean_train, std_train


class LinearRegressionGD:
    def __init__(self, eta, epochs):
        self.eta = eta
        self.epochs = epochs
        self.w = None
        self.b = None

    def fit(self, X_train_scaled, y_train):
        self.w = np.zeros(X_train_scaled.shape[1])
        self.b = 0

        y_hat = X_train_scaled @ self.w + self.b
        error = y_hat - y_train
        dw = 2 * (X_train_scaled.T @ error) / len(y_train)
        db = 2 * np.mean(error)
        mse = np.mean(error ** 2)

        for epoch in range(self.epochs):
            (self.w, self.b) = (self.w - self.eta * dw, self.b - self.eta * db)
            y_hat = X_train_scaled @ self.w + self.b
            error = y_hat - y_train
            dw = 2 * (X_train_scaled.T @ error) / len(y_train)
            db = 2 * np.mean(error)
            mse = np.mean(error ** 2)

    def predict(self, X):
        y_hat = X @ self.w + self.b

        return y_hat



'''data = generate_data(1000, 4)
X, y = data
X_train, y_train, X_test, y_test = split_data(X, y)
X_train_scaled, X_test_scaled, x_min, x_max = scale_features(X_train, X_test, 'minmax')

model = LinearRegressionGD(eta=0.05, epochs=2000)
model.fit(X_train_scaled, y_train)
y_hat = model.predict(X_test_scaled)
mse = np.mean((y_hat - y_test) ** 2)
print(mse)

y_clean_test = X_test @ w + b

mse_clean = np.mean((y_hat - y_clean_test) ** 2)
print(mse_clean)'''

df = pd.read_excel("Real estate valuation data set.xlsx")
X = df[['X1 transaction date', 'X2 house age', 'X3 distance to the nearest MRT station', 'X4 number of convenience stores', 'X5 latitude', 'X6 longitude']]
y = df['Y house price of unit area']

X, y = X.to_numpy(), y.to_numpy()
X_train, y_train, X_test, y_test = split_data(X, y)
X_train_scaled, X_test_scaled, mean_train, std_train = scale_features(X_train, X_test, 'minmax')

model = LinearRegressionGD(eta=0.05, epochs=2000)
model.fit(X_train_scaled, y_train)

y_hat = model.predict(X_test_scaled)
mse = np.mean((y_hat - y_test) ** 2)

r_squared = 1 - (np.sum((y_test - y_hat) ** 2)) / np.sum((y_test - np.mean(y_test)) ** 2)
print(r_squared)

abs_errors = np.abs(y_hat - y_test)
le = np.argsort(abs_errors)[-1: -4: -1]

for real, pred in zip(y_test[le], y_hat[le]):
    mae = np.abs(pred - real)
    print(real, pred)
    print(mae)
print(X_test[le])

