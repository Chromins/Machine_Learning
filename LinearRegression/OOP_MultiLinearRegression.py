import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATASETS = ROOT / "Datasets"
w = np.array([0.3, -0.2, -0.15, 1.5])
b = 5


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

if __name__ = '__main__':
        X, y = generate_data(1000, 4)
        X_train, y_train = split_data(X, y)
    df = pd.read_excel(
        DATASETS / "RealEstate" / "Real estate valuation data set.xlsx"
    )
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

    iqr = 46.6 - 27.7
    q1_bound = 27.7 - iqr * 1.5
    q2_bound = iqr * 1.5 + 46.6
    print(q1_bound, q2_bound)
    plt.hist(y, bins=20, edgecolor='black')
    plt.show()
