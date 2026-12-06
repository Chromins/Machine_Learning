from pathlib import Path
import numpy as np
from Utils.data_utils import split_data
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent

DATASETS = ROOT / "Datasets"
DIGITS = DATASETS / "Optdigits"

def prepare_data(data, pixel_max=16):
    X = data[:, :-1]
    y = data[:, -1]
    X = X / pixel_max
    mask = (y == 3) | (y == 8)

    X = X[mask]
    y = y[mask]

    y = (y == 8).astype(int)
    return X, y

class LogisticRegressionGD:

    def __init__(self, eta=0.1, epochs=1000, regularization=None, lam=0.0):
        self.eta = eta
        self.epochs = epochs
        self.w = None
        self.b = None
        self.loss_history = []
        self.total_loss_history = []
        self.regularization = regularization
        self.lam = lam


    def sigmoid(self, z):
        return 1 / (1 + np.exp(-z))

    def predict_proba(self, X):
        z = X @ self.w + self.b
        return self.sigmoid(z)

    def loss(self, y, p):
         p = np.clip(p, 1e-15, 1 - 1e-15)
         bce = - np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)) / len(y)
         return bce

    def penalty(self):
        if self.regularization == "l1":
            penalty = np.sum(np.abs(self.w)) * self.lam

        elif self.regularization == "l2":
            penalty = np.sum(np.square(self.w)) * self.lam

        elif self.regularization is None:
            penalty = 0

        else:
            raise ValueError("Unknown regularization type")

        return penalty

    def penalty_gradient(self):
        if self.regularization == "l1":
            penalty_grad = self.lam * np.sign(self.w)

        elif self.regularization == "l2":
            penalty_grad = 2 * self.lam * self.w

        elif self.regularization is None:
            penalty_grad = 0

        else:
            raise ValueError("Unknown regularization type")

        return penalty_grad

    def fit(self, X, y):
        self.loss_history = []
        self.total_loss_history = []
        self.w = np.zeros(X.shape[1])
        self.b = 0
        p = self.predict_proba(X)
        error = p - y

        dw = X.T @ error / len(y) + self.penalty_gradient()
        db = np.mean(error)

        for epoch in range(self.epochs):
            self.w, self.b = self.w - dw * self.eta, self.b - db * self.eta
            p = self.predict_proba(X)
            error = p - y
            dw = X.T @ error / len(y) + self.penalty_gradient()
            db = np.mean(error)
            bce = self.loss(y, p)
            total_loss = bce + self.penalty()
            self.loss_history.append(bce)
            self.total_loss_history.append(total_loss)
        return self

    def predict(self, X, threshold=0.5):
        y = self.predict_proba(X)
        result = (y >= threshold).astype(int)
        return result

train_data = np.loadtxt(DIGITS / "optdigits.tra", delimiter=",")
test_data = np.loadtxt(DIGITS / "optdigits.tes", delimiter=",")

X, y = prepare_data(train_data, 16)
X_test, y_test = prepare_data(test_data, 16)

X_train, y_train, X_val, y_val = split_data(X, y)

models = {
    "Baseline": LogisticRegressionGD(),
    "L1": LogisticRegressionGD(regularization="l1", lam=0.001),
    "L2": LogisticRegressionGD(regularization="l2", lam=0.001)
}

datasets = {
    "Train": (X_train, y_train),
    "Validation": (X_val, y_val)
}

for name, model in models.items():
    model.fit(X_train, y_train)

    print(f"\n{'=' * 35}")
    print(f"Model: {name}")
    print(f"{'=' * 35}")

    for split, (X_data, y_data) in datasets.items():
        p = model.predict_proba(X_data)
        classes = model.predict(X_data)

        bce = model.loss(y_data, p)
        accuracy = np.mean(classes == y_data)
        errors = np.sum(classes != y_data)

        print(f"\n{split}:")
        print(f"BCE:      {bce:.6f}")
        print(f"Accuracy: {accuracy:.2%}")
        print(f"Errors:   {errors}/{len(y_data)}")

    print("\nWeights:")
    print(f"L1 norm: {np.sum(np.abs(model.w)):.6f}")
    print(f"L2 norm: {np.linalg.norm(model.w):.6f}")
    print(f"Bias:    {model.b:.6f}")
    print(f"Zero weights: {np.sum(model.w == 0)}")
    print(f"Near-zero weights: {np.sum(np.abs(model.w) < 0.001)}")

plt.figure(figsize=(10, 5))

for name, model in models.items():
    plt.plot(model.loss_history, label=name)

plt.xlabel("Epoch")
plt.ylabel("BCE")
plt.title("Logistic Regression — Regularization Comparison")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()