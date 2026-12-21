import numpy as np


class Dense:
    def __init__(self, input_size, output_size, seed=43):
        self.seed = seed
        self.input_size = input_size
        self.output_size = output_size
        rng = np.random.default_rng(seed)
        self.W = rng.normal(0, np.sqrt(2 / input_size), size=(input_size, output_size))
        self.b = np.zeros(output_size)

    def forward(self, X):
        self.Z = X @ self.W + self.b
        self.X = X
        return self.Z

    def backward(self, dZ):
        self.dW = self.X.T @ dZ     # dW = X.T @ dZ (64, 615) @ (615, 16) = (64, 16)
        self.db = np.sum(dZ, axis=0)
        self.dX = dZ @ self.W.T     # dX = dz @ W.T (615, 16) @ (16, 64) = (615, 64)
        return self.dX

