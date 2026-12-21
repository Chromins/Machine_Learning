import numpy as np


class ReLU:
    def forward(self, Z):
        self.Z = Z
        A = np.maximum(0, Z)
        return A

    def backward(self, dA):
        dz = dA * (self.Z > 0)
        return dz

class Sigmoid:
    def forward(self, Z):
        self. A = 1/ (1 + np.exp(-Z))
        return self.A

    def backward(self, dA):
        self.dZ = dA * self.A * (1 - self.A)
        return self.dZ

