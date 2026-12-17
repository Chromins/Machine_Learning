import numpy as np
from pathlib import Path
from Utils.data_utils import split_data, prepare_data

ROOT = Path(__file__).resolve().parent.parent

DATASETS = ROOT / "Datasets"
DIGITS = DATASETS / "Optdigits"


class MLPClassifierGD:

    def __init__(self, hidden_size=16, eta=0.1,
                 epochs=1000, seed=43):

        self.eta = eta                  # scalar
        self.epochs = epochs            # scalar
        self.seed = seed                # scalar
        self.hidden_size = hidden_size  # scalar (16)

        self.loss_history = []          # список скаляров

        self.W1 = None                  # будущая (64, 16)
        self.W2 = None                  # будущая (16, 1)

    def initialize_parameters(self, input_size):
        # input_size = 64

        rng = np.random.default_rng(self.seed)

        self.W1 = rng.normal(
            0, np.sqrt(2 / input_size),
            size=(input_size, self.hidden_size)
        )                               # (64, 16)

        self.W2 = rng.normal(
            0, np.sqrt(1 / self.hidden_size),
            size=(self.hidden_size, 1)
        )                               # (16, 1)

        self.b1 = np.zeros(self.hidden_size)  # (16,)
        self.b2 = np.zeros(1)                 # (1,)

        return self

    def relu(self, z):
        # z: (615, 16)
        return np.maximum(0, z)         # (615, 16)

    def loss(self, y, p):
        # y: (615, 1)
        # p: (615, 1)

        p = np.clip(p, 1e-15, 1 - 1e-15)  # (615, 1)

        bce = -np.sum(
            y * np.log(p) + (1 - y) * np.log(1 - p)
        ) / len(y)                      # scalar

        return bce

    def sigmoid(self, z):
        # z: (615, 1)
        return 1 / (1 + np.exp(-z))      # (615, 1)

    def forward(self, X):


    def backward(self, X, y):

       


# ==================== DATA ====================

train_data = np.loadtxt(
    DIGITS / "optdigits.tra", delimiter=","
)                                      # (3823, 65)

test_data = np.loadtxt(
    DIGITS / "optdigits.tes", delimiter=","
)                                      # (1797, 65)


X, y = prepare_data(train_data)
# X: (769, 64)
# y: (769,)

X_test, y_test = prepare_data(test_data)
# X_test: (357, 64)
# y_test: (357,)


X_train, y_train, X_val, y_val = split_data(X, y)

# X_train: (615, 64)
# y_train: (615,)
# X_val:   (154, 64)
# y_val:   (154,)


y_train = y_train.reshape(-1, 1)       # (615, 1)
y_val = y_val.reshape(-1, 1)           # (154, 1)
y_test = y_test.reshape(-1, 1)         # (357, 1)


# ==================== MODEL ====================

model = MLPClassifierGD()

model.initialize_parameters(X_train.shape[1])

p = model.forward(X_train)             # (615, 1)

print("Z1:", model.Z1.shape)
print("A1:", model.A1.shape)
print("Z2:", model.Z2.shape)
print("p:", p.shape)

print("Min probability:", np.min(p))    # scalar
print("Max probability:", np.max(p))    # scalar
print("Mean probability:", np.mean(p))  # scalar