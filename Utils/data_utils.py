import numpy as np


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

    return X_train, X_test, y_train, y_test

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

def prepare_data(data, pixel_max=16, classes=(3, 8)):
    X = data[:, :-1]
    y = data[:, -1]

    X = X / pixel_max

    mask = (y == classes[0]) | (y == classes[1])

    X = X[mask]
    y = y[mask]

    y = (y == classes[1]).astype(int)

    return X, y