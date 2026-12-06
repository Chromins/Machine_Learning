import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

df = pd.read_excel('Real estate valuation data set.xlsx')

X = df[['X1 transaction date', 'X2 house age', 'X3 distance to the nearest MRT station', 'X4 number of convenience stores', 'X5 latitude', 'X6 longitude']]
y = df['Y house price of unit area']

model_lr = LinearRegression()
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=43)

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

best_mse = float('inf')
best_alpha = None
best_model = None

model_lr.fit(X_train, y_train)

for alphas in np.linspace(0.01, 1, 50):

    model_ridge = Ridge(alpha=alphas)
    model_lasso = Lasso(alpha=alphas)

    model_ridge.fit(X_train, y_train)
    model_lasso.fit(X_train, y_train)

    for model in [model_lr, model_ridge, model_lasso]:
        y_hat = model.predict(X_test)
        mse = mean_squared_error(y_test, y_hat)
        if mse < best_mse:
            best_mse = mse
            best_alpha = alphas
            best_model = model
print("Best alpha: ", best_alpha, best_mse, best_model)
model = Lasso(alpha=best_alpha)
model.fit(X_train, y_train)
y_hat = best_model.predict(X_train)
train_mse = mean_squared_error(y_train, y_hat)
print("Train MSE:", train_mse)

