import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

# Create synthetic nonlinear data
np.random.seed(0)

X = np.random.rand(100, 1) * 10
y = 3*(X**2) + 2*X + np.random.randn(100,1)*10

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# Linear model without polynomial features
model_linear = LinearRegression()
model_linear.fit(X_train, y_train)

y_pred_linear = model_linear.predict(X_test)

r2_linear = r2_score(y_test, y_pred_linear)

print("R² Score (Original Linear Model):", r2_linear)

poly = PolynomialFeatures(degree=2)

X_train_poly = poly.fit_transform(X_train)
X_test_poly = poly.transform(X_test)

model_poly = LinearRegression()
model_poly.fit(X_train_poly, y_train)

y_pred_poly = model_poly.predict(X_test_poly)

r2_poly = r2_score(y_test, y_pred_poly)

print("R² Score (Polynomial Model):", r2_poly)
