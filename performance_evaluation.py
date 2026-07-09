from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import r2_score
import numpy as np


# Evaluate model accuracy on each set
train_pred = model.predict(X_train_s)
val_pred = model.predict(X_val_s)
test_pred = model.predict(X_test_s)

train_rmse = np.sqrt(mean_squared_error(y_train, train_pred))
val_rmse = np.sqrt(mean_squared_error(y_val, val_pred))
test_rmse = np.sqrt(mean_squared_error(y_test, test_pred))

train_mae = mean_absolute_error(y_train, train_pred)
val_mae = mean_absolute_error(y_val, val_pred)
test_mae = mean_absolute_error(y_test, test_pred)

train_r2 = r2_score(y_train, train_pred)
val_r2 = r2_score(y_val, val_pred)
test_r2 = r2_score(y_test, test_pred)

print("\n📊 MODEL PERFORMANCE:")
print(f"Train  → RMSE={train_rmse:.2f}, MAE={train_mae:.2f}, R²={train_r2:.3f}")
print(f"Val    → RMSE={val_rmse:.2f}, MAE={val_mae:.2f}, R²={val_r2:.3f}")
print(f"Test   → RMSE={test_rmse:.2f}, MAE={test_mae:.2f}, R²={test_r2:.3f}")


# Make predictions on the test set
y_pred = model.predict(X_test_s)

# Compute R² and convert to %
r2 = r2_score(y_test, y_pred)
accuracy_percent = r2 * 100

print(f"📊 Model Accuracy (R²-based): {accuracy_percent:.2f}%")
tolerance = 0.10  # 10%
within_tolerance = np.mean(np.abs((y_pred - y_test) / y_test) <= tolerance) * 100
print(f"🎯 Predictions within ±10% of true value: {within_tolerance:.2f}% accurate")

from sklearn.metrics import mean_absolute_error

# y_test = true points or ranks
# y_pred = model predictions

mae = mean_absolute_error(y_test, y_pred)
mean_true = np.mean(y_test)

accuracy_percent = (1 - mae / mean_true) * 100
print(f"📈 Approx. Prediction Accuracy: {accuracy_percent:.2f}%")


