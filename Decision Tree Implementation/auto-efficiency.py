import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tree.base import DecisionTree
from metrics import *
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error

np.random.seed(2308)

# Reading and cleaning the data
url = 'https://archive.ics.uci.edu/ml/machine-learning-databases/auto-mpg/auto-mpg.data'
data = pd.read_csv(url, delim_whitespace=True, header=None,
                 names=["mpg", "cylinders", "displacement", "horsepower", "weight",
                        "acceleration", "model year", "origin", "car name"])

data = data.drop("car name", axis=1)
data['horsepower'] = data['horsepower'].replace('?', np.nan)
data = data.dropna()
data['horsepower'] = data['horsepower'].astype(float)

X = data.drop("mpg", axis=1)
y = data["mpg"]

# Splitting the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
X_train = X_train.reset_index(drop = True)
X_test = X_test.reset_index(drop = True)
y_train = y_train.reset_index(drop = True)
y_test = y_test.reset_index(drop = True)

# Define the range of depths to test
max_depths = range(2, 12)

# Lists to store the results
custom_rmses, custom_maes = [], []
sklearn_rmses, sklearn_maes = [], []

# Loop through each depth, train models, and evaluate
for depth in max_depths:
    print(f"--- Training models with max_depth = {depth} ---")

    # Your custom decision tree
    tree = DecisionTree(criterion="mse", max_depth=depth)
    tree.fit(X_train, y_train)
    y_hat_custom = tree.predict(X_test)
    custom_rmses.append(rmse(y_hat_custom, y_test))
    custom_maes.append(mae(y_hat_custom, y_test))

    # Scikit-learn decision tree
    sklearn_tree = DecisionTreeRegressor(max_depth=depth)
    sklearn_tree.fit(X_train, y_train)
    y_hat_sklearn = sklearn_tree.predict(X_test)
    sklearn_rmses.append(np.sqrt(mean_squared_error(y_test, y_hat_sklearn)))
    sklearn_maes.append(mean_absolute_error(y_test, y_hat_sklearn))

# --- Plotting the results ---
print("\n--- Summary Across All Depths ---")
print(f"Avg. RMSE for our Decision Tree across depths: {np.mean(custom_rmses)}")
print(f"Avg. MAE for our Decision Tree across depths: {np.mean(custom_maes)}")
print(f"Avg. RMSE for scikit's Decision Tree across depths: {np.mean(sklearn_rmses)}")
print(f"Avg. MAE for scikit's Decision Tree across depths: {np.mean(sklearn_maes)}")
print(f"Avg. Error in RMSE (abs(scikit - our)): {np.mean(np.abs(np.array(custom_rmses) - np.array(sklearn_rmses)))}")
print(f"Avg. Error in MAE (abs(scikit - our)): {np.mean(np.abs(np.array(custom_maes) - np.array(sklearn_maes)))}")

# # Plot for RMSE comparison
# plt.figure(figsize=(12, 6))
# plt.subplot(1, 2, 1)
# plt.plot(max_depths, custom_rmses, 'o-', label='Your Custom Tree')
# plt.plot(max_depths, sklearn_rmses, 's-', label='Scikit-learn Tree')
# plt.xlabel("Max Depth of Tree")
# plt.ylabel("Root Mean Squared Error (RMSE)")
# plt.title("RMSE Comparison vs. Tree Depth")
# plt.legend()
# plt.grid(True)

# # Plot for MAE comparison
# plt.subplot(1, 2, 2)
# plt.plot(max_depths, custom_maes, 'o-', label='Your Custom Tree')
# plt.plot(max_depths, sklearn_maes, 's-', label='Scikit-learn Tree')
# plt.xlabel("Max Depth of Tree")
# plt.ylabel("Mean Absolute Error (MAE)")
# plt.title("MAE Comparison vs. Tree Depth")
# plt.legend()
# plt.grid(True)

# plt.tight_layout()
# plt.show()
