import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tree.base import DecisionTree
from metrics import *
from sklearn.datasets import make_classification
from sklearn.model_selection import KFold, train_test_split

np.random.seed(42)

# Code given in the question
X, y = make_classification(
    n_features=2, n_redundant=0, n_informative=2, random_state=1, n_clusters_per_class=2, class_sep=0.5)

X = pd.DataFrame(X, columns=['feature_1', 'feature_2'])
y = pd.Series(y,dtype="category")

# For plotting
plt.scatter(X.iloc[:, 0], X.iloc[:, 1], c=y)
plt.title("Generated Classification Data")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.savefig("DTI_plots/task_2a.png")


# --- Question 2 a) ---
print("--- Question 2 a) ---")
# Standard train-test split for the first part of the question
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Initialize and train the Decision Tree with a fixed depth
tree = DecisionTree(criterion="entropy", max_depth=5)
tree.fit(X_train, y_train)
y_hat = tree.predict(X_test)

# Print performance metrics
print("Accuracy:", accuracy(y_hat, y_test))
for cls in y.unique():
    print(f"Precision for class {cls}:", precision(y_hat, y_test, cls))
    print(f"Recall for class {cls}:", recall(y_hat, y_test, cls))

# --- Question 2 b) ---
print("\n--- Question 2 b) ---")
# Set up the outer and inner folds for nested cross-validation
outer_kf = KFold(n_splits=5, shuffle=True, random_state=42)
inner_kf = KFold(n_splits=5, shuffle=True, random_state=42)
depths = range(1, 9) # Depths to test
optimal_depths_per_fold = []
test_accuracies = []

# For storing curves across folds
all_fold_accuracies = []

# Outer loop: Splits data into training/validation and test sets
for i, (train_val_index, test_index) in enumerate(outer_kf.split(X)):
    X_train_val, X_test_fold = X.iloc[train_val_index], X.iloc[test_index]
    y_train_val, y_test_fold = y.iloc[train_val_index], y.iloc[test_index]

    mean_depth_accuracies = {}
    # Inner loop: Find the best depth using the training/validation set
    for depth in depths:
        val_accuracies = []
        for train_index, val_index in inner_kf.split(X_train_val):
            # Split data for hyperparameter tuning
            X_train_fold, X_val_fold = X_train_val.iloc[train_index], X_train_val.iloc[val_index]
            y_train_fold, y_val_fold = y_train_val.iloc[train_index], y_train_val.iloc[val_index]

            # Train a tree for each depth
            tree = DecisionTree(criterion="entropy", max_depth=depth)
            tree.fit(X_train_fold, y_train_fold)
            y_hat_val = tree.predict(X_val_fold)
            val_accuracies.append(accuracy(y_hat_val, y_val_fold))
        
        # Calculate the mean accuracy for the current depth
        mean_depth_accuracies[depth] = np.mean(val_accuracies)

    # Save results for plotting later
    all_fold_accuracies.append(mean_depth_accuracies)

    # Select the best depth (highest mean accuracy)
    best_depth = max(reversed(mean_depth_accuracies.keys()),key=mean_depth_accuracies.get)
    optimal_depths_per_fold.append(best_depth)
    
    # Train the final model for this fold on the full train+validation set using the best depth
    final_tree = DecisionTree(criterion="entropy", max_depth=best_depth)
    final_tree.fit(X_train_val, y_train_val)
    y_hat_test = final_tree.predict(X_test_fold)
    test_accuracy = accuracy(y_hat_test, y_test_fold)
    test_accuracies.append(test_accuracy)
    
    # Report the test accuracy for this fold
    print(f"Fold {i}, Best Depth: {best_depth}, Accuracy on Test dataset: {test_accuracy}")


# Print the final summary results
print("\nMean Accuracy across 5 folds: ", np.mean(test_accuracies))
print("Optimal Depths per fold: ", optimal_depths_per_fold)

