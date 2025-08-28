"""
The current code given is for the Assignment 1.
You will be expected to use this to make trees for:
> discrete input, discrete output
> real input, real output
> real input, discrete output
> discrete input, real output
"""
from dataclasses import dataclass
from typing import Literal, Union, Dict, Any

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tree.utils import *

np.random.seed(42)


class TreeNode:
    """
    Class to represent a node in the decision tree
    """
    def __init__(self):
        self.attribute = None  # Feature to split on
        self.split_value = None  # Split value for real features
        self.children = {}  # Dictionary of children nodes
        self.prediction = None  # Prediction for leaf nodes
        self.is_leaf = False
        self.depth = 0


@dataclass
class DecisionTree:
    criterion: Literal["entropy", "gini_index","mse"]  # criterion won't be used for regression
    max_depth: int  # The maximum depth the tree can grow to

    def __init__(self, criterion, max_depth=5):
        self.criterion = criterion
        self.max_depth = max_depth
        self.tree = None
        self.feature_names = None
        self.is_regression = False

    def _is_pure(self, y: pd.Series) -> bool:
        """Check if all samples have the same target value"""
        return len(y.unique()) == 1

    def _get_prediction(self, y: pd.Series):
        """Get prediction for a leaf node"""
        if self.is_regression:
            return y.mean()  # Mean for regression
        else:
            return y.mode().iloc[0]  # Most common class for classification

    def _build_tree(self, X: pd.DataFrame, y: pd.Series, features: pd.Series, depth: int = 0) -> TreeNode:
        """
        Recursively build the decision tree
        """
        node = TreeNode()
        node.depth = depth
        # node.prediction = self._get_prediction(y)
        # Base cases for stopping recursion
        if (depth >= self.max_depth or 
            len(y) == 0 or 
            self._is_pure(y) or 
            len(features) == 0):
            
            node.is_leaf = True
            node.prediction = self._get_prediction(y)
            return node
        
        # Determine criterion based on output type
        if self.is_regression:
            criterion = "mse"
        else:
            criterion = self.criterion
        
        # Find the best attribute to split
        best_attribute, best_split_value = opt_split_attribute(X, y, criterion, features)
        
        if best_attribute is None:
            node.is_leaf = True
            node.prediction = self._get_prediction(y)
            return node
        
        node.attribute = best_attribute
        node.split_value = best_split_value
        
        # Split the data
        splits = split_data(X, y, best_attribute, best_split_value)
        
        # Create child nodes
        # remaining_features = features[features != best_attribute].reset_index(drop=True)
        remaining_features = features 
        
        for split_key, (split_X, split_y) in splits.items():
            if len(split_y) > 0:  # Only create child if split has samples
                child_node = self._build_tree(split_X, split_y, remaining_features, depth + 1)
                node.children[split_key] = child_node
        
        # If no valid children were created, make this a leaf
        if not node.children:
            node.is_leaf = True
            node.prediction = self._get_prediction(y)
        
        return node

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        """
        Function to train and construct the decision tree
        """
        # Store feature names
        self.feature_names = X.columns.tolist()
        
        # Determine if this is a regression or classification problem
        self.is_regression = check_ifreal(y)
        
        # Convert discrete features to one-hot encoding if needed
        X_processed = one_hot_encoding(X).reset_index(drop=True)
        
        # Get all features for splitting
        features = pd.Series(X_processed.columns.tolist())
        
        # Build the tree
        self.tree = self._build_tree(X_processed, y.reset_index(drop=True), features)

    def _predict_sample(self, sample: pd.Series) -> Union[float, int, str]:
        """
        Predict a single sample
        """
        if self.tree is None:
            raise ValueError("Tree has not been fitted yet")

        current_node = self.tree

        while not current_node.is_leaf:
            # Store the last valid node before traversing deeper
            last_node = current_node
            attribute = current_node.attribute

            if current_node.split_value is not None:
                # Real-valued feature
                if sample[attribute] <= current_node.split_value:
                    current_node = current_node.children.get('left')
                else:
                    current_node = current_node.children.get('right')
            else:
                # Discrete feature
                value = sample[attribute]
                current_node = current_node.children.get(value)

            # If we can't find a path, use the prediction from the last valid node
            if current_node is None:
                return last_node.prediction

        return current_node.prediction

    def predict(self, X: pd.DataFrame) -> pd.Series:
        """
        Function to run the decision tree on test inputs
        """
        if self.tree is None:
            raise ValueError("Tree has not been fitted yet")
        
        # Apply same preprocessing as training
        X_processed = one_hot_encoding(X)
        
        predictions = []
        for idx in range(len(X_processed)):
            sample = X_processed.iloc[idx]
            pred = self._predict_sample(sample)
            predictions.append(pred)
        
        return pd.Series(predictions, index=X.index)

    def _plot_tree(self, node: TreeNode, prefix: str = "", is_last: bool = True, is_root: bool = True):
        """
        Helper function to recursively plot the tree structure
        """
        if node is None:
            return
        
        # Print current node
        if is_root:
            print("Decision Tree:")
            connector = ""
        else:
            connector = "└── " if is_last else "├── "
        
        if node.is_leaf:
            print(f"{prefix}{connector}Prediction: {node.prediction}")
        else:
            if node.split_value is not None:
                # Real-valued feature
                print(f"{prefix}{connector}({node.attribute} <= {node.split_value:.3f})?")
            else:
                # Discrete feature
                print(f"{prefix}{connector}{node.attribute}?")
            
            # Prepare prefix for children
            child_prefix = prefix + ("    " if is_last or is_root else "│   ")
            
            # Print children
            children_items = list(node.children.items())
            for i, (key, child) in enumerate(children_items):
                is_last_child = (i == len(children_items) - 1)
                
                if node.split_value is not None:
                    # Real-valued split
                    if key == 'left':
                        print(f"{child_prefix}├── Yes:")
                    else:
                        print(f"{child_prefix}└── No:")
                else:
                    # Discrete split
                    connector = "└── " if is_last_child else "├── "
                    print(f"{child_prefix}{connector}{key}:")
                
                # Recursively print child
                grandchild_prefix = child_prefix + ("    " if is_last_child else "│   ")
                self._plot_tree(child, grandchild_prefix, is_last_child, False)

    def plot(self) -> None:
        """
        Function to plot the tree

        Output Example:
        ?(X1 > 4)
            Y: ?(X2 > 7)
                Y: Class A
                N: Class B
            N: Class C
        Where Y => Yes and N => No
        """
        if self.tree is None:
            print("Tree has not been fitted yet")
            return
        
        self._plot_tree(self.tree)

    def get_tree_depth(self) -> int:
        """
        Get the actual depth of the built tree
        """
        if self.tree is None:
            return 0
        
        def _get_depth(node):
            if node is None or node.is_leaf:
                return 0
            return 1 + max(_get_depth(child) for child in node.children.values())
        
        return _get_depth(self.tree)

    def get_num_nodes(self) -> int:
        """
        Get the total number of nodes in the tree
        """
        if self.tree is None:
            return 0
        
        def _count_nodes(node):
            if node is None:
                return 0
            if node.is_leaf:
                return 1
            return 1 + sum(_count_nodes(child) for child in node.children.values())
        
        return _count_nodes(self.tree)
