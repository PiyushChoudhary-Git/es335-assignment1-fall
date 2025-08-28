"""
You can add your own functions here according to your decision tree implementation.
There is no restriction on following the below template, these fucntions are here to simply help you.
"""

import pandas as pd
import numpy as np

def one_hot_encoding(X: pd.DataFrame) -> pd.DataFrame:
    """
    Function to perform one hot encoding on the input data
    """
    return pd.get_dummies(X)


def check_ifreal(y: pd.Series) -> bool:
    """
    Function to check if the given series has real or discrete values
    """
    # Check if all values are numeric and if there are non-integer values
    if y.dtype in ['object', 'category', 'bool']:
        return False
    return True


def entropy(Y: pd.Series) -> float:
    """
    Function to calculate the entropy
    """
    if len(Y) == 0:
        return 0
    
    # Calculate probabilities of each unique value
    value_counts = Y.value_counts()
    probabilities = value_counts / len(Y)
    
    # Calculate entropy: H(Y) = -Σ(p_i * log2(p_i))
    entropy_value = 0
    for prob in probabilities:
        if prob > 0:  # Avoid log(0)
            entropy_value -= prob * np.log2(prob)
    
    return entropy_value


def gini_index(Y: pd.Series) -> float:
    """
    Function to calculate the gini index
    """
    if len(Y) == 0:
        return 0
    
    # Calculate probabilities of each unique value
    value_counts = Y.value_counts()
    probabilities = value_counts / len(Y)
    
    # Calculate Gini index: Gini(Y) = 1 - Σ(p_i^2)
    gini_value = 1 - sum(prob**2 for prob in probabilities)
    
    return gini_value


def mse(Y: pd.Series) -> float:
    """
    Function to calculate Mean Squared Error (for regression)
    """
    if len(Y) == 0:
        return 0
    
    mean_y = Y.mean()
    return ((Y - mean_y) ** 2).mean()


def information_gain(Y: pd.Series, attr: pd.Series, criterion: str) -> float:
    """
    Function to calculate the information gain using criterion (entropy, gini index or MSE)
    """
    if len(Y) == 0:
        return 0
    
    # Calculate initial impurity
    if criterion == "entropy":
        initial_impurity = entropy(Y)
    elif criterion == "gini_index":
        initial_impurity = gini_index(Y)
    elif criterion == "mse":
        initial_impurity = mse(Y)
    else:
        raise ValueError(f"Unknown criterion: {criterion}. Supported criteria: 'entropy', 'gini_index', 'mse'")
    
    # Calculate weighted average impurity after split
    weighted_impurity = 0
    total_samples = len(Y)
    
    for value in attr.unique():
        subset_mask = attr == value
        subset_y = Y[subset_mask]
        
        if len(subset_y) == 0:
            continue
            
        subset_weight = len(subset_y) / total_samples
        
        if criterion == "entropy":
            subset_impurity = entropy(subset_y)
        elif criterion == "gini_index":
            subset_impurity = gini_index(subset_y)
        elif criterion == "mse":
            subset_impurity = mse(subset_y)
        else:
            subset_impurity = 100
        
        weighted_impurity += subset_weight * subset_impurity
    
    # Information gain = Initial impurity - Weighted impurity after split
    return initial_impurity - weighted_impurity


def opt_split_attribute(X: pd.DataFrame, y: pd.Series, criterion, features: pd.Series):
    """
    Function to find the optimal attribute to split about.
    If needed you can split this function into 2, one for discrete and one for real valued features.
    You can also change the parameters of this function according to your implementation.

    features: pd.Series is a list of all the attributes we have to split upon

    return: attribute to split upon and the best split value (for real features)
    """
    best_gain = -float('inf')
    best_attribute = None
    best_split_value = None
    
    for feature in features:
        if feature not in X.columns:
            continue
            
        attr_values = X[feature]
        
        # Skip if all values are the same
        if len(attr_values.unique()) <= 1:
            continue
        
        # Check if feature is real-valued
        if check_ifreal(attr_values):
            # For real-valued features, try different split points
            unique_values = sorted(attr_values.unique())
            
            # Try split points between consecutive unique values
            for i in range(len(unique_values) - 1):
                split_value = (unique_values[i] + unique_values[i + 1]) / 2
                
                # Create binary split: left (<=) and right (>)
                binary_attr = (attr_values <= split_value).astype(int)
                
                # Skip if split doesn't actually split the data
                if len(binary_attr.unique()) <= 1:
                    continue
           
                gain = information_gain(y, binary_attr, criterion)
                
                if gain > best_gain:
                    best_gain = gain
                    best_attribute = feature
                    best_split_value = split_value
               
        else:
            # For discrete features, calculate information gain directly
            # try:
            gain = information_gain(y, attr_values, criterion)
            
            if gain > best_gain:
                best_gain = gain
                best_attribute = feature
                best_split_value = None  # No split value for discrete features
            # except Exception as e:
            #     continue  # Skip this feature if it causes an error
    
    return best_attribute, best_split_value


def split_data(X: pd.DataFrame, y: pd.Series, attribute, value):
    """
    Function to split the data according to an attribute.
    If needed you can split this function into 2, one for discrete and one for real valued features.
    You can also change the parameters of this function according to your implementation.

    attribute: attribute/feature to split upon
    value: value of that attribute to split upon (None for discrete features)

    return: splitted data(Input and output)
    """
    if value is None:
        # Discrete feature - split by unique values
        splits = {}
        for val in X[attribute].unique():
            mask = X[attribute] == val
            splits[val] = (X[mask].reset_index(drop=True), y[mask].reset_index(drop=True))
        return splits
    else:
        # Real feature - binary split
        left_mask = X[attribute] <= value
        right_mask = X[attribute] > value
        
        left_X = X[left_mask].reset_index(drop=True)
        left_y = y[left_mask].reset_index(drop=True)
        right_X = X[right_mask].reset_index(drop=True)
        right_y = y[right_mask].reset_index(drop=True)
        
        return {
            'left': (left_X, left_y),
            'right': (right_X, right_y)
        }
