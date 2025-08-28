from typing import Union
import pandas as pd
import numpy as np

def accuracy(y_hat: pd.Series, y: pd.Series) -> float:
    """
    Function to calculate the accuracy
    """
    """
    The following assert checks if sizes of y_hat and y are equal.
    Students are required to add appropriate assert checks at places to
    ensure that the function does not fail in corner cases.
    """
    assert y_hat.size == y.size, "y_hat and y must have the same size"
    assert y_hat.size > 0, "Input series cannot be empty"
    
    # Calculate accuracy as the fraction of correct predictions
    correct_predictions = (y_hat == y).sum()
    total_predictions = y_hat.size
    
    return correct_predictions / total_predictions


def precision(y_hat: pd.Series, y: pd.Series, cls: Union[int, str]) -> float:
    """
    Function to calculate the precision
    """
    assert y_hat.size == y.size, "y_hat and y must have the same size"
    assert y_hat.size > 0, "Input series cannot be empty"
    assert cls in y_hat.values or cls in y.values, f"Class {cls} not found in predictions or actual values"
    
    # True Positives: predicted as cls and actually cls
    true_positives = ((y_hat == cls) & (y == cls)).sum()
    
    # False Positives: predicted as cls but not actually cls
    false_positives = ((y_hat == cls) & (y != cls)).sum()
    
    # Precision = TP / (TP + FP)
    denominator = true_positives + false_positives
    
    if denominator == 0:
        return 0.0  # If no predictions were made for this class
    
    return true_positives / denominator


def recall(y_hat: pd.Series, y: pd.Series, cls: Union[int, str]) -> float:
    """
    Function to calculate the recall
    """
    assert y_hat.size == y.size, "y_hat and y must have the same size"
    assert y_hat.size > 0, "Input series cannot be empty"
    assert cls in y_hat.values or cls in y.values, f"Class {cls} not found in predictions or actual values"
    
    # True Positives: predicted as cls and actually cls
    true_positives = ((y_hat == cls) & (y == cls)).sum()
    
    # False Negatives: not predicted as cls but actually cls
    false_negatives = ((y_hat != cls) & (y == cls)).sum()
    
    # Recall = TP / (TP + FN)
    denominator = true_positives + false_negatives
    
    if denominator == 0:
        return 0.0  # If no actual instances of this class exist
    
    return true_positives / denominator


def rmse(y_hat: pd.Series, y: pd.Series) -> float:
    """
    Function to calculate the root-mean-squared-error(rmse)
    """
    assert y_hat.size == y.size, "y_hat and y must have the same size"
    assert y_hat.size > 0, "Input series cannot be empty"
    
    # Ensure both series are numeric
    try:
        y_hat_numeric = pd.to_numeric(y_hat, errors='coerce')
        y_numeric = pd.to_numeric(y, errors='coerce')
    except:
        raise ValueError("y_hat and y must be numeric for RMSE calculation")
    
    # Check for NaN values after conversion
    if y_hat_numeric.isna().any() or y_numeric.isna().any():
        raise ValueError("y_hat and y must not contain non-numeric values")
    
    # Calculate RMSE: sqrt(mean((y_hat - y)^2))
    squared_errors = (y_hat_numeric - y_numeric) ** 2
    mean_squared_error = squared_errors.mean()
    
    return np.sqrt(mean_squared_error)


def mae(y_hat: pd.Series, y: pd.Series) -> float:
    """
    Function to calculate the mean-absolute-error(mae)
    """
    assert y_hat.size == y.size, "y_hat and y must have the same size"
    assert y_hat.size > 0, "Input series cannot be empty"
    
    # Ensure both series are numeric
    try:
        y_hat_numeric = pd.to_numeric(y_hat, errors='coerce')
        y_numeric = pd.to_numeric(y, errors='coerce')
    except:
        raise ValueError("y_hat and y must be numeric for MAE calculation")
    
    # Check for NaN values after conversion
    if y_hat_numeric.isna().any() or y_numeric.isna().any():
        raise ValueError("y_hat and y must not contain non-numeric values")
    
    # Calculate MAE: mean(|y_hat - y|)
    absolute_errors = np.abs(y_hat_numeric - y_numeric)
    
    return absolute_errors.mean()
