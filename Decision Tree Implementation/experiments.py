import pandas as pd
import numpy as np
import time
import matplotlib.pyplot as plt
from tree.base import DecisionTree
from metrics import *

np.random.seed(42)
num_average_time = 10  # Reduced for faster execution

def create_fake_data(N, M, input_type='real', output_type='real'):
    if input_type == 'real':
        X = pd.DataFrame(np.random.randn(N, M))
    else:  # discrete features
        X = pd.DataFrame({i: pd.Series(np.random.randint(M, size=N), dtype="category") for i in range(M)})

    if output_type == 'real':
        y = pd.Series(np.random.randn(N))
    else:  # discrete outputs
        y = pd.Series(np.random.randint(2, size=N), dtype="category")
        
    return X, y

def time_tree(X, y, max_depth=5, output_type='real'):
    fit_times = []
    predict_times = []
    
    if y.dtype.name == "category":
        criterion = "entropy"   
    else:
        criterion = "mse"      
    
    for i in range(num_average_time):
        print(f"    Trial {i+1}/{num_average_time} with criterion={criterion}...", flush=True)
        tree = DecisionTree(criterion=criterion, max_depth=max_depth)
        
        start_time = time.time()
        tree.fit(X, y)
        fit_times.append(time.time() - start_time)
        
        start_time = time.time()
        tree.predict(X)
        predict_times.append(time.time() - start_time)
        
    return np.mean(fit_times), np.mean(predict_times)


def plot_results(N_values, M_values, fit_times_N, predict_times_N, fit_times_M, predict_times_M, title):
    fig, axs = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle(f"Runtime Complexity Analysis: {title}", fontsize=16)

    # Training time vs. N
    axs[0, 0].plot(N_values, fit_times_N, marker='o')
    axs[0, 0].set_xlabel("Number of Samples (N)")
    axs[0, 0].set_ylabel("Average Fit Time (s)")
    axs[0, 0].set_title("Training Time vs. N")

    # Prediction time vs. N
    axs[0, 1].plot(N_values, predict_times_N, marker='o')
    axs[0, 1].set_xlabel("Number of Samples (N)")
    axs[0, 1].set_ylabel("Average Predict Time (s)")
    axs[0, 1].set_title("Prediction Time vs. N")

    # Training time vs. M
    axs[1, 0].plot(M_values, fit_times_M, marker='o')
    axs[1, 0].set_xlabel("Number of Features (M)")
    axs[1, 0].set_ylabel("Average Fit Time (s)")
    axs[1, 0].set_title("Training Time vs. M")

    # Prediction time vs. M
    axs[1, 1].plot(M_values, predict_times_M, marker='o')
    axs[1, 1].set_xlabel("Number of Features (M)")
    axs[1, 1].set_ylabel("Average Predict Time (s)")
    axs[1, 1].set_title("Prediction Time vs. M")
    
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(f"DTI_plots/task_4_{title}.png")

# Experiment parameters
N_range = [5, 10, 15, 20, 25]
M_range = [2, 4, 6, 8, 10]
fixed_N = 15
fixed_M = 6

# Run experiments for all four cases
cases = [
    ('real', 'real', "Real Input, Real Output"),
    ('real', 'discrete', "Real Input, Discrete Output"),
    ('discrete', 'discrete', "Discrete Input, Discrete Output"),
    ('discrete', 'real', "Discrete Input, Real Output")
]

for input_type, output_type, title in cases:
    print(f"\n--- Running Experiment: {title} ---", flush=True)
    
    # Varying N
    fit_times_N = []
    predict_times_N = []
    for N in N_range:
        print(f"  [Varying N] Running with N={N} ...", flush=True)
        X, y = create_fake_data(N, fixed_M, input_type, output_type)
        fit_t, pred_t = time_tree(X, y, output_type=output_type)
        fit_times_N.append(fit_t)
        predict_times_N.append(pred_t)

    # Varying M
    fit_times_M = []
    predict_times_M = []
    for M in M_range:
        print(f"  [Varying M] Running with M={M} ...", flush=True)
        X, y = create_fake_data(fixed_N, M, input_type, output_type)
        fit_t, pred_t = time_tree(X, y, output_type=output_type)
        fit_times_M.append(fit_t)
        predict_times_M.append(pred_t)
        
    plot_results(N_range, M_range, fit_times_N, predict_times_N, fit_times_M, predict_times_M, title)
