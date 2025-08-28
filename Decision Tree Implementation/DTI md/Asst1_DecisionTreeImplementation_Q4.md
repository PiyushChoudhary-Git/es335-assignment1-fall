# ES 335 Assignment 1 - Task 5 Question 4


## 1. Introduction
This document analyzes the runtime complexity of a decision tree implementation. The analysis is performed by running the algorithm on generated datasets and measuring the time taken for two key operations: **training (fitting the tree)** and **prediction**.

We investigate the empirical performance by systematically varying:

- **N**: The number of samples in the dataset.
- **M**: The number of features for each sample.

The experiments are conducted for four different combinations of input and output data types, with results presented for both a small and a large dataset configuration to observe the scaling behavior.

---

## 2. Theoretical Time Complexity

### Training Complexity
The theoretical time complexity for building a decision tree is generally given by:

$$O(N \cdot M \cdot d)$$

where:  
- **N** is the number of samples.  
- **M** is the number of features.  
- **d** is the maximum depth of the tree.  

At each node, the algorithm iterates through every feature (M) and every sample (N) to find the best split. For a fixed depth `d=5` as used in our script, the complexity simplifies.  
We expect the training time to scale **linearly with respect to both N and M**.

---

### Prediction Complexity
The time complexity for predicting the output for a dataset of **N** samples is:

$$O(N \cdot d)$$

where:  
- **N** is the number of samples to predict.  
- **d** is the maximum depth of the tree.  

For each sample, prediction involves traversing the tree from the root to a leaf, taking $O(d)$ time.  
Since depth **d** is held constant, we expect prediction time to be **linear with respect to N** and **constant with respect to M**.

---

## 3. Results on Small Dataset
For this experiment, the parameters were:  
- `N_range = [5, 10, 15, 20, 25]` (with `fixed_M = 6`)  
- `M_range = [2, 4, 6, 8, 10]` (with `fixed_N = 15`)  




### Real Input Real Output

![Plot](../DTI_plots/task_4_Real%20Input,%20Real%20Output.png)

### Real Input Discrete Output

![Plot](../DTI_plots/task_4_Real%20Input,%20Discrete%20Output.png)


### Discrete Input Real Output

![Plot](../DTI_plots/task_4_Discrete%20Input,%20Real%20Output.png)


### Discrete Input Discrete Output

![Plot](../DTI_plots/task_4_Discrete%20Input,%20Discrete%20Output.png)





---

## 4. Results on Large Dataset
For this experiment, the parameters were:  
- `N_range = [50, 100, 200, 400, 800]` (with `fixed_M = 10`)  
- `M_range = [5, 10, 15, 20, 25]` (with `fixed_N = 200`)  


### Real Input Real Output

![Plot](../DTI_plots/task_4_Large_Real%20Input,%20Real%20Output.png)

### Real Input Discrete Output

![Plot](../DTI_plots/task_4_Large_Real%20Input,%20Discrete%20Output.png)


### Discrete Input Real Output

![Plot](../DTI_plots/task_4_Large_Discrete%20Input,%20Real%20Output.png)


### Discrete Input Discrete Output

![Plot](../DTI_plots/task_4_Large_Discrete%20Input,%20Discrete%20Output.png)


---

## 5. Conclusion
The generated plots confirm the theoretical time complexities. In all eight experiments (four cases on two dataset sizes), the **training time shows a clear linear relationship with both the number of samples (N) and the number of features (M).**

Similarly, the **prediction time scales linearly with the number of samples (N) but remains relatively constant as the number of features (M) increases.**  
This empirical evidence aligns perfectly with our theoretical analysis.
