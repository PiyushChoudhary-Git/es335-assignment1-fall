# ES 335 Assignment 1 - Task 1 Question 3

In this question we were asked to run our implementation of the decision tree for the automotive efficiency problem. We kept the depth of the tree to be 10. The dataset was split into training and testing sets (70% and 30% respectively).

We removed the rows which had missing horsepower values. We then trained our decision tree on the training set and evaluated its performance on the testing set. The results are as follows:

```
Decision Tree Scratch RMSE:  3.467666974137777
Decision Tree Scratch MAE:   2.473864421358103
Decision Tree Sklearn RMSE:  3.510829988237937
Decision Tree Sklearn MAE:   2.502137405436171
```

Note: We have kept the depth to be constant for both the Scikit-learn and Scratch implementations. The RMSE and MAE values are very close to each other, which shows that our implementation is working correctly.

Below we have shown the plot of the error metrics vs depth of both the trees:


### Summary Across All Depths

* **Avg. RMSE (Scratch):** 3.4677
* **Avg. MAE (Scratch):** 2.4739
* **Avg. RMSE (Scikit):** 3.5108
* **Avg. MAE (Scikit):** 2.5021
* **Avg. Error in RMSE (abs):** 0.0432
* **Avg. Error in MAE (abs):** 0.0283

As we can see, our model performs very close to the Scikit-learn model across all depths, validating the correctness of our decision tree implementation.
