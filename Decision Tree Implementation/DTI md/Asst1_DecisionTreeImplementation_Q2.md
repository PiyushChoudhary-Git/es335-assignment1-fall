# ES 335 Assignment 1 - Task 1 Question 2

In this questions, we were asked to run our implementation of the decision tree on the given dataset that was generated using the `make_classification` function from the `sklearn.datasets` module. We first randomly shuffle the data and then split it into training and testing sets (70% and 30% respectively). We then train our decision tree on the training set and evaluate its performance on the testing set.

The plot of the given dataset looks like this:

![Dataset](../DTI_plots/task_2a.png)

Running the decision tree on the dataset, we get the following results:

<center>
    <table>
        <tr>
            <th colspan="2">Metric</th>
            <th>Value</th>
        </tr>
        <tr>
            <td colspan="2">Accuracy</td>
            <td>0.8333</td>
        </tr>
        <tr>
            <th rowspan="2">Class 0</th>
            <td>Precision</td>
            <td>0.8666</td>
        </tr>
        <tr>
            <td>Recall</td>
            <td>0.8125</td>
        </tr>
        <tr>
            <th rowspan="2">Class 1</th>
            <td>Precision</td>
            <td>0.8571</td>
        </tr>
        <tr>
            <td>Recall</td>
            <td>0.8</td>
        </tr>
    </table>
</center>

The max depth of the decision tree was taken to be 5.

For the second part we do 5-fold nested cross-validation to find the best depth for the decision tree. After running the cross-validation, we get the following results:

```
Fold 0, Best Depth: 2, Accuracy on Test dataset: 0.95
Fold 1, Best Depth: 2, Accuracy on Test dataset: 0.8
Fold 2, Best Depth: 1, Accuracy on Test dataset: 0.85
Fold 3, Best Depth: 2, Accuracy on Test dataset: 0.95
Fold 4, Best Depth: 1, Accuracy on Test dataset: 0.95

Mean Accuracy across 5 folds:  0.9
Optimal Depths per fold:  [2, 2, 1, 2, 1]
```

If we have to say a single depth then the most optimal depth across all the folds is `2`.
