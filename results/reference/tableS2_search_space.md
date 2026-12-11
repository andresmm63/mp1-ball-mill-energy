Randomised search, 25 configurations per model and task, seed 42, scored by cross-validated MSE within the development set. Ridge, kNN and MLP inputs were standardised inside the pipeline, so scaling statistics came from training folds only. MLP: early stopping, max. 2000 iterations.

| Model | Hyperparameter | Values |
|---|---|---|
| Ridge | alpha | 30 values, log-spaced 0.001–1e+03 |
| kNN | n_neighbors | 5, 10, 20, 50, 100 |
| kNN | weights | uniform, distance |
| RandomForest | n_estimators | 200, 400 |
| RandomForest | max_depth | 3, 5, 8, 12, None |
| RandomForest | min_samples_leaf | 5, 10, 20, 50 |
| RandomForest | max_features | 0.3, 0.6, 1.0 |
| ExtraTrees | n_estimators | 200, 400 |
| ExtraTrees | max_depth | 3, 5, 8, 12, None |
| ExtraTrees | min_samples_leaf | 5, 10, 20, 50 |
| ExtraTrees | max_features | 0.3, 0.6, 1.0 |
| HistGB | learning_rate | 0.01, 0.03, 0.1 |
| HistGB | max_depth | 2, 3, 5, None |
| HistGB | max_leaf_nodes | 7, 15, 31 |
| HistGB | min_samples_leaf | 10, 20, 50, 100 |
| HistGB | l2_regularization | 0, 0.1, 1, 10 |
| HistGB | max_iter | 100, 300, 600 |
| MLP | hidden_layer_sizes | (16,), (32,), (32, 16) |
| MLP | alpha | 12 values, log-spaced 0.0001–10 |
| MLP | learning_rate_init | 0.001, 0.003 |

