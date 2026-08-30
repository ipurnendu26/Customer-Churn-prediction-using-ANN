# Bank Customer Churn Classification with an ANN

A Jupyter notebook exploring binary customer-churn classification with a feed-forward neural network on tabular bank-customer data.

## Repository contents

- `Customer churn Prediction ANN.ipynb`: preprocessing, model training, and evaluation
- `BankCustomers.csv`: checked-in learning dataset

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install jupyter pandas numpy matplotlib scikit-learn tensorflow
jupyter lab
```

## Skills demonstrated

- Encoding categorical variables and scaling numeric features
- Train/test splitting
- Dense neural-network construction
- Binary classification metrics and confusion-matrix interpretation

## Limitations

The notebook is an educational experiment, not a deployed retention model. A credible business evaluation also needs leakage checks, class-imbalance analysis, threshold selection, calibration, subgroup fairness, drift monitoring, explainability, and comparison with simpler baselines such as logistic regression or gradient boosting.

## License

Code is available under the [MIT License](LICENSE). Dataset reuse is governed by its original source.
