# Customer Churn Prediction with an Artificial Neural Network

A binary-classification notebook that predicts whether a bank customer is likely to leave using demographic and account attributes.

## Workflow

- Load and inspect customer records
- Encode categorical features
- Split training and test data
- Standardize numerical features
- Build a feed-forward neural network with Keras
- Train with binary cross-entropy
- Evaluate predictions with accuracy and a confusion matrix

## Repository contents

- `Customer churn Prediction ANN.ipynb` — modeling workflow
- `BankCustomers.csv` — project dataset

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook "Customer churn Prediction ANN.ipynb"
```

## Evaluation guidance

The saved notebook output shows training accuracy in approximately the mid-80% range. A recruiter-ready extension should compare the ANN with logistic regression and gradient boosting, report precision, recall, ROC-AUC and PR-AUC, and address class imbalance and probability calibration.

## Limitations

This is a learning project based on a static dataset. It does not include production monitoring, causal interpretation, or a financial retention strategy.

## Author

**Purnendu Kale** · [LinkedIn](https://www.linkedin.com/in/purnendukale/)
