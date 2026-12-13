# Model Calibration (reliability diagrams)

Does a predicted probability of 0.8 mean the event happens 80% of the time? Often it does not. This project measures how far three classifiers drift from that promise on a churn problem, and fixes it with Platt scaling and isotonic regression.

![Reliability diagrams](reliability_diagram.png)

## Overview

- **Task:** predict customer churn (binary classification) on the IBM Telco dataset - 7,043 customers, 26.5% churn
- **Why this dataset:** with a 26.5% base rate, a model that says "80% likely to churn" on customers who churn 50% of the time sends retention offers to the wrong people. Ranking quality (ROC-AUC) does not catch that; calibration does.
- **Models:** logistic regression, random forest, k-nearest-neighbours (k=25)
- **Calibration methods:** Platt scaling (sigmoid) and isotonic regression, both fit with 5-fold internal cross-validation on the training set only

## Metrics

- **ECE (Expected Calibration Error):** weighted average gap between mean predicted probability and observed frequency, across 10 bins. Lower is better.
- **Brier score:** mean squared error of the probabilities. Rewards being both accurate and honest.
- **Log loss:** punishes confident mistakes hardest.
- **ROC-AUC:** ranking quality only. Calibration should barely move it.

## Results (real run, seed 42, 1,761 test customers)

| Model | ECE | Brier | Log loss | ROC-AUC |
|---|---|---|---|---|
| Logistic regression: raw | 0.0205 | 0.1362 | 0.4149 | 0.8467 |
| Logistic regression: sigmoid | 0.0187 | 0.1362 | 0.4150 | 0.8466 |
| Logistic regression: isotonic | **0.0157** | 0.1368 | 0.4187 | 0.8461 |
| Random forest: raw | 0.0348 | 0.1456 | 0.4836 | 0.8236 |
| Random forest: sigmoid | 0.0406 | 0.1434 | 0.4430 | 0.8307 |
| Random forest: isotonic | **0.0171** | **0.1414** | **0.4324** | 0.8310 |
| KNN (k=25): raw | 0.0360 | 0.1421 | 0.5230 | 0.8331 |
| KNN (k=25): sigmoid | 0.0302 | 0.1397 | 0.4309 | 0.8368 |
| KNN (k=25): isotonic | **0.0200** | **0.1397** | **0.4284** | 0.8355 |

Three things to read from this table:

1. **Logistic regression barely needed calibration.** ECE 0.0205 raw, 0.0157 after isotonic - the model's probabilities were already close to honest. A linear model with a log-loss objective tends to be well calibrated.
2. **Random forest and KNN were off, and isotonic halved the error.** RF's ECE went 0.0348 to 0.0171 and its log loss 0.4836 to 0.4324. The reliability diagram shows the shape of the problem: raw RF sits *above* the diagonal in the mid range (it says 40% when the real rate is 35%) and undershoots at the top.
3. **ROC-AUC hardly moved** (0.8236 to 0.8310 for RF). Calibration changes the meaning of the numbers, not the ranking. If you only ever act on the ranking, calibration buys you nothing; the moment you compare probabilities to costs, it is essential.

## Approach

1. Clean `TotalCharges` (11 blank rows become 0), drop `customerID`.
2. One `ColumnTransformer`: standard scaling for 3 numeric features, one-hot for the 16 categorical ones.
3. Stratified 75/25 split. All calibrators are fit inside the training set with `CalibratedClassifierCV(cv=5)`, so the test set stays untouched.
4. Compute ECE, Brier, log loss and ROC-AUC for every variant; plot reliability diagrams with quantile bins (each bin holds a similar number of customers, which matters with imbalanced probabilities).

## Run it

```bash
pip install -r requirements.txt
python calibrate.py
```

Writes `reliability_diagram.png` next to the script. CPU only, about 20 seconds.

## Repo structure

```
calibrate.py                        # all models, calibration, metrics, plot
reliability_diagram.png             # output of the run above
Telco-Customer-Churn.csv            # dataset (IBM sample data)
STUDY_NOTES.md                      # interview questions to answer about this code
requirements.txt
```

## Honest limitations

- One dataset, one seed, one split. Calibration results vary with sample size, and the test set here is 1,761 rows - ECE has real variance at that size.
- Isotonic regression needs enough data per bin. On smaller datasets it overfits and can make log loss worse, which is why both methods are compared rather than assumed.
- `CalibratedClassifierCV` with `cv=5` refits the base model five times; the AUC differences above come from that refitting, not from calibration itself.
- No threshold analysis. The next step for a real retention team is choosing the operating threshold from the calibrated probabilities and the cost of an offer versus a lost customer.

## Dataset source

IBM Telco Customer Churn sample dataset (public): [IBM/telco-customer-churn-on-icp4d](https://github.com/IBM/telco-customer-churn-on-icp4d).
