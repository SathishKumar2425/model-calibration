# Study notes - questions you should be able to answer about this repo

Say the answers out loud. If one feels shaky, open `calibrate.py` and find the line that answers it.

1. **What does it mean for a model to be calibrated?**
   Among all cases where the model predicts probability p, the event should happen about p of the time. Predict 0.3 on 1,000 customers, roughly 300 should churn.

2. **Why is ROC-AUC not enough?**
   AUC only measures ranking - it is unchanged by any monotonic rescaling of the scores. A model can rank perfectly and still claim 0.95 when the truth is 0.6. The moment you multiply a probability by a cost, you need the probability itself.

3. **What is ECE and how is it computed?**
   Expected Calibration Error: bin the predictions (here 10 bins), and for each bin take |mean predicted probability - observed positive rate|, weighted by the number of samples in the bin. Lower is better; 0 is perfect.

4. **Platt scaling vs isotonic regression - what is the difference?**
   Platt fits a logistic function to the scores: two parameters, assumes a sigmoid-shaped distortion, needs little data. Isotonic fits any monotonic step function: far more flexible, needs much more data, and can overfit on small sets.

5. **Why fit the calibrator with cross-validation inside the training set?**
   A calibrator fit on the same data the model was trained on learns the model's overfit, overconfident-on-training-data behaviour. `CalibratedClassifierCV(cv=5)` fits the base model on 4 folds and the calibrator on the held-out fold, then averages. The test set is never touched.

6. **Which model needed calibration most, and why?**
   Random forest and KNN. A forest's probability is a vote fraction over trees, which clusters toward the middle and rarely reaches 0 or 1 honestly; KNN's probability is just the fraction of 25 neighbours, which is coarse. Logistic regression optimises log loss directly, so it comes out close to calibrated.

7. **Does calibration change accuracy?**
   Usually not. It is a monotonic map of the scores, so the ranking and the best threshold's accuracy stay the same. It changes what the numbers mean, not which side of a threshold a case falls on.

8. **Why quantile bins instead of uniform bins in the diagram?**
   With a 26.5% base rate, most predictions sit below 0.5 and uniform bins leave the high bins nearly empty, so their points are noise. Quantile bins put a similar number of customers in each bin.

9. **When would isotonic make things worse?**
   Small calibration sets. Each step needs enough points to be trusted; with a few hundred samples it chases noise, which shows up as worse log loss. That is why this repo compares sigmoid and isotonic instead of picking one.

10. **How does this connect to the business decision?**
    Calibrated probabilities let you compare expected value: if an offer costs 500 and a lost customer costs 5,000, you target anyone whose calibrated churn probability exceeds 500/5,000 = 0.1. Without calibration that comparison is meaningless.
