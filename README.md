# Credit risk: an honest evaluation

Credit risk modelling from a Machine Learning course workshop (Mackenzie): predict whether a credit card client is a good or bad payer, building the label from the payment history and handling a heavily imbalanced target.

This version **reworks the evaluation**. The original approach reported 91% accuracy, but that number came from the test setup, not from the model. The notebook shows the problem, fixes it, and reports what the data can actually predict.

## Findings

| | Result |
|---|---|
| Original recipe (SMOTE also on the test set) | accuracy **0.91** |
| Same model on a real test set | precision **0.05**, recall **0.12** for bad payers, PR-AUC 0.043 (base rate 0.015) |
| Duplicated people | 33,320 of 36,457 rows share their profile with another row (9,728 distinct profiles) |
| Random split vs split by person (random forest) | ROC-AUC **0.75 → 0.59**, PR-AUC 0.144 → 0.033 |
| Best leak-free result | PR-AUC 0.05 (base rate 0.017); 36% of bad payers inside the riskiest 20% of clients (random: 20%) |

- **Evaluation leak.** SMOTE on the test set means half of the "bad payers" being scored are synthetic.
- **Data leak.** The same person appears under several IDs. With a random split, the model is tested on people it has already seen.
- **Honest result.** Once both are fixed, the profile data carries only a weak signal (ROC-AUC 0.53-0.59 across four models).
- **The label is a design choice.** With "30+ days late" there are 4,291 positives and ROC-AUC 0.50; with 60+ days (616) and 90+ days (302) the signal is weak but present (0.58-0.59).

## What is in the notebook

1. Label: bad payer = 60+ days late in any month.
2. Duplicate profiles and label conflicts between copies.
3. The original approach, reproduced, and the same model on a real test set.
4. Leak-free evaluation: `StratifiedGroupKFold` by person, balancing only inside training, PR-AUC / ROC-AUC / capture in the top 20%. Four models: logistic regression, random forest, XGBoost (class weights) and gradient boosting + SMOTE (train only).
5. Random split vs split by person.
6. Three label definitions (30+, 60+, 90+ days).

## Run it

```bash
pip install -r requirements.txt
# put the two CSVs in data/ (see data/README.md)
jupyter notebook credit_risk_analysis.ipynb
```

The notebook takes about 2 minutes. Seeds are fixed.

## Limitations

- Profile data only. No behavioral features from the payment history, and no time-based split.
- Grouping by identical profile is a proxy for "same person"; there is no real person ID in the data.
- The SMOTE comparison is not controlled: the SMOTE model uses a different learner from the class-weight models.

## Author

[Diego Sugai](https://github.com/DiegoSugai)
