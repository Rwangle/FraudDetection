# Does identity data really improve fraud detection?

For our best model, adding identity data (device, browser, IP) appeared to raise fraud-detection performance (PR-AUC) by about 14 points. Most of that gain was **selection bias**. Compared on the same transactions, identity features added only about 2.5 points.

Team project (4 people) for ISyE 7406, Data Mining and Statistical Learning, Georgia Tech, Fall 2025.

## The question

Only about 25% of transactions in the [IEEE-CIS Fraud Detection dataset](https://www.kaggle.com/competitions/ieee-fraud-detection/data) have identity information. Is it worth training on far fewer rows to use it?

## The approach

Comparing "all transactions" with "transactions plus identity" changes two things at once: the features and the rows. We added a third dataset to separate them.

| Dataset | Rows | Features |
|---|---|---|
| Full transactions | ~590,000 | Transaction only |
| Transaction subset | ~144,000 (rows that have identity data) | Transaction only |
| Combined | Same ~144,000 rows | Transaction + identity |

- **Subset vs. combined** isolates the effect of the identity features.
- **Full vs. subset** shows the effect of which rows were kept.

## Results

PR-AUC from 5-fold stratified cross-validation. PR-AUC suits this problem because fraud cases are rare.

| Model | Full transactions | Transaction subset | Combined | Gain from identity features |
|---|---|---|---|---|
| CatBoost | 0.783 | 0.894 | **0.919** | +0.025 |
| LightGBM | 0.713 | 0.833 | 0.851 | +0.019 |
| XGBoost | 0.576 | 0.816 | 0.812 | -0.004 |
| Random Forest | 0.544 | 0.733 | 0.736 | +0.003 |

Every model improved sharply just by moving to the rows that have identity data, before any identity features were added. Those transactions are easier to classify. A likely reason is how identity data was collected, which is worth investigating before paying to collect more of it.

## Handling missing data

Missing values can themselves signal fraud, so the shared cleaning step:

- adds a missing-value flag to every column with at least 20% missing
- drops columns with at least 90% missing, but keeps their flags
- fills remaining numeric gaps
- encodes categories by size: 0/1 for two values, one-hot for 3 to 10, frequency for more than 10

## My role

I led the experiment design, including the three-dataset comparison and the approach to missing identity data, and wrote the project report.

## What's in this repo

| File | Contents |
|---|---|
| `Full_Data_Processing.ipynb` | Data cleaning, encoding, and the Random Forest model with tuning and cross-validation |
| `Full_Data_Processing.py` | Data cleaning and exploratory analysis |
| `Clean_trainID_final.ipynb` | Identity data cleaning |
| `FDproject_Roger.R` | Early data exploration and cleaning in R |
| `XGBoost.ipynb` | XGBoost model (the saved output is from an early test run, not the final results) |
| `LightGBM_Melody.ipynb` | LightGBM model |
| `CatBoost_model.py` | CatBoost model, from the project report. It expects cleaned CSV files that are not in this repo; the names are listed at the top of the script. |

## Running it

1. Download `train_transaction.csv` and `train_identity.csv` from the [Kaggle competition page](https://www.kaggle.com/competitions/ieee-fraud-detection/data) and put them in the repo folder. The data is not included here.
2. Install the packages: `pip install pandas numpy scikit-learn matplotlib seaborn xgboost lightgbm catboost jupyter`
3. Start with `Full_Data_Processing.ipynb`, then open the model notebooks. Some notebooks use different file names or paths, so update those first.

## Limitations

- Model rankings are approximate. Random Forest and LightGBM were cross-validated on a 25% sample to save computing time, and tuning was limited.
- CatBoost and LightGBM used each validation fold for early stopping, so their scores are slightly optimistic.
- Most features are anonymized, which limits what we can say about why a transaction looks fraudulent.
