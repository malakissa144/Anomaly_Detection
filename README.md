# Credit Card Fraud Detection using Anomaly Detection

## Project Overview

This project detects potentially fraudulent credit card transactions. It is an **unsupervised anomaly detection** problem: the model learns what transactions usually look like, without using the fraud labels, and flags the ones that look unusual. The labels are used only to evaluate the results.

The main model is **Isolation Forest**. On the test set it catches **52% of fraud cases** with **17% precision**, while flagging only 303 of 56,962 transactions. One-Class SVM was also compared and performed better.

---

## Dataset

- **Source:** [Credit Card Fraud Detection (Kaggle)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (`creditcard.csv`)
- **Size:** 284,807 transactions, 31 columns
- **Features:** `Time`, `Amount` and `V1` to `V28` (anonymized PCA features)
- **Label:** `Class` (0 = normal, 1 = fraud)
- **Fraud rate:** 492 transactions, about 0.17%

The dataset is too large for this repository, so it is not included. Download it from Kaggle and place `creditcard.csv` in the project's root folder, next to `anomalyDetection.ipynb`.

---

## Project Structure

| File | Description |
|------|-------------|
| `anomalyDetection.ipynb` | The full analysis and models |
| `creditcard.csv` | Dataset (download it from Kaggle) |
| `requirements.txt` | Required packages and their versions |
| `images/` | Charts shown in this README |

---

## How to Run

1. Install Python 3.13.
2. Download `creditcard.csv` as described above.
3. Install the requirements:

```
pip install -r requirements.txt
```

4. Open `anomalyDetection.ipynb` and run all cells from top to bottom.

---

## Workflow

### 1. Data Exploration

We used `head()`, `shape` and `info()` to understand the data. There are **no missing values**, and all features are numeric.

### 2. Data Visualization

The classes are extremely imbalanced. The fraud bar is barely visible next to the normal one.

![Class distribution](images/class_distribution.png)

Comparing the two classes shows what makes fraud different. Each class is shown as a density, so the small fraud class stays visible.

![Fraud compared with normal](images/fraud_vs_normal.png)

| Feature | What the chart shows |
|---------|----------------------|
| V4 | Fraud tends to have higher values |
| V12, V14, V17 | Fraud tends to have lower and more spread out values |
| Amount | The two classes overlap, so amount alone does not separate them |

### 3. Data Preprocessing

`Class` is separated from the features, and the data is split with stratification:

| Set | Transactions | Used for |
|-----|--------------|----------|
| Training | 182,276 | Fitting the scaler and the model |
| Validation | 45,569 | Choosing the threshold |
| Test | 56,962 | Final evaluation |

`MinMaxScaler` is fitted on the training set only, which prevents **data leakage**.

### 4. Outlier Check

Boxplots show extreme values in several features. **They were not removed**, because unusual transactions may be exactly the fraud we want to detect.

### 5. Model Training

**Isolation Forest** isolates transactions with random splits. Unusual transactions need fewer splits, so they get a higher anomaly score. It was chosen because it needs no labels and handles large datasets well.

### 6. Threshold Selection

Instead of `contamination="auto"`, each transaction gets a score from `-score_samples()`. The cutoff is set on the validation set so that the **top 0.5%** of scores are flagged, and it is then applied to the test set.

---

## Results

### Model Evaluation

Isolation Forest on the test set:

| Metric | Result | Meaning |
|--------|--------|---------|
| Precision | 16.8% | Of the flagged transactions, how many were fraud |
| Recall | 52.0% | Of the fraud cases, how many were caught |
| F1 Score | 25.4% | Balance of precision and recall |
| Average Precision | 0.179 | How well fraud is ranked above normal, across all thresholds |
| Accuracy | 99.48% | Share of correct predictions |

Accuracy is misleading here. A model that never flags anything would reach **99.83%** accuracy and catch no fraud.

### Confusion Matrix

| | Predicted: normal | Predicted: fraud |
|---|---|---|
| **Actual: normal** | 56,612 | 252 |
| **Actual: fraud** | 47 | 51 |

![Confusion matrix](images/confusion_matrix.png)

### Precision-Recall Curve

![Precision-recall curve](images/precision_recall_curve.png)

### Effect of the Threshold

| Version | Flagged | Fraud caught (of 98) | False alarms | Precision | Recall |
|---------|---------|----------------------|--------------|-----------|--------|
| `contamination="auto"` | 1,968 | 83 | 1,885 | 4.2% | 84.7% |
| **Top 0.5% cutoff** | **303** | **51** | **252** | **16.8%** | **52.0%** |

The stricter cutoff removes most false alarms but misses more fraud. The best choice depends on the cost of a missed fraud compared with a false alarm. The first version was also trained on more data (227,845 transactions), because it had no validation set.

### Model Comparison

One-Class SVM was tested with the same split and the same 0.5% cutoff method. Because it is slow on large data, it was trained on a random sample of 10,000 transactions.

| Model | Fraud caught | False alarms | Precision | Recall | F1 Score | Average Precision |
|-------|--------------|--------------|-----------|--------|----------|-------------------|
| Isolation Forest | 51 | 252 | 16.8% | 52.0% | 25.4% | 0.179 |
| **One-Class SVM** | **62** | **240** | **20.5%** | **63.3%** | **31.0%** | **0.335** |

---

## Key Findings

- Fraud is very rare: about 0.17% of all transactions.
- Features such as V4, V12, V14 and V17 differ clearly between fraud and normal transactions.
- Choosing the threshold reduced false alarms from 1,885 to 252, at the cost of lower recall.
- One-Class SVM performed better than Isolation Forest in this experiment.

---

## Limitations and Future Work

- Both models still miss many fraud cases and raise several false alarms for each one caught.
- The 0.5% cutoff is a fixed choice. Other values could be compared on the validation set.
- Model settings were not tuned, and One-Class SVM was tested on only one training sample.
- Local Outlier Factor and other scaling methods could be tried.

---

## Technologies Used

- Python
- NumPy and Pandas
- Matplotlib
- Scikit-learn
- Jupyter (ipykernel)

---

## Conclusion

This project follows a complete anomaly detection workflow: exploration, visualization, preprocessing, training, threshold selection, evaluation and comparison. It shows that unsupervised models can find a good share of fraud without seeing any labels, but the number of missed cases and false alarms means they are not enough on their own.
