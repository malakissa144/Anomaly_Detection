# 💳 Anomaly Detection in Credit Card Transactions

## 📌 Project Overview

This project uses **unsupervised machine learning** to detect potentially fraudulent credit card transactions.

The main objective is to identify transactions that behave differently from the majority without using the fraud label during model training.

The `Class` column is therefore hidden from the model and used only after training to evaluate how well the detected anomalies correspond to actual fraudulent transactions.

---

## 📊 Dataset

The project uses the **Credit Card Fraud Detection** dataset from Kaggle.

The dataset contains:

* **284,807 transactions**
* **31 columns**
* `Time` — time elapsed between transactions
* `Amount` — transaction amount
* `V1` to `V28` — anonymized PCA-transformed numerical features
* `Class` — actual transaction label:

  * `0` = Normal transaction
  * `1` = Fraudulent transaction

The dataset is highly imbalanced, with fraudulent transactions representing only a very small proportion of all transactions.

---

## 🔍 Exploratory Data Analysis

Exploratory Data Analysis was performed before training the anomaly detection model.

The analysis included:

* Inspecting the dataset shape and structure
* Checking data types
* Checking for missing values
* Visualizing the distribution of all numerical features
* Examining the `Time` and `Amount` distributions
* Examining the distribution of normal and fraudulent transactions
* Using boxplots to identify potential outliers

The dataset contained **no missing values**.

The `Amount` feature showed a strongly right-skewed distribution with some very large transaction values. Several of the PCA features also contained extreme observations.

These outliers were **not removed**, because unusual observations may represent the anomalies that the model is intended to detect.

---

## ⚖️ Preprocessing

The `Class` column was separated from the input features before model training:

```python
X = dataframe.drop(columns=['Class'])
y = dataframe['Class']
```

This ensures that the anomaly detection model does not have access to the actual fraud labels during training.

The data was first split into 80% training and 20% test sets (stratified by Class). The input features were then scaled using MinMaxScaler, fit on the training set only to avoid data leakage.

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

This transforms the numerical features to a comparable scale.

---

## 🌲 Isolation Forest

**Isolation Forest** was used as the unsupervised anomaly detection algorithm.

```python
isolation_forest = IsolationForest(
    contamination='auto',
    random_state=42
)
```

The model was trained using only the scaled training features and then used to predict on the test set:

```python
isolation_forest.fit(X_train_scaled)
predictions = isolation_forest.predict(X_test_scaled)
```

Isolation Forest originally returns:

* `1` = Normal
* `-1` = Anomaly

The predictions were converted to:

* `0` = Normal
* `1` = Anomaly

so that they could later be compared with the hidden `Class` labels.

---

## 🎯 Model Evaluation

After training was completed, the hidden Class labels of the test set were revealed and compared with the anomalies detected by Isolation Forest on the test set.

The model achieved:

| Metric    |     Result |
| --------- | ---------: |
| Accuracy  | **96.66%** |
| Precision |  **4.22%** |
| Recall    | **84.69%** |
| F1 Score  |  **8.03%** |

A confusion matrix was also used to examine the model's predictions in more detail.

---

## 🧠 Results and Insights

The most important result is the model's **84.69% recall**.

This means that Isolation Forest successfully detected approximately **approximately 85% of the actual fraudulent transactions**.

However, the model achieved only **4.22% precision**. This means that many transactions identified as anomalies were actually normal transactions.

Therefore, the model demonstrates the following tradeoff:

> **Isolation Forest detects a large proportion of fraudulent transactions, but it also produces many false-positive fraud alerts.**

The F1 score is consequently low because it balances the high recall with the low precision.

Although the model achieved **96.66% accuracy**, accuracy is not the most informative metric for this dataset because the classes are extremely imbalanced. Since most transactions are normal, a high overall accuracy can be achieved even when fraud detection performance is limited.

---

## 💡 Key Findings

* Credit card fraud is extremely rare compared with normal transactions.
* Transaction amounts are strongly right-skewed.
* Several features contain extreme values that may be useful for anomaly detection.
* Isolation Forest can identify unusual transactions without using fraud labels during training.
* The model detected approximately **85% of actual fraud cases**.
* The model generated many false positives, resulting in low precision.
* Precision, recall, F1-score, and the confusion matrix provide more meaningful information than accuracy alone for this imbalanced dataset.

---

## 🛠️ Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Scikit-learn
* Jupyter Notebook / VS Code

---

## 📁 Project Structure

```text
Anomaly-Detection/
│
├── anomalyDetection.ipynb
├── creditcard.csv
└── README.md
```

> The dataset may be excluded from the GitHub repository due to its size and downloaded directly from Kaggle instead.

---

## 🚀 Possible Improvements

Future improvements could include:

* Tuning the Isolation Forest `contamination` parameter
* Comparing Isolation Forest with **One-Class SVM**
* Experimenting with alternative scaling techniques
* Analyzing the characteristics of detected anomalies in greater detail
* Comparing precision, recall, and F1-score across different anomaly detection approaches

---

## 🏁 Conclusion

This project demonstrates how unsupervised learning can be used to identify potentially fraudulent credit card transactions without exposing the model to fraud labels during training.

Isolation Forest achieved **high recall (84.69%)**, showing that it was able to detect most fraudulent transactions. However, its **low precision (4.22%)** indicates that many normal transactions were also flagged as anomalies.

The results demonstrate an important challenge in real-world fraud detection: detecting rare fraudulent behavior while minimizing false alarms.

Overall, the project shows both the usefulness and limitations of unsupervised anomaly detection when applied to a highly imbalanced financial dataset.
