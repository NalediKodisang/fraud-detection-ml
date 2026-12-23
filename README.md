# AI Fraud Detection System

A machine-learning project developed using **Python, Pandas and Scikit-learn** to identify potentially fraudulent financial transactions. The project uses Random Forest classification to distinguish between legitimate and fraudulent transactions and explores how class weighting affects model performance when working with highly imbalanced data.

## Project Overview

Financial fraud detection is a challenging machine-learning problem because fraudulent transactions typically represent a very small proportion of all transactions.

This project explores how supervised machine learning can identify suspicious transaction patterns using historical credit card transaction data.

Two Random Forest configurations are trained and evaluated:

- **Normal Random Forest:** Uses the default class weighting.
- **Balanced Random Forest:** Uses `class_weight="balanced"` to give greater weight to the minority fraud class during training.

Their performance is compared using precision, recall, F1-score and confusion matrices.

## Dataset

This project uses the **Credit Card Fraud Detection dataset by ULB (Machine Learning Group)**, available on Kaggle.

**Dataset:** [Credit Card Fraud Detection – Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

Dataset characteristics:

- Original dataset: 284,807 transactions.
- Transactions remaining after duplicate removal: 283,726.
- Fraudulent transactions after cleaning: 473.
- Legitimate transactions after cleaning: 283,253.
- Fraud class: `1`
- Legitimate class: `0`

The dataset contains 30 input features and one target column (`Class`).

The features include:
- `Time`: Time elapsed between transactions.
- `Amount`: Transaction amount.
- `V1` to `V28`: Anonymised features produced through Principal Component Analysis (PCA).
- `Class`: Transaction classification (0 = legitimate, 1 = fraud).

**Note:** The dataset is historical and represents transactions collected over two days in September 2013.

## Technologies Used

- **Python** – Main programming language.
- **Pandas** – Data loading, exploration and preparation.
- **Matplotlib** – Data visualisation.
- **Scikit-learn** – Machine-learning models and evaluation.
- **Random Forest Classifier** – Supervised classification algorithm.

## Project Workflow

### 1. Data Loading and Exploration

- Loaded the transaction dataset using Pandas.
- Checked the number of records.
- Inspected missing values.
- Identified duplicate rows.
- Examined the distribution of legitimate and fraudulent transactions.

### 2. Data Preparation

- Removed exact duplicate rows.
- Separated the input features (`X`) from the target variable (`y`).
- Used an 80/20 training and testing split.
- Applied stratified sampling to preserve the class distribution in both sets.

### 3. Model Training

Trained two Random Forest classifiers using the same training and testing data.

| Model | Configuration |
|---|---|
| Normal Random Forest | Default class weighting |
| Balanced Random Forest | `class_weight="balanced"` |

Both models use 50 decision trees and a random state of 42.

### 4. Model Evaluation

The models were evaluated using:

- **Precision:** Measures how many transactions predicted as fraudulent were actually fraudulent.
- **Recall:** Measures how many actual fraudulent transactions were correctly identified.
- **F1-score:** Provides a balance between precision and recall.
- **Confusion Matrix:** Shows correct and incorrect classifications.
- **Feature Importance:** Identifies the features the model relied on most when making predictions.
- **Precision-Recall Curve:** Visualises the trade-off between precision and recall at different classification thresholds.

## Results

The following results were obtained using the held-out test set.

| Evaluation Metric | Normal Model | Balanced Model |
|---|---:|---:|
| Precision | 97.2% | 98.5% |
| Recall | 72.6% | 69.5% |
| F1-score | 83.1% | 81.5% |
| Fraud cases detected | 69 of 95 | 66 of 95 |
| False alarms | 2 | 1 |

### Results Analysis

The Normal Random Forest achieved a higher recall and F1-score, identifying 69 out of 95 fraudulent transactions in the test set.

The Balanced Random Forest achieved slightly higher precision and produced fewer false alarms, but detected fewer fraudulent transactions.

This comparison demonstrates that adjusting class weights does not automatically improve every evaluation metric. The choice of model depends on the balance between detecting fraudulent transactions and minimising false alarms.

### Feature Importance

The five most important features identified by each model were:

**Normal Random Forest:**
1. V14
2. V17
3. V12
4. V10
5. V16

**Balanced Random Forest:**
1. V14
2. V10
3. V17
4. V4
5. V3

Feature importance indicates which inputs contributed most to the trained models' predictions. It does not establish that these features cause fraudulent activity.

## Visualisations

The project generates the following charts in the `images/` directory:

- Fraud distribution.
- Normal model confusion matrix.
- Balanced model confusion matrix.
- Normal model precision-recall curve.
- Balanced model precision-recall curve.
- Normal model feature importance.
- Balanced model feature importance.

## Project Structure

```text
fraud-detection-ml/
│
├── data/
│   └── creditcard.csv
│
├── images/
│   ├── fraud_distribution.png
│   ├── confusion_matrix_normal.png
│   ├── confusion_matrix_balanced.png
│   ├── precision_recall_normal.png
│   ├── precision_recall_balanced.png
│   ├── feature_importance_normal.png
│   └── feature_importance_balanced.png
│
├── fraud_detection.py
├── .gitignore
└── README.md
```

The raw dataset is excluded from GitHub because of its size. Download it from Kaggle and place `creditcard.csv` inside the `data/` directory before running the project.

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/NalediKodisang/fraud-detection-ml.git
```

### 2. Navigate to the project folder

```bash
cd fraud-detection-ml
```

### 3. Install the required libraries

```bash
pip install pandas matplotlib scikit-learn
```

### 4. Download the dataset

Download the [Credit Card Fraud Detection dataset from Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).

Extract `creditcard.csv` into the project's `data/` directory.

### 5. Run the project

```bash
python fraud_detection.py
```

The evaluation results will be displayed in the terminal, and the generated visualisations will be saved in the `images/` directory.

## Limitations

- The dataset represents historical transactions from September 2013 and may not reflect current fraud patterns.
- The PCA-transformed features are anonymised, limiting their direct business interpretation.
- The evaluation is based on a single stratified train/test split.
- The model is an experimental machine-learning implementation and has not been deployed in a production banking environment.

## Purpose

The purpose of this project is to explore the application of machine learning in financial fraud detection, compare classification approaches for imbalanced data and understand how model evaluation metrics can support informed decisions when identifying potentially fraudulent transactions.

## Author

**Naledi Kodisang**

- [GitHub](https://github.com/NalediKodisang)
- [LinkedIn](https://www.linkedin.com/in/naledi-kodisang-37086729b/)
- [Portfolio](https://naledikodisang.github.io/Portfolio-Website/)
