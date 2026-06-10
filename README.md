# 💳 Credit Scoring Model — 

A machine learning project that predicts the **creditworthiness** of loan applicants using financial and employment features. Three classifiers are trained, evaluated, and compared with rich visualisations.

---

## 📌 Project Overview

This project builds a binary classification pipeline to determine whether an applicant is **creditworthy (1)** or **not creditworthy (0)** based on features like income, credit score, debt, and employment history.

It covers the full ML workflow:
- Synthetic dataset generation with realistic financial features
- Feature engineering & encoding
- Model training & evaluation
- Visualisation of performance and feature importance

---

## 🗂️ Project Structure

```
credit-scoring-model/
│
├── credit_scoring.py          # Main script
├── 01_dataset_overview.png    # Dataset distributions & correlation heatmap
├── 02_model_performance.png   # Metric comparison, ROC curves, confusion matrix
├── 03_feature_importance.png  # Gini & permutation importance
├── 04_cross_validation.png    # 5-fold CV boxplots
└── README.md
```

---

## 📊 Dataset

A synthetic dataset of **2,000 applicants** generated with `numpy`, designed to mimic real-world credit data.

| Feature | Description |
|---|---|
| `Income` | Annual income ($) |
| `Debt` | Total existing debt ($) |
| `CreditScore` | Credit score (300–850) |
| `NumLatePays` | Number of late payments |
| `YearsEmployed` | Years at current/last job |
| `LoanAmount` | Requested loan amount ($) |
| `NumOpenAccounts` | Number of open credit accounts |
| `DebtToIncome` | Debt-to-income ratio |
| `EmploymentType` | Salaried / Self-Employed / Part-Time |

**Engineered features:** `IncomePerYear`, `LoanToIncome`, `CreditUtilization`, `PaymentReliability`

---

## 🤖 Models

| Model | Notes |
|---|---|
| Logistic Regression | Baseline linear model, trained on scaled features |
| Decision Tree | `max_depth=6`, interpretable splits |
| Random Forest | 150 estimators, `max_depth=10` — best performer |

---

## 📈 Evaluation Metrics

Each model is evaluated on a **25% held-out test set** using:
- Accuracy, Precision, Recall, F1-Score
- ROC-AUC score & ROC curve
- Confusion matrix (Random Forest)
- 5-fold cross-validation (ROC-AUC)

---

## 📉 Visualisations

| File | Contents |
|---|---|
| `01_dataset_overview.png` | Class distribution, income/DTI histograms, credit score dist., late payments boxplot, correlation heatmap |
| `02_model_performance.png` | Grouped bar chart of metrics, ROC curves, RF confusion matrix |
| `03_feature_importance.png` | Gini importance + permutation importance (Random Forest) |
| `04_cross_validation.png` | 5-fold CV ROC-AUC boxplots for all models |

---

## 🛠️ Installation & Usage

**1. Clone the repository**
```bash
git clone https://github.com/your-username/credit-scoring-model.git
cd credit-scoring-model
```

**2. Install dependencies**
```bash
pip install numpy pandas matplotlib seaborn scikit-learn
```

**3. Run the script**
```bash
python credit_scoring.py
```

All 4 chart files will be saved to your working directory automatically.

---

## 🧰 Tech Stack

- **Python 3.x**
- `numpy`, `pandas` — data generation & manipulation
- `scikit-learn` — modelling, metrics, cross-validation
- `matplotlib`, `seaborn` — visualisation

---

## 🎓 Internship Context

This project was completed as part of the **Machine Learning Internship at [CodeAlpha](https://codealpha.tech/)**.

**Task:** Credit Scoring Model  
**Intern:** Akila shree M
**Goal:** Build a classification model to assess applicant creditworthiness using financial features.

---

## 📄 License

This project is open-source and available under the [MIT License](LICENSE).
