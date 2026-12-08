# FraudShield AI

**AI-powered credit card fraud detection and investigation prototype** built with Python, scikit-learn and Streamlit.

> Academic EDI project (first-year Data Science). A local prototype that connects a machine-learning risk score to a review workflow: score a transaction, flag it, open a case, record the decision.

---

## Table of Contents
1. [Problem Statement](#problem-statement)
2. [Features](#features)
3. [How It Works](#how-it-works)
4. [Dataset](#dataset)
5. [Model and Results](#model-and-results)
6. [Database Design](#database-design)
7. [Tech Stack](#tech-stack)
8. [Project Structure](#project-structure)
9. [Setup and Run](#setup-and-run)
10. [How to Use the App](#how-to-use-the-app)
11. [Project Status](#project-status)
12. [Limitations](#limitations)
13. [Future Scope](#future-scope)
14. [Team](#team)

---

## Problem Statement
Fraud detection is not only about predicting a label. Three issues make it hard:

- **Rare events:** fraud is about 0.172% of transactions, so accuracy alone is misleading (predicting "legit" for everything gives about 99.8% accuracy).
- **False alarms:** flagging legitimate transactions creates extra investigation work and annoys customers.
- **Workflow gap:** a useful system must connect a risk score to case review, history and reporting.

FraudShield AI demonstrates this end-to-end workflow using anonymized historical data and simulated transactions.

---

## Features

### 1. Transaction Simulator
- Replays real, labelled transactions from the dataset.
- Choose **Random legit** or **Random fraud**, then click **Replay transaction**.
- Shows the amount, the true label, the model's fraud probability and the decision.

### 2. AI Risk Engine
- A Random Forest model outputs a **fraud probability** between 0 and 1.
- A configurable **review threshold** (default `0.3`) converts the score into a decision:
  - score >= threshold: **Needs Review**
  - score < threshold: **Low Risk**
- Input is scaled with the same `StandardScaler` that was fitted during training.

### 3. Transaction History (Audit Trail)
- Every replayed transaction is saved to a local SQLite database.
- The **History** table shows ID, amount, true label, score, decision and timestamp (latest first).

### 4. Investigation Centre
- Every **Needs Review** transaction becomes a case.
- An investigator can pick a case, set its **status** and write **notes**:
  - Open
  - Under Review
  - Confirmed Fraud
  - False Alarm
- Status, notes and the update time are stored permanently in the database.

### 5. Human-in-the-loop by design
A model prediction is a **risk estimate, not proof of fraud**. The final decision always belongs to the human investigator.

> Planned features (batch test, analytics page, CSV export, input validation) are listed under [Project Status](#project-status).

---

## How It Works

```
creditcard.csv  ->  pick a labelled row  ->  StandardScaler  ->  Random Forest
                                                                      |
                                                              fraud probability
                                                                      |
                                              score >= 0.3 ?  Needs Review / Low Risk
                                                                      |
                                                     saved to SQLite (transactions)
                                                                      |
                                      Needs Review -> Investigation Centre (cases)
```

**Phase 1: training (offline, Google Colab)**
1. Load the dataset, split features (`X`) and target (`y = Class`).
2. Stratified train/test split so fraud ratio is the same in both parts.
3. Scale features (scaler fitted on training data only to avoid leakage).
4. Train Logistic Regression and Random Forest with `class_weight="balanced"`.
5. Evaluate with precision, recall, F1 and confusion matrix.
6. Save the chosen model and scaler with `joblib`.

**Phase 2: app (Streamlit)**
1. Load `rf_model.pkl` and `scaler.pkl`.
2. Replay a transaction, score it, apply the threshold.
3. Save the result and manage cases through SQLite.

---

## Dataset
**ULB / Worldline Credit Card Fraud Detection** (public, anonymized, from Kaggle).

| Item | Value |
|---|---|
| Transactions | 284,807 |
| Fraud cases | 492 (about 0.172%) |
| Features | `Time`, `V1`-`V28` (PCA-anonymized), `Amount` |
| Target | `Class` (0 = legit, 1 = fraud) |

The dataset is **not included** in this repository because of its size (about 150 MB, above GitHub's 100 MB file limit). Download `creditcard.csv` from Kaggle and place it in the project folder. No real card numbers or personal data are used.

---

## Model and Results

Two models were trained and compared on one held-out test split (56,962 transactions, of which 98 were fraud):

| Model | Threshold | False alarms | Fraud caught | Fraud missed | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.5 | 1,386 | 90 | 8 | 0.06 | 0.92 | 0.11 |
| Logistic Regression | 0.9 | 265 | 87 | 11 | 0.25 | 0.89 | 0.39 |
| Random Forest | 0.5 | 3 | 73 | 25 | 0.96 | 0.74 | 0.84 |
| **Random Forest (used in app)** | **0.3** | **7** | **83** | **15** | **0.92** | **0.85** | **0.88** |

**Key takeaways**
- Random Forest gives far fewer false alarms than Logistic Regression.
- Lowering the threshold raises recall (catches more fraud) at the cost of a few more false alarms. This **precision-recall trade-off** is the core idea of the project.
- Metrics reported are for the fraud class. Accuracy is deliberately not used as the main metric.

**Honest notes**
- Results come from a **single split** with only 98 fraud cases, so they can vary with a different split.
- The threshold (0.3) was explored on the test split to understand the trade-off. A stricter setup would tune it on a separate validation set and use the test set only once at the end.

---

## Database Design
SQLite file: `fraudshield.db` (created automatically on first run, not committed to Git).

**`transactions`**

| Column | Type | Description |
|---|---|---|
| id | INTEGER (PK) | Auto-increment transaction ID |
| amount | REAL | Transaction amount |
| actual_label | INTEGER | True label (0 legit, 1 fraud) |
| score | REAL | Model fraud probability |
| decision | TEXT | `Needs Review` or `Low Risk` |
| created_at | TEXT | Timestamp (ISO format) |

**`cases`**

| Column | Type | Description |
|---|---|---|
| transaction_id | INTEGER (PK) | Links to `transactions.id` |
| status | TEXT | Open / Under Review / Confirmed Fraud / False Alarm |
| notes | TEXT | Investigator notes |
| updated_at | TEXT | Last update time |

Cases with no saved record are shown as **Open** by default (via a `LEFT JOIN`).

---

## Tech Stack

| Tool | Purpose |
|---|---|
| Python | Core application and ML code |
| Pandas, NumPy | Data handling |
| Scikit-learn | Models, scaling, metrics |
| Streamlit | Interactive web UI |
| SQLite | Local storage for history and cases |
| Joblib | Saving and loading the trained model |
| Google Colab | Model training |
| Git and GitHub | Version control |

---

## Project Structure

```
FraudShield-AI/
├── app.py            # Streamlit app (simulator, history, investigation centre)
├── db.py             # SQLite functions (transactions and cases)
├── test_load.py      # Quick check that model and scaler load correctly
├── rf_model.pkl      # Trained Random Forest model
├── scaler.pkl        # Fitted StandardScaler
├── .gitignore        # Excludes dataset, database, caches
└── README.md
```

Not in the repo (create/download locally): `creditcard.csv`, `fraudshield.db` (auto-created).

---

## Setup and Run

**1. Clone the repository**
```bash
git clone https://github.com/tejas-ac/FraudShield-AI.git
cd FraudShield-AI
```

**2. Install dependencies**
```bash
pip install streamlit joblib pandas scikit-learn
```

**3. Add the dataset**
Download `creditcard.csv` from Kaggle ("Credit Card Fraud Detection") and place it in the project folder.

**4. Run the app**
```bash
streamlit run app.py
```
The app opens at `http://localhost:8501`.

**Version note:** the model was trained with scikit-learn 1.6.1. Loading it with a different version (for example 1.9.1) shows an `InconsistentVersionWarning`. The app still runs, but for exact reproducibility install the same version:
```bash
pip install scikit-learn==1.6.1
```

---

## How to Use the App
1. Choose **Random legit** or **Random fraud**.
2. Click **Replay transaction** to see the amount, true label, fraud probability and the decision.
3. Scroll to **History** to see every transaction that was scored.
4. In the **Investigation Centre**, pick a case, set its status, add notes and click **Save case**.
5. Replay several fraud examples. Most should be flagged **Needs Review**, and occasionally one is missed (recall is about 85%).

Legit examples are almost always **Low Risk**; false alarms are very rare (7 out of 56,864 legit test transactions), so you may need many replays to see one.

---

## Project Status

| Feature | Status |
|---|---|
| Data exploration and model training | Done |
| Model comparison (Logistic Regression vs Random Forest) | Done |
| Transaction simulator | Done |
| Risk score and threshold decision | Done |
| SQLite storage and History table | Done |
| Investigation Centre (status and notes) | Done |
| Batch test (fraud-heavy sample table) | Planned |
| Analytics page (metrics, confusion matrix, charts) | Planned |
| CSV report export | Planned |
| Input validation (NaN, negative amount, missing features) | Planned |
| Threshold tuning on a validation set | Planned |
| Comparison of team members' models | Planned |
| Automated tests (pytest) | Planned |

---

## Limitations
- Historical, anonymized data from 2013 may not represent modern transactions.
- Features `V1`-`V28` are PCA components and are not directly interpretable.
- Performance can change with data drift and with the chosen threshold.
- Results are from one train/test split with few fraud examples.
- The simulator replays dataset rows; there is no real card processing or bank integration.
- This is an academic prototype, not a production-certified payment control. A prediction is a risk estimate, not proof of fraud.

---

## Future Scope
- Analytics dashboard with confusion matrix and threshold slider
- CSV export of history and cases
- Cross-validation and hyperparameter tuning, plus gradient boosting models
- Explainability for flagged transactions
- Authentication and multi-user investigation workflow

---

## Team
| Name | Role |
|---|---|
| [Member 1] | ML Engineer |
| [Member 2] | Frontend Developer |
| [Member 3] | Backend / Data Engineer |
| [Member 4] | QA / Product Engineer |

EDI Instructor: [Instructor Name]
Department / Class: [Your Class]

---

*Educational project. Uses only public, anonymized data.*