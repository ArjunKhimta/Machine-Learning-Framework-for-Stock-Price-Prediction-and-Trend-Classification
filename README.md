<div align="center">

# 📈 ML Framework for Stock Price Prediction and Trend Classification

**Regression and classification models on a NIFTY 500 market snapshot: predicting each stock's last traded price and classifying whether it closed up or down.**

![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

</div>

---

## Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Pipeline](#pipeline)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Models and Metrics](#models-and-metrics)
- [Limitations](#limitations)
- [Roadmap](#roadmap)
- [License](#license)

## Overview

This project was built as the 2nd-year AI/ML task for the **SRM Quantum Computing Club**. It takes a one-day snapshot of all **NIFTY 500** constituents and builds two kinds of models:

| Task | Target | Models |
|---|---|---|
| **Regression** | `Last Traded Price` | Random Forest Regressor |
| **Classification** | Up / down day (`Percentage Change > 0`) | Linear SVM, Random Forest Classifier |

The script runs the whole flow: cleaning, feature encoding, training, and evaluation of both tasks.

## Dataset

`data/nifty_500.csv` holds **501 rows × 17 columns**, one row per NIFTY 500 company on a single trading day, across **21 industries**.

| Group | Columns |
|---|---|
| Identity | `Company Name`, `Symbol`, `Industry`, `Series` |
| Price | `Open`, `High`, `Low`, `Previous Close`, **`Last Traded Price`** |
| Daily change | `Change`, `Percentage Change` |
| Volume | `Share Volume`, `Value (Indian Rupee)` |
| Longer-term | `52 Week High`, `52 Week Low`, `365 Day Percentage Change`, `30 Day Percentage Change` |

`data/nifty_500_companies.txt` lists the constituent company names.

## Pipeline

```mermaid
flowchart LR
    A[nifty_500.csv] --> B[Clean<br/>to numeric + mean imputation]
    B --> C[One-hot encode<br/>Industry, Series]
    C --> D[Regression<br/>Random Forest → Last Traded Price]
    C --> E[Binary target<br/>Percentage Change > 0]
    E --> F[Linear SVM]
    E --> G[Random Forest Classifier]
    D --> H[RMSE · MAE]
    F --> I[Accuracy · Precision · Recall · F1]
    G --> I
```

1. **Cleaning**: converts `Change`, `Percentage Change`, `365 Day Percentage Change` and `30 Day Percentage Change` to numbers, and fills missing values with the column mean.
2. **Encoding**: one-hot encodes `Industry` and `Series`, using `drop_first=True` to avoid multicollinearity.
3. **Regression**: predicts `Last Traded Price` from all numeric and encoded features (company name and symbol excluded), using an 80/20 split with `random_state=42`.
4. **Classification**: builds a binary `Target Change` label (1 = price went up). A linear SVM and a Random Forest are trained and compared on the same split.

The full step-by-step write-up is in [`docs/methodology.md`](docs/methodology.md).

## Project Structure

```
Machine-Learning-Framework-for-Stock-Price-Prediction-and-Trend-Classification/
├── stock_price_pipeline.py      # End-to-end script: preprocessing, regression, classification
├── data/
│   ├── nifty_500.csv            # NIFTY 500 one-day market snapshot (501 × 17)
│   └── nifty_500_companies.txt  # List of constituent companies
├── docs/
│   └── methodology.md           # Detailed description of every step
├── requirements.txt
├── LICENSE
└── README.md
```

## Getting Started

```bash
git clone https://github.com/ArjunKhimta/Machine-Learning-Framework-for-Stock-Price-Prediction-and-Trend-Classification.git
cd Machine-Learning-Framework-for-Stock-Price-Prediction-and-Trend-Classification

python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt

python stock_price_pipeline.py
```

The script finds the dataset on its own path, so it runs from any working directory. It prints regression metrics first, then the SVM and Random Forest classification metrics.

## Models and Metrics

| Model | Task | Metrics reported |
|---|---|---|
| `RandomForestRegressor` | Price regression | RMSE, MAE |
| `SVC(kernel="linear")` | Up/down classification | Accuracy, Precision, Recall, F1 |
| `RandomForestClassifier` | Up/down classification | Accuracy, Precision, Recall, F1 |

About 58% of stocks in the snapshot closed up, so the classes are only mildly imbalanced.

## Limitations

This was an early learning project, and its framing has known weaknesses that the roadmap addresses:

- **Target leakage.** The regression features include `Open`, `High`, `Low` and `Previous Close`, which are almost identical to the `Last Traded Price` target. The classification features include `Change`, whose sign matches the label. Both tasks are therefore much easier than real forecasting, and the scores overstate predictive power.
- **Cross-sectional, not time-series.** The data is a single day across 500 companies, so the models learn relationships *between stocks on that day*, not how prices move over time.
- **Unscaled SVM inputs.** The linear SVM sees raw volumes and rupee values alongside small percentages, which slows convergence. Expect the SVM step to take several minutes.

## Roadmap

- [ ] Drop leaking features and re-evaluate both tasks
- [ ] Reframe as true forecasting on daily OHLCV history (predict day *t+1* from days ≤ *t*) with walk-forward validation
- [ ] Add feature scaling in a scikit-learn `Pipeline`
- [ ] Add baselines (previous close, majority class) for honest comparison
- [ ] Engineer technical indicators (returns, moving averages, RSI, volatility)

## License

This project is licensed under the [MIT License](LICENSE).

---

<div align="center">

Built by **Arjun Singh Khimta** · [GitHub](https://github.com/ArjunKhimta) · [LinkedIn](https://www.linkedin.com/in/arjunsinghkhimta)

</div>
