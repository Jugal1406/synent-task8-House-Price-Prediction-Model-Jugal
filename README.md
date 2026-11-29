# 🏠 Smart House Price Valuation Dashboard

## 🔹 Project Overview
An end-to-end Machine Learning & Market Analytics application that predicts residential property prices using the Ames Housing dataset (`train.csv`). The project covers **Exploratory Data Analysis (EDA)**, **statistical feature selection**, a **Linear Regression → XGBoost Gradient Boosting** pipeline, and an interactive **Streamlit Smart Dashboard** (`app2.py`).

---

## 🔹 Dataset
- **Source:** Kaggle — *House Prices: Advanced Regression Techniques*
- **File:** `train.csv` (1,460 properties, 81 raw columns)
- **Target Variable:** `SalePrice`

---

## 🔹 Exploratory Data Analysis (EDA)
Based on the data analysis in [`house_price_predictions.ipynb`](house_price_predictions.ipynb):
1. **Missing Value Profiling & Imputation:** Identified 19 columns with missing values; imputed numeric columns with column mean and categorical columns with `"Unknown"`.
2. **Target Skewness Analysis:** `SalePrice` is right-skewed (`skew = 1.88`), while `log1p(SalePrice)` is nearly symmetric (`skew = 0.12`).
3. **Correlation & Multicollinearity:** Selected the top 6 numeric predictors correlated with `SalePrice`, while noting collinearity between `GarageCars`/`GarageArea` (`r = 0.88`) and `TotalBsmtSF`/`1stFlrSF` (`r = 0.82`).
4. **Outlier Detection:** Highlighted extreme `GrLivArea > 4000` sq ft homes with unusually low `SalePrice` (`< $300,000`).
5. **Categorical ANOVA Testing:** Evaluated 10 key categorical features using boxplots and One-Way ANOVA (`f_oneway`), confirming strong statistical significance (`p < 0.005`) for `Neighborhood`, `ExterQual`, `BsmtQual`, `KitchenQual`, `SaleCondition`, `MSZoning`, `HouseStyle`, `GarageQual`, and `CentralAir`.

---

## 🔹 Selected Features (16 Features)
- **Numeric (6):** `OverallQual`, `GrLivArea`, `GarageCars`, `GarageArea`, `TotalBsmtSF`, `1stFlrSF`
- **Nominal Categorical (6):** `MSZoning`, `Street`, `Neighborhood`, `HouseStyle`, `CentralAir`, `SaleCondition`
- **Ordinal Categorical (4):** `ExterQual`, `BsmtQual`, `KitchenQual`, `GarageQual` (ordered: `Unknown < Po < Fa < TA < Gd < Ex`)

---

## 🔹 Machine Learning Pipeline & Model Comparison
A unified `ColumnTransformer` (`StandardScaler` + `OneHotEncoder` + `OrdinalEncoder`) feeds into:
1. **Linear Regression** (Baseline)
2. **XGBoost Regressor (`XGBRegressor`)** (Gradient Boosting to capture non-linearities and feature interactions)

| Model | MAE | RMSE | R² Score | Variance Explained |
| :--- | :---: | :---: | :---: | :---: |
| **Linear Regression (Baseline)** | \$21,140.78 | \$34,942.97 | 0.8408 | 84.08% |
| **XGBoost (Default)** | \$18,437.98 | \$28,413.08 | 0.8947 | 89.47% |
| **XGBoost (Tuned)** | **\$17,313.74** | **\$27,250.46** | **0.9032** | **90.32%** |

> The tuned **XGBoost Regressor** reduces RMSE by **\$7,692.51** and improves R² from **84.08% to 90.32%** over Linear Regression. The final pipeline is exported to `house_price_model.pkl`, with metrics saved in `model_metrics.json`.

---

## 🔹 Smart Streamlit Dashboard (`app2.py`)
The Streamlit UI is designed as a multi-tab smart analytics dashboard:
- **Top KPI Strip:** Real-time Estimated Market Value, Price per Sq Ft, Model R² Score, and Model RMSE.
- **🎯 Valuation & Comparables:** Live property valuation with ±1 RMSE range, market price distribution position, property profile summary, and top 5 comparable homes in the selected neighborhood.
- **📊 EDA & Market Insights:** Interactive Plotly visualizations for Living Area vs. Sale Price, Neighborhood median rankings, Kitchen Quality impact, and log-transformed `SalePrice` distribution.
- **🧠 Model & Feature Importance:** Side-by-side Linear Regression vs. XGBoost performance charts and Top 15 XGBoost feature importances.

---

## 🔹 Running Locally
```bash
pip install -r requirements.txt
streamlit run app2.py
```
