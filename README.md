# Flight Price Prediction

A reproducible linear-regression portfolio analysis of **300,153 listed Indian flights** (300,030 after price-outlier removal). The goal is to explain how airline, cabin class, stops, booking lead time, departure/arrival time, duration and route relate to the listed ticket price, and to compare a full OLS model with a compact top-five OLS model and non-OLS baselines.

The dataset comes from the ProjectPro Data Science workspace hands-on lab and is publicly hosted here: <https://daxg39y63pxwu.cloudfront.net/hands-on-labs/2874/flight-price-prediction-using-machine-learning/datasets/Flight_Price_Prediction.csv>. The repository's `data/raw/Flight_Price_Prediction.csv.gz` is a compressed copy of that CSV (ignored by git); `scripts/download_data.py` re-downloads the CSV, compresses it, and fetches the data dictionary when raw files are absent.

## Workflow

```mermaid
flowchart LR
    A[Raw CSV<br/>300,153 rows] --> B[Load and drop unnamed index]
    B --> C[Remove price outliers<br/>Tukey 1.5x IQR]
    C --> D[EDA figures]
    C --> E[One-hot encode categoricals<br/>exclude flight ID]
    E --> F[80/20 train/test split<br/>seed 42]
    F --> G[OLS m1: all features]
    G --> H[Rank features by<br/>standardized coefficient magnitude]
    H --> I[OLS m2: top 5 features]
    F --> J[scikit-learn LinearRegression<br/>same top 5 features]
    F --> K[Polynomial regression<br/>degree 2 and 3 on duration + days_left]
    G --> L[Metrics, tables, summary]
    I --> L
    J --> L
    K --> L
```

## Method

- **Data cleaning:** `flight` is dropped from predictors because it is a high-cardinality schedule identifier (e.g. `SG-8709`) that would not generalise as a meaningful explanatory variable. It is not used as a target or leak.
- **Outlier rule:** Tukey's 1.5×IQR fence on `price` gives bounds of -51,824 and 99,128. This removes 123 high-fare rows and leaves 300,030 rows. The rule is transparent but conservative at the top end, where business-class fares live.
- **Encoding:** categorical predictors are one-hot encoded with `drop_first=True`, including airline, source/destination city, departure/arrival time, stops and cabin class.
- **Split:** 80/20 random split with `random_state=42`. All preprocessing is fit on the training split only.
- **OLS m1:** statsmodels OLS on all encoded features plus an intercept.
- **Top-five selection (m2):** features are ranked by **standardised coefficient magnitude**, computed on the training split as `|beta_j| * std(x_j)` from the m1 fit (zero-variance columns are excluded). The five highest-magnitude features are refit with statsmodels OLS and an intercept as m2.
- **scikit-learn comparison:** `LinearRegression` is fit on the same training split and top-five design, and evaluated on the same test split.
- **Polynomial extension:** degree-2 and degree-3 `PolynomialFeatures` on the two numeric features `duration` and `days_left` only, with `LinearRegression`; this keeps the design small while testing nonlinearity in the continuous predictors.

## Results

### EDA highlights

- **Price distribution:** strongly right-skewed. Median listed price is about 5,772 for Economy and 53,164 for Business; Business fares are the main source of the high-price tail.
- **Booking lead time:** median price is highest very close to departure — 15,154 at 1 day left and 17,958 at 2 days left — and falls to about 6,000 once 20 or more days remain. The relationship is not perfectly monotonic in the raw data (7 days is about 12,990 and 15 days about 10,552).
- **Airline/route:** on the whole cleaned dataset, median price ranges from about 3,276 (AirAsia) and 4,453 (Indigo) to 11,520 (Air_India) and 15,512 (Vistara). The three busiest routes are Delhi→Mumbai (15,289 listings), Mumbai→Delhi (14,808) and Delhi→Bangalore (14,012); `reports/figures/busy_routes_airline.png` compares airline medians on those routes rather than mixing routes.
- **Timing:** median price is lowest for Late_Night departures (4,499) and Late_Night arrivals (4,867), and highest for Morning departures (8,112) and Evening arrivals (8,842). These are descriptive patterns, not causal effects.
- **Stops:** non-stop flights have a median price of 4,499 versus 7,958 for one stop and 8,280 for two or more stops in this dataset.
- **Figures:** `reports/figures/` contains price distribution, price by days before departure, price by departure time, and airline comparison on busy routes.

### Model comparison (actual run)

The table comes from `reports/metrics.json` and `reports/model_comparison.csv`. MAE/RMSE and test R² are evaluated on the held-out 20% test split; adjusted R² is reported for the statsmodels training fits.

| Model | MAE | RMSE | Test R² | Adjusted R² (OLS training) |
|---|---:|---:|---:|---:|
| OLS m1 (all encoded features) | 4,526.18 | 6,664.38 | 0.91295 | 0.91263 |
| OLS m2 (top 5 standardised features) | 4,604.31 | 6,856.85 | 0.90785 | 0.90764 |
| scikit-learn LinearRegression (top 5) | 4,604.31 | 6,856.85 | 0.90785 | — |
| Polynomial degree 2 (`duration`, `days_left`) | 18,714.42 | 21,653.58 | 0.0810 | — |
| Polynomial degree 3 (`duration`, `days_left`) | 18,719.52 | 21,652.56 | 0.0811 | — |

- **Training fit:** m1 training R² 0.91264 / adjusted R² 0.91263; m2 training R² 0.90765 / adjusted R² 0.90764. On the held-out test split, the full model explains about 0.5 percentage points more price variance than the top-five model (test R² 0.91295 vs 0.90785).
- **Selected top five by standardised magnitude:** `class_Economy` (20,776.8), `stops_zero` (2,465.0), `airline_Vistara` (1,998.2), `days_left` (1,756.8), `airline_Indigo` (733.4). Cabin class dominates, followed by non-stop status and airline brand.
- **OLS vs scikit-learn:** on the identical top-five design, statsmodels OLS and scikit-learn produce matching test predictions and errors (MAE 4,604.31, RMSE 6,856.85, R² 0.90785). A synthetic unit test also checks that OLS and sklearn coefficients/predictions match within numerical tolerance.
- **Polynomial baselines:** nonlinear terms only on duration and days_left perform poorly (test R² about 0.08–0.09) because they omit cabin class, stops and airline, which carry most of the explanatory signal.
- **Best evaluated model:** OLS m1 on all encoded features.

## Reproduce

```bash
# Optional: download raw CSV and dictionary if missing
.venv/bin/python scripts/download_data.py

# Run the full EDA + modelling pipeline (writes reports/)
.venv/bin/python scripts/run_analysis.py

# Run synthetic-data unit tests
.venv/bin/pytest -q
```

The prepared virtual environment lives at `.venv` and uses Python 3.13. Dependencies are listed in `requirements.txt`. In VS Code, open the project folder, select `.venv/bin/python` (the `.vscode/settings.json` already points to it), and use the **Run full flight price analysis** or **Run pytest** tasks.

## Project structure

```text
flight-price-prediction/
├── .vscode/                 # interpreter, pytest and task settings
├── data/raw/                # local raw CSV.gz and data dictionary (git-ignored)
├── reports/
│   ├── figures/             # EDA PNGs
│   ├── metrics.json         # machine-readable metrics
│   ├── model_comparison.csv # model table
│   └── summary.md           # concise narrative tables
├── scripts/
│   ├── download_data.py     # fetch public CSV + dictionary when missing
│   └── run_analysis.py      # end-to-end CLI
├── src/flight_price/
│   ├── data.py              # loading and IQR outlier removal
│   ├── eda.py               # EDA figures
│   └── modeling.py          # design matrix, standardised ranking, OLS/sklearn/poly
├── tests/test_project.py    # pytest unit tests with synthetic data
├── requirements.txt
└── README.md
```

## Limitations and next steps

- The random split can place near-duplicate listings (same route, airline and schedule) in both train and test, which may make test metrics optimistic. Use route-aware or time-based validation next.
- IQR trimming removes 123 high-price/business fares; this improves linear-model stability but changes the target population slightly.
- One-hot dummies can dominate standardised coefficient ranking; selection is training-only but should be interpreted with care, and collinearity among airline/class/city dummies remains.
- `flight` was excluded as an identifier; a target-encoded or frequency-encoded schedule feature could be tested with proper out-of-fold encoding.
- Add residual diagnostics, prediction intervals, regularised models (Ridge/Lasso) and a nonlinear tree-based benchmark for a stronger price-prediction comparison.
- Expand EDA to test price differences across arrival time and route-conditioned airline effects more formally.
