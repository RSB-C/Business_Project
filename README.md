# Business_Project


# Rossmann Daily Sales Forecasting

Forecasts the daily sales of 1,115 Rossmann drug stores six weeks ahead, compares a simple baseline with two machine learning models, and serves the result in a small Streamlit application that store managers can use to plan the next six weeks.

## 1. Problem definition

| | |
|---|---|
| **Business problem** | Rossmann operates over 3,000 drug stores in 7 European countries. Store managers must predict daily sales up to six weeks in advance to schedule staff, order stock and plan cash. Today these forecasts are made by hand, so their quality varies widely between stores and managers. Under forecasting leaves shelves empty and queues long over forecasting wastes staff hours and ties up stock. |
| **Who needs the solution** | Store managers (rosters, ordering), regional/area managers (comparing stores, setting targets), supply chain and replenishment planners (distribution centre volumes), and the marketing team (judging promotion uplift). |
| **Dataset** | Kaggle competition *Rossmann Store Sales*: <https://www.kaggle.com/competitions/rossmann-store-sales/data>. `train.csv` has 1,017,209 daily rows (store, date, sales, customers, open flag, promotion, state and school holidays) from 1 Jan 2013 to 31 Jul 2015; `store.csv` has one row per store (type, assortment, competition distance and opening date, continuous "Promo2" promotion). `test.csv` covers 1 Aug to 17 Sep 2015 without sales. |
| **Prediction objective** | Supervised regression: predict `Sales` (EUR) for each open store on each day of the next 6 weeks, using only information known in advance (calendar, planned promotions and opening days, store attributes, the store's past sales). |
| **Success measure** | Primary metric **RMSPE** (root mean squared percentage error, the official competition metric) on a time based hold out of the last 6 weeks. Success = (1) the best model beats the baseline by a statistically reliable margin (paired bootstrap 95% CI excludes 0) and (2) RMSPE < 0.15, i.e. a typical daily error of a few hundred euros per store. Also reported: RMSE, MAE, MAPE, share of days within +/-10%, total bias and R2. |

## 2. Project structure

```
project/
├── data/
│   ├── raw/                  # Kaggle CSVs (not committed -> see "Dataset")
│   └── processed/            # validation report, hold out predictions, future forecast
├── notebooks/
│   ├── 01_eda.ipynb          # exploratory analysis (imports src/)
│   └── 02_modelling.ipynb    # runs the pipeline, critical evaluation, conclusion
├── src/
│   ├── config.py             # reads config.yaml
│   ├── pipeline.py           # end to end pipeline (entry point)
│   ├── app.py                # Streamlit application
│   ├── data/                 # download.py, load.py, validate.py, clean.py
│   ├── features/             # build.py time split and feature engineering
│   ├── models/               # models.py baseline, ridge, gradient boosting
│   └── evaluation/           # metrics.py (metrics, bootstrap, error analysis), plots.py
├── tests/                    # pytest suite on synthetic data in the Kaggle schema
├── models/                   # trained models, metrics.json, figures/
├── README.md
├── requirements.txt
└── config.yaml               # all paths, split and model settings
```

All final logic lives in `src/`; the notebooks only import and call it.

## 3. Installation

Python 3.10 or newer.

```bash
cd project
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 4. Dataset

The data comes from the Kaggle competition [Rossmann Store Sales](https://www.kaggle.com/competitions/rossmann-store-sales/data). Kaggle's rules do not allow redistributing it, so it is not in the repository.

1. Sign in to Kaggle and accept the competition rules once at <https://www.kaggle.com/competitions/rossmann-store-sales/rules>.
2. Put your API token in `~/.kaggle/kaggle.json` (Kaggle > Settings > API > Create New Token).
3. Download with kagglehub:

```bash
python -m src.data.download
```

This calls `kagglehub.competition_download('rossmann-store-sales')` and copies `train.csv`, `store.csv` and `test.csv` into `data/raw/`. Alternatively, download the zip from the Kaggle page and unzip the three CSVs into `data/raw/`.

## 5. How to run

```bash
# 1. Full pipeline: validate, clean, build features, train 3 models, evaluate, plot,
#    then refit on all history and forecast the Kaggle test period
python -m src.pipeline                 # about 1-3 minutes on a laptop

#    quick check on 100 random stores
python -m src.pipeline --sample 100

# 2. Application
streamlit run src/app.py               # opens http://localhost:8501

# 3. Notebooks
jupyter notebook notebooks/

# 4. Tests
pytest -q
```

## 6. Pipeline

| Step | Where | What it does |
|---|---|---|
| Data loading | `src/data/load.py`, `download.py` | Reads the CSVs with explicit dtypes (`StateHoliday` mixes `0` and `"0"` in the raw file). |
| Data validation | `src/data/validate.py` | Required columns, no duplicate store days, non negative sales, `DayOfWeek` matches `Date`, binary flags, known category codes, every store in `store.csv`; warns on nulls, closed days with sales, open days with zero sales and stores with calendar gaps. Report saved to `data/processed/validation_report.json`. |
| Data cleaning | `src/data/clean.py` | Normalises holiday codes; drops closed days and zero sales days from training (closed = 0 sales by definition; the metric ignores them); missing competition distance = "no competitor" (100 km + `HasCompetitor` flag); Promo2 fields emptied for stores not in Promo2. |
| Feature engineering | `src/features/build.py` | Calendar (year, month, day, week, day of year, weekday); promotion and Promo2 (weeks since joining, restart month); competition (log distance, months since opening); closures (days since / until the store was last / next closed); per-store statistics learned **on the training period only** (mean and std of log sales, mean by weekday, promo uplift). `Customers` is excluded: it is only known after the day (leakage). |
| Exploratory analysis | `notebooks/01_eda.ipynb` | Distribution, seasonality, weekday, promo, store type, competition, closures, data gaps. |
| Baseline | `src/models/models.py` | Median sales of the same store, weekday and promo status. |
| Improved models | `src/models/models.py` | Ridge regression on log sales (one-hot categoricals, scaled numerics) and HistGradientBoosting on log sales with native categorical support and early stopping. |
| Evaluation | `src/evaluation/metrics.py` | Time-based split (last 6 weeks held out), RMSPE/RMSE/MAE/MAPE/R2/within-10%/bias, store-level paired bootstrap, error by store type, promo, weekday, holidays, worst stores, permutation importance. |
| Visualisation | `src/evaluation/plots.py` | PNGs in `models/figures/`. |
| Application | `src/app.py` | Streamlit: model performance, per-store hold-out explorer, 6-week "what-if" planner with promotion weeks and Sunday opening. |

## 7. Expected output

After `python -m src.pipeline`:

* `models/baseline.joblib`, `ridge.joblib`, `gradient_boosting.joblib`, `final_model.joblib` (+ store statistics)
* `models/metrics.json` - all metrics, bootstrap results, error breakdowns, worst stores, feature importance
* `models/figures/*.png` - model comparison, hold-out actual vs forecast, error by store type and weekday, error distribution, example stores, feature importance
* `data/processed/validation_report.json`, `holdout_predictions.csv`, `future_forecast.csv` (1 Aug - 17 Sep 2015)
* console log ending in `done. best model: ...`

## 8. Results

Trained on 804,056 open store-days up to 19 Jun 2015 and evaluated on 40,282 open store days from 20 Jun to 31 Jul 2015 (all 1,115 stores). Full numbers are in `models/metrics.json`.

| Model | RMSPE (primary) | RMSE (EUR) | MAE (EUR) | Within +/-10% ("accuracy") | Bias | R2 | Main limitation |
|---|---|---|---|---|---|---|---|
| Baseline: store x weekday x promo median | 0.145 | 1,149 | 766 | 56.2% | -4.3% | 0.859 | Ignores seasonality, closures and trends under forecasts the busy days after a closure |
| Model 1: Ridge regression | 0.164 | 1,191 | 828 | 51.4% | +0.8% | 0.848 | Additive in log space, so it cannot learn store-specific promo or weekday effects; *worse* than the baseline |
| **Model 2: Gradient boosting** | **0.116** | **837** | **570** | **68.0%** | **-0.05%** | **0.925** | Cannot foresee one-off events (clearance sales, re openings); no uncertainty estimate |

### Critical evaluation

**Why these metrics.** 

RMSPE is the official competition metric and is relative a EUR 500 miss matters more for a small store than for a large one, which is how managers judge a forecast. Squaring punishes the large misses that cause empty shelves or idle staff. RMSE and MAE give the error in euros, "within +/-10%" is the closest thing to accuracy for a regression task, and bias shows whether a model consistently over or under orders. Classification metrics such as precision and recall do not apply because the target is a continuous amount.

**Best model.** Gradient boosting wins on every metric. It cuts RMSPE by 20% relative to the baseline (0.145 to 0.116) and MAE by EUR 195 per store day. Its bias is almost exactly zero.

**Is the improvement meaningful?** 

Yes. A paired bootstrap that resamples whole stores 1,000 times gives an RMSPE reduction of 0.029, with a 95% CI of 0.025 to 0.033. Gradient boosting beat the baseline in 100% of resamples. At the planning level, the store's 6 week total is off by a median of 2.6%, against 5.5% for the baseline. The chain's daily total is off by 3.6%, against 6.4%. Ridge regression is *significantly worse* than the baseline (CI -0.022 to -0.017). A single global linear model cannot express "this store reacts to promotions more than that one", which the baseline's per store lookup table gets for free. More complex is not automatically better.

**Where the model fails.**
* **One off events.** The two worst stores account for a visible part of the error. Without them, RMSPE drops from 0.116 to 0.112. Store 292 had a three day sales burst of up to 5x normal before a long closure, which looks like a clearance sale before refurbishment. Store 909 had a similar spike around a mid July closure. Nothing in the data announces these events.
* **Refurbished stores.** The 181 stores with history gaps have an RMSPE of 0.129, against 0.114 for the rest.
* **Weekends.** Errors are highest on Saturdays (0.134) and on the few Sunday open stores (0.139), where volumes are smaller and more irregular.
* **Store type a**, the largest group, is the hardest (0.126). Type b stores are the easiest (0.100).
* **What drives the forecast.** Permutation importance says the forecast is driven mostly by the store's own weekday level, then promotions, then the days since the last closure. That last feature captures the rush after Sundays and public holidays.

**Useful to the business?** 

Mostly yes. The model meets the success target (RMSPE < 0.15, a reliable improvement over the baseline). Two thirds of store days are within +/-10%, and 6 week store totals are within about 3%. That is precise enough for weekly rosters and for replenishment volumes at the distribution centre. It is not precise enough to plan individual days at stores with planned closures or events. Managers should adjust those days by hand, which is why the app shows the forecast day by day.

**Assumptions and bias.** The model assumes promotions, opening days and holidays are known in advance. It has been tested only on a summer window. It learns correlation, not cause: stores near competitors sell more because they are in busy city centres. The data covers only German stores in 2013 to 2015.

**Additional data that would help.** Planned refurbishments and closures with dates, local events, weather, school holiday calendars per state, prices and promotion depth, competitor promotions, and store size or footfall. Prediction intervals would also tell managers how far to trust each day.

## 9. Limitations and assumptions

* **Single hold out window.** Results come from one 6 week summer window (20 Jun to 31 Jul 2015). Winter, and especially the December peak, is not in the hold out, so accuracy there is unproven.
* **Planned inputs assumed known.** Promotions, opening days and holidays for the forecast period are assumed to be known in advance (true for Rossmann's central promo calendar, but a change at short notice breaks the forecast).
* **No external drivers.** Weather, local events, competitor promotions, prices and macro economics are not in the data.
* **Store gaps.** 180 stores have no data for the second half of 2014 (probably refurbishment); store statistics for them rely on less history, and post-refurbishment level changes are not modelled.
* **Bias in the data.** Only German stores from 2013 to 2015 behaviour may differ in other countries or after 2015 (e.g. online shopping growth). Stores near competitors look *more* successful because they sit in busy city centres: the model learns correlation, not causation, so it must not be used to judge the effect of a new competitor.
* **Customers not used**, although it is the strongest correlate of sales, because it is not known in advance.
* **Hyper-parameters not tuned.** The gradient boosting settings in `config.yaml` are reasonable defaults, not tuned, so the hold out stays a fair test time series cross validation could improve them.
* **Point forecasts only.** No prediction intervals a manager does not see how uncertain a given day is.
* **Store-level, not product-level.** The model forecasts total store sales, not individual products, so it helps with staffing more directly than with product replenishment.
