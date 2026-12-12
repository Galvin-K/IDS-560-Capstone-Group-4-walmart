<div align="center">

# Walmart M5 | Demand & Inventory Decision Support

**UIC IDS 560 Capstone, Group 4**

Forecasting store-level demand on public Walmart M5 data and explaining the results with retrieval-augmented generation (RAG), in a dashboard a store manager can review.

[![Open the Streamlit dashboard](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://ids-560-capstone-group-4-walmart.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![LightGBM](https://img.shields.io/badge/Model-LightGBM-2E8B57)
![Status](https://img.shields.io/badge/Status-working_academic_prototype-orange)

</div>

> **Status:** working academic prototype. Sponsor and faculty feedback are pending.
> **Not a production system.** The project has no access to Walmart's internal stock, supplier, purchasing, or order-management systems. The dashboard does not place orders or determine an operationally optimal ordering policy.

---

## Team and Contact Information

| Name | Personal Email |
|---|---|
| Keta Patel | Ketapatel444@gmail.com |
| Hao (Galvin) Kao | galvin7k@gmail.com |
| Tyler Yuen | tcyuen2@gmail.com |
| Fan Mengxi | chicagoraginafan@gmail.com |
| Mengyi Wang | carmenwang19@gmail.com |

**Sponsor:** Walmart  |  **Faculty Advisor:** Prof. Fatemeh Sarayloo

## At a glance

| | |
|---|---|
| **Business question** | How can a store manager order enough inventory to meet customer demand without ordering too much? |
| **Data** | Public M5 Forecasting dataset: 59.2M daily sales observations, 30,490 item–store series, 10 stores, January 2011 to May 2016 |
| **Forecast model** | LightGBM (Tweedie objective), compared against baselines and intermittent-demand methods |
| **Headline result** | 7-day WAPE of **71.6%** vs. **74.6%** for a recent-mean baseline on the January to May 2016 holdout |
| **Explanations** | Date-filtered retrieval over about 7,333 passages from 4,796 public documents, with Gemini writing the explanation |
| **Live demo** | [ids-560-capstone-group-4-walmart.streamlit.app](https://ids-560-capstone-group-4-walmart.streamlit.app/) |
 | **Research Paper** | Our research paper documents the Walmart M5 capstone project, including demand forecasting, inventory planning, and AI-assisted decision support | 

**[Research paper (Word copy)](Docs/Walmart_M5_Research_Paper.docx)** — the final PDF is submitted separately.

## Contents

1. [Overview](#1-overview)
2. [Architecture](#2-architecture)
3. [Data](#3-data)
4. [Exploratory data analysis](#4-exploratory-data-analysis)
5. [Forecasting methodology](#5-forecasting-methodology)
6. [Forecasting results](#6-forecasting-results)
7. [RAG and AI explanations](#7-rag-and-ai-explanations)
8. [Dashboard](#8-dashboard)
9. [Getting started](#9-getting-started)
10. [Repository structure](#10-repository-structure)
11. [Limitations](#11-limitations)
12. [Roadmap](#12-roadmap)

---

## 1. Overview

The project uses the public Walmart M5 data to study sales behavior, forecast demand by product and store, and turn the numerical results into a dashboard that supports inventory decisions. It has four parts:

1. **Understand past demand.** Explore sales patterns across products, stores, dates, prices, and SNAP benefit days.
2. **Forecast demand.** Compare simple baselines, intermittent-demand models, and LightGBM on future periods the models have not seen.
3. **Explain the results.** Retrieve historical evidence and use a language model to explain Python-calculated forecasts and inventory gaps.
4. **Present possible actions.** Show forecasts, illustrative inventory levels, prioritized items, order-gap calculations, and limitations for a manager to review.

## 2. Architecture

```mermaid
flowchart TD
    A["M5 sales, calendar and prices"] --> B["Offline forecast training and evaluation"]
    B --> C["dashboard_forecasts.csv"]
    C --> D["Python forecast and inventory calculations"]
    U["User stock input or simulation"] --> D
    D --> E["KPIs and tables shown in the dashboard"]
    D --> F["Structured context"]
    G["Historical documents and M5 evidence cards"] --> H["Date-filtered RAG retrieval"]
    F --> I["Gemini explanation"]
    H --> I
    I --> J["Manager reviews the result"]
    E --> J
```

All numbers shown in the dashboard are calculated in Python. Gemini only explains them, and the retrieved evidence is context, not a substitute for the numerical forecast or inventory calculations.

## 3. Data

### Sources and granularity

| Source | Contents | How it is used |
|---|---|---|
| Sales (`sales_train_*`) | Daily unit sales for each item–store series | Historical outcomes and lag and rolling-demand features |
| Calendar (`calendar.csv`) | Dates, weekdays, events and holidays, SNAP flags by state | Calendar and event features |
| Selling prices (`sell_prices.csv`) | Historical weekly selling prices by item, store, and Walmart week | Price analysis and forecast features |

The modeling unit is an item–store–day. The original data cover 3,049 items, seven departments, three categories (Foods, Hobbies, Household), and 10 stores in California (4), Texas (3), and Wisconsin (3). The dataset has about 59.2 million daily sales observations, 30,490 item–store series, and 1,941 daily observations per series. These are dataset-level counts, not the number of records loaded into the Streamlit application.

Sales are joined to the calendar by day and to prices by item, store, and Walmart week. The team ran nine integrity checks, removed pre-launch periods before an item's first sale from relevant analysis, and handled incomplete price coverage. The source price table covers about 79% of item–store weeks, and the project does not treat a missing price as a sale price of zero.

### Sampling strategy

The team sampled complete item–store series, not isolated daily rows. It used proportional quotas across nine state × category groups and a fixed random ordering.

| Dataset | Item–store series | Share of full M5 series |
|---|---|---|
| Full M5 set | 30,490 | 100% |
| Larger modeling sample | 15,245 | 50% |
| Smaller modeling sample | 6,098 | 20% |
| Initial prototype subset | 100 | Exploratory |

The 20% sample is nested within the 50% sample. The deployed dashboard uses the 50% sample's precomputed forecasts. Results should not be described as performance for all of Walmart's products.

## 4. Exploratory data analysis

These findings describe observed relationships, not established causes.

| Area | Finding | Why it matters |
|---|---|---|
| Sparse demand | 68.0% of item–store days had zero recorded sales | A single overall accuracy score can hide poor performance on sporadic series |
| Demand types | 72.7% intermittent, 18.3% lumpy, 6.2% smooth, 2.8% erratic | Motivates intermittent-demand baselines and segmented evaluation |
| Sales trend | Average daily units rose 14.7% from 2012 to 2015 | Older training data can produce systematic bias as sales levels change |
| Category mix | Foods were 68.6% of units but about 58.0% of estimated revenue | Volume and financial importance are different rankings |
| Revenue concentration | About 37% of item–store series made up 80% of estimated revenue | Reviewing items in priority order is more practical than reviewing all 30,490 series |
| Weekdays | Saturday sales were about 21% above an average day, and Wednesdays about 13% below | Weekday features and planning cycles matter |
| Holidays | Labor Day was about 24% above a local baseline, and Thanksgiving 29% below | Event effects need explicit calendar treatment |
| SNAP | Wisconsin Foods sales were about 30.4% higher on SNAP days (Texas 15.9%, California 10.6%) | State and category calendar information helps describe variation |
| Price association | Sales were about 1.24× normal for weeks priced 10 to 20% below the item's typical price | A useful predictive association, not proof of discount causality |

> **Important limitation.** M5 provides sales, not unconstrained demand. A zero-sale day may reflect no customer purchases, a stockout, a product not being offered, or other factors. Actual inventory and lost sales are not observed.

## 5. Forecasting methodology

### Evaluation design

Evaluation is chronological, so training and testing stay in their correct time order.

- **Training:** 2011 to 2014.
- **Validation:** rolling-origin evaluation during 2015, with about 50 weekly forecast origins.
- **Final holdout:** January to May 2016, evaluated after model selection.
- **Horizons:** 7, 14, and 28 days.
- **Unit of comparison:** daily item–store forecasts, using comparable series, forecast dates, and error definitions.

Demand-type classifications were calculated from the training period, not from future observations. A leakage audit confirmed that forecasts did not use future sales as input.

### Demand segmentation

Demand patterns were classified with the Average Demand Interval (ADI) and the squared coefficient of variation (CV²) of nonzero demand. The cutoffs were ADI = 1.32 and CV² = 0.49, which separate smooth, intermittent, erratic, and lumpy series. A separate group holds series with no positive sales in the training history. The segmentation was used to understand error patterns and to guide forecast-range calibration.

### Forecast candidates

| Family | Methods |
|---|---|
| Simple baselines | Zero Naive, Weekly Seasonal Naive, Recent Mean (7-day), and a 28-day Recent Mean control |
| Intermittent demand | Croston, Syntetos–Boylan Approximation (SBA), Teunter–Syntetos–Babai (TSB) |
| Machine learning | LightGBM with a Tweedie objective, suited to nonnegative, zero-heavy sales |

The final LightGBM model uses 28 features in six groups:

1. Rolling sales levels and variability
2. Price information
3. Item and store attributes
4. Calendar, SNAP, and event signals
5. Same-weekday history
6. Forecast lead time

Model-gain analysis assigned about 89.3% of gain to recent sales features. That describes what the model uses, not a causal estimate of added accuracy.

### Bias handling and model selection

The first LightGBM version under-forecast as total sales grew over time.

| Step | 2015 signed bias |
|---|---|
| Initial model | about −4.4% |
| Quarterly retraining | about −3.1% |
| Correction from the previous 13 weeks of known errors, by demand type, capped at 0.8 to 1.25× | about −0.3% |

The team set four model-selection checks in advance: improvement on sporadic demand, performance relative to the 28-day control, not harming smooth or erratic demand, and avoiding excessive aggregate bias. The selected LightGBM configuration passed them in the evaluated samples and horizons.

### Metrics

| Metric | Definition | Note |
|---|---|---|
| WAPE | `sum(abs(actual − forecast)) / sum(actual) × 100%` | Primary relative error metric. Lower is better |
| Signed bias | `sum(forecast − actual) / sum(actual) × 100%` | Net over- or under-forecasting |
| RMSE | Root mean squared error | Emphasizes larger misses |
| Pinball loss and coverage | Quantile loss and empirical coverage | Evaluate the daily P10/P90 ranges |

WAPE depends on granularity. Daily item–store WAPE is not comparable to a score computed on weekly totals or aggregate store sales.

## 6. Forecasting results

### Final 2016 holdout: WAPE by horizon

Results use the 50% stratified sample.

| Horizon | LightGBM | Recent Mean (7-day) | Recent Mean (28-day) |
|---|---|---|---|
| 7 days | **71.6%** | 74.6% | 73.9% |
| 14 days | **72.6%** | 75.8% | 74.7% |
| 28 days | **73.9%** | 77.3% | 75.9% |

At the 7-day horizon, RMSE was 2.040 for LightGBM vs. 2.219 for Recent Mean, and signed bias was −0.7% vs. −1.8%. On the 2015 validation set, the final LightGBM reached about 75.0% 7-day WAPE vs. 77.5% for Recent Mean. These are results on historical holdout sales, not live-order performance.

### Worked example: January 1 to 7, 2016

The week after Christmas shows the value of recognizing calendar effects. This is the historical week used in the deployed dashboard, not a prediction for the current calendar week.

| Measure | Value |
|---|---|
| Actual sales (15,245-series sample) | 130,915 units |
| LightGBM forecast | about 136,272 units (+4.1% vs. actual) |
| Recent Mean 7-day forecast | about −19.6% vs. actual, partly because the previous week included the Christmas closure |

A close forecast is useful, but it does not show avoided stockouts or optimal orders.

### Where errors remain

Baseline (Recent Mean) diagnostics found:

- Intermittent and lumpy series contributed about 71.9% of total absolute error.
- Foods contributed about 59.4% of absolute error, while Hobbies had the largest category-level WAPE (104.7%).
- High-volume series contributed about 62.4% of the baseline's absolute error, even though low-volume products often had worse relative WAPE.

These figures describe the baseline. They are not a segmented error breakdown of the final LightGBM model.

### Prediction ranges

The forecasting work also produced daily P10/P90 ranges. On 2016 daily observations the empirical coverage was **77.7%**, slightly below the 80% target. Demand-type-based calibration was proposed because a single pooled range performed unevenly across demand types.

> **Dashboard caution.** `dashboard_forecasts.csv` contains daily `p10` and `p90` columns. Summing daily bounds gives illustrative seven-day scenarios, not a calibrated interval for the seven-day total. Check the range-calibration variant in the file against the saved forecasting notebook before claiming that the deployed bounds use the selected demand-type calibration.

## 7. RAG and AI explanations

### Evidence sources

The retrieval index was built from public historical sources:

- Federal Reserve Beige Book materials
- NOAA Storm Events records
- SNAP-related government information
- Walmart SEC filings
- M5-derived historical evidence cards

The index holds about **7,333 dated passages from 4,796 documents**, embedded with a BGE-small sentence embedding model. Passages carry dates and geographic context, and retrieval filters out documents published after the forecast decision date to reduce future-information leakage.

The deployed app calls `rag_backend.py` to retrieve supporting passages, and Google Gemini writes the readable explanation.

### Retrieval test results

| Test | Result |
|---|---|
| Questions that need a relevant source | 13 of 15 returned the expected kind of evidence |
| Date-filter leakage checks (16 queries plus 200 random checks) | No future-dated documents appeared |
| No-answer question (COVID-19 demand in a pre-2020 library) | Still scored 0.68 similarity, overlapping the scores of valid matches |

The last result matters. A similarity threshold alone is not a reliable no-answer detector, so the assistant must still separate supported claims from missing evidence.

An early comparison on three test orders found that RAG + LLM cited sources in 84% of its reasons, vs. 0% for an LLM without retrieval. A LangChain variant reached more kinds of evidence but cited less consistently and needed more model calls. These are small-sample experiments, not validated benchmarks and not claims about the current Gemini deployment.

### RAG agent development (separate from the deployed dashboard)

Tyler's `M5_RAG_agent_v2_lightgbm.ipynb` explores a more detailed workflow that combines LightGBM forecasts, inventory decision rules, and historical evidence. It includes:

- LightGBM forecast loading, with a Recent Mean fallback when a forecast is missing
- An illustrative order-up-to calculation using forecast demand, lead time, review period, and safety stock, with review flags for potentially misleading zero-sales periods
- Date-aware retrieval with metadata filtering and controls over retrieved passages
- Four explanation approaches for comparison: a fixed template, RAG + LLM, a LangChain agent, and an LLM without RAG
- Evaluation checks for citation use, unsupported claims, future-information leakage, preservation of order quantities, and response cost and latency

The notebook's ordering rule differs from the dashboard's simpler seven-day demand-gap calculation, and the notebook should be reviewed before any integration. The saved notebook is labeled `v2_lightgbm`. An updated v3 and replacement index files have been mentioned but are not confirmed as integrated or validated in the deployed app.

## 8. Dashboard

**Live app:** https://ids-560-capstone-group-4-walmart.streamlit.app/

The Streamlit interface reads precomputed LightGBM results from `dashboard_forecasts.csv` and has four pages. It is a decision-support demonstration, not an inventory management system.

| Page | What it does |
|---|---|
| **Executive Overview** | Forecast overview for a selected store, inventory KPIs, adjustable assumed costs and lead time, store comparisons, and a priority list (5, 10, 20, or 50 rows) with illustrative ordering costs |
| **Demand Forecasting** | Department-level summary table and chart, then department and product selection with item KPIs, daily point forecasts, P10/P90 displays, and evaluation details |
| **Inventory Planning** | Prioritized action list, simulated order list, product or department selection with a stock override, inventory KPIs, product stock trajectories, a multi-product stock runway, and potential-shortage views |
| **AI Assistant** | Automatic or manual analysis scope, forecast and inventory context, comparisons at product, department, store, and all-store level, historical RAG retrieval, and Gemini explanations |

### Inventory input

The sidebar supports **Simulated inventory** and **Uploaded inventory**. The uploaded CSV format is:

```csv
store_id,item_id,on_hand
CA_1,FOODS_1_001,25
CA_1,FOODS_1_002,0
TX_1,HOUSEHOLD_1_001,12
```

If an item–store pair is missing from the file, or its `on_hand` value is blank, the user can choose a simulated fallback or assume 0 units. An explicit zero stays zero. Missing inventory is not confirmed zero inventory, so assuming zero is a demonstration scenario, not a verified stock reading.

### What the calculations mean

For each item–store series, the dashboard compares 7-day predicted units with starting stock:

```text
illustrative_positive_gap   = max(0, predicted_7_day_units - starting_stock)
illustrative_units_to_cover = ceil(illustrative_positive_gap)
estimated_order_cost        = illustrative_units_to_cover × assumed_unit_cost
```

The dashboard also shows estimated runoff and stockout timing assuming no new replenishment. These are scenario calculations, not verified order quantities or observed stockouts. The sum of positive item-level gaps is not total forecast demand minus total starting stock, because excess stock for one item cannot cover another item's shortage.

The default assumed unit cost is **$5** and users can change it. M5 provides historical selling prices, not Walmart's procurement costs, so estimated order expense uses an assumption.

### Example questions

- Which stores have the largest predicted inventory shortages over the next seven days?
- Which departments have the highest predicted inventory gaps across all stores?
- What is the forecast and starting stock for this selected product?
- What historical evidence could help explain Foods demand in Wisconsin?
- Compare the predicted inventory shortages between WI_3 and CA_4 over the next 7 days.

For the first two examples, the team manually checked that Gemini's rankings matched the Python-generated tables. That is limited UI verification, not full system validation. The Automatic scope selector uses rules based on question wording, and it is not an independently validated semantic planner.

## 9. Getting started

### Run locally

```bash
git clone https://github.com/Galvin-K/IDS-560-Capstone-Group-4-walmart.git
cd IDS-560-Capstone-Group-4-walmart

# Historical M5 datasets are stored with Git LFS
git lfs install
git lfs pull

pip install -r requirements.txt
streamlit run app.py
```

### Gemini API key

Store the key in Streamlit Secrets for the deployed app, or in a securely configured local environment. Never commit it to the repository.

```toml
GEMINI_API_KEY = "YOUR_KEY_HERE"
```

The app reads forecasts from the checked-in CSV and does not retrain LightGBM on each page load. If Gemini is unavailable, the forecasting and calculation parts still work, and only the generated explanation is affected. The app may need the local RAG index files for evidence retrieval.

## 10. Repository structure

Complete file inventory of the submitted archive.

### .devcontainer

| File | Contents |
|---|---|
| `devcontainer.json` | Development container configuration |

### Repository root

| File | Contents |
|---|---|
| `.gitattributes` | Git attributes and LFS tracking rules |
| `.gitignore` | Git exclusion rules |
| `README.md` | Project documentation and submission contacts |
| `analysis_scope.py` | Question-driven analysis scope and summaries |
| `app.py` | Streamlit dashboard and page logic |
| `dashboard_forecasts.csv` | Precomputed dashboard forecasts |
| `export_m5_prices.py` | Historical price export |
| `inventory_bridge.py` | Inventory input and fallback handling |
| `inventory_engine.py` | Inventory planning calculations |
| `precompute_v4_inventory.py` | Offline v4 inventory policy precomputation |
| `rag_backend.py` | Date-safe retrieval and v4 activation |
| `rag_common.py` | Shared RAG notebook and agent utilities |
| `requirements.txt` | Python dependencies |
| `v4_policy_bridge.py` | Adapter for v4 ordering policy |
| `v4_verify.py` | V4 readiness smoke test |

### .streamlit

| File | Contents |
|---|---|
| `config.toml` | Streamlit configuration |

### Assets/Teams

| File | Contents |
|---|---|
| `Galvin Headshot.jpeg` | Team member headshot |
| `Galvin QR code.jpeg` | Team member QR code image |
| `Keta Headshot.png` | Team member headshot |
| `Keta_QR code.jpeg` | Team member QR code image |
| `Mengxi Headshot.jpeg` | Team member headshot |
| `Mengxi QR code.jpeg` | Team member QR code image |
| `Mengyi Headshot.jpeg` | Team member headshot |
| `Mengyi QR Code.jpeg` | Team member QR code image |
| `Tyler Headshot.jpeg` | Team member headshot |
| `Tyler QR Code.png` | Team member QR code image |

### Assets

| File | Contents |
|---|---|
| `UIC_logo.png` | University logo |

### Components

| File | Contents |
|---|---|
| `dashboard_theme.py` | Visual styling |
| `footer.py` | Reusable dashboard footer |
| `model_summary.py` | Model selection and results overview |
| `overview_intro.py` | Executive overview navigation guide |

### Docs

| File | Contents |
|---|---|
| `Walmart_M5_Research_Paper.docx` | Word copy of research paper |

### M5/datasets

| File | Contents |
|---|---|
| `calendar.csv` | M5 calendar and events |
| `sales_train_evaluation.csv` | Historical sales (Git LFS pointer in this ZIP) |
| `sales_weather_by_state_day.csv` | Sales joined with state-day weather |
| `sell_prices.csv` | Historical selling prices (Git LFS pointer in this ZIP) |
| `weather_by_state_day.csv` | Aggregated state-day weather |
| `weather_stations_raw.csv` | Raw weather station observations |

### RAG

| File | Contents |
|---|---|
| `M5_RAG_1_evidence_library_v4.ipynb` | Evidence library construction |
| `M5_RAG_2_retrieval_tests_v4.ipynb` | Retrieval testing |
| `M5_RAG_3_agent_v4.ipynb` | Agent implementation |
| `M5_RAG_4_evaluation_v4.ipynb` | Agent evaluation |
| `M5_RAG_5_benchmark_v4.ipynb` | Benchmark experiments |
| `M5_RAG_6_heldout_benchmark_v4 (1).ipynb` | Held-out benchmark experiments |
| `RAG README.md` | RAG-specific documentation |
| `chunks_v2_lightgbm.pkl` | Serialized evidence passages — v2_lightgbm |
| `chunks_v3.pkl` | Serialized evidence passages — v3 |
| `chunks_v4.pkl` | Serialized evidence passages — v4 |
| `index_v2_lightgbm.pkl` | Serialized retrieval index — v2_lightgbm |
| `index_v3.pkl` | Serialized retrieval index — v3 |
| `index_v4.pkl` | Serialized retrieval index — v4 |
| `settings_v4.json` | V4 settings |

### evaluation/RAG

| File | Contents |
|---|---|
| `agent_answers_v4.csv` | Agent answers (v4) results/data |
| `agent_validation_v4.csv` | Agent validation (v4) results/data |
| `benchmark_agent_v4.csv` | Benchmark agent (v4) results/data |
| `benchmark_confidence_v4.csv` | Benchmark confidence (v4) results/data |
| `benchmark_flags_v4.csv` | Benchmark flags (v4) results/data |
| `benchmark_new_items_v4.csv` | Benchmark new items (v4) results/data |
| `benchmark_no_answer_v4.csv` | Benchmark no answer (v4) results/data |
| `benchmark_orders_v4.csv` | Benchmark orders (v4) results/data |
| `benchmark_retrieval_v4.csv` | Benchmark retrieval (v4) results/data |
| `benchmark_summary_v4.csv` | Benchmark summary (v4) results/data |
| `confidence_check_v4.csv` | Confidence check (v4) results/data |
| `embedding_map_v4 (1).html` | Embedding map (v4) (1) visualization |
| `library_passages_v4.csv` | Library passages (v4) results/data |
| `new_item_simulation_v4.csv` | New item simulation (v4) results/data |
| `order_backtest_v4.csv` | Order backtest (v4) results/data |
| `question_answers_v4.csv` | Question answers (v4) results/data |
| `question_validation_v4.csv` | Question validation (v4) results/data |
| `retrieval_methods_v4.csv` | Retrieval methods (v4) results/data |
| `retrieval_test_results_v4.csv` | Retrieval test results (v4) results/data |
| `scenario_orders_v4.csv` | Scenario orders (v4) results/data |

### evaluation

| File | Contents |
|---|---|
| `lightgbm_final_test_results.csv` | Final LightGBM test results |

### forecasting

| File | Contents |
|---|---|
| `01_M5_Data_Preparation.ipynb` | M5 preparation notebook |
| `02_Baseline_Forecasting_and_Error_Analysis.ipynb` | Baseline forecasting and error analysis notebook |
| `03_M5_Statistical_Model_Exploration.ipynb` | Statistical model exploration notebook |
| `04_M5_LightGBM_Final_Forecasting.ipynb` | Final LightGBM forecasting notebook |
| `05_M5_Exploratory_Data_Analysis` | Exploratory data analysis file (extensionless) |
| `dashboard_forecasts_14d_2015_12_31.csv.gz` | Compressed 14-day forecasts |
| `forecast_cube_lightgbm_50.npz` | Saved LightGBM forecast arrays for 50% sample |
| `lightgbm_error_by_segment_50.csv` | Segment-level model errors |
| `m5_prices_asof_2015_12_31.csv.gz` | Compressed historical price snapshot |
| `series_segments_50.csv` | Demand segment assignments |
| `v4_inventory_policy_2015_12_31.csv` | Precomputed v4 inventory policy |

### test

| File | Contents |
|---|---|
| `test_inventory_engine.py` | Inventory calculation tests |
| `test_offline_policy.py` | Offline policy tests |
| `test_precompute_policy.py` | Precomputation and stock override tests |
| `test_rag_retrieval[1].py` | Offline retrieval selection tests |
| `test_retrieval.py` | Mocked retrieval integration tests |
| `test_v4_policy_bridge.py` | V4 policy adapter tests |
| `test_v4_rag_activation.py` | V4 retrieval activation tests |

**Data availability:** The sales and selling-price CSVs in this ZIP are Git LFS pointer files, not the full datasets. Retrieve the original files using `git lfs pull` in a cloned repository or obtain them from the public M5 competition.

Keep `app.py` at the repository root and preserve relative data paths.

## 11. Limitations

- **Historical, limited scope.** M5 covers 2011 to 2016. The live UI shows a historical January 2016 case on the 15,245-series sample, not current Walmart demand.
- **Sales are not unconstrained demand.** Out-of-stock periods and missed sales cannot be observed directly.
- **No verified inventory or purchasing inputs.** Stock, replenishment timing, procurement costs, and order constraints are user-provided or assumed, so order suggestions are illustrative.
- **Cost is not selling price.** The adjustable $5 unit cost is not Walmart's procurement cost, and M5 selling prices cannot simply replace it.
- **Imperfect forecasts and uncertainty.** Daily WAPE stays high for sparse series, and historical P10/P90 coverage fell below the 80% target. Summing daily bounds does not give a calibrated 7-day interval.
- **RAG and LLM limits.** A high similarity score does not guarantee useful evidence. Retrieval can miss relevant context, and Gemini can overstate or misread statistics. Original sources and the Python tables take priority.
- **No production integration.** There is no live database connection, validated stockout record, warehouse synchronization, production forecasting endpoint, or autonomous ordering.
- **Not fully regression-tested.** Selected cross-store and department questions worked in manual testing, but stock-upload scenarios, overrides, page combinations, and explanation claims still need systematic verification.

> **How to read the evidence.** Offline model-evaluation results, manually checked dashboard examples, and proposed future work are different kinds of evidence. They should not be presented as independently validated results for the current system.

## 12. Roadmap

All items below are proposed. None has been validated or deployed.

### Better retrieval

Retrieving the top K similar passages does not guarantee relevance. Options to test:

- **Metadata filtering** by publication date, state, document type, and other attributes before ranking.
- **Similarity thresholds**, while recognizing that relevant and irrelevant passages can have overlapping scores.
- **Reranking** retrieved candidates with a second relevance check.
- **Retrieval evaluation** across supported answers, irrelevant passages, no-answer questions, and citation quality.

Because the COVID-19 no-answer test returned a plausible score, a threshold should not be the only safeguard.

### New-product (cold-start) forecasting

The current model relies on an item's sales history, which is a problem for products with little or no recorded demand. A possible approach:

1. Group comparable products by category, price range, and region, and use their demand patterns as an initial estimate.
2. Shift gradually toward product-specific history as the new item collects sales.
3. Broaden the matching criteria step by step (for example, from department and price band to the full category) when few matches exist.

This needs experiments, such as treating known products as new and comparing grouping strategies in historical simulations.

### Other next steps

- Review and, if appropriate, integrate the RAG agent notebook and its evaluation.
- Add systematic regression tests for stock uploads, overrides, and page combinations.
- Define a separate estimated sales-value metric using historical selling prices, subject to sponsor and faculty input.

Built for the University of Illinois Chicago, IDS 560 Capstone. Data from the public [M5 Forecasting competition](https://www.kaggle.com/competitions/m5-forecasting-accuracy).

*Last updated: December 2026.*
