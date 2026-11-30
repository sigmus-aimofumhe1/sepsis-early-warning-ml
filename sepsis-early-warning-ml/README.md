# Sepsis Early Warning: Predictive Analytics on 40,000 ICU Stays

An end-to-end clinical machine-learning pipeline that predicts sepsis hour by hour in the ICU. It loads raw bedside data into a SQL warehouse, engineers temporal features with SQL window functions, trains and compares four models, and evaluates them the way the PhysioNet 2019 Challenge does: how early, and how reliably, an alert fires before onset.

**Headline result (8,068 held-out patients):** gradient boosting reaches **AUROC 0.818** and a **PhysioNet utility score of 0.359**. It warns **84% of patients who go on to develop sepsis** in the 12 hours before to 3 hours after onset. The alert threshold was tuned on separate validation patients.

![ROC and precision-recall curves](reports/figures/roc_pr_curves.png)

---

## Why sepsis

Sepsis is the body's extreme response to an infection. According to the CDC, at least **1.7 million adults** in the U.S. develop sepsis each year, at least **350,000** of them die in hospital or are discharged to hospice, and **1 in 3 people who die in a hospital** had sepsis during that stay. It is also the most expensive condition treated in U.S. hospitals: about **$60 billion** in 2022, roughly 11% of all inpatient hospital costs (AHRQ HCUP).

Outcomes depend heavily on how quickly sepsis is recognised and treated. A model that flags rising risk several hours before clinical onset gives care teams time to order cultures and lactate and to start antibiotics sooner. CDC's Hospital Sepsis Program Core Elements call for exactly this kind of early identification.

## Data

The [PhysioNet/Computing in Cardiology Challenge 2019](https://physionet.org/content/challenge-2019/1.0.0/) training set, open access under CC BY 4.0:

| | Hospital A | Hospital B | Total |
|---|---|---|---|
| Source | Beth Israel Deaconess Medical Center | Emory University Hospital | |
| ICU stays | 20,336 | 20,000 | **40,336** |
| Develop sepsis | 1,790 (8.8%) | 1,142 (5.7%) | 2,932 (7.3%) |
| Patient-hours | 790,215 | 761,995 | **1,552,210** |

Each stay is one hourly time series of 8 vital signs, 26 lab values and 6 demographic/admin fields. The labels follow the Sepsis-3 definition and are **shifted 6 hours earlier**: `SepsisLabel = 1` from 6 hours *before* clinical onset. So a model that predicts the label is already predicting ahead of time.

The data is sparse: temperature is missing in 66% of hours, and lactate in 97%.

## Pipeline

```mermaid
flowchart LR
    A[40,336 .psv files] -->|seed_db.py| B[(SQLite<br/>icu_vitals)]
    B -->|engineer_features.sql<br/>window functions| C[(v_engineered_icu_vitals<br/>73 features)]
    C -->|preprocess.py<br/>patient split + imputation| D[Train / Val / Test]
    D -->|train_models.py| E[4 models]
    E -->|evaluate.py| F[AUROC, AUPRC,<br/>utility, lead time]
    E --> G[models/sepsis_model.joblib]
    G -->|predict.py| H[Streamlit risk monitor]
```

| Step | File | What it does |
|---|---|---|
| Ingest | `src/seed_db.py` | Stacks the per-patient files into one `icu_vitals` table with a patient id, hour index and hospital, plus indexes |
| Features | `sql/engineer_features.sql` | A SQL view of 73 features (below), all computed from the current and past hours only |
| Explore | `src/explore_data.py`, `src/plot_eda.py` | SQL cohort queries and exploratory charts |
| Preprocess | `src/preprocess.py` | Splits by **patient**, carries readings forward within each patient, fills gaps with training-set medians |
| Train | `src/train_models.py`, `src/models.py` | Logistic regression, random forest, gradient boosting, neural network (MLP) |
| Evaluate | `src/evaluate.py`, `src/report.py` | Hour-level, patient-level and PhysioNet utility metrics, plus figures |
| Serve | `src/predict.py`, `app/streamlit_app.py` | Scores a new patient hour by hour with the same SQL features |

### Engineered features (SQL window functions)

Every window is `PARTITION BY patient_id ORDER BY hour_idx ROWS BETWEEN n PRECEDING AND CURRENT ROW`, so no feature can see the future. A unit test (`test_features_never_look_ahead`) checks this by changing a future reading and confirming the earlier features don't move.

- **Original features:** 3-hour heart-rate volatility, 4-hour temperature trend, shock index (HR / SBP)
- **6-hour summaries:** mean, min and max of HR, respiratory rate, MAP, SBP, temperature and SpO2
- **Drift from the patient's own baseline:** 6-hour vs 24-hour mean for HR, respiration and MAP
- **Recent labs (24 h):** WBC, peak lactate, peak creatinine, lowest platelets, peak bilirubin
- **Clinical scores:** SIRS criteria met (0–4), qSOFA vital-sign criteria (0–2), BUN/creatinine ratio, pulse pressure
- **Ordering intensity:** how many lactate and WBC draws and temperature checks were charted in the last 24 h. Clinicians order more tests when they're worried, so this is a strong signal in its own right.

## How the models were evaluated

The goal was to avoid the common ways sepsis models end up looking better than they are:

1. **Patient-level split.** 26,217 / 6,051 / 8,068 stays for train / validation / test. No patient's hours appear in more than one set, and the share of septic patients is matched across sets.
2. **No test data in preprocessing.** Fill-in medians and scalers are learned on training patients only.
3. **Class imbalance handled with class weights.** Only 1.8% of hours are labelled septic. The models weight those hours more heavily rather than training on synthetic rows. SMOTE-ENN is still available (`--resample smoteenn`), but it builds synthetic hours by blending different patients' readings and scales poorly to 1M+ rows.
4. **Threshold and model chosen on validation patients.** The alert threshold maximises the utility score on validation patients. The deployed model is the one with the best validation AUPRC. The test set is scored once at the end.
5. **Clinically meaningful metrics**, not just accuracy:
   - **AUROC / AUPRC** on every patient-hour. AUPRC is the more honest one when positives are rare: chance level is 0.018.
   - **PhysioNet 2019 utility score**, the challenge's official metric. Alerts 6 to 12 hours before onset score highest, and late or missed detection is penalised heavily. 1 = perfect, 0 = never alerting.
   - **Patient-level warning rate:** the share of septic patients alerted between 12 h before and 3 h after onset, and the share of non-septic patients who never trigger an alert.

## Results

Held-out test set: 8,068 ICU stays, 586 of which develop sepsis.

| Model | AUROC | AUPRC | Utility | Septic patients warned in time | Warned 6+ h ahead | Non-septic patients with no alert |
|---|---|---|---|---|---|---|
| Logistic regression | 0.775 | 0.081 | 0.304 | 74% | 50% | 65% |
| Random forest *(deployed)* | 0.811 | 0.087 | 0.337 | 84% | 73% | 28% |
| **Gradient boosting** | **0.818** | **0.096** | **0.359** | 84% | 69% | 49% |
| Neural network (MLP) | 0.680 | 0.048 | 0.176 | 68% | 45% | 46% |

![Utility by model](reports/figures/utility_by_model.png)

**Cross-hospital test.** To test whether the model transfers to a hospital it has never seen, a random forest was trained on one hospital and tested on every patient from the other:

| Trained on → tested on | AUROC | AUPRC | Utility |
|---|---|---|---|
| Beth Israel → Emory | 0.785 | 0.056 | 0.226 |
| Emory → Beth Israel | 0.757 | 0.062 | 0.306 |

Performance drops when the model moves to a new hospital (AUROC 0.81 → 0.76–0.79), so any real deployment would need local validation and recalibration.

**What drives the predictions** (drop in AUPRC when each feature is randomly shuffled):

![Feature importance](reports/figures/feature_importance.png)

**Timing of the first alert** among septic patients who were warned:

![Lead time](reports/figures/lead_time.png)

![Example patient](reports/figures/example_patient.png)

Full tables, including per-hospital results: [`reports/RESULTS.md`](reports/RESULTS.md). Raw numbers: [`reports/metrics.json`](reports/metrics.json).

### Interpreting the results honestly

- **Alarm burden is the main weakness.** The utility score penalises a false alarm only lightly (−0.05 per hour), so the utility-optimal threshold is permissive. At that threshold, the random forest alerts at some point for 72% of patients who never develop sepsis, and only about 6% of alerting hours are septic hours. Gradient boosting is quieter (51% of non-septic patients alerted) with the same 84% detection rate. A bedside system would need a stricter threshold, alert suppression (e.g. require two consecutive alert hours) or tiered alerts.
- **Many alerts are "always-on" rather than truly anticipatory.** For most warned patients the alert was already active 12 hours before onset (the tall bar in the lead-time chart). That suggests the model is partly identifying generally high-risk patients rather than pinpointing the moment of deterioration.
- **Time in the ICU (`ICULOS`) is the strongest feature by far.** That's partly real (risk accumulates over a stay) and partly a known quirk of this dataset: septic patients have longer recorded stays. Results without time features would be a useful robustness check.
- **For context:** the best teams in the 2019 Challenge scored around 0.36 utility on a hidden test set, which included a third hospital. These numbers come from a held-out split of the public training data, so they are not directly comparable.
- **Model selection:** the random forest was deployed because it had the best AUPRC on validation patients. Gradient boosting turned out better on the test set. Picking the deployed model by test results would leak test information, so the validation choice stands.
- **The neural network** results are from scikit-learn's MLP (PyTorch wasn't available in the training environment). With PyTorch installed, the pipeline uses the original `SepsisMLP` architecture with a class-weighted loss instead.

This is a research and portfolio project. It is **not a medical device** and must not be used for patient care.

## Quick start

```bash
git clone https://github.com/sigmus-aimofumhe1/sepsis-early-warning-ml.git
cd sepsis-early-warning-ml
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt          # optional: pip install torch

bash scripts/download_data.sh            # ~42 MB from PhysioNet into data/raw/
python run_pipeline.py                   # ingest -> features -> EDA -> train -> report
```

Or step by step:

```bash
python src/seed_db.py          # build data/sepsis_hospital.db
python src/build_features.py   # compile the SQL feature view
python src/explore_data.py     # cohort statistics
python src/plot_eda.py         # exploratory charts -> reports/figures/
python src/train_models.py     # train, evaluate, save model + reports/RESULTS.md
                               #   --fast for a quicker run, --resample smoteenn to compare
python src/predict.py data/raw/p000009.psv   # score one patient
streamlit run app/streamlit_app.py           # interactive risk monitor
pytest -q                                    # tests (synthetic data, no download needed)
```

A full run on all 40,336 stays takes about 15 minutes on a 2-core machine and fits comfortably in 8 GB of RAM.

## Project structure

```
├── app/streamlit_app.py        interactive hourly risk monitor
├── data/                       (git-ignored) raw .psv files and the SQLite database
├── reports/
│   ├── RESULTS.md              generated results tables
│   ├── metrics.json            all metrics, machine-readable
│   └── figures/                ROC/PR, utility, calibration, feature importance, lead time, EDA
├── scripts/download_data.sh    fetch the PhysioNet data
├── sql/engineer_features.sql   temporal feature view
├── src/
│   ├── config.py               paths and column definitions
│   ├── seed_db.py              raw files -> SQLite
│   ├── build_features.py       compile the feature view
│   ├── explore_data.py         SQL exploratory queries
│   ├── plot_eda.py             exploratory charts
│   ├── preprocess.py           patient split, forward fill, imputation
│   ├── models.py               the four models
│   ├── evaluate.py             AUROC/AUPRC, PhysioNet utility, patient-level metrics
│   ├── report.py               figures and RESULTS.md
│   ├── train_models.py         training and evaluation orchestration
│   └── predict.py              score a single patient
├── tests/                      pytest suite + synthetic data generator
├── run_pipeline.py             one-command run
└── requirements.txt
```

## Next steps

- Choose an operating point for alarm burden (e.g. fixed 90% specificity) and add alert-suppression logic
- Sequence models (GRU/LSTM or temporal transformers) over the hourly history
- SHAP explanations per alert in the Streamlit app
- Probability calibration (isotonic) so scores can be read as risk
- Robustness check without `ICULOS` and other time features

## References

- Reyna MA, Josef CS, Jeter R, et al. *Early Prediction of Sepsis From Clinical Data: The PhysioNet/Computing in Cardiology Challenge 2019.* Critical Care Medicine. 2020;48(2):210–217. doi:10.1097/CCM.0000000000004145
- Reyna M, Josef C, Jeter R, et al. *Early Prediction of Sepsis from Clinical Data* (dataset, v1.0.0). PhysioNet, 2019. doi:10.13026/v64v-d857
- Pollard et al. PhysioNet (standard PhysioNet citation). Nature Health. 2026. doi:10.1038/s44360-026-00096-z
- CDC. *About Sepsis* and *Hospital Sepsis Program Core Elements.* https://www.cdc.gov/sepsis/
- AHRQ Healthcare Cost and Utilization Project. *Most Expensive Conditions Treated in U.S. Hospitals, 2022.*
