-- =============================================================================
-- v_engineered_icu_vitals
-- Temporal feature view over the hourly ICU table.
--
-- Every window is PARTITION BY patient_id ORDER BY hour_idx and looks only
-- backwards (n PRECEDING .. CURRENT ROW), so a feature at hour t never uses
-- information from after hour t. That is what makes the features usable for
-- real-time early warning and keeps the evaluation free of look-ahead leakage.
--
-- SQL aggregates ignore NULLs, so a rolling AVG over a sparsely measured
-- signal is the mean of the readings that were actually taken in the window.
-- =============================================================================
DROP VIEW IF EXISTS v_engineered_icu_vitals;

CREATE VIEW v_engineered_icu_vitals AS
WITH windowed AS (
    SELECT
        v.*,

        -- Short-term rolling means (your original features)
        AVG(HR)   OVER w3 AS hr_mean_3h,
        AVG(Temp) OVER w4 AS temp_mean_4h,

        -- 6-hour vital-sign summaries
        AVG(HR)    OVER w6 AS hr_mean_6h,
        MIN(HR)    OVER w6 AS hr_min_6h,
        MAX(HR)    OVER w6 AS hr_max_6h,
        AVG(Resp)  OVER w6 AS resp_mean_6h,
        MAX(Resp)  OVER w6 AS resp_max_6h,
        AVG(MAP)   OVER w6 AS map_mean_6h,
        MIN(MAP)   OVER w6 AS map_min_6h,
        AVG(SBP)   OVER w6 AS sbp_mean_6h,
        MIN(SBP)   OVER w6 AS sbp_min_6h,
        AVG(Temp)  OVER w6 AS temp_mean_6h,
        MAX(Temp)  OVER w6 AS temp_max_6h,
        MIN(O2Sat) OVER w6 AS o2sat_min_6h,

        -- 24-hour baselines, to measure drift away from the patient's own norm
        AVG(HR)   OVER w24 AS hr_mean_24h,
        AVG(Resp) OVER w24 AS resp_mean_24h,
        AVG(MAP)  OVER w24 AS map_mean_24h,

        -- Most recent lab values within the last 24 h (labs are drawn rarely)
        AVG(WBC)        OVER w24 AS wbc_mean_24h,
        MAX(Lactate)    OVER w24 AS lactate_max_24h,
        MAX(Creatinine) OVER w24 AS creatinine_max_24h,
        MIN(Platelets)  OVER w24 AS platelets_min_24h,
        MAX(Bilirubin_total) OVER w24 AS bilirubin_max_24h,

        -- Measurement intensity: how often clinicians ordered each test.
        -- Ordering behaviour is itself a strong signal of clinical concern.
        COUNT(Lactate) OVER w24 AS lactate_draws_24h,
        COUNT(WBC)     OVER w24 AS wbc_draws_24h,
        COUNT(Temp)    OVER w24 AS temp_checks_24h,
        COUNT(HR)      OVER w6  AS hr_checks_6h

    FROM icu_vitals AS v
    WINDOW
        w3  AS (PARTITION BY patient_id ORDER BY hour_idx ROWS BETWEEN 2  PRECEDING AND CURRENT ROW),
        w4  AS (PARTITION BY patient_id ORDER BY hour_idx ROWS BETWEEN 3  PRECEDING AND CURRENT ROW),
        w6  AS (PARTITION BY patient_id ORDER BY hour_idx ROWS BETWEEN 5  PRECEDING AND CURRENT ROW),
        w24 AS (PARTITION BY patient_id ORDER BY hour_idx ROWS BETWEEN 23 PRECEDING AND CURRENT ROW)
)
SELECT
    -- Identifiers and label
    patient_id, cohort, hour_idx, SepsisLabel,

    -- Raw vitals, labs and demographics
    HR, O2Sat, Temp, SBP, MAP, DBP, Resp, EtCO2,
    BaseExcess, HCO3, FiO2, pH, PaCO2, SaO2, AST, BUN, Alkalinephos, Calcium,
    Chloride, Creatinine, Bilirubin_direct, Glucose, Lactate, Magnesium,
    Phosphate, Potassium, Bilirubin_total, TroponinI, Hct, Hgb, PTT, WBC,
    Fibrinogen, Platelets,
    Age, Gender, Unit1, Unit2, HospAdmTime, ICULOS,

    -- Original engineered features
    ROUND(ABS(HR - hr_mean_3h), 2)  AS hr_volatility_3h,
    ROUND(Temp - temp_mean_4h, 2)   AS temp_trend_4h,
    CASE WHEN SBP > 0 THEN ROUND(CAST(HR AS REAL) / SBP, 3) END AS shock_index,

    -- Rolling summaries
    hr_mean_6h, hr_min_6h, hr_max_6h, (hr_max_6h - hr_min_6h) AS hr_range_6h,
    resp_mean_6h, resp_max_6h,
    map_mean_6h, map_min_6h,
    sbp_mean_6h, sbp_min_6h,
    temp_mean_6h, temp_max_6h,
    o2sat_min_6h,

    -- Drift from the patient's own 24-hour baseline
    (hr_mean_6h   - hr_mean_24h)   AS hr_drift_6v24,
    (resp_mean_6h - resp_mean_24h) AS resp_drift_6v24,
    (map_mean_6h  - map_mean_24h)  AS map_drift_6v24,

    -- Recent labs
    wbc_mean_24h, lactate_max_24h, creatinine_max_24h,
    platelets_min_24h, bilirubin_max_24h,

    -- Derived physiology
    (SBP - DBP) AS pulse_pressure,
    CASE WHEN Creatinine > 0 THEN ROUND(BUN / Creatinine, 2) END AS bun_creatinine_ratio,
    CASE WHEN sbp_mean_6h > 0 THEN ROUND(hr_mean_6h / sbp_mean_6h, 3) END AS shock_index_6h,

    -- SIRS criteria met in the last 6 h (0-4); missing readings count as not met
    (CASE WHEN hr_mean_6h > 90 THEN 1 ELSE 0 END
   + CASE WHEN resp_mean_6h > 20 THEN 1 ELSE 0 END
   + CASE WHEN temp_max_6h > 38 OR temp_mean_6h < 36 THEN 1 ELSE 0 END
   + CASE WHEN wbc_mean_24h > 12 OR wbc_mean_24h < 4 THEN 1 ELSE 0 END) AS sirs_score,

    -- qSOFA-style vitals (no mental-status data in this dataset, so 0-2)
    (CASE WHEN resp_max_6h >= 22 THEN 1 ELSE 0 END
   + CASE WHEN sbp_min_6h <= 100 THEN 1 ELSE 0 END) AS qsofa_vitals,

    -- Measurement intensity
    lactate_draws_24h, wbc_draws_24h, temp_checks_24h, hr_checks_6h

FROM windowed;
