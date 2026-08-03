-- Create a high-performance relational database view for engineered features
DROP VIEW IF EXISTS v_engineered_icu_vitals;

CREATE VIEW v_engineered_icu_vitals AS
WITH windowed_vitals AS (
    SELECT 
        patient_id,
        hour_idx,
        HR,
        O2Sat,
        Temp,
        SBP,
        MAP,
        DBP,
        Resp,
        Glucose,
        Lactate,
        WBC,
        Age,
        Gender,
        ICULOS,
        SepsisLabel,
        
        -- 1. Rolling 3-Hour Average Heart Rate per patient
        AVG(HR) OVER (
            PARTITION BY patient_id 
            ORDER BY hour_idx 
            ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
        ) AS rolling_avg_hr_3h,

        -- 2. Rolling 4-Hour Average Temperature per patient
        AVG(Temp) OVER (
            PARTITION BY patient_id 
            ORDER BY hour_idx 
            ROWS BETWEEN 3 PRECEDING AND CURRENT ROW
        ) AS rolling_avg_temp_4h

    FROM icu_vitals
)
SELECT 
    patient_id,
    hour_idx,
    HR,
    O2Sat,
    Temp,
    SBP,
    MAP,
    DBP,
    Resp,
    Glucose,
    Lactate,
    WBC,
    Age,
    Gender,
    ICULOS,
    SepsisLabel,

    -- 1. Heart Rate Volatility (3-Hour rolling absolute deviation from local mean)
    ROUND(ABS(HR - rolling_avg_hr_3h), 2) AS hr_volatility_3h,

    -- 2. Thermoregulatory Trend (4-Hour temperature delta against local mean)
    ROUND(Temp - rolling_avg_temp_4h, 2) AS temp_trend_4h,

    -- 3. Clinical Shock Index (HR / SBP) with safe divide protection
    CASE 
        WHEN SBP > 0 THEN ROUND(CAST(HR AS REAL) / SBP, 2)
        ELSE 0 
    END AS shock_index

FROM windowed_vitals;