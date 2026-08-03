import os
import sqlite3
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Path Configurations
DB_PATH = os.path.join("data", "sepsis_hospital.db")
OUTPUT_DIR = "eda_plots"

def load_and_impute_data():
    """Extract data from SQL view and apply clinical 4-hr forward fill."""
    if not os.path.exists(DB_PATH):
        raise FileNotFoundError(f"Database missing at '{DB_PATH}'. Run seed_db.py and build_features.py first.")

    print("🔌 Connecting to database and pulling engineered clinical view...")
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query("SELECT * FROM v_engineered_icu_vitals;", conn)
    conn.close()

    # Impute missing values for clean plotting
    non_impute_cols = ['patient_id', 'hour_idx', 'SepsisLabel']
    feature_cols = [c for c in df.columns if c not in non_impute_cols]
    
    df[feature_cols] = df.groupby('patient_id')[feature_cols].transform(lambda x: x.ffill(limit=4))
    df[feature_cols] = df[feature_cols].fillna(df[feature_cols].median())
    
    return df

def generate_eda_plots(df):
    """
    Generates pathophysiological EDA visualizations:
    1. Heart Rate Volatility Distribution Overlay
    2. Clinical Feature Correlation Heatmap
    3. Shock Index Comparison Boxplot
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="muted")

    # -------------------------------------------------------------------
    # Plot 1: Heart Rate Volatility Distribution Overlay
    # -------------------------------------------------------------------
    print("📊 Generating Plot 1: Heart Rate Volatility Distribution...")
    plt.figure(figsize=(10, 6))
    
    sns.kdeplot(
        data=df[df['SepsisLabel'] == 0], 
        x='hr_volatility_3h', 
        fill=True, 
        color="#2ecc71", 
        label="Stable (SepsisLabel = 0)", 
        alpha=0.4, 
        common_norm=False
    )
    sns.kdeplot(
        data=df[df['SepsisLabel'] == 1], 
        x='hr_volatility_3h', 
        fill=True, 
        color="#e74c3c", 
        label="High Risk (SepsisLabel = 1)", 
        alpha=0.5, 
        common_norm=False
    )
    
    plt.title("Pathophysiological Shift: 3-Hour Heart Rate Volatility Overlay", fontsize=14, fontweight='bold', pad=15)
    plt.xlabel("Heart Rate Volatility Index (Rolling Absolute Deviation)", fontsize=12)
    plt.ylabel("Probability Density", fontsize=12)
    plt.xlim(0, 30)  # Filter outliers for clean display
    plt.legend(title="Patient Status", loc="upper right")
    
    plot1_path = os.path.join(OUTPUT_DIR, "hr_volatility_distribution.png")
    plt.savefig(plot1_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f" Saved: {plot1_path}")

    # -------------------------------------------------------------------
    # Plot 2: Correlation Heatmap of Key Physiological Markers
    # -------------------------------------------------------------------
    print("📊 Generating Plot 2: Feature Correlation Heatmap...")
    plt.figure(figsize=(11, 8))
    
    selected_features = [
        'HR', 'Resp', 'Temp', 'SBP', 'MAP', 'O2Sat', 
        'hr_volatility_3h', 'temp_trend_4h', 'shock_index', 'SepsisLabel'
    ]
    
    corr_matrix = df[selected_features].corr()
    
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    cmap = sns.diverging_palette(230, 20, as_cmap=True)
    
    sns.heatmap(
        corr_matrix, 
        mask=mask, 
        cmap=cmap, 
        vmax=0.5, 
        vmin=-0.5, 
        center=0,
        annot=True, 
        fmt=".2f", 
        square=True, 
        linewidths=.5, 
        cbar_kws={"shrink": .8}
    )
    
    plt.title("Clinical Feature Correlation Matrix", fontsize=14, fontweight='bold', pad=15)
    
    plot2_path = os.path.join(OUTPUT_DIR, "clinical_correlation_heatmap.png")
    plt.savefig(plot2_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f" Saved: {plot2_path}")

    # -------------------------------------------------------------------
    # Plot 3: Clinical Shock Index Distribution across Cohorts
    # -------------------------------------------------------------------
    print("📊 Generating Plot 3: Shock Index Comparison Boxplot...")
    plt.figure(figsize=(8, 6))
    
    sns.boxplot(
        data=df, 
        x='SepsisLabel', 
        y='shock_index', 
        palette=["#3498db", "#e74c3c"],
        showfliers=False  # Hide extreme outliers for readability
    )
    
    plt.xticks([0, 1], ['Stable ICU Hours (0)', 'Impending Sepsis Hours (1)'])
    plt.title("Systemic Failure Indicator: Clinical Shock Index (HR / SBP)", fontsize=14, fontweight='bold', pad=15)
    plt.xlabel("Patient Cohort Status", fontsize=12)
    plt.ylabel("Shock Index Ratio", fontsize=12)
    
    plot3_path = os.path.join(OUTPUT_DIR, "shock_index_comparison.png")
    plt.savefig(plot3_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f" Saved: {plot3_path}")

    print("=" * 80)
    print(f"✨ All EDA visual assets generated and saved to '{OUTPUT_DIR}/' folder!")
    print("=" * 80)

if __name__ == "__main__":
    clinical_df = load_and_impute_data()
    generate_eda_plots(clinical_df)