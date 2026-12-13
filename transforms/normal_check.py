import pandas as pd
import numpy as np
from scipy.stats import skew, kurtosis, normaltest
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

warnings.filterwarnings('ignore')

# ====== INPUT FILE PATH HERE ======
file_path = "data/merged_dataset_9_nonhandheld_3.csv"  # Change this to your .xlsx file path

# ====== LOAD CSV ======
df = pd.read_csv(file_path)

# ====== ANALYZE NUMERIC COLUMNS ======
numeric_df = df.select_dtypes(include=[np.number])
analysis_results = []


def suggest_normalization(col_data):
    col_data = col_data.dropna()
    sk = skew(col_data)
    ku = kurtosis(col_data)
    _, p_val = normaltest(col_data)

    q1 = col_data.quantile(0.25)
    q3 = col_data.quantile(0.75)
    iqr = q3 - q1
    outliers = ((col_data < (q1 - 1.5 * iqr)) | (col_data > (q3 + 1.5 * iqr))).sum()

    if p_val > 0.05 and outliers == 0:
        method = 'StandardScaler'
        reason = 'Data appears normal and free of outliers.'
    elif outliers > 0:
        method = 'RobustScaler'
        reason = f'Data has {outliers} outliers; robust scaling preferred.'
    elif abs(sk) > 1 or abs(ku) > 3:
        method = 'PowerTransformer'
        reason = 'Highly skewed or heavy tails; use PowerTransformer.'
    else:
        method = 'MinMaxScaler'
        reason = 'Data is not normal but has no severe skew or outliers.'

    return method, reason, sk, ku, p_val, outliers


for col in numeric_df.columns:
    method, reason, sk, ku, p_val, outliers = suggest_normalization(numeric_df[col])
    analysis_results.append({
        'Column': col,
        'Recommended Method': method,
        'Reason': reason,
        'Skewness': sk,
        'Kurtosis': ku,
        'Normality p-value': p_val,
        'Outliers': outliers
    })

results_df = pd.DataFrame(analysis_results)

# Optional: Save the results
results_df.to_csv("output/normalization_analysis_results.csv", index=False)

# Show first few results
print(results_df.head(10))
