import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.diagnostic import het_breuschpagan, linear_reset
from scipy.stats import shapiro
import matplotlib.pyplot as plt
import seaborn as sns
import os
import numpy as np
from pathlib import Path
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LinearRegression

# Ensure output directory exists
output_dir = "Lag_Test"
os.makedirs(output_dir, exist_ok=True)

# Read the dataset
df = pd.read_excel("data/Ln_Final.xlsx")
#df = pd.read_excel("data/US.xlsx")

# Ensure 'Year' is numeric
df['Year'] = pd.to_numeric(df['Year'], errors='coerce')

# Define variables based on dataset
dv1 = "Ln_NA_sales"
dv2 = "Platform_adoption_NA"
iv1 = "Ln_MP_On_SH"  # Online, multiplayer, single-home
iv2 = "Ln_MP_On_MH"  # Online, multiplayer, multi-home

controls = [
    "Ln_Total_Games",
    "Ln_Installed_base_NA",
    "Age",
    "Age-Square",
    "Ln_Price",
    "Quality_Index",
    "MonthPeriod",
    "OnlineRatio",
    "MultiHomeRatio",
]
control_dummies = ["Console", "Generation", "Season"]

# Summary statistics for data quality check
print("\nSummary statistics for main regression variables:")
summary_stats = df[[dv1, dv2, iv1, iv2] + controls].describe()
print(summary_stats)
summary_stats.to_csv(os.path.join(output_dir, "summary_statistics.csv"))

# Check normality of dependent variables
print("\nShapiro-Wilk test for normality of dependent variables:")
normality_tests = []
for dv in [dv1, dv2]:
    stat, p = shapiro(df[dv].dropna())
    normality_tests.append({
        'Variable': dv,
        'Shapiro_Wilk_Statistic': stat,
        'Shapiro_Wilk_p_value': p
    })
    print(f"{dv}: Statistic={stat:.4f}, p-value={p:.4f}")
normality_df = pd.DataFrame(normality_tests)
normality_df.to_csv(os.path.join(output_dir, "dv_normality_tests.csv"), index=False)

# Correlation matrix for all variables
print("\nCorrelation matrix for all variables:")
all_vars = [dv1, dv2, iv1, iv2] + controls
corr_matrix = df[all_vars].corr()
plt.figure(figsize=(14, 10))
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', vmin=-1, vmax=1, fmt='.3f')
plt.title("Correlation Matrix of All Variables (DVs, IVs, and Controls)")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "correlation_matrix.png"))
plt.close()
print(corr_matrix)
corr_matrix.to_csv(os.path.join(output_dir, "correlation_matrix.csv"))

# Verify unique values for dummy columns
dummy_info = []
for dummy in control_dummies:
    unique_vals = df[dummy].unique()
    print(f"Unique values in {dummy}:", unique_vals)
    dummy_info.append({
        'Column': dummy,
        'Unique_Values': ', '.join(map(str, unique_vals)),
        'Count': len(unique_vals)
    })
dummy_info_df = pd.DataFrame(dummy_info)
dummy_info_df.to_csv(os.path.join(output_dir, "dummy_variables_info.csv"), index=False)

# Check data types of main regression columns
print("\nData types of main regression columns:")
data_types = df[[dv1, dv2, iv1, iv2] + controls].dtypes
print(data_types)
data_types_df = pd.DataFrame({'Column': data_types.index, 'Data_Type': data_types.values})
data_types_df.to_csv(os.path.join(output_dir, "data_types.csv"), index=False)

# Check for non-numeric values in main regression columns
print("\nChecking for non-numeric values in main regression columns:")
non_numeric_info = []
for col in [dv1, dv2, iv1, iv2] + controls:
    non_numeric = df[col].apply(lambda x: not isinstance(x, (int, float, np.number)))
    if non_numeric.any():
        print(f"Non-numeric values found in {col}:")
        print(df[non_numeric][col])
        non_numeric_info.append({
            'Column': col,
            'Non_Numeric_Count': non_numeric.sum(),
            'Non_Numeric_Values': ', '.join(map(str, df[non_numeric][col].unique()))
        })
    else:
        non_numeric_info.append({
            'Column': col,
            'Non_Numeric_Count': 0,
            'Non_Numeric_Values': 'None'
        })
non_numeric_df = pd.DataFrame(non_numeric_info)
non_numeric_df.to_csv(os.path.join(output_dir, "non_numeric_values.csv"), index=False)

# Convert regression columns to numeric, coercing errors to NaN
for col in [dv1, dv2, iv1, iv2] + controls:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# Check for missing values after conversion
print("\nMissing values after numeric conversion:")
missing_values = df[[dv1, dv2, iv1, iv2] + controls + control_dummies].isna().sum()
print(missing_values)
missing_values_df = pd.DataFrame({'Column': missing_values.index, 'Missing_Count': missing_values.values})
missing_values_df.to_csv(os.path.join(output_dir, "missing_values.csv"), index=False)

# Drop rows with NaNs in regression columns
original_shape = df.shape
df = df.dropna(subset=[dv1, dv2, iv1, iv2] + controls + control_dummies)
print(f"\nDataset shape after dropping NaNs: {df.shape}")
data_cleaning_summary = pd.DataFrame({
    'Step': ['Original Data', 'After Dropping NaNs'],
    'Rows': [original_shape[0], df.shape[0]],
    'Columns': [original_shape[1], df.shape[1]],
    'Rows_Dropped': [0, original_shape[0] - df.shape[0]]
})
data_cleaning_summary.to_csv(os.path.join(output_dir, "data_cleaning_summary.csv"), index=False)

# ============================================================================
# LAG VARIABLES CREATION
# ============================================================================

# Define variables that should have lags created
lag_variables = [iv1, iv2, "Ln_Total_Games", "Quality_Index"]

# Define number of lags to create
max_lags = 12  # Creates t-0 (current) to t-12 lags

print(f"\nCreating lag variables for: {lag_variables}")
print(f"Maximum lags: {max_lags}")

# Sort dataframe by Console and Year-Month to ensure proper time ordering
df['YearMonth'] = df['Year'].astype(str) + df['Month'].astype(str).str.zfill(2)
df['YearMonth'] = pd.to_numeric(df['YearMonth'])

# Sort by Console and YearMonth
df = df.sort_values(['Console', 'YearMonth'])

# Create lag variables
lag_cols_created = []
for var in lag_variables:
    for lag in range(0, max_lags + 1):  # Include lag 0 (current period)
        lag_col_name = f"{var}_lag{lag}" if lag > 0 else var
        if lag > 0:
            df[lag_col_name] = df.groupby('Console')[var].shift(lag)
            lag_cols_created.append(lag_col_name)
            print(f"Created {lag_col_name}")
        else:
            lag_cols_created.append(var)  # Include original variable as lag 0
            print(f"Including {var} as lag 0")

# Check missing values in lag variables
print(f"\nObservations before creating lags: {len(df)}")
print(f"Missing values in lag variables:")
for col in lag_cols_created:
    missing = df[col].isna().sum()
    print(f"  {col}: {missing} missing values")

# Drop rows with missing lag values
print(f"\nDropping rows with missing lag values...")
df_with_lags = df.dropna(subset=lag_cols_created)
print(f"Observations after dropping missing lags: {len(df_with_lags)}")

# Save lag variables info
lag_info = pd.DataFrame({
    'Original_Variable': [var for var in lag_variables for _ in range(max_lags + 1)],
    'Lag_Variable': lag_cols_created,
    'Lag_Period': [i for var in lag_variables for i in range(max_lags + 1)],
    'Missing_Values': [df[col].isna().sum() for col in lag_cols_created]
})
lag_info.to_csv(os.path.join(output_dir, "lag_variables_info.csv"), index=False)

# Update the dataframe
df = df_with_lags.copy()

# Convert dummy columns to strings
for dummy in control_dummies:
    df[dummy] = df[dummy].astype(str)

# Convert to dummy variables
df = pd.get_dummies(df, columns=control_dummies, drop_first=True)

# Get dummy variable columns
dummy_cols = [col for col in df.columns if any(col.startswith(f"{dummy}_") for dummy in control_dummies)]

# Convert dummy columns to numeric
for col in dummy_cols:
    df[col] = df[col].astype(float)

# Combine controls with dummies
all_controls = controls + dummy_cols

# Update all_controls to include lag variables
lag_controls = lag_cols_created
all_controls_with_lags = controls + dummy_cols + lag_controls

print(f"\nTotal control variables (including lags): {len(all_controls_with_lags)}")
print(f"Lag variables added to controls: {lag_controls}")

print("\nLag variables creation completed!")
print("=" * 50)

# Function to compute VIF
def calculate_vif(X):
    vif_data = pd.DataFrame()
    vif_data["Variable"] = X.columns
    vif_data["VIF"] = [
        variance_inflation_factor(X.values, i) if np.isfinite(variance_inflation_factor(X.values, i)) else np.inf for i
        in range(X.shape[1])]
    return vif_data

# Function to run OLS regression
def run_ols_regression(dv, ivs, controls, data, dummy_prefixes, model_name):
    X = data[ivs + controls]
    y = data[dv]

    print(f"\nData types for X in model with DV={dv}, IVs={ivs}:")
    print(X.dtypes)

    X = X.astype(float)
    y = y.astype(float)

    if X.isna().any().any():
        print(f"NaN values found in X for DV={dv}, IVs={ivs}:")
        print(X.isna().sum())
    if y.isna().any():
        print(f"NaN values found in y ({dv})")

    X = sm.add_constant(X)
    model = sm.OLS(y, X).fit(cov_type='HC3')

    vif = calculate_vif(X.drop(columns=['const'], errors='ignore'))
    print(f"\nVIF for model with DV={dv}, IVs={ivs}:\n", vif)

    try:
        stat, p = shapiro(model.resid)
        normality_result = {"Shapiro-Wilk Statistic": stat, "Shapiro-Wilk p-value": p}
    except Exception as e:
        print(f"Error in Shapiro-Wilk test for {dv}, {ivs}: {e}")
        normality_result = {"Shapiro-Wilk Statistic": np.nan, "Shapiro-Wilk p-value": np.nan}

    try:
        bp_test = het_breuschpagan(model.resid, X)
        bp_result = {"Breusch-Pagan Statistic": bp_test[0], "Breusch-Pagan p-value": bp_test[1]}
    except Exception as e:
        print(f"Error in Breusch-Pagan test for {dv}, {ivs}: {e}")
        bp_result = {"Breusch-Pagan Statistic": np.nan, "Breusch-Pagan p-value": np.nan}

    try:
        reset_test = linear_reset(model, power=2, test_type='fitted')
        reset_result = {
            "Ramsey RESET Statistic": float(np.atleast_1d(reset_test.statistic).flatten()[0]),
            "Ramsey RESET p-value": float(np.atleast_1d(reset_test.pvalue).flatten()[0])
        }
    except Exception as e:
        print(f"Error in Ramsey RESET test for {dv}, {ivs}: {e}")
        reset_result = {"Ramsey RESET Statistic": np.nan, "Ramsey RESET p-value": np.nan}

    try:
        influence = model.get_influence()
        cooks_d = influence.cooks_distance[0]
        cooks_result = {"Max Cook's Distance": np.max(cooks_d), "Influential Points (>1)": np.sum(cooks_d > 1)}
    except Exception as e:
        print(f"Error in Cook's Distance for {dv}, {ivs}: {e}")
        cooks_result = {"Max Cook's Distance": np.nan, "Influential Points (>1)": 0}

    try:
        dw_stat = sm.stats.stattools.durbin_watson(model.resid)
        dw_result = {"Durbin-Watson Statistic": dw_stat}
    except Exception as e:
        print(f"Error in Durbin-Watson test for {dv}, {ivs}: {e}")
        dw_result = {"Durbin-Watson Statistic": np.nan}

    f_test_results = {}
    for prefix in dummy_prefixes:
        group_cols = [col for col in X.columns if col.startswith(f"{prefix}_")]
        if group_cols:
            restrictions = [f"{col}=0" for col in group_cols]
            try:
                f_test = model.f_test(restrictions)
                f_stat = float(np.atleast_1d(f_test.statistic).flatten()[0])
                f_pvalue = float(np.atleast_1d(f_test.pvalue).flatten()[0])
                f_test_results[prefix] = {
                    "F-statistic": f_stat,
                    "F-test p-value": f_pvalue
                }
            except Exception as e:
                print(f"Error in F-test for {prefix}: {e}")
                f_test_results[prefix] = {
                    "F-statistic": np.nan,
                    "F-test p-value": np.nan
                }

    plt.figure(figsize=(10, 6))
    plt.scatter(model.fittedvalues, model.resid, alpha=0.5)
    plt.axhline(0, color='red', linestyle='--')
    plt.xlabel("Fitted Values")
    plt.ylabel("Residuals")
    plt.title(f"Residuals vs Fitted for {dv} with IVs={ivs}")
    plt.savefig(os.path.join(output_dir, f"residuals_vs_fitted_{dv}_{'_'.join(ivs)}.png"))
    plt.close()

    sm.qqplot(model.resid, line='s')
    plt.title(f"Q-Q Plot of Residuals for {dv} with IVs={ivs}")
    plt.savefig(os.path.join(output_dir, f"qq_plot_{dv}_{'_'.join(ivs)}.png"))
    plt.close()

    plt.figure(figsize=(10, 6))
    sns.histplot(model.resid, kde=True)
    plt.title(f"Histogram of Residuals for {dv} with IVs={ivs}")
    plt.savefig(os.path.join(output_dir, f"residuals_histogram_{dv}_{'_'.join(ivs)}.png"))
    plt.close()

    print(f"\nModel Summary for {model_name}:\n", model.summary())

    return model, {
        "VIF": vif,
        "Normality": normality_result,
        "Breusch-Pagan": bp_result,
        "Ramsey RESET": reset_result,
        "Cook's Distance": cooks_result,
        "Durbin-Watson": dw_result,
        "F-tests": f_test_results
    }

# ============================================================================
# MODEL DEFINITIONS
# ============================================================================

# Define original models (without lags)
original_models = [
    (dv1, [iv1], all_controls, "Model1_Ln_NA_sales_Ln_MP_On_SH"),
    (dv1, [iv2], all_controls, "Model2_Ln_NA_sales_Ln_MP_On_MH"),
    (dv1, [iv1, iv2], all_controls, "Model3_Ln_NA_sales_Ln_MP_On_SH_Ln_MP_On_MH"),
    (dv2, [iv1], all_controls, "Model4_Platform_adoption_NA_Ln_MP_On_SH"),
    (dv2, [iv2], all_controls, "Model5_Platform_adoption_NA_Ln_MP_On_MH"),
    (dv2, [iv1, iv2], all_controls, "Model6_Platform_adoption_NA_Ln_MP_On_SH_Ln_MP_MH")
]

# Define models with lag variables
models_with_lags = []
for lag in range(max_lags + 1):
    lag_suffix = f"_lag{lag}" if lag > 0 else ""
    model_list = [
        (dv1, [iv1 + lag_suffix], all_controls, f"Model_Ln_NA_sales_Ln_MP_On_SH_lag{lag}"),
        (dv1, [iv2 + lag_suffix], all_controls, f"Model_Ln_NA_sales_Ln_MP_On_MH_lag{lag}"),
        (dv1, [iv1 + lag_suffix, iv2 + lag_suffix], all_controls, f"Model_Ln_NA_sales_both_lag{lag}"),
        (dv2, [iv1 + lag_suffix], all_controls, f"Model_Platform_adoption_Ln_MP_On_SH_lag{lag}"),
        (dv2, [iv2 + lag_suffix], all_controls, f"Model_Platform_adoption_Ln_MP_On_MH_lag{lag}"),
        (dv2, [iv1 + lag_suffix, iv2 + lag_suffix], all_controls, f"Model_Platform_adoption_both_lag{lag}")
    ]
    models_with_lags.extend(model_list)

# Combine all models
models = original_models + models_with_lags

print(f"\nTotal number of models to run: {len(models)}")
print("Model list:")
for i, (dv, ivs, controls, name) in enumerate(models, 1):
    print(f"{i:2d}. {name}")

print("\n" + "=" * 60)
print("STARTING REGRESSION ANALYSIS")
print("=" * 60)

# Run regressions and collect results
results = []
diagnostic_results = []
all_vif_results = []
regression_summary_by_lag = {f"lag_{i}": [] for i in range(max_lags + 1)}

for dv, ivs, controls, model_name in models:
    try:
        model, diagnostics = run_ols_regression(dv, ivs, controls, df, dummy_prefixes=control_dummies, model_name=model_name)

        # Store main regression results
        result = {
            "Model": model_name,
            "Params": model.params,
            "Pvalues": model.pvalues,
            "Std_Errors": model.bse,
            "Confidence_Intervals_Lower": model.conf_int()[0],
            "Confidence_Intervals_Upper": model.conf_int()[1],
            "F-statistic": model.fvalue if hasattr(model, 'fvalue') else np.nan,
            "F-p-value": model.f_pvalue if hasattr(model, 'f_pvalue') else np.nan,
            "R-squared": model.rsquared,
            "Adj R-squared": model.rsquared_adj,
            "AIC": model.aic,
            "BIC": model.bic,
            "Log-likelihood": model.llf,
            "N_observations": model.nobs
        }
        results.append(result)

        # Store VIF results
        vif_df = diagnostics["VIF"].copy()
        vif_df["Model"] = model_name
        all_vif_results.append(vif_df)

        # Store diagnostic results
        diagnostic_result_row = {
            "Model": model_name,
            "Shapiro_Wilk_Statistic": diagnostics["Normality"]["Shapiro-Wilk Statistic"],
            "Shapiro_Wilk_p_value": diagnostics["Normality"]["Shapiro-Wilk p-value"],
            "Breusch_Pagan_Statistic": diagnostics["Breusch-Pagan"]["Breusch-Pagan Statistic"],
            "Breusch_Pagan_p_value": diagnostics["Breusch-Pagan"]["Breusch-Pagan p-value"],
            "Ramsey_RESET_Statistic": diagnostics["Ramsey RESET"]["Ramsey RESET Statistic"],
            "Ramsey_RESET_p_value": diagnostics["Ramsey RESET"]["Ramsey RESET p-value"],
            "Max_Cooks_Distance": diagnostics["Cook's Distance"]["Max Cook's Distance"],
            "Influential_Points_Count": diagnostics["Cook's Distance"]["Influential Points (>1)"],
            "Durbin_Watson_Statistic": diagnostics["Durbin-Watson"]["Durbin-Watson Statistic"]
        }

        for prefix, f_result in diagnostics["F-tests"].items():
            diagnostic_result_row[f"{prefix}_F_statistic"] = f_result["F-statistic"]
            diagnostic_result_row[f"{prefix}_F_p_value"] = f_result["F-test p-value"]

        diagnostic_results.append(diagnostic_result_row)

        # Assign regression results to appropriate lag group
        assigned = False
        for lag in range(max_lags + 1):
            if lag == 0 and "_lag" not in model_name:
                model_info = {
                    'Model': model_name,
                    'R_squared': result["R-squared"],
                    'Adj_R_squared': result["Adj R-squared"],
                    'F_statistic': result["F-statistic"],
                    'F_p_value': result["F-p-value"],
                    'N_observations': result["N_observations"],
                    'AIC': result["AIC"],
                    'BIC': result["BIC"]
                }
                for var_name in result["Params"].index:
                    row = model_info.copy()
                    p_val = result["Pvalues"].get(var_name, np.nan)
                    row.update({
                        'Variable': var_name,
                        'Coefficient': result["Params"].get(var_name, np.nan),
                        'Std_Error': result["Std_Errors"].get(var_name, np.nan),
                        't_value': result["Params"].get(var_name, np.nan) / result["Std_Errors"].get(var_name, np.nan) if result["Std_Errors"].get(var_name, 0) != 0 else np.nan,
                        'P_value': p_val,
                        'CI_Lower_95': result["Confidence_Intervals_Lower"].get(var_name, np.nan),
                        'CI_Upper_95': result["Confidence_Intervals_Upper"].get(var_name, np.nan),
                        'Significance': '***' if p_val < 0.001 else '**' if p_val < 0.01 else '*' if p_val < 0.05 else '.' if p_val < 0.1 else ''
                    })
                    regression_summary_by_lag["lag_0"].append(row)
                assigned = True
                break
            elif model_name.endswith(f"_lag{lag}"):
                model_info = {
                    'Model': model_name,
                    'R_squared': result["R-squared"],
                    'Adj_R_squared': result["Adj R-squared"],
                    'F_statistic': result["F-statistic"],
                    'F_p_value': result["F-p-value"],
                    'N_observations': result["N_observations"],
                    'AIC': result["AIC"],
                    'BIC': result["BIC"]
                }
                for var_name in result["Params"].index:
                    row = model_info.copy()
                    p_val = result["Pvalues"].get(var_name, np.nan)
                    row.update({
                        'Variable': var_name,
                        'Coefficient': result["Params"].get(var_name, np.nan),
                        'Std_Error': result["Std_Errors"].get(var_name, np.nan),
                        't_value': result["Params"].get(var_name, np.nan) / result["Std_Errors"].get(var_name, np.nan) if result["Std_Errors"].get(var_name, 0) != 0 else np.nan,
                        'P_value': p_val,
                        'CI_Lower_95': result["Confidence_Intervals_Lower"].get(var_name, np.nan),
                        'CI_Upper_95': result["Confidence_Intervals_Upper"].get(var_name, np.nan),
                        'Significance': '***' if p_val < 0.001 else '**' if p_val < 0.01 else '*' if p_val < 0.05 else '.' if p_val < 0.1 else ''
                    })
                    regression_summary_by_lag[f"lag_{lag}"].append(row)
                assigned = True
                break
        if not assigned:
            print(f"Warning: Model {model_name} was not assigned to any lag group.")

    except Exception as e:
        print(f"Error running model {model_name}: {e}")
        results.append({
            "Model": model_name,
            "Params": pd.Series(),
            "Pvalues": pd.Series(),
            "Std_Errors": pd.Series(),
            "Confidence_Intervals_Lower": pd.Series(),
            "Confidence_Intervals_Upper": pd.Series(),
            "F-statistic": np.nan,
            "F-p-value": np.nan,
            "R-squared": np.nan,
            "Adj R-squared": np.nan,
            "AIC": np.nan,
            "BIC": np.nan,
            "Log-likelihood": np.nan,
            "N_observations": 0
        })
        diagnostic_results.append({
            "Model": model_name,
            "Shapiro_Wilk_Statistic": np.nan,
            "Shapiro_Wilk_p_value": np.nan,
            "Breusch_Pagan_Statistic": np.nan,
            "Breusch_Pagan_p_value": np.nan,
            "Ramsey_RESET_Statistic": np.nan,
            "Ramsey_RESET_p_value": np.nan,
            "Max_Cooks_Distance": np.nan,
            "Influential_Points_Count": 0,
            "Durbin_Watson_Statistic": np.nan
        })

# Save VIF results
if all_vif_results:
    vif_combined = pd.concat(all_vif_results, ignore_index=True)
    vif_combined = vif_combined.round(4)
    vif_combined.to_csv(os.path.join(output_dir, "vif_results.csv"), index=False)
else:
    pd.DataFrame({"Model": [], "Variable": [], "VIF": []}).to_csv(os.path.join(output_dir, "vif_results.csv"), index=False)

# Save diagnostic results
if diagnostic_results:
    diagnostic_df = pd.DataFrame(diagnostic_results)
    numeric_cols = diagnostic_df.select_dtypes(include=[np.number]).columns
    diagnostic_df[numeric_cols] = diagnostic_df[numeric_cols].round(4)
    diagnostic_df.to_csv(os.path.join(output_dir, "diagnostic_results.csv"), index=False)
else:
    pd.DataFrame({
        "Model": [],
        "Shapiro_Wilk_Statistic": [],
        "Shapiro_Wilk_p_value": [],
        "Breusch_Pagan_Statistic": [],
        "Breusch_Pagan_p_value": [],
        "Ramsey_RESET_Statistic": [],
        "Ramsey_RESET_p_value": [],
        "Max_Cooks_Distance": [],
        "Influential_Points_Count": [],
        "Durbin_Watson_Statistic": []
    }).to_csv(os.path.join(output_dir, "diagnostic_results.csv"), index=False)

# Save regression summaries for each lag
for lag in range(max_lags + 1):
    regression_summary_data = regression_summary_by_lag[f"lag_{lag}"]
    if regression_summary_data:
        regression_summary_df = pd.DataFrame(regression_summary_data)
        numeric_cols = ['R_squared', 'Adj_R_squared', 'F_statistic', 'F_p_value', 'N_observations',
                        'AIC', 'BIC', 'Coefficient', 'Std_Error', 't_value', 'P_value', 'CI_Lower_95', 'CI_Upper_95']
        regression_summary_df[numeric_cols] = regression_summary_df[numeric_cols].apply(lambda x: pd.to_numeric(x, errors='coerce')).round(4)
        regression_summary_df.to_csv(os.path.join(output_dir, f"regression_summary_lag_{lag}.csv"), index=False)
    else:
        pd.DataFrame({
            'Model': [], 'R_squared': [], 'Adj_R_squared': [], 'F_statistic': [], 'F_p_value': [],
            'N_observations': [], 'AIC': [], 'BIC': [], 'Variable': [], 'Coefficient': [],
            'Std_Error': [], 't_value': [], 'P_value': [], 'CI_Lower_95': [], 'CI_Upper_95': [], 'Significance': []
        }).to_csv(os.path.join(output_dir, f"regression_summary_lag_{lag}.csv"), index=False)

# Create F-test results summary
f_test_summary = []
for result in diagnostic_results:
    model_name = result["Model"]
    for key, value in result.items():
        if key.endswith("_F_statistic") or key.endswith("_F_p_value"):
            test_type = key.replace("_F_statistic", "").replace("_F_p_value", "")
            if key.endswith("_F_statistic"):
                f_test_summary.append({
                    "Model": model_name,
                    "Test_Type": test_type,
                    "F_statistic": value,
                    "F_p_value": result.get(f"{test_type}_F_p_value", np.nan)
                })

if f_test_summary:
    f_test_df = pd.DataFrame(f_test_summary)
    f_test_df = f_test_df.round(4)
    f_test_df.to_csv(os.path.join(output_dir, "f_test_results.csv"), index=False)
else:
    pd.DataFrame({"Model": [], "Test_Type": [], "F_statistic": [], "F_p_value": []}).to_csv(os.path.join(output_dir, "f_test_results.csv"), index=False)

# Plotting function for boxplots
def create_plots(dv, variables, group_by, group_name, output_dir, data):
    plt.figure(figsize=(12, 8))
    melted_df = pd.melt(data, id_vars=[group_by], value_vars=variables,
                        var_name="Variable", value_name="Value")
    sns.boxplot(x=group_by, y="Value", hue="Variable", data=melted_df)
    plt.title(f"{', '.join(variables)} by {group_name}")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{dv}_variables_by_{group_name}.png"))
    plt.close()

# Generate plots for each DV by Console
console_cols = [col for col in df.columns if col.startswith("Console_")]
if console_cols:
    df["Console"] = df[console_cols].idxmax(axis=1).str.replace("Console_", "")
    create_plots(dv1, [dv1, iv1, iv2, "Ln_Total_Games"], "Console", "Console", output_dir, df)
    create_plots(dv2, [dv2, iv1, iv2, "Ln_Total_Games"], "Console", "Console", output_dir, df)

print("\n" + "=" * 50)
print("REGRESSION ANALYSIS COMPLETED")
print("=" * 50)
print("All results have been saved to CSV files:")
print(f"1. Summary statistics: {os.path.join(output_dir, 'summary_statistics.csv')}")
print(f"2. DV normality tests: {os.path.join(output_dir, 'dv_normality_tests.csv')}")
print(f"3. Correlation matrix: {os.path.join(output_dir, 'correlation_matrix.csv')}")
print(f"4. Data types: {os.path.join(output_dir, 'data_types.csv')}")
print(f"5. Missing values: {os.path.join(output_dir, 'missing_values.csv')}")
print(f"6. Data cleaning summary: {os.path.join(output_dir, 'data_cleaning_summary.csv')}")
for lag in range(max_lags + 1):
    print(f"7. Regression summary (lag {lag}): {os.path.join(output_dir, f'regression_summary_lag_{lag}.csv')}")
print(f"8. Diagnostic results: {os.path.join(output_dir, 'diagnostic_results.csv')}")
print(f"9. VIF results: {os.path.join(output_dir, 'vif_results.csv')}")
print(f"10. F-test results: {os.path.join(output_dir, 'f_test_results.csv')}")
print(f"11. Plots saved in '{output_dir}' directory.")
print("=" * 50)

# Save model setup info
model_info_path = os.path.join(output_dir, "model_variables_summary.txt")
with open(model_info_path, "w") as f:
    f.write("Dependent Variables (DVs):\n")
    f.write(f"  dv1 = {dv1}\n")
    f.write(f"  dv2 = {dv2}\n\n")
    f.write("Independent Variables (IVs):\n")
    f.write(f"  iv1 = {iv1}  # Online, multiplayer, single-home\n")
    f.write(f"  iv2 = {iv2}  # Online, multiplayer, multi-home\n\n")
    f.write("Control Variables:\n")
    for ctrl in controls:
        f.write(f"  - {ctrl}\n")
    f.write("\nControl Dummies:\n")
    for dummy in control_dummies:
        f.write(f"  - {dummy}\n")

print(f"12. Model variable summary saved at: {model_info_path}")

# Cross-validation
for dv, ivs, controls, model_name in models:
    try:
        X = df[ivs + controls].astype(float)
        y = df[dv].astype(float)
        lr = LinearRegression()
        scores = cross_val_score(lr, X, y, cv=5, scoring='r2')
        print(f"Cross-validated R-squared for {model_name}: {scores.mean():.4f} ± {scores.std():.4f}")
    except Exception as e:
        print(f"Error in cross-validation for {model_name}: {e}")