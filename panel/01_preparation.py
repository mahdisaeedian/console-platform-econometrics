import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats


# Part 1: Read the data
def load_data(file_path):
    """
    Load the dataset from a CSV file.
    """
    print(f"Loading data from {file_path}...")
    try:
        df = pd.read_csv(file_path)
        print(f"Successfully loaded data with {df.shape[0]} rows and {df.shape[1]} columns.")
        return df
    except Exception as e:
        print(f"Error loading data: {e}")
        return None


# Assume file_path is provided
df = load_data("sample_platform_data.csv")


# Display basic information about the dataset
def explore_data(df):
    """
    Display basic information about the dataset.
    """
    print("\n--- Dataset Overview ---")
    print(f"Shape: {df.shape}")
    print("\nFirst 5 rows:")
    print(df.head())
    print("\nData types:")
    print(df.dtypes)
    print("\nMissing values per column:")
    missing = df.isnull().sum()
    print(missing[missing > 0])

    return None


explore_data(df)


# Part 2: Handle missing values using multiple imputation
def handle_missing_values(df, method='iterative'):
    """
    Handle missing values in the dataset using specified method.

    Parameters:
    - df: pandas DataFrame
    - method: 'iterative' (MICE) or 'mean' or 'median'

    Returns:
    - DataFrame with imputed values
    """
    print("\n--- Handling Missing Values ---")

    # Make a copy to avoid modifying the original
    df_imputed = df.copy()

    # Separate categorical and numerical columns
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns
    numerical_cols = df.select_dtypes(include=['int64', 'float64']).columns

    # Fill categorical columns with mode
    for col in categorical_cols:
        if df_imputed[col].isnull().sum() > 0:
            mode_val = df_imputed[col].mode()[0]
            df_imputed[col].fillna(mode_val, inplace=True)
            print(f"Filled missing values in {col} with mode: {mode_val}")

    # Handle numerical columns based on specified method
    if method == 'iterative':
        # MICE (Multiple Imputation by Chained Equations)
        imputer = IterativeImputer(random_state=42, max_iter=10)
        numerical_data = df_imputed[numerical_cols]

        # Only impute if there are missing values
        if numerical_data.isnull().sum().sum() > 0:
            imputed_data = imputer.fit_transform(numerical_data)
            df_imputed[numerical_cols] = imputed_data
            print(f"Performed iterative imputation on {len(numerical_cols)} numerical columns")

    elif method == 'mean':
        for col in numerical_cols:
            if df_imputed[col].isnull().sum() > 0:
                mean_val = df_imputed[col].mean()
                df_imputed[col].fillna(mean_val, inplace=True)
                print(f"Filled missing values in {col} with mean: {mean_val:.2f}")

    elif method == 'median':
        for col in numerical_cols:
            if df_imputed[col].isnull().sum() > 0:
                median_val = df_imputed[col].median()
                df_imputed[col].fillna(median_val, inplace=True)
                print(f"Filled missing values in {col} with median: {median_val:.2f}")

    # Confirm no missing values remain
    missing_after = df_imputed.isnull().sum().sum()
    print(f"Missing values after imputation: {missing_after}")

    return df_imputed


# Apply multiple imputation
df_imputed = handle_missing_values(df, method='iterative')


# Part 3: Normalize variables using min-max or z-score standardization
def normalize_variables(df, method='z-score', columns_to_normalize=None):
    """
    Normalize numerical variables using specified method.

    Parameters:
    - df: pandas DataFrame
    - method: 'z-score' or 'min-max'
    - columns_to_normalize: list of columns to normalize, if None, all numerical columns are normalized

    Returns:
    - DataFrame with normalized values
    - Scaler object for future use
    """
    print("\n--- Normalizing Variables ---")

    df_normalized = df.copy()

    # Identify numerical columns
    if columns_to_normalize is None:
        columns_to_normalize = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
        # Exclude identification, date and certain count columns
        exclude_cols = ['Year', 'Month', 'NumberOfGames', 'Generation']
        columns_to_normalize = [col for col in columns_to_normalize if col not in exclude_cols]

    print(f"Normalizing {len(columns_to_normalize)} columns using {method} method")

    # Initialize appropriate scaler
    if method == 'z-score':
        scaler = StandardScaler()
    else:  # min-max
        scaler = MinMaxScaler()

    # Fit and transform the selected columns
    df_normalized[columns_to_normalize] = scaler.fit_transform(df_normalized[columns_to_normalize])

    # Display sample of normalized data
    print("\nSample of normalized data:")
    print(df_normalized[columns_to_normalize].head())

    return df_normalized, scaler, columns_to_normalize


# Apply normalization to appropriate columns
sales_columns = [col for col in df_imputed.columns if 'Sales' in col]
price_columns = [col for col in df_imputed.columns if 'Price' in col]
ratio_columns = [col for col in df_imputed.columns if 'Ratio' in col]
index_columns = [col for col in df_imputed.columns if 'Index' in col]

columns_to_normalize = sales_columns + price_columns + ratio_columns + index_columns

df_normalized, scaler, normalized_cols = normalize_variables(
    df_imputed,
    method='z-score',
    columns_to_normalize=columns_to_normalize
)


# Part 4: Create lag and difference variables
def create_lag_variables(df, lag_columns, lag_periods=[1, 3, 6, 12]):
    """
    Create lag variables for specified columns.

    Parameters:
    - df: pandas DataFrame
    - lag_columns: list of columns to create lags for
    - lag_periods: list of lag periods in months

    Returns:
    - DataFrame with added lag variables
    """
    print("\n--- Creating Lag Variables ---")

    df_with_lags = df.copy()

    # Define the key columns for grouping
    key_cols = ['Console', 'Region']

    # Sort the data by Console, Region, Year, and Month to ensure correct lagging
    df_with_lags = df_with_lags.sort_values(by=key_cols + ['Year', 'Month'])

    # Create lag variables for each column and period
    for col in lag_columns:
        for period in lag_periods:
            lag_col_name = f"{col}_lag{period}"

            # Group by Console and Region, then shift by the specified period
            df_with_lags[lag_col_name] = df_with_lags.groupby(key_cols)[col].shift(period)

            print(f"Created lag variable {lag_col_name}")

    # Create difference variables (month-over-month changes)
    for col in lag_columns:
        diff_col_name = f"{col}_diff1"
        df_with_lags[diff_col_name] = df_with_lags.groupby(key_cols)[col].diff()
        print(f"Created difference variable {diff_col_name}")

    # Report how many lag variables were created
    num_lag_vars = len(lag_columns) * len(lag_periods)
    num_diff_vars = len(lag_columns)
    print(f"Created {num_lag_vars} lag variables and {num_diff_vars} difference variables")

    return df_with_lags


# Define columns to create lags for
lag_columns = [
    'Monthly_Sales',
    'Platform_Sociability_Index',
    'Online_Ratio',
    'Multiplayer_Ratio',
    'Platform_Price',
    'Market_Share_Percentage',
    'Platform_Adoption_Rate'
]

# Create lag variables
df_with_lags = create_lag_variables(df_normalized, lag_columns)


# Part 5: Test for and address outliers
def handle_outliers(df, columns_to_check, method='winsorize'):
    """
    Detect and handle outliers in specified columns.

    Parameters:
    - df: pandas DataFrame
    - columns_to_check: list of columns to check for outliers
    - method: 'winsorize', 'trim', or 'z-score'

    Returns:
    - DataFrame with handled outliers
    """
    print("\n--- Handling Outliers ---")

    df_clean = df.copy()

    for col in columns_to_check:
        if col not in df.columns:
            print(f"Column {col} not found in DataFrame. Skipping.")
            continue

        print(f"\nChecking column {col} for outliers...")

        # Calculate z-scores to identify outliers
        z_scores = np.abs(stats.zscore(df_clean[col].dropna()))
        outliers_mask = z_scores > 3
        num_outliers = np.sum(outliers_mask)

        if num_outliers == 0:
            print(f"No outliers found in {col}")
            continue
        else:
            print(f"Found {num_outliers} outliers in {col}")

        if method == 'winsorize':
            # Winsorize the data (cap at 5th and 95th percentiles)
            lower_bound = df_clean[col].quantile(0.05)
            upper_bound = df_clean[col].quantile(0.95)
            df_clean[col] = df_clean[col].clip(lower=lower_bound, upper=upper_bound)
            print(f"Winsorized {col} between {lower_bound:.2f} and {upper_bound:.2f}")

        elif method == 'trim':
            # Remove the outliers
            q1 = df_clean[col].quantile(0.25)
            q3 = df_clean[col].quantile(0.75)
            iqr = q3 - q1
            lower_bound = q1 - 1.5 * iqr
            upper_bound = q3 + 1.5 * iqr
            outlier_mask = (df_clean[col] < lower_bound) | (df_clean[col] > upper_bound)
            df_clean.loc[outlier_mask, col] = np.nan
            print(f"Set {np.sum(outlier_mask)} outliers to NaN in {col}")

        elif method == 'z-score':
            # Replace outliers (|z| > 3) with NaN
            df_col = df_clean[col].copy()
            z = np.abs(stats.zscore(df_col.dropna()))
            df_col[z > 3] = np.nan
            df_clean[col] = df_col
            print(f"Set outliers with |z| > 3 to NaN in {col}")

    # If we set values to NaN, we need to handle these missing values
    if method in ['trim', 'z-score']:
        missing_after = df_clean.isnull().sum()
        if missing_after.sum() > 0:
            print("\nMissing values after outlier handling:")
            print(missing_after[missing_after > 0])
            print("Applying iterative imputation to fill these values...")
            df_clean = handle_missing_values(df_clean, method='iterative')

    return df_clean


# Define columns to check for outliers
outlier_columns = [
    'Monthly_Sales',
    'NA_Sales',
    'EU_Sales',
    'JPN_Sales',
    'Global_Sales',
    'Platform_Price',
    'Price_Index_Normalized',
    'Platform_Sociability_Index',
    'Market_Share_Percentage'
]

# Handle outliers
df_clean = handle_outliers(df_with_lags, outlier_columns, method='winsorize')


# Part 6: Save the prepared data
def save_prepared_data(df, file_path):
    """
    Save the prepared data to a CSV file.
    """
    print(f"\nSaving prepared data to {file_path}...")
    df.to_csv(file_path, index=False)
    print("Data saved successfully!")

    return None


# Save the prepared data
save_prepared_data(df_clean, "prepared_platform_sociability_data.csv")


# Part 7: Create a summary of the data preparation process
def summarize_preparation(original_df, final_df):
    """
    Create a summary of the data preparation process.
    """
    print("\n--- Data Preparation Summary ---")
    print(f"Original dataset: {original_df.shape[0]} rows, {original_df.shape[1]} columns")
    print(f"Final prepared dataset: {final_df.shape[0]} rows, {final_df.shape[1]} columns")

    # Count of added variables
    new_columns = set(final_df.columns) - set(original_df.columns)
    print(f"Added {len(new_columns)} new variables:")
    for col_type, prefix in [
        ("Lag variables", "_lag"),
        ("Difference variables", "_diff"),
    ]:
        cols = [col for col in new_columns if prefix in col]
        if cols:
            print(f"  - {col_type}: {len(cols)}")

    # Missing values comparison
    orig_missing = original_df.isnull().sum().sum()
    final_missing = final_df.isnull().sum().sum()
    print(f"Missing values in original data: {orig_missing}")
    print(f"Missing values in prepared data: {final_missing}")

    return None


# Generate summary
summarize_preparation(df, df_clean)


# Optional: Create visual inspection of the prepared data
def create_visual_inspection(df, key_metrics):
    """
    Create some visualizations to inspect the prepared data.
    """
    print("\n--- Visual Inspection of Prepared Data ---")

    # Set up the figure
    n_metrics = len(key_metrics)
    fig, axes = plt.subplots(n_metrics, 2, figsize=(15, 4 * n_metrics))

    for i, metric in enumerate(key_metrics):
        if metric not in df.columns:
            print(f"Column {metric} not found. Skipping visualization.")
            continue

        # Distribution plot
        sns.histplot(df[metric].dropna(), kde=True, ax=axes[i, 0])
        axes[i, 0].set_title(f'Distribution of {metric}')
        axes[i, 0].set_xlabel(metric)

        # Time series by console (for a specific region)
        if 'Console' in df.columns and 'Year' in df.columns and 'Month' in df.columns:
            # Create a datetime column for proper time series plotting
            if 'date' not in df.columns:
                df['date'] = pd.to_datetime(df['Year'].astype(str) + '-' + df['Month'].astype(str), format='%Y-%m')

            # Get a subset of data for a specific region
            if 'Region' in df.columns:
                region_sample = df[df['Region'] == df['Region'].value_counts().index[0]]
            else:
                region_sample = df

            # Plot time series by Console
            for console, data in region_sample.groupby('Console'):
                if data.shape[0] > 5:  # Only plot if enough data points
                    data = data.sort_values('date')
                    axes[i, 1].plot(data['date'], data[metric], label=console)

            axes[i, 1].set_title(f'{metric} Over Time by Console')
            axes[i, 1].set_xlabel('Date')
            axes[i, 1].set_ylabel(metric)
            if i == 0:  # Only show legend for the first plot to avoid clutter
                axes[i, 1].legend()

            # Rotate x-axis labels for better readability
            plt.setp(axes[i, 1].get_xticklabels(), rotation=45)

    plt.tight_layout()
    plt.savefig('output/data_inspection.png')
    print("Visual inspection plots saved as 'data_inspection.png'")

    return None


# Define key metrics to visualize
key_metrics = [
    'Platform_Sociability_Index',
    'Monthly_Sales',
    'Platform_Adoption_Rate',
    'Market_Share_Percentage',
    'Online_Ratio'
]

# Create visual inspection (uncomment to run)
# create_visual_inspection(df_clean, key_metrics)

print("\nData preparation complete! The dataset is now ready for econometric analysis.")