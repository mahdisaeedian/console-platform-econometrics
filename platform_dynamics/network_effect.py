import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from scipy import stats

# Load the datasets
games_df = pd.read_csv("data/9_Platforms_2006_2025_Dated_2.csv")
sales_df = pd.read_csv("data/merged_dataset_9_nonhandheld_1.csv")

# Clean and prepare the data
# Convert date columns to datetime - specify format to avoid warnings
sales_df['Date'] = pd.to_datetime(sales_df['Date'])

# List of platform columns with release dates
platform_date_columns = [
    'PlayStation 5 Release Date', 'Xbox Series Release Date', 'Nintendo Switch Release Date',
    'PlayStation 4 Release Date', 'Xbox One Release Date', 'Nintendo WiiU Release Date',
    'Nintendo Wii Release Date', 'PlayStation 3 Release Date', 'Xbox 360 Release Date'
]

# Convert release date columns to datetime - with explicit error handling
for col in platform_date_columns:
    if col in games_df.columns:
        games_df[col] = pd.to_datetime(games_df[col], errors='coerce')

# Map platform names from date columns to console names in sales data
platform_mapping = {
    'PlayStation 5 Release Date': 'PS5',
    'Xbox Series Release Date': 'XS',
    'Nintendo Switch Release Date': 'Switch',
    'PlayStation 4 Release Date': 'PS4',
    'Xbox One Release Date': 'XOne',
    'Nintendo WiiU Release Date': 'WiiU',
    'Nintendo Wii Release Date': 'Wii',
    'PlayStation 3 Release Date': 'PS3',
    'Xbox 360 Release Date': 'X360'
}


# Function to count monthly game releases per platform
def count_monthly_releases(games_df, platform_date_columns, platform_mapping):
    # Create an empty dataframe to store monthly releases
    all_dates = pd.date_range(start='2006-01-01', end='2025-01-01', freq='MS')
    platforms = list(platform_mapping.values())
    monthly_releases = pd.DataFrame(index=all_dates, columns=platforms)
    # Use infer_objects to avoid FutureWarning
    monthly_releases = monthly_releases.fillna(0).infer_objects()

    # Count releases per month per platform
    for date_col, platform in platform_mapping.items():
        if date_col in games_df.columns:
            # Filter out NaN dates
            valid_dates = games_df[date_col].dropna()

            # Convert to year-month
            valid_dates = pd.to_datetime(valid_dates).dt.to_period('M').dt.to_timestamp()

            # Count releases by month
            if not valid_dates.empty:
                counts = valid_dates.value_counts().sort_index()

                # Add to monthly_releases dataframe
                for date, count in counts.items():
                    if date in monthly_releases.index:
                        monthly_releases.loc[date, platform] += count

    # Reset index to have Date as a column
    monthly_releases = monthly_releases.reset_index()
    monthly_releases.rename(columns={'index': 'Date'}, inplace=True)

    return monthly_releases


# Get monthly game releases
monthly_releases = count_monthly_releases(games_df, platform_date_columns, platform_mapping)

# Merge sales data with release data
sales_df['YearMonth'] = sales_df['Date'].dt.to_period('M').dt.to_timestamp()
monthly_releases['YearMonth'] = monthly_releases['Date'].dt.to_period('M').dt.to_timestamp()

# Merge on YearMonth and Console
merged_data = pd.merge(
    sales_df,
    monthly_releases,
    left_on=['YearMonth'],
    right_on=['YearMonth'],
    how='left'
)

# Fill NaN values in game releases with 0
platform_cols = list(platform_mapping.values())
for col in platform_cols:
    if col in merged_data.columns:
        merged_data[col] = merged_data[col].fillna(0)

# Calculate cumulative game releases per platform over time
for platform in platform_cols:
    if platform in merged_data.columns:
        # Group by Console and calculate cumulative sum for each platform
        merged_data[f'{platform}_cumulative_games'] = merged_data.groupby('Console')[platform].transform('cumsum')


# Calculate network effects
def calculate_network_effect(data, platform):
    """
    Calculate network effect for a specific platform:
    - Monthly effect: relationship between cumulative games and monthly sales
    - Lifetime effect: relationship between cumulative games and lifetime sales
    """
    # Filter data for the specific platform
    platform_data = data[data['Console'] == platform].copy()

    if platform_data.empty or platform not in platform_data.columns:
        return None, None

    # Make sure to sort by the correct column (YearMonth instead of Date)
    platform_data = platform_data.sort_values('YearMonth')

    # Avoid division by zero by adding a small constant
    epsilon = 1e-5

    # Calculate monthly network effect (change in sales per additional game)
    # Using log-log model to get elasticity
    platform_data['log_monthly_sales'] = np.log(platform_data['Global_sales'] + epsilon)
    platform_data['log_cumulative_games'] = np.log(platform_data[f'{platform}_cumulative_games'] + epsilon)

    # Monthly effect - regression model
    valid_data = platform_data.dropna(subset=['log_monthly_sales', 'log_cumulative_games'])

    if len(valid_data) < 5:  # Need minimum data points for regression
        monthly_effect = None
    else:
        X = valid_data['log_cumulative_games'].values.reshape(-1, 1)
        y = valid_data['log_monthly_sales'].values
        try:
            model = LinearRegression().fit(X, y)
            monthly_effect = model.coef_[0]  # Elasticity
        except Exception as e:
            print(f"Error calculating monthly effect for {platform}: {e}")
            monthly_effect = None

    # Lifetime effect - correlation between lifetime sales and cumulative games
    platform_data['log_lifetime_sales'] = np.log(platform_data['Lifetime_Global_sales'] + epsilon)

    valid_lifetime_data = platform_data.dropna(subset=['log_lifetime_sales', 'log_cumulative_games'])

    if len(valid_lifetime_data) < 5:
        lifetime_effect = None
    else:
        try:
            lifetime_correlation = stats.pearsonr(
                valid_lifetime_data['log_cumulative_games'],
                valid_lifetime_data['log_lifetime_sales']
            )[0]

            # For lifetime effect, use elasticity similar to monthly
            X_lifetime = valid_lifetime_data['log_cumulative_games'].values.reshape(-1, 1)
            y_lifetime = valid_lifetime_data['log_lifetime_sales'].values
            lifetime_model = LinearRegression().fit(X_lifetime, y_lifetime)
            lifetime_effect = lifetime_model.coef_[0]
        except Exception as e:
            print(f"Error calculating lifetime effect for {platform}: {e}")
            lifetime_effect = None

    return monthly_effect, lifetime_effect


# Calculate network effects for each platform
network_effects = {}
for platform in platform_mapping.values():
    try:
        monthly_effect, lifetime_effect = calculate_network_effect(merged_data, platform)
        network_effects[platform] = {
            'monthly_network_effect': monthly_effect,
            'lifetime_network_effect': lifetime_effect
        }
    except Exception as e:
        print(f"Error processing platform {platform}: {e}")
        network_effects[platform] = {
            'monthly_network_effect': None,
            'lifetime_network_effect': None
        }

# Create a results dataframe
results = pd.DataFrame.from_dict(network_effects, orient='index')
print("Platform Network Effects (Elasticity):")
print(results)

# Additional metrics - direct network effect over time
# For each platform, calculate the ratio of sales to cumulative games over time
for platform in platform_mapping.values():
    try:
        platform_data = merged_data[merged_data['Console'] == platform].copy()

        if not platform_data.empty and platform in platform_data.columns:
            platform_data = platform_data.sort_values('YearMonth')  # Use YearMonth instead of Date

            # Calculate value per game (direct network effect)
            platform_data['value_per_game'] = platform_data['Global_sales'] / (
                        platform_data[f'{platform}_cumulative_games'] + epsilon)

            # Plot trend if there's sufficient data
            if len(platform_data) > 10:
                plt.figure(figsize=(10, 6))
                plt.plot(platform_data['YearMonth'], platform_data['value_per_game'])
                plt.title(f'Network Effect Over Time: {platform}')
                plt.xlabel('Date')
                plt.ylabel('Sales per Cumulative Game')
                plt.savefig(f'{platform}_network_effect.png')
                plt.close()
    except Exception as e:
        print(f"Error plotting network effect for {platform}: {e}")

# Calculate multihome vs. singlehome effect
# Check if these columns exist in the dataset
if 'List Multihome' in games_df.columns and 'List Singlehome' in games_df.columns:
    # This measures if platforms with more multihome games show stronger network effects
    # First, get counts of multihome vs. singlehome games per platform
    multihome_counts = {}
    for platform_date, platform in platform_mapping.items():
        if platform_date in games_df.columns:
            platform_games = games_df.dropna(subset=[platform_date])
            multihome_count = platform_games[platform_games['List Multihome'] == 1].shape[0]
            singlehome_count = platform_games[platform_games['List Singlehome'] == 1].shape[0]
            multihome_counts[platform] = {
                'multihome_count': multihome_count,
                'singlehome_count': singlehome_count,
                'multihome_ratio': multihome_count / (multihome_count + singlehome_count) if (
                                                                                                         multihome_count + singlehome_count) > 0 else 0
            }

    multihome_df = pd.DataFrame.from_dict(multihome_counts, orient='index')

    # Merge with results if both dataframes have data
    if not results.empty and not multihome_df.empty:
        results = pd.merge(results, multihome_df, left_index=True, right_index=True, how='left')
else:
    print("Warning: 'List Multihome' or 'List Singlehome' columns not found in the games dataset")

# Final output with all metrics
print("\nComprehensive Network Effect Analysis:")
print(results)

# Export results
results.to_csv('output/platform_network_effects.csv')

# Generate a correlation matrix between network effects and multihome ratios if possible
if 'multihome_ratio' in results.columns:
    try:
        correlation_matrix = results.corr()
        print("\nCorrelation Matrix:")
        print(correlation_matrix)

        # Visualize network effects vs. platform size
        if 'monthly_network_effect' in results.columns and not results['monthly_network_effect'].isna().all():
            plt.figure(figsize=(12, 8))
            sns.scatterplot(x='multihome_ratio', y='monthly_network_effect',
                            data=results.dropna(subset=['monthly_network_effect', 'multihome_ratio']))
            for i, row in results.dropna(subset=['monthly_network_effect', 'multihome_ratio']).iterrows():
                plt.annotate(i, (row['multihome_ratio'], row['monthly_network_effect']))
            plt.title('Monthly Network Effect vs. Multihome Ratio')
            plt.xlabel('Multihome Ratio')
            plt.ylabel('Monthly Network Effect (Elasticity)')
            plt.savefig('output/network_effect_vs_multihome.png')
            plt.close()
    except Exception as e:
        print(f"Error generating correlation matrix or visualization: {e}")