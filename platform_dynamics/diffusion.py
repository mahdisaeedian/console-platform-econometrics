import pandas as pd
import numpy as np

# Read the Excel dataset and preserve original index
df = pd.read_excel('data/EightPlatforms-Monthly-LifetimeSales.xlsx')
df = df[df['Console_Type'] == 'Home'].copy()
df['original_index'] = df.index  # Store original index to restore order later

# Ensure Date is in datetime format
df['Date'] = pd.to_datetime(df['Date'])

# Sort data by Console and Date for calculations
df_sorted = df.sort_values(by=['Console', 'Date']).copy()

# Define regions and their population/sales columns
regions = {
    'NA': {'pop_col': 'NA_pop', 'sales_col': 'NA_sales', 'lifetime_sales_col': 'Lifetime_NA_sales'},
    'EU': {'pop_col': 'EU_pop', 'sales_col': 'EU_sales', 'lifetime_sales_col': 'Lifetime_EU_sales'},
    'JPN': {'pop_col': 'JPN_pop', 'sales_col': 'JPN_sales', 'lifetime_sales_col': 'Lifetime_JPN_sales'}
}

# Monthly decay rate
decay_rate = 0.0085  # 0.85%

# Initialize columns for results
for region in regions:
    df[f'Installed_base_{region}'] = 0.0
    df[f'Total_adopters_{region}'] = 0.0
    df[f'Potential_market_{region}'] = 0.0
    df[f'Platform_adoption_{region}'] = 0.0
    df[f'Platform_diffusion_{region}'] = 0.0


# Function to calculate decayed adopters for a given month
def calculate_decayed_adopters(sales_series, months_elapsed):
    decayed_sales = 0.0
    for i, sales in enumerate(sales_series):
        elapsed = months_elapsed - i
        decayed_sales += sales * (1 - decay_rate) ** elapsed
    return decayed_sales


# Calculate installed base and platform diffusion for each console
for console in df_sorted['Console'].unique():
    console_mask = df_sorted['Console'] == console
    console_data = df_sorted[console_mask].copy()

    for region, cols in regions.items():
        sales_col = cols['sales_col']
        lifetime_sales_col = cols['lifetime_sales_col']

        # Calculate installed base up to month t (cumulative sales)
        installed_base = console_data[sales_col].cumsum()

        # Map installed base back to original dataframe using index
        df.loc[console_data.index, f'Installed_base_{region}'] = installed_base

        # Calculate platform diffusion: Lifetime_{region}_sales / max(Lifetime_{region}_sales)
        max_lifetime_sales = console_data[lifetime_sales_col].max()
        if max_lifetime_sales > 0:
            df.loc[console_data.index, f'Platform_diffusion_{region}'] = (
                    console_data[lifetime_sales_col] / max_lifetime_sales
            )
        else:
            df.loc[console_data.index, f'Platform_diffusion_{region}'] = 0.0

# Calculate total adopters, potential market, and platform adoption
for region, cols in regions.items():
    sales_col = cols['sales_col']
    pop_col = cols['pop_col']

    # Group by Date to sum sales across all consoles for each month
    monthly_sales = df_sorted.groupby('Date')[sales_col].sum().reset_index()
    monthly_sales = monthly_sales.sort_values('Date')

    # For each date, calculate total adopters with decay
    for date in df_sorted['Date'].unique():
        date_mask = df['Date'] == date
        date_idx = monthly_sales['Date'].searchsorted(date, side='left')

        # Get all sales up to this date
        sales_up_to_date = monthly_sales.iloc[:date_idx + 1][sales_col].values
        months_elapsed = len(sales_up_to_date)

        # Calculate decayed total adopters
        total_adopters = calculate_decayed_adopters(sales_up_to_date, months_elapsed)
        df.loc[date_mask, f'Total_adopters_{region}'] = total_adopters

        # Calculate potential market
        population = df.loc[date_mask, pop_col].iloc[0]
        df.loc[date_mask, f'Potential_market_{region}'] = population - total_adopters

        # Calculate platform adoption for each console at this date
        for console in df[date_mask]['Console'].unique():
            console_date_mask = (df['Date'] == date) & (df['Console'] == console)
            sales = df.loc[console_date_mask, sales_col].iloc[0]
            potential_market = df.loc[console_date_mask, f'Potential_market_{region}'].iloc[0]
            if potential_market > 0 and sales > 0:
                platform_adoption = np.log(sales / potential_market)
                df.loc[console_date_mask, f'Platform_adoption_{region}'] = platform_adoption
            else:
                df.loc[console_date_mask, f'Platform_adoption_{region}'] = 0.0

# Restore original order
df = df.sort_values(by='original_index').drop(columns='original_index')

# Save the results to a new Excel file
df.to_excel('output/Corrected_Platform_Adoption_Results.xlsx', index=False)

print("Calculations completed. Results saved to 'Corrected_Platform_Adoption_Results.xlsx' in original order.")