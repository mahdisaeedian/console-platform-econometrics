import pandas as pd
import numpy as np

# Constants
DECAY_RATE = 0.85
REGIONS = ['NA', 'EU', 'JPN']

# Step 1: Load dataset and preserve original order
df = pd.read_excel("data/EightPlatforms-Monthly-LifetimeSales.xlsx")
df['original_order'] = df.index  # Track row order

# Step 2: Sort for correct cumulative computation
df = df.sort_values(by=['Console', 'Year', 'Month'])

# Step 3: Calculate decay-adjusted installed base per region
for region in REGIONS:
    sales_col = f'{region}_sales'
    base_col = f'{region}_InstalledBase'
    df[base_col] = 0.0

    prev_base = {}
    for idx, row in df.iterrows():
        key = (row['Console'], region)
        current_sales = row[sales_col]
        last_base = prev_base.get(key, 0.0)
        new_base = current_sales + (1 - DECAY_RATE) * last_base
        df.at[idx, base_col] = new_base
        prev_base[key] = new_base

# Step 4: Compute total adopters, potential market, and adoption rate
df['Date'] = pd.to_datetime(df['Date'])  # Optional: for grouping

grouped = df.groupby(['Year', 'Month'])

for region in REGIONS:
    base_col = f'{region}_InstalledBase'
    pop_col = f'{region}_pop'

    # Total adopters per region per month
    df[f'{region}_TotalAdopters'] = grouped[base_col].transform('sum')

    # Potential market
    df[f'{region}_PotentialMarket'] = df[pop_col] - df[f'{region}_TotalAdopters']

    # Adoption rate with protection from divide-by-zero
    with np.errstate(divide='ignore', invalid='ignore'):
        ratio = np.where(
            df[f'{region}_PotentialMarket'] > 0,
            df[base_col] / df[f'{region}_PotentialMarket'],
            np.nan
        )
        df[f'{region}_AdoptionRate'] = np.log(ratio)

# Step 5: Prepare final output in original order
output_cols = ['Console', 'Year', 'Month', 'original_order']
for region in REGIONS:
    output_cols += [
        f'{region}_InstalledBase',
        f'{region}_TotalAdopters',
        f'{region}_PotentialMarket',
        f'{region}_AdoptionRate'
    ]

# Sort back to original input order
result = df[output_cols].sort_values(by='original_order').drop(columns=['original_order'])

# Save to Excel
result.to_excel("output/Platform_Adoption_By_Region.xlsx", index=False)

print("✅ Adoption metrics calculated and exported successfully.")
