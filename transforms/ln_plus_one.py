import pandas as pd
import numpy as np

# Load the Excel file
file_path = "data/Ln_merged_dataset_8_nonhandheld_Complete.xlsx"
df = pd.read_excel(file_path)

# Step 1: Select the first 11 columns to retain as-is
first_11_columns = df.iloc[:, :11]

# Step 2: List of columns to transform with ln(x + 1)
columns_to_transform = [
    "Price", "Age", "Age-Square",
    "Global_sales", "NA_sales", "EU_sales", "JPN_sales",
    "Lifetime_Global_sales", "Lifetime_NA_sales", "Lifetime_EU_sales", "Lifetime_JPN_sales",
    "Installed_base_NA", "Total_adopters_NA",  "Installed_base_EU", "Total_adopters_EU", "Installed_base_JPN", "Total_adopters_JPN", "Potential_market_JPN", "Platform_adoption_JPN",
    "Total_Games", "Online", "Offline", "SinglePlayer", "MultiPlayer", "SingleHome", "MultiHome",
    "SP_Of_SH", "MP_Of_SH", "SP_On_SH", "MP_On_SH", "SP_Of_MH", "MP_Of_MH", "SP_On_MH", "MP_On_MH", "Quality_Index",
    "Sociability_Index_v1", "Sociability_Index_v2", "Sociability_Index_v3", "Sociability_Index_v4",
    "rank_Index", "Quality_Rank_Boosted",
    "Lifetime_Total", "Lifetime_Online", "Lifetime_Offline", "Lifetime_SinglePlayer",
    "Lifetime_MultiPlayer", "Lifetime_SingleHome", "Lifetime_MultiHome", "Lifetime_SP_Of_SH",
    "Lifetime_MP_Of_SH", "Lifetime_SP_On_SH", "Lifetime_MP_On_SH", "Lifetime_SP_Of_MH",
    "Lifetime_MP_Of_MH", "Lifetime_SP_On_MH", "Lifetime_MP_On_MH", "Lifetime_rank_Index",
    "Lifetime_Sociability_Index_v1", "Lifetime_Sociability_Index_v2",
    "Lifetime_Sociability_Index_v3", "Lifetime_Sociability_Index_v4",
    "Lifetime_Quality_Index"
]

# Step 3: Compute ln(x + 1) for specified columns (if they exist and are numeric)
ln_transformed = pd.DataFrame()
for col in columns_to_transform:
    if col in df.columns:
        ln_transformed[f'Ln_{col}'] = df[col].apply(lambda x: np.log(x + 1) if pd.api.types.is_number(x) else x)
    else:
        print(f"⚠️ Warning: Column '{col}' not found in the dataset.")

# Step 4: Concatenate and save
result_df = pd.concat([first_11_columns, ln_transformed], axis=1)
# Step 5: Save to a new Excel file
output_path = "output/Ln_transformed_selected_columns_with_id.xlsx"
result_df.to_excel(output_path, index=False)

print(f"✅ Done! Transformed file saved as: {output_path}")
