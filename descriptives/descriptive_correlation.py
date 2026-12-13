import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from openpyxl import Workbook
from openpyxl.utils.dataframe import dataframe_to_rows
import os


def load_data(file_path):
    """
    Load the dataset from the specified file path.
    """
    try:
        # Try to infer file type from extension
        if file_path.endswith('.csv'):
            df = pd.read_csv(file_path)
        elif file_path.endswith(('.xls', '.xlsx')):
            df = pd.read_excel(file_path)
        else:
            try:
                df = pd.read_csv(file_path)  # Default to CSV
            except:
                df = pd.read_excel(file_path)  # Try Excel if CSV fails

        print(f"Dataset loaded successfully with {df.shape[0]} rows and {df.shape[1]} columns.")
        print("Column names:", df.columns.tolist())

        # Print unique values for Console and Generation columns if they exist
        if 'Console' in df.columns:
            print(f"Unique Console values: {df['Console'].unique()}")
        else:
            print("Warning: 'Console' column not found in dataset")

        if 'Generation' in df.columns:
            print(f"Unique Generation values: {df['Generation'].unique()}")
        else:
            print("Warning: 'Generation' column not found in dataset")

        return df

    except Exception as e:
        print(f"Error loading dataset: {e}")
        return pd.DataFrame()


def filter_data_by_console_and_generation(df, generations, consoles):
    """
    Filter the dataframe based on specified generations and consoles.
    Case-insensitive matching for better flexibility.
    """
    filtered_df = df.copy()

    # Identify the actual column names for Console and Generation (case-insensitive)
    console_col = None
    gen_col = None

    for col in filtered_df.columns:
        if col.lower() == 'console':
            console_col = col
        elif col.lower() == 'generation':
            gen_col = col

    if console_col is None:
        print("Error: Could not find a column for Console in the dataset")
        return pd.DataFrame()

    if gen_col is None:
        print("Error: Could not find a column for Generation in the dataset")
        return pd.DataFrame()

    # Filter by generation if not "All" (case-insensitive)
    if not (len(generations) == 1 and generations[0].lower() == 'all'):
        # Try both string and numeric matching for generation
        gen_matches = []
        for gen in generations:
            # Check string match
            string_match = filtered_df[filtered_df[gen_col].astype(str).str.lower() == gen.lower()]
            gen_matches.append(string_match)

            # Check numeric match if gen can be converted to a number
            try:
                num_gen = float(gen)
                num_match = filtered_df[filtered_df[gen_col] == num_gen]
                gen_matches.append(num_match)
            except ValueError:
                pass

        # Combine all matches
        if gen_matches:
            filtered_df = pd.concat(gen_matches).drop_duplicates()
        else:
            filtered_df = pd.DataFrame()

    # Filter by console if not "All" (case-insensitive)
    if not filtered_df.empty and not (len(consoles) == 1 and consoles[0].lower() == 'all'):
        console_matches = []
        for console in consoles:
            match = filtered_df[filtered_df[console_col].astype(str).str.lower() == console.lower()]
            console_matches.append(match)

        if console_matches:
            filtered_df = pd.concat(console_matches).drop_duplicates()
        else:
            filtered_df = pd.DataFrame()

    print(f"After filtering: {filtered_df.shape[0]} rows match the specified criteria.")

    # If no matches, print some debug info
    if filtered_df.empty:
        print("\nDebugging information:")
        print(f"Looking for Generation values: {generations}")
        print(f"Looking for Console values: {consoles}")
        if not df.empty:
            print(f"Sample Console values in data: {df[console_col].head(10).tolist()}")
            print(f"Sample Generation values in data: {df[gen_col].head(10).tolist()}")

    return filtered_df


def compute_descriptive_statistics(df):
    """
    Compute descriptive statistics for all numerical columns.
    """
    # Select only numerical columns
    numerical_cols = df.select_dtypes(include=['int64', 'float64']).columns

    # Calculate standard descriptive statistics
    desc_stats = df[numerical_cols].describe().T

    # Add additional statistics
    desc_stats['Variance'] = df[numerical_cols].var()
    desc_stats['Skewness'] = df[numerical_cols].skew()
    desc_stats['Kurtosis'] = df[numerical_cols].kurtosis()

    # No need to handle missing values as per user request

    return desc_stats


def compute_correlation(df, var_list1, var_list2, method='pearson'):
    """
    Compute correlation between two lists of variables.
    """
    # Check if any of the lists is empty
    if not var_list1 or not var_list2:
        return pd.DataFrame()

    # Ensure all variables are in the dataframe
    valid_var_list1 = [var for var in var_list1 if var in df.columns]
    valid_var_list2 = [var for var in var_list2 if var in df.columns]

    # Check if any list is empty after validation
    if not valid_var_list1 or not valid_var_list2:
        return pd.DataFrame()

    # Calculate correlation between the two subsets
    correlation_df = pd.DataFrame(
        index=valid_var_list1,
        columns=valid_var_list2
    )

    for var1 in valid_var_list1:
        for var2 in valid_var_list2:
            correlation_df.loc[var1, var2] = df[var1].corr(df[var2], method=method)

    return correlation_df


def save_to_excel(results_dict, output_path):
    """
    Save all results to an Excel file with multiple sheets.
    """
    writer = pd.ExcelWriter(output_path, engine='openpyxl')

    for sheet_name, df in results_dict.items():
        if not df.empty:
            df.to_excel(writer, sheet_name=sheet_name)

    writer.close()
    print(f"Results saved to {output_path}")


def main():
    # Define the path to your dataset file
    file_path = "data/merged_dataset_9_nonhandheld_3.csv"  # Replace with your file path

    # Define the generations and consoles to analyze
    # These can be adjusted as needed
    generations = ['7']  # Or use ['All'] for all generations
    consoles = ['All']  # Or use ['All'] for all consoles

    # Define variable lists - Replace these with your actual column names
    independent_monthly = [
        "Total_Games", "List_Singlehome", "List_Multihome",
        "Total_Online", "Total_MultiPlayer",
        "Sociability_Index_Simple", "Sociability_Index_Weighted",
        "SP_Of_SH", "MP_Of_SH", "SP_On_SH", "MP_On_SH",
        "SP_Of_MH", "MP_Of_MH", "SP_On_MH", "MP_On_MH",
        "Sociability_Index_Positive", "Sociability_Index_Positive_Weighted"
    ]

    dependent_monthly = [
        "Global_sales", "NA_Sales", "EU_sales", "JPN_sales",
        "Ln_Global_sales", "Ln_NA_Sales", "Ln_EU_sales", "Ln_JPN_sales",
    ]

    independent_lifetime = [
        "Lifetime_Total", "Lifetime_List_Singlehome", "Lifetime_List_Multihome",
        "Lifetime_Total_Online", "Lifetime_Total_MultiPlayer",
        "Lifetime_Sociability_Index_Simple", "Lifetime_Sociability_Index_Weighted",
        "Lifetime_Total_Lifetime", "Lifetime_SP_Of_SH", "Lifetime_MP_Of_SH",
        "Lifetime_SP_On_SH", "Lifetime_MP_On_SH", "Lifetime_SP_Of_MH",
        "Lifetime_MP_Of_MH", "Lifetime_SP_On_MH", "Lifetime_MP_On_MH",
        "Lifetime_Sociability_Index_Positive", "Lifetime_Sociability_Index_Positive_Weighted"
    ]

    dependent_lifetime = [
        "Lifetime_Global_sales", "Lifetime_NA_Sales", "Lifetime_EU_sales", "Lifetime_JPN_sales",
        "Ln_Lifetime_Global_sales", "Ln_Lifetime_NA_Sales", "Ln_Lifetime_EU_sales", "Ln_Lifetime_JPN_sales",
        "Platform_Adoption_NA", "Platform_Adoption_EU", "Platform_Adoption_JPN", "Platform_Adoption_Global",
        "Platform_Diffusion_NA", "Platform_Diffusion_EU", "Platform_Diffusion_JPN", "Platform_Diffusion_Global"
    ]

    # Load data
    df = load_data(file_path)

    # Filter data
    filtered_df = filter_data_by_console_and_generation(df, generations, consoles)

    if filtered_df.empty:
        print("No data matches the specified filters.")
        return

    # Store results for each analysis
    results = {}

    # 1. Descriptive statistics
    results['Descriptive_Stats'] = compute_descriptive_statistics(filtered_df)

    # 2. Monthly independent with monthly dependent
    results['Monthly_Ind_Dep'] = compute_correlation(
        filtered_df, independent_monthly, dependent_monthly
    )

    # 3. Monthly independent with monthly independent
    results['Monthly_Ind_Ind'] = compute_correlation(
        filtered_df, independent_monthly, independent_monthly
    )

    # 4. Monthly dependent with monthly dependent
    results['Monthly_Dep_Dep'] = compute_correlation(
        filtered_df, dependent_monthly, dependent_monthly
    )

    # 5. Lifetime independent with lifetime dependent
    results['Lifetime_Ind_Dep'] = compute_correlation(
        filtered_df, independent_lifetime, dependent_lifetime
    )

    # 6. Lifetime independent with lifetime independent
    results['Lifetime_Ind_Ind'] = compute_correlation(
        filtered_df, independent_lifetime, independent_lifetime
    )

    # 7. Lifetime dependent with lifetime dependent
    results['Lifetime_Dep_Dep'] = compute_correlation(
        filtered_df, dependent_lifetime, dependent_lifetime
    )

    # Save results to Excel
    output_folder = os.path.dirname(file_path) if os.path.dirname(file_path) else '.'
    output_path = os.path.join(output_folder, 'console_analysis_results_gen7.xlsx')
    save_to_excel(results, output_path)

    # Generate some basic visualizations
    print("\nGenerating visualizations...")

    # Distribution plots for a few key variables
    key_vars = independent_monthly[:2] + dependent_monthly[:2]

    for var in key_vars:
        if var in filtered_df.columns and pd.api.types.is_numeric_dtype(filtered_df[var]):
            plt.figure(figsize=(10, 6))
            sns.histplot(filtered_df[var], kde=True)
            plt.title(f'Distribution of {var}')
            plt.tight_layout()
            plt.savefig(os.path.join(output_folder, f'dist_{var}.png'))
            plt.close()

    # Create a correlation heatmap for most correlated variables
    if not results['Monthly_Ind_Dep'].empty:
        plt.figure(figsize=(12, 10))
        sns.heatmap(results['Monthly_Ind_Dep'], annot=True, cmap='coolwarm', vmin=-1, vmax=1)
        plt.title('Monthly Independent vs Dependent Variables Correlation')
        plt.tight_layout()
        plt.savefig(os.path.join(output_folder, 'monthly_corr_heatmap.png'))
        plt.close()

    print("Analysis complete!")


if __name__ == "__main__":
    main()