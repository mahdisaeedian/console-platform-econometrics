import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.backends.backend_pdf import PdfPages
import os
from scipy import stats
import matplotlib.ticker as ticker

# Set the style for plots
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_context("paper", font_scale=0.9)

# Define the variable lists based on the requirements
DEPENDENT_VARS = [
    'Global_sales', 'NA_Sales', 'EU_sales', 'JPN_sales',
    'Lifetime_Global_sales', 'Lifetime_NA_Sales', 'Lifetime_EU_sales', 'Lifetime_JPN_sales',
    'Ln_Global_sales', 'Ln_NA_Sales', 'Ln_EU_sales', 'Ln_JPN_sales',
    'Ln_Lifetime_Global_sales', 'Ln_Lifetime_NA_Sales', 'Ln_Lifetime_EU_sales', 'Ln_Lifetime_JPN_sales',
    'Platform_Adoption_NA', 'Platform_Adoption_EU', 'Platform_Adoption_JPN', 'Platform_Adoption_Global',
    'Platform_Diffusion_NA', 'Platform_Diffusion_EU', 'Platform_Diffusion_JPN', 'Platform_Diffusion_Global'
]

INDEPENDENT_VARS = [
    'Age', 'Total_Games', 'List Singlehome', 'List Multihome', 'Total Online', 'Total MultiPlayer',
    'Sociability_Index_Simple', 'Sociability_Index_Weighted',
    'Lifetime_Total', 'Lifetime_List Singlehome', 'Lifetime_List Multihome',
    'Lifetime_Total Online', 'Lifetime_Total MultiPlayer',
    'Lifetime_Sociability_Index_Simple', 'Lifetime_Sociability_Index_Weighted'
]

# Combined list of all variables of interest
ALL_VARS = DEPENDENT_VARS + INDEPENDENT_VARS


# Function to create descriptive statistics tables for specific variables
def create_descriptive_stats(df, variables, group_col=None, group_val=None):
    """
    Create descriptive statistics table for specified variables

    Parameters:
    - df: DataFrame containing the data
    - variables: List of variables to include in the analysis
    - group_col: Column name to group by (e.g., 'Generation', 'Console')
    - group_val: Value of the group column to filter (e.g., 7, 'PS3')

    Returns:
    - DataFrame with descriptive statistics
    """
    # Filter data if group_col and group_val are provided
    if group_col is not None and group_val is not None:
        filtered_df = df[df[group_col] == group_val]
    else:
        filtered_df = df.copy()

    # Filter the variables to only include those present in the dataframe
    existing_vars = [var for var in variables if var in filtered_df.columns]

    if not existing_vars:
        print(f"Warning: None of the specified variables found in the dataframe for {group_col}={group_val}")
        return pd.DataFrame()  # Return empty DataFrame if no variables found

    # Filter out non-numeric columns to avoid errors
    numeric_vars = []
    for var in existing_vars:
        try:
            pd.to_numeric(filtered_df[var], errors='raise')
            numeric_vars.append(var)
        except (ValueError, TypeError):
            print(f"Skipping non-numeric column: {var}")

    if not numeric_vars:
        print(f"Warning: No numeric variables found for {group_col}={group_val}")
        return pd.DataFrame()  # Return empty DataFrame if no numeric variables

    # Create descriptive statistics
    desc_stats = filtered_df[numeric_vars].describe().T.reset_index()
    desc_stats = desc_stats.rename(columns={'index': 'Variable'})

    # Add skewness and kurtosis
    desc_stats['skewness'] = filtered_df[numeric_vars].skew().values
    desc_stats['kurtosis'] = filtered_df[numeric_vars].kurtosis().values

    # Reorder columns for better presentation
    desc_stats = desc_stats[
        ['Variable', 'count', 'mean', 'std', 'min', '25%', '50%', '75%', 'max', 'skewness', 'kurtosis']
    ]

    # Add variable type (dependent or independent)
    def get_var_type(var):
        if var in DEPENDENT_VARS:
            return "Dependent"
        elif var in INDEPENDENT_VARS:
            return "Independent"
        else:
            return "Other"

    desc_stats['Type'] = desc_stats['Variable'].apply(get_var_type)

    # Reorder the table to group by variable type
    desc_stats = desc_stats.sort_values(by=['Type', 'Variable'])

    return desc_stats


# Function to create correlation matrix for specific variables using scipy.stats.pearsonr
def create_correlation_matrix(df, variables, group_col=None, group_val=None):
    """
    Create correlation matrix for specified variables using scipy.stats.pearsonr

    Parameters:
    - df: DataFrame containing the data
    - variables: List of variables to include in the correlation matrix
    - group_col: Column name to group by (e.g., 'Generation', 'Console')
    - group_val: Value of the group column to filter (e.g., 7, 'PS3')

    Returns:
    - DataFrame with correlation matrix
    - DataFrame with p-values
    """
    # Filter data if group_col and group_val are provided
    if group_col is not None and group_val is not None:
        filtered_df = df[df[group_col] == group_val]
    else:
        filtered_df = df.copy()

    # Filter the variables to only include those present in the dataframe
    existing_vars = [var for var in variables if var in filtered_df.columns]

    if not existing_vars:
        print(f"Warning: None of the specified variables found in the dataframe for {group_col}={group_val}")
        return pd.DataFrame(), pd.DataFrame()  # Return empty DataFrames if no variables found

    # Filter out non-numeric columns to avoid errors
    numeric_vars = []
    for var in existing_vars:
        try:
            # Convert column to numeric and check if it contains any non-NaN values
            numeric_col = pd.to_numeric(filtered_df[var], errors='coerce')
            if not numeric_col.isna().all():
                numeric_vars.append(var)
            else:
                print(f"Skipping column with all NaN values after conversion: {var}")
        except (ValueError, TypeError):
            print(f"Skipping non-numeric column for correlation: {var}")

    if not numeric_vars:
        print(f"Warning: No numeric variables found for {group_col}={group_val}")
        return pd.DataFrame(), pd.DataFrame()  # Return empty DataFrames if no numeric variables

    # Convert all numeric columns to float64 to ensure consistency
    for var in numeric_vars:
        filtered_df[var] = pd.to_numeric(filtered_df[var], errors='coerce')

    # Initialize empty dataframes for correlations and p-values with float dtype
    corr_matrix = pd.DataFrame(np.nan, index=numeric_vars, columns=numeric_vars, dtype=float)
    p_values = pd.DataFrame(np.nan, index=numeric_vars, columns=numeric_vars, dtype=float)

    # Calculate correlations and p-values using scipy.stats.pearsonr
    for i in range(len(numeric_vars)):
        for j in range(len(numeric_vars)):
            var1 = numeric_vars[i]
            var2 = numeric_vars[j]

            # For diagonal elements, set correlation to 1.0 and p-value to 0.0
            if i == j:
                corr_matrix.loc[var1, var2] = 1.0
                p_values.loc[var1, var2] = 0.0
                continue

            # Remove rows with NaN values for either variable
            valid_data = filtered_df[[var1, var2]].dropna()

            # If not enough data points, set to NaN
            if len(valid_data) < 3:  # Need at least 3 data points for correlation
                corr_matrix.loc[var1, var2] = np.nan
                p_values.loc[var1, var2] = np.nan
                continue

            # Calculate Pearson correlation and p-value
            try:
                corr, p_val = stats.pearsonr(valid_data[var1], valid_data[var2])
                # Check if results are valid numbers
                if np.isfinite(corr) and np.isfinite(p_val):
                    corr_matrix.loc[var1, var2] = float(corr)
                    p_values.loc[var1, var2] = float(p_val)
                else:
                    corr_matrix.loc[var1, var2] = np.nan
                    p_values.loc[var1, var2] = np.nan
            except Exception as e:
                print(f"Error calculating correlation between {var1} and {var2}: {e}")
                corr_matrix.loc[var1, var2] = np.nan
                p_values.loc[var1, var2] = np.nan

    return corr_matrix, p_values


# Function to save correlation matrix as a heatmap
def save_correlation_heatmap(corr_matrix, p_values, filename, title):
    """
    Save correlation matrix as a heatmap with improved formatting and p-value legend

    Parameters:
    - corr_matrix: Correlation matrix DataFrame
    - p_values: DataFrame with p-values
    - filename: Filename to save the plot
    - title: Title of the plot
    """
    # Skip if either corr_matrix or p_values is empty
    if corr_matrix.empty or p_values.empty:
        print(f"Skipping heatmap for {title} - empty correlation matrix or p-values")
        return

    # Convert correlation matrix to numeric values, replacing non-numeric with NaN
    corr_matrix_numeric = corr_matrix.apply(pd.to_numeric, errors='coerce')

    # Fill NaN values with 0 for visualization purposes
    corr_matrix_numeric = corr_matrix_numeric.fillna(0)

    # Create figure with extra space for the legend
    fig = plt.figure(figsize=(16, 14))

    # Define grid layout: main plot area and legend area
    grid_spec = plt.GridSpec(2, 1, height_ratios=[6, 1])

    # Create axes for heatmap and legend
    ax_heatmap = plt.subplot(grid_spec[0])
    ax_legend = plt.subplot(grid_spec[1])

    # Generate a mask for the upper triangle
    mask = np.triu(np.ones_like(corr_matrix_numeric, dtype=bool))

    # Set up the matplotlib figure
    cmap = sns.diverging_palette(230, 20, as_cmap=True)

    # Draw the heatmap with the mask and correct aspect ratio
    # Decrease font size by 20%
    sns.heatmap(corr_matrix_numeric, mask=mask, cmap=cmap, vmax=1, vmin=-1, center=0,
                square=True, linewidths=.5, cbar_kws={"shrink": .5}, annot=True,
                fmt='.2f', annot_kws={"size": 7.2}, ax=ax_heatmap)  # Default size is 9, reduced by 20%

    # Add significance markers
    for i in range(len(corr_matrix_numeric)):
        for j in range(len(corr_matrix_numeric)):
            if i > j:  # Lower triangular elements only
                # Make sure we have valid p-values before adding markers
                if pd.notnull(p_values.iloc[i, j]) and isinstance(p_values.iloc[i, j], (int, float)):
                    if p_values.iloc[i, j] < 0.001:
                        ax_heatmap.text(j + 0.5, i + 0.85, '***', ha='center', va='center', color='black', fontsize=8)
                    elif p_values.iloc[i, j] < 0.01:
                        ax_heatmap.text(j + 0.5, i + 0.85, '**', ha='center', va='center', color='black', fontsize=8)
                    elif p_values.iloc[i, j] < 0.05:
                        ax_heatmap.text(j + 0.5, i + 0.85, '*', ha='center', va='center', color='black', fontsize=8)

    # Set title for heatmap
    ax_heatmap.set_title(title, fontsize=14, fontweight='bold')
    ax_heatmap.set_xticklabels(ax_heatmap.get_xticklabels(), rotation=45, ha='right', fontsize=8)
    ax_heatmap.set_yticklabels(ax_heatmap.get_yticklabels(), fontsize=8)

    # Add p-value interpretation legend
    ax_legend.axis('off')  # Hide the axis

    # Create a table for p-value interpretation
    p_value_info = [
        ['p-value', 'Notation', 'Interpretation'],
        ['≤ 0.001', '***', 'Very strong evidence against the null hypothesis (very significant)'],
        ['≤ 0.01', '**', 'Strong evidence against the null hypothesis (significant)'],
        ['≤ 0.05', '*', 'Evidence against the null hypothesis (commonly used threshold)'],
        ['> 0.05', '', 'Not statistically significant']
    ]

    # Create the table
    p_value_table = ax_legend.table(
        cellText=p_value_info[1:],  # Data rows
        colLabels=p_value_info[0],  # Header row
        loc='center',
        cellLoc='center',
        colWidths=[0.1, 0.1, 0.8]
    )

    # Format the table
    p_value_table.auto_set_font_size(False)
    p_value_table.set_fontsize(9)
    p_value_table.scale(1, 1.5)

    # Color the header row
    for i, key in enumerate(p_value_table._cells):
        if key[0] == 0:  # Header row
            p_value_table._cells[key].set_facecolor('#D3D3D3')
            p_value_table._cells[key].set_text_props(weight='bold')

    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close(fig)


# Function to format descriptive statistics table for PDF
def format_desc_stats_table(desc_stats, ax, title):
    """Format descriptive statistics table for PDF"""
    # Skip if desc_stats is empty
    if desc_stats.empty:
        print(f"Skipping table for {title} - empty descriptive statistics")
        return None

    # Format the table for better readability
    table_data = desc_stats.values
    columns = desc_stats.columns

    # Create a table
    table = ax.table(
        cellText=table_data,
        colLabels=columns,
        loc='center',
        cellLoc='center',
        colColours=['#f2f2f2'] * len(columns)
    )

    # Format the table
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1.2, 1.5)  # Adjust scaling for better appearance

    # Set column widths
    table.auto_set_column_width(range(len(columns)))

    # Add title
    ax.set_title(title, fontsize=12, fontweight='bold', pad=20)

    # Hide axes
    ax.axis('off')

    return table


# Main function to generate all tables with specified variables
def generate_tables_for_specified_variables(data_path, output_folder):
    """
    Generate tables for specified variables based on the dataset

    Parameters:
    - data_path: Path to the dataset
    - output_folder: Folder to save the output files
    """
    # Create output folder if it doesn't exist
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    # Load the dataset
    print("Loading dataset...")
    df = pd.read_csv(data_path)
    print(f"Dataset loaded with {len(df)} rows and {len(df.columns)} columns")

    # Create Excel writer
    excel_path = os.path.join(output_folder, 'descriptive_stats_and_correlations.xlsx')
    excel_writer = pd.ExcelWriter(excel_path, engine='xlsxwriter')

    # Create PDF files
    desc_stats_pdf = PdfPages(os.path.join(output_folder, 'descriptive_statistics.pdf'))
    corr_matrix_pdf = PdfPages(os.path.join(output_folder, 'correlation_matrices.pdf'))

    # Get unique platforms and filter generations to include only 7, 8, and 9
    platforms = df['Console'].unique()
    generations = [7, 8, 9]  # Specifically focus on generations 7, 8, and 9

    print(f"Found {len(platforms)} unique platforms")
    print(f"Focusing on generations: {generations}")
    print(f"Platforms: {platforms}")

    # --- Descriptive Statistics for All Platforms ---
    print("\nGenerating descriptive statistics for all platforms...")
    desc_stats_all = create_descriptive_stats(df, ALL_VARS)

    if not desc_stats_all.empty:
        desc_stats_all.to_excel(excel_writer, sheet_name='Stats_All_Platforms', index=False)

        # Create PDF
        fig, ax = plt.subplots(figsize=(14, max(6, len(desc_stats_all) * 0.3)))
        format_desc_stats_table(desc_stats_all, ax, 'Descriptive Statistics - All Platforms')
        desc_stats_pdf.savefig(fig, bbox_inches='tight')
        plt.close(fig)

    # --- Descriptive Statistics by Generation ---
    for gen in generations:
        print(f"Generating descriptive statistics for Generation {gen}...")
        desc_stats_gen = create_descriptive_stats(df, ALL_VARS, 'Generation', gen)

        if not desc_stats_gen.empty:
            desc_stats_gen.to_excel(excel_writer, sheet_name=f'Stats_Gen{gen}', index=False)

            # Create PDF
            fig, ax = plt.subplots(figsize=(14, max(6, len(desc_stats_gen) * 0.3)))
            format_desc_stats_table(desc_stats_gen, ax, f'Descriptive Statistics - Generation {gen}')
            desc_stats_pdf.savefig(fig, bbox_inches='tight')
            plt.close(fig)

    # --- Descriptive Statistics by Platform ---
    for platform in platforms:
        print(f"Generating descriptive statistics for platform {platform}...")
        desc_stats_platform = create_descriptive_stats(df, ALL_VARS, 'Console', platform)

        if not desc_stats_platform.empty:
            # Excel sheet names have a 31 character limit, so we abbreviate
            sheet_name = f'Stats_{platform.replace(" ", "_")}'[:31]
            desc_stats_platform.to_excel(excel_writer, sheet_name=sheet_name, index=False)

            # Create PDF
            fig, ax = plt.subplots(figsize=(14, max(6, len(desc_stats_platform) * 0.3)))
            format_desc_stats_table(desc_stats_platform, ax, f'Descriptive Statistics - {platform}')
            desc_stats_pdf.savefig(fig, bbox_inches='tight')
            plt.close(fig)

    # --- Correlation Matrices for All Platforms ---
    print("\nGenerating correlation matrices for all platforms...")
    corr_matrix_all, p_values_all = create_correlation_matrix(df, ALL_VARS)

    if not corr_matrix_all.empty:
        corr_matrix_all.to_excel(excel_writer, sheet_name='Corr_All_Platforms')
        p_values_all.to_excel(excel_writer, sheet_name='P_All_Platforms')  # Add p-values to Excel

        # Save heatmap
        img_path = os.path.join(output_folder, 'corr_all_platforms.png')
        save_correlation_heatmap(
            corr_matrix_all,
            p_values_all,
            img_path,
            'Pearson Correlation Matrix - All Platforms'
        )

        # Add to PDF if the image file exists
        if os.path.exists(img_path):
            plt.figure(figsize=(12, 10))
            plt.imshow(plt.imread(img_path))
            plt.axis('off')
            corr_matrix_pdf.savefig(bbox_inches='tight')
            plt.close()

    # --- Correlation Matrices by Generation ---
    for gen in generations:
        print(f"Generating correlation matrices for Generation {gen}...")
        corr_matrix_gen, p_values_gen = create_correlation_matrix(df, ALL_VARS, 'Generation', gen)

        if not corr_matrix_gen.empty:
            corr_matrix_gen.to_excel(excel_writer, sheet_name=f'Corr_Gen{gen}')
            p_values_gen.to_excel(excel_writer, sheet_name=f'P_Gen{gen}')  # Add p-values to Excel

            # Save heatmap
            img_path = os.path.join(output_folder, f'corr_gen{gen}.png')
            save_correlation_heatmap(
                corr_matrix_gen,
                p_values_gen,
                img_path,
                f'Pearson Correlation Matrix - Generation {gen}'
            )

            # Add to PDF if the image file exists
            if os.path.exists(img_path):
                plt.figure(figsize=(12, 10))
                plt.imshow(plt.imread(img_path))
                plt.axis('off')
                corr_matrix_pdf.savefig(bbox_inches='tight')
                plt.close()

    # --- Correlation Matrices by Platform ---
    for platform in platforms:
        print(f"Generating correlation matrices for platform {platform}...")
        corr_matrix_platform, p_values_platform = create_correlation_matrix(df, ALL_VARS, 'Console', platform)

        if not corr_matrix_platform.empty:
            # Excel sheet names have a 31 character limit, so we abbreviate
            corr_sheet_name = f'Corr_{platform.replace(" ", "_")}'[:31]
            p_val_sheet_name = f'P_{platform.replace(" ", "_")}'[:31]

            corr_matrix_platform.to_excel(excel_writer, sheet_name=corr_sheet_name)
            p_values_platform.to_excel(excel_writer, sheet_name=p_val_sheet_name)  # Add p-values to Excel

            # Save heatmap
            platform_safe = platform.replace(" ", "_").replace("/", "_")
            img_path = os.path.join(output_folder, f'corr_{platform_safe}.png')
            save_correlation_heatmap(
                corr_matrix_platform,
                p_values_platform,
                img_path,
                f'Pearson Correlation Matrix - {platform}'
            )

            # Add to PDF if the image file exists
            if os.path.exists(img_path):
                plt.figure(figsize=(12, 10))
                plt.imshow(plt.imread(img_path))
                plt.axis('off')
                corr_matrix_pdf.savefig(bbox_inches='tight')
                plt.close()

    # Close files
    print("\nSaving all files...")
    excel_writer.close()
    desc_stats_pdf.close()
    corr_matrix_pdf.close()

    print("\nAll tables have been generated successfully!")
    print(f"Excel file: {excel_path}")
    print(f"Descriptive statistics PDF: {os.path.join(output_folder, 'descriptive_statistics.pdf')}")
    print(f"Correlation matrices PDF: {os.path.join(output_folder, 'correlation_matrices.pdf')}")


# Example usage
if __name__ == "__main__":
    # Replace with your actual data path
    data_path = "data/merged_dataset_9_nonhandheld.csv"
    output_folder = "output_tables"

    generate_tables_for_specified_variables(data_path, output_folder)