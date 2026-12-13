import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# Load the dataset (replace with your actual file path)
df = pd.read_csv('data/merged_dataset.csv')

# Define independent and dependent variables based on your actual columns
# Independent variables (potential predictors/factors)
independent_variables = [
    # Console characteristics
    'Console', 'Generation', 'Console_Type', 'Age',

    # Market variables
    'Potential_Market_NA', 'Potential_Market_EU', 'Potential_Market_JPN', 'Potential_Market_Global',

    # Game-related variables
    'Total_Games', 'Complete', 'Singlehome', 'Multihome', 'Online_Mode', 'Offline_Mode',
    'Is_Multiplayer', 'Single_Num', 'Multi_Num', 'Online_Num', 'Total_Online', 'Total_Multi', 'Add-on',

    # Yearly game releases
    'Lifetime_Total', 'Lifetime_Complete', 'Lifetime_Singlehome', 'Lifetime_Multihome',
    'Lifetime_Online_Mode', 'Lifetime_Offline_Mode', 'Lifetime_Is_Multiplayer',
    'Lifetime_Single_Num', 'Lifetime_Multi_Num', 'Lifetime_Online_Num',
    'Lifetime_Total_Online', 'Lifetime_Total_Multi', 'Lifetime_Add-on',

    # Time variables
    'Year', 'Month'
]

# Dependent variables (outcomes we're interested in)
dependent_variables = [
    # Sales variables
    'Global_sales', 'NA_Sales', 'EU_sales', 'JPN_sales',
    'Lifetime_Global_sales', 'Lifetime_NA_Sales', 'Lifetime_EU_sales', 'Lifetime_JPN_sales',

    # Log-transformed sales
    'Ln_Global_sales', 'Ln_NA_Sales', 'Ln_EU_sales', 'Ln_JPN_sales',
    'Ln_Lifetime_Global_sales', 'Ln_Lifetime_NA_Sales', 'Ln_Lifetime_EU_sales', 'Ln_Lifetime_JPN_sales',

    # Adoption and diffusion metrics
    'Total_Adopters_NA', 'Total_Adopters_EU', 'Total_Adopters_JPN', 'Total_Adopters_Global',
    'Platform_Adoption_NA', 'Platform_Adoption_EU', 'Platform_Adoption_JPN', 'Platform_Adoption_Global',
    'Platform_Diffusion_NA', 'Platform_Diffusion_EU', 'Platform_Diffusion_JPN', 'Platform_Diffusion_Global',

    # Installed base
    'Installed_Base_NA', 'Installed_Base_EU', 'Installed_Base_JPN', 'Installed_Base_Global',
    'Installed_Base_NA_Total', 'Installed_Base_EU_Total', 'Installed_Base_JPN_Total', 'Installed_Base_Global_Total'
]


# Fix column names that might have spaces or special characters
def clean_column_names(df):
    # Replace spaces and special characters in column names
    df.columns = [col.replace(' ', '_').replace('(', '').replace(')', '').replace('-', '_') for col in df.columns]
    return df


# Function to create descriptive statistics
def create_descriptive_stats(df, variables, group_name):
    stats_df = pd.DataFrame()

    for var in variables:
        if var in df.columns:
            # Skip non-numeric columns for statistics
            if not pd.api.types.is_numeric_dtype(df[var]):
                continue

            # Calculate basic statistics
            mean_val = df[var].mean()
            median_val = df[var].median()
            std_val = df[var].std()
            min_val = df[var].min()
            max_val = df[var].max()
            q1 = df[var].quantile(0.25)
            q3 = df[var].quantile(0.75)

            # Add to the dataframe
            stats_df = pd.concat([stats_df, pd.DataFrame({
                'Variable': [var],
                'Group': [group_name],
                'Mean': [mean_val],
                'Median': [median_val],
                'Std Dev': [std_val],
                'Min': [min_val],
                'Q1 (25%)': [q1],
                'Q3 (75%)': [q3],
                'Max': [max_val],
                'Count': [df[var].count()],
                'Missing': [df[var].isna().sum()]
            })])

    return stats_df


try:
    # Load your actual data
    # This is where you should load your real data instead of using the sample data
    # df = pd.read_csv('data/your_dataset.csv')

    # For demonstration, I'll create a simple sample based on your columns
    # In a real scenario, you would replace this with your actual data loading
    def create_sample_data(columns):
        # Create sample data with the provided columns
        num_rows = 1000
        data = {}

        # Generate random data for each column
        for col in columns:
            if col in ['Console', 'Generation', 'Console_Type']:
                # Categorical variables
                if col == 'Console':
                    data[col] = np.random.choice(['PS3', 'Xbox 360', 'Wii', 'PS4', 'Xbox One',
                                                  'Wii U', 'Switch', 'PS5', 'Xbox Series X'], num_rows)
                elif col == 'Generation':
                    data[col] = np.random.choice([7, 8, 9], num_rows)
                elif col == 'Console_Type':
                    data[col] = np.random.choice(['Home', 'Hybrid'], num_rows)
            elif col in ['Year', 'Month', 'Age']:
                # Time-related variables
                if col == 'Year':
                    data[col] = np.random.choice(range(2005, 2025), num_rows)
                elif col == 'Month':
                    data[col] = np.random.choice(range(1, 13), num_rows)
                elif col == 'Age':
                    data[col] = np.random.randint(0, 120, num_rows)  # Age in months
            elif 'sales' in col.lower():
                # Sales-related variables
                if 'global' in col.lower():
                    base = np.random.lognormal(11, 1, num_rows)
                elif 'na' in col.lower():
                    base = np.random.lognormal(10, 1, num_rows)
                elif 'eu' in col.lower():
                    base = np.random.lognormal(9.5, 1, num_rows)
                elif 'jpn' in col.lower():
                    base = np.random.lognormal(9, 1, num_rows)
                else:
                    base = np.random.lognormal(10, 1, num_rows)

                if 'lifetime' in col.lower():
                    base *= 10

                data[col] = base
            elif 'ln_' in col.lower():
                # Log-transformed variables - calculate directly
                if 'global' in col.lower():
                    data[col] = np.random.normal(5, 1, num_rows)
                elif 'na' in col.lower():
                    data[col] = np.random.normal(4.5, 1, num_rows)
                elif 'eu' in col.lower():
                    data[col] = np.random.normal(4, 1, num_rows)
                elif 'jpn' in col.lower():
                    data[col] = np.random.normal(3.5, 1, num_rows)
                else:
                    data[col] = np.random.normal(4, 1, num_rows)

                if 'lifetime' in col.lower():
                    data[col] += 2.3  # Add ~10x for lifetime values in log space
            elif 'adopters' in col.lower() or 'adoption' in col.lower():
                # Adoption metrics
                data[col] = np.random.randint(1000, 10000000, num_rows)
            elif 'diffusion' in col.lower():
                # Diffusion metrics (percentage)
                data[col] = np.random.uniform(0, 100, num_rows)
            elif 'installed_base' in col.lower():
                # Installed base metrics
                data[col] = np.random.randint(10000, 100000000, num_rows)
            elif 'market' in col.lower():
                # Potential market metrics
                data[col] = np.random.randint(1000000, 500000000, num_rows)
            elif 'games' in col.lower() or 'total' in col.lower() or 'num' in col.lower():
                # Game-related count variables
                if 'yearly' in col.lower():
                    data[col] = np.random.randint(0, 50, num_rows)
                else:
                    data[col] = np.random.randint(0, 500, num_rows)
            elif 'date' in col.lower():
                # Date field
                start_date = pd.Timestamp('2005-11-01')
                end_date = pd.Timestamp('2024-12-31')
                data[col] = [start_date + pd.Timedelta(days=np.random.randint(0, (end_date - start_date).days))
                             for _ in range(num_rows)]
            elif 'mode' in col.lower() or 'multiplayer' in col.lower():
                # Binary game characteristic variables
                data[col] = np.random.choice([0, 1], num_rows)
            elif 'pop' in col.lower():
                # Population variables
                data[col] = np.random.randint(100000000, 1000000000, num_rows)
            else:
                # Default to random integers for any remaining variables
                data[col] = np.random.randint(0, 1000, num_rows)

        return pd.DataFrame(data)


    # Get all columns from the input
    all_columns = [col.strip() for col in
                   """Console Year Month Age Global_sales NA_Sales EU_sales JPN_sales Date NA_pop EU_pop JPN_pop Global_pop Generation Console_Type Lifetime_Global_sales Lifetime_NA_Sales Lifetime_EU_sales Lifetime_JPN_sales Ln_Global_sales Ln_NA_Sales Ln_EU_sales Ln_JPN_sales Ln_Lifetime_Global_sales Ln_Lifetime_NA_Sales Ln_Lifetime_EU_sales Ln_Lifetime_JPN_sales Total_Adopters_NA Total_Adopters_EU Total_Adopters_JPN Total_Adopters_Global Potential_Market_NA Potential_Market_EU Potential_Market_JPN Potential_Market_Global Platform_Adoption_NA Platform_Adoption_EU Platform_Adoption_JPN Platform_Adoption_Global Installed_Base_NA Installed_Base_EU Installed_Base_JPN Installed_Base_Global Installed_Base_NA_Total Installed_Base_EU_Total Installed_Base_JPN_Total Installed_Base_Global_Total Platform_Diffusion_NA Platform_Diffusion_EU Platform_Diffusion_JPN Platform_Diffusion_Global Total_Games Complete Singlehome List_Singlehome Totally_Multihome List_Multihome Online_Mode Offline_Mode Is_Multiplayer Single_Num Multi_Num Online_Num Total_Online Total_Multi Add-on Yearly_Total Yearly_Complete_Singlehome Yearly_List_Singlehome Yearly_Totally_Multihome Yearly_List_Multihome Yearly_Online_Mode Yearly_Offline_Mode Yearly_Is_Multiplayer Yearly_Single_Num Yearly_Multi_Num Yearly_Online_Num Yearly_Total_Online Yearly_Total_Multi Yearly_Add-on Lifetime_Total Lifetime_Complete_Singlehome Lifetime_List_Singlehome Lifetime_Totally_Multihome Lifetime_List_Multihome Lifetime_Online_Mode Lifetime_Offline_Mode Lifetime_Is_Multiplayer Lifetime_Single_Num Lifetime_Multi_Num Lifetime_Online_Num Lifetime_Total_Online Lifetime_Total_Multi Lifetime_Add-on""".split()]

    # Fix column names
    all_columns = [col.replace(' ', '_').replace('(', '').replace(')', '').replace('-', '_') for col in all_columns]

    # IMPORTANT: You should use your actual data here instead of sample data
    # Comment out the following line and uncomment the data loading line above when using real data
    df = create_sample_data(all_columns)

    # Ensure column names are clean and consistent
    df = clean_column_names(df)

    # Update the variable lists to match the clean column names
    independent_variables = [col.replace(' ', '_').replace('(', '').replace(')', '').replace('-', '_')
                             for col in independent_variables]
    dependent_variables = [col.replace(' ', '_').replace('(', '').replace(')', '').replace('-', '_')
                           for col in dependent_variables]

    # Filter to keep only variables that exist in the dataframe
    independent_variables = [var for var in independent_variables if var in df.columns]
    dependent_variables = [var for var in dependent_variables if var in df.columns]

    # Create descriptive statistics for numeric variables only
    numeric_independent_vars = [var for var in independent_variables
                                if var in df.columns and pd.api.types.is_numeric_dtype(df[var])]
    numeric_dependent_vars = [var for var in dependent_variables
                              if var in df.columns and pd.api.types.is_numeric_dtype(df[var])]

    # Generate descriptive statistics
    independent_stats = create_descriptive_stats(df, numeric_independent_vars, 'Independent')
    dependent_stats = create_descriptive_stats(df, numeric_dependent_vars, 'Dependent')

    # Combine the statistics
    all_stats = pd.concat([independent_stats, dependent_stats])

    # Reset index
    all_stats = all_stats.reset_index(drop=True)

    # Print the descriptive statistics
    print("Descriptive Statistics Table:")
    print(all_stats.to_string())

    # Save the descriptive statistics to CSV
    all_stats.to_csv('output/descriptive_statistics.csv', index=False)

    # Create a correlation matrix for numeric variables
    correlation_variables = numeric_independent_vars + numeric_dependent_vars
    correlation_df = df[correlation_variables].corr()

    # Print the correlation matrix
    print("\nCorrelation Matrix:")
    print(correlation_df.round(2).to_string())

    # Save the correlation matrix to CSV
    correlation_df.to_csv('output/correlation_matrix.csv')

    # Create a heatmap visualization of the correlation matrix
    # For better visualization, select top variables or split into multiple plots if too large

    # Option 1: Full correlation matrix (can be very large)
    plt.figure(figsize=(20, 16))
    sns.heatmap(correlation_df, annot=False, cmap='coolwarm', linewidths=0.5)
    plt.title('Correlation Matrix of Video Game Console Variables')
    plt.tight_layout()
    plt.savefig('output/correlation_heatmap_full.png', dpi=300)
    plt.close()

    # Option 2: Selected key variables for a more readable heatmap
    key_independent_vars = [
        'Age', 'Generation', 'Year',
        'Total_Games', 'Yearly_Total',
        'Potential_Market_Global'
    ]

    key_dependent_vars = [
        'Global_sales', 'Lifetime_Global_sales',
        'Platform_Adoption_Global', 'Platform_Diffusion_Global',
        'Installed_Base_Global'
    ]

    key_vars = [var for var in key_independent_vars + key_dependent_vars
                if var in df.columns and pd.api.types.is_numeric_dtype(df[var])]

    key_corr = df[key_vars].corr()

    plt.figure(figsize=(12, 10))
    sns.heatmap(key_corr, annot=True, cmap='coolwarm', fmt='.2f', linewidths=0.5)
    plt.title('Correlation Matrix of Key Video Game Console Variables')
    plt.tight_layout()
    plt.savefig('output/correlation_heatmap_key_variables.png', dpi=300)
    plt.close()

    # Create regional analysis
    # Assuming you're interested in sales by region
    regions = ['NA', 'EU', 'JPN', 'Global']

    for region in regions:
        # Create region-specific correlation matrix for key variables
        sales_var = f'{region}_Sales' if region != 'Global' else 'Global_sales'
        lifetime_sales_var = f'Lifetime_{region}_Sales' if region != 'Global' else 'Lifetime_Global_sales'
        adopters_var = f'Total_Adopters_{region}'
        adoption_var = f'Platform_Adoption_{region}'
        diffusion_var = f'Platform_Diffusion_{region}'
        installed_base_var = f'Installed_Base_{region}'
        installed_base_total_var = f'Installed_Base_{region}_Total'

        regional_dependent_vars = [
            var for var in [sales_var, lifetime_sales_var, adopters_var,
                            adoption_var, diffusion_var,
                            installed_base_var, installed_base_total_var]
            if var in df.columns and pd.api.types.is_numeric_dtype(df[var])
        ]

        if regional_dependent_vars:
            region_vars = numeric_independent_vars + regional_dependent_vars
            region_corr = df[region_vars].corr()

            # Save the regional correlation matrix
            region_corr.to_csv(f'correlation_matrix_{region}.csv')

            # Create a heatmap for key regional variables
            key_region_independent_vars = [var for var in key_independent_vars
                                           if var in df.columns and pd.api.types.is_numeric_dtype(df[var])]

            key_region_vars = key_region_independent_vars + regional_dependent_vars
            key_region_corr = df[key_region_vars].corr()

            plt.figure(figsize=(12, 10))
            sns.heatmap(key_region_corr, annot=True, cmap='coolwarm', fmt='.2f', linewidths=0.5)
            plt.title(f'Correlation Matrix for {region} Region')
            plt.tight_layout()
            plt.savefig(f'correlation_heatmap_{region}.png', dpi=300)
            plt.close()

    # Create console-specific analysis
    if 'Console' in df.columns:
        for console in df['Console'].unique():
            console_df = df[df['Console'] == console]

            # Create console-specific correlation matrix for key variables
            console_vars = [var for var in correlation_variables
                            if var in console_df.columns and pd.api.types.is_numeric_dtype(console_df[var])]

            if len(console_df) > 10 and console_vars:  # Ensure enough data for correlation
                console_corr = console_df[console_vars].corr()

                # Save the console-specific correlation matrix
                console_corr.to_csv(f'correlation_matrix_{console}.csv')


    # Function to format numbers for academic tables
    def format_academic_table(df, round_digits=2):
        """Format a dataframe for academic presentation"""
        formatted_df = df.copy()

        # Round numeric columns
        numeric_cols = formatted_df.select_dtypes(include=['float64', 'int64']).columns
        for col in numeric_cols:
            formatted_df[col] = formatted_df[col].round(round_digits)

        return formatted_df


    # Create academic-style tables
    academic_stats = format_academic_table(all_stats)
    academic_corr = format_academic_table(correlation_df)

    # Save academic-style tables
    academic_stats.to_csv('output/academic_descriptive_statistics.csv', index=False)
    academic_corr.to_csv('output/academic_correlation_matrix.csv')

    print("\nAnalysis complete. All files have been saved.")


    # Create a formatted version for academic publications
    # For LaTeX or other academic publication formats

    # Example: LaTeX table for descriptive statistics
    def df_to_latex(df, caption, label):
        """Convert a DataFrame to LaTeX table format"""
        latex_str = "\\begin{table}[htbp]\n\\centering\n"
        latex_str += "\\caption{" + caption + "}\n"
        latex_str += "\\label{" + label + "}\n"

        # Convert to LaTeX table string
        latex_table = df.to_latex(index=False, float_format="%.2f")
        latex_str += latex_table

        latex_str += "\\end{table}\n"
        return latex_str


    # Create subset tables for better readability in academic papers
    # Key sales variables
    sales_vars = [var for var in dependent_variables if 'sales' in var.lower() and not 'ln_' in var.lower()
                  and var in df.columns and pd.api.types.is_numeric_dtype(df[var])]
    sales_stats = create_descriptive_stats(df, sales_vars, 'Sales')

    # Adoption and diffusion variables
    adoption_vars = [var for var in dependent_variables if ('adoption' in var.lower() or 'diffusion' in var.lower())
                     and var in df.columns and pd.api.types.is_numeric_dtype(df[var])]
    adoption_stats = create_descriptive_stats(df, adoption_vars, 'Adoption & Diffusion')

    # Game-related variables
    game_vars = [var for var in independent_variables if any(term in var.lower() for term in
                                                             ['games', 'online', 'offline', 'multi', 'single'])
                 and var in df.columns and pd.api.types.is_numeric_dtype(df[var])]
    game_stats = create_descriptive_stats(df, game_vars, 'Game Characteristics')

    # Save these to LaTeX format for academic papers
    with open('academic_tables.tex', 'w') as f:
        f.write(df_to_latex(format_academic_table(sales_stats),
                            "Descriptive Statistics: Video Game Console Sales", "tab:sales_stats"))
        f.write("\n\n")
        f.write(df_to_latex(format_academic_table(adoption_stats),
                            "Descriptive Statistics: Platform Adoption and Diffusion", "tab:adoption_stats"))
        f.write("\n\n")
        f.write(df_to_latex(format_academic_table(game_stats),
                            "Descriptive Statistics: Game Characteristics", "tab:game_stats"))

    print("Academic LaTeX tables have been created and saved to 'academic_tables.tex'")

except Exception as e:
    print(f"An error occurred: {e}")

    # Provide helpful error information
    import traceback

    traceback.print_exc()