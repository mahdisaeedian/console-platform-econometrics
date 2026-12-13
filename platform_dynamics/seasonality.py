import pandas as pd
import numpy as np


def add_seasonality_features(df):
    """
    Add seasonality features to the console sales dataset

    Parameters:
    -----------
    df : pandas DataFrame
        The dataframe containing console sales data

    Returns:
    --------
    pandas DataFrame
        Original dataframe with seasonality features added
    """
    # Create a copy to avoid modifying the original dataframe
    result_df = df.copy()

    # Ensure Date column is datetime type if it exists
    if 'Date' in result_df.columns:
        result_df['Date'] = pd.to_datetime(result_df['Date'])
    else:
        # If no Date column, create it from Year and Month
        result_df['Date'] = pd.to_datetime(result_df['Year'].astype(str) + '-' +
                                           result_df['Month'].astype(str).str.zfill(2) + '-01')

    # Add quarter (Q1, Q2, Q3, Q4)
    result_df['quarter'] = 'Q' + result_df['Date'].dt.quarter.astype(str)

    # Add season
    def get_season(month):
        if month in [3, 4, 5]:
            return 'Spring'
        elif month in [6, 7, 8]:
            return 'Summer'
        elif month in [9, 10, 11]:
            return 'Fall'
        else:  # month in [12, 1, 2]
            return 'Winter'

    result_df['season'] = result_df['Month'].apply(get_season)

    # Add holiday flag - adjusted for gaming industry
    def is_holiday_month(month):
        # Major gaming seasons:
        # - Holiday season (Nov, Dec)
        # - Summer vacation (Jun, Jul)
        # - Back to school (Aug, Sep)
        if month in [6, 7, 8, 9, 11, 12]:
            return True
        return False

    result_df['is_holiday'] = result_df['Month'].apply(is_holiday_month)

    # Add fiscal quarter (assuming Sony/Nintendo/Microsoft fiscal year starts in April)
    def get_fiscal_quarter(month):
        if month in [4, 5, 6]:
            return 'FQ1'
        elif month in [7, 8, 9]:
            return 'FQ2'
        elif month in [10, 11, 12]:
            return 'FQ3'
        else:  # month in [1, 2, 3]
            return 'FQ4'

    result_df['fiscal_quarter'] = result_df['Month'].apply(get_fiscal_quarter)

    # Add release window indicator (especially important for gaming)
    def get_release_window(month):
        if month in [10, 11]:  # Major AAA titles often release before holidays
            return 'Holiday_Release'
        elif month in [2, 3]:  # Q1 releases after holiday season
            return 'Q1_Release'
        elif month in [5, 6]:  # Summer releases
            return 'Summer_Release'
        else:
            return 'Regular'

    result_df['release_window'] = result_df['Month'].apply(get_release_window)

    return result_df


# Main execution code
if __name__ == "__main__":
    # Load your dataset
    file_path = "data/merged_dataset_9_nonhandheld.xlsx"
    try:
        console_sales_data = pd.read_excel(file_path)
        print(f"Successfully loaded dataset with {len(console_sales_data)} rows")

        # Display first few rows to confirm data structure
        print("\nFirst 5 rows of original dataset:")
        print(console_sales_data.head())

        # Add seasonality features
        enriched_data = add_seasonality_features(console_sales_data)

        # Display the enriched dataset
        print("\nFirst 5 rows with added seasonality features:")
        print(enriched_data.head())

        # Save the enriched dataset
        output_file = "output/merged_dataset_9_nonhandheld_with_seasonality.xlsx"
        enriched_data.to_excel(output_file, index=False)
        print(f"\nEnriched dataset saved to {output_file}")

    except Exception as e:
        print(f"Error loading or processing the dataset: {e}")