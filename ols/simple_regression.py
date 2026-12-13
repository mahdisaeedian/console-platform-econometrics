import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from datetime import datetime
import openpyxl
import os  # For directory and path handling


# === 1. Filter dataset based on user inputs ===
def filter_data(df, platforms, start_date, end_date, generations):
    print("Initial DataFrame shape:", df.shape)
    print("Columns in DataFrame:", df.columns.tolist())

    # Ensure necessary columns
    if 'Year' not in df.columns or 'Month' not in df.columns:
        raise ValueError("Dataset must contain 'Year' and 'Month' columns")
    df['Date'] = pd.to_datetime(df[['Year', 'Month']].assign(day=1))

    # Filter by platform(s)
    if platforms:
        if 'Console' not in df.columns:
            raise ValueError("Dataset must contain 'Console' column")
        print("Available Consoles:", df['Console'].unique())
        df = df[df['Console'].isin(platforms)]
        print("After platform filter shape:", df.shape)

    # Filter by date range
    if start_date and end_date:
        start_date = pd.to_datetime(start_date)
        end_date = pd.to_datetime(end_date)
        df = df[(df['Date'] >= start_date) & (df['Date'] <= end_date)]
        print("After date filter shape:", df.shape)

    # Filter by generation(s)
    if generations:
        if 'Generation' not in df.columns:
            raise ValueError("Dataset must contain 'Generation' column")
        print("Available Generations:", df['Generation'].unique())
        df = df[df['Generation'].isin(generations)]
        print("After generation filter shape:", df.shape)

    return df


# === 2. Perform regression and optional plotting ===
def perform_regression(df, iv_columns, dv_column, control_columns=None, plot_iv=None, output_dir='RegResults'):
    if control_columns:
        all_iv_columns = iv_columns + control_columns
    else:
        all_iv_columns = iv_columns.copy()

    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

    excel_filename = f"regression_results_{timestamp}.xlsx"
    plot_filename = f"regression_plot_{timestamp}.png"
    output_excel_path = os.path.join(output_dir, excel_filename)
    plot_path = os.path.join(output_dir, plot_filename)

    # Validate columns
    missing_cols = [col for col in all_iv_columns + [dv_column] if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing columns in DataFrame: {missing_cols}")

    # Clean and validate numeric data
    df = df.dropna(subset=all_iv_columns + [dv_column])
    for col in all_iv_columns + [dv_column]:
        if not np.issubdtype(df[col].dtype, np.number):
            raise ValueError(f"Column {col} must be numeric")

    X = df[all_iv_columns].values
    y = df[dv_column].values

    model = LinearRegression()
    model.fit(X, y)

    alpha = model.intercept_
    beta = model.coef_
    y_pred = model.predict(X)
    residuals = y - y_pred
    r_squared = model.score(X, y)

    results = pd.DataFrame({
        'Parameter': ['Intercept'] + [f'Beta_{col}' for col in all_iv_columns] + ['R-squared'],
        'Value': [alpha] + list(beta) + [r_squared]
    })

    predictions = pd.DataFrame({
        'Actual': y,
        'Predicted': y_pred,
        'Residual': residuals
    })

    with pd.ExcelWriter(output_excel_path, engine='openpyxl') as writer:
        results.to_excel(writer, sheet_name='Model_Parameters', index=False)
        predictions.to_excel(writer, sheet_name='Predictions_Residuals', index=False)

    # === Visualization (optional) ===
    if plot_iv and plot_iv in iv_columns and len(iv_columns) == 1:
        plt.figure(figsize=(10, 6))
        sorted_idx = np.argsort(df[plot_iv].values)
        X_sorted = df[plot_iv].values[sorted_idx]
        y_sorted = y_pred[sorted_idx]

        plt.scatter(df[plot_iv], y, alpha=0.5, label='Actual')
        plt.plot(X_sorted, y_sorted, color='red', label='Regression Line')

        plt.xlabel(plot_iv)
        plt.ylabel(dv_column)
        plt.title(f'{dv_column} vs {plot_iv}')
        plt.text(0.05, 0.95,
                 f'y = {alpha:.2f} + {beta[0]:.2f}x\nR² = {r_squared:.4f}',
                 transform=plt.gca().transAxes,
                 verticalalignment='top',
                 bbox=dict(facecolor='white', alpha=0.8))
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.savefig(plot_path, dpi=300)
        plt.close()
    else:
        print("Skipping plot - either no `plot_iv` specified or multiple IVs provided.")


# === 3. Main Execution ===
def main():
    dataset_path = 'data/US.xlsx'
    try:
        df = pd.read_excel(dataset_path)
    except FileNotFoundError:
        raise FileNotFoundError(f"Dataset file {dataset_path} not found")

    platforms = []  # Specify platforms, e.g., ['PS4', 'XOne'], or leave empty
    start_date = '2006-11-01'
    end_date = '2024-12-31'
    generations = []  # e.g., [7, 8, 9]

    # === USER CONFIG: Adjust these ===
    iv_columns = ['Ln_MP_On_SH','Ln_MP_On_MH']
    control_columns = [
        "Ln_Total_Games",
        "OnlineRatio",
        "MultiHomeRatio",
        "Ln_Age",
        "Ln_Age-Square",
        "Ln_Price",
        "Ln_Quality_Index"
    ]
    dv_column = "Ln_NA_sales"
    plot_iv = ["Ln_Total_Games", "Ln_NA_sales", "Platform_adoption_NA",
               "Ln_MP_On_SH", "Ln_MP_On_MH"
               ]

    # Filter and analyze
    filtered_df = filter_data(df, platforms, start_date, end_date, generations)
    perform_regression(filtered_df, iv_columns, dv_column, control_columns, plot_iv)


if __name__ == '__main__':
    main()
