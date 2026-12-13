import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
import plotly.graph_objects as go
from openpyxl import Workbook
from openpyxl.utils.dataframe import dataframe_to_rows


# 1. Data Loading and Filtering
def load_and_filter_data(file_path):
    df = pd.read_csv(file_path)
    df['Date'] = pd.to_datetime(df['Date'])

    # Filter for selected consoles
    consoles = ['PS5', 'PS4']
    df_filtered = df[df['Console'].isin(consoles)].copy()

    return df_filtered


# 2. Rolling Correlation Calculation
def calculate_rolling_correlation(df, var1, var2, window=6):
    # Group by Console and calculate rolling correlation
    rolling_corr = {}
    for console in ['PS5', 'PS4']:
        subset = df[df['Console'] == console].sort_values('Date')
        # Ensure no NaN values for correlation
        subset = subset[[var1, var2]].dropna()
        if len(subset) >= window:
            corr = subset[var1].rolling(window).corr(subset[var2])
            rolling_corr[console] = pd.Series(corr, index=subset.index)
    return rolling_corr


# 3. Time Series and Correlation Plot (Matplotlib - PNG)
def plot_time_series_and_correlation(df, var1, var2, output_prefix, window=6):
    for console in ['PS5', 'PS4']:
        subset = df[df['Console'] == console].sort_values('Date')

        # Dual-axis plot
        fig, ax1 = plt.subplots(figsize=(15, 8))

        # Plot var1 (Lifetime_Complete Singlehome)
        color1 = 'tab:blue'
        ax1.set_xlabel('Date')
        ax1.set_ylabel(var1, color=color1)
        ax1.plot(subset['Date'], subset[var1], color=color1, label=var1)
        ax1.tick_params(axis='y', labelcolor=color1)

        # Plot var2 (Platform_Diffusion_Global) on second axis
        ax2 = ax1.twinx()
        color2 = 'tab:red'
        ax2.set_ylabel(var2, color=color2)
        ax2.plot(subset['Date'], subset[var2], color=color2, label=var2)
        ax2.tick_params(axis='y', labelcolor=color2)

        plt.title(f'{var1} vs {var2} Over Time - {console}')
        fig.legend(loc='upper center', bbox_to_anchor=(0.5, -0.05), ncol=2)
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(f'{output_prefix}_{console}_time_series.png', dpi=300, bbox_inches='tight')
        plt.close()

        # Rolling correlation plot
        rolling_corr = calculate_rolling_correlation(df[df['Console'] == console], var1, var2, window)
        if rolling_corr:
            plt.figure(figsize=(15, 6))
            plt.plot(subset['Date'].iloc[window - 1:], rolling_corr[console].iloc[window - 1:],
                     label=f'Rolling Correlation (window={window})')
            plt.title(f'Rolling Correlation between {var1} and {var2} - {console}')
            plt.xlabel('Date')
            plt.ylabel('Pearson Correlation')
            plt.legend()
            plt.xticks(rotation=45)
            plt.tight_layout()
            plt.savefig(f'{output_prefix}_{console}_rolling_correlation.png', dpi=300, bbox_inches='tight')
            plt.close()


# 4. Interactive Time Series and Correlation Plot (Plotly - HTML)
def plot_interactive_time_series_and_correlation(df, var1, var2, output_prefix, window=6):
    for console in ['PS5', 'PS4']:
        subset = df[df['Console'] == console].sort_values('Date')

        # Dual-axis time series
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=subset['Date'], y=subset[var1], name=var1, yaxis='y1'))
        fig.add_trace(go.Scatter(x=subset['Date'], y=subset[var2], name=var2, yaxis='y2'))

        fig.update_layout(
            title=f'{var1} vs {var2} Over Time - {console}',
            xaxis_title='Date',
            yaxis=dict(title=var1, side='left'),
            yaxis2=dict(title=var2, side='right', overlaying='y'),
            legend=dict(x=0.5, y=-0.1, xanchor='center', yanchor='top')
        )
        fig.write_html(f'{output_prefix}_{console}_time_series.html')

        # Rolling correlation
        rolling_corr = calculate_rolling_correlation(df[df['Console'] == console], var1, var2, window)
        if rolling_corr:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=subset['Date'].iloc[window - 1:],
                                     y=rolling_corr[console].iloc[window - 1:],
                                     name=f'Rolling Correlation (window={window})'))
            fig.update_layout(
                title=f'Rolling Correlation between {var1} and {var2} - {console}',
                xaxis_title='Date',
                yaxis_title='Pearson Correlation'
            )
            fig.write_html(f'{output_prefix}_{console}_rolling_correlation.html')


# 5. Export to Excel
def export_to_excel(df, var1, var2, output_prefix, window=6):
    wb = Workbook()
    for console in ['PS5', 'PS4']:
        subset = df[df['Console'] == console].sort_values('Date')
        ws = wb.create_sheet(title=console)

        # Data
        data = subset[['Date', var1, var2]].dropna()
        rolling_corr = calculate_rolling_correlation(df[df['Console'] == console], var1, var2, window)
        if rolling_corr:
            data['Rolling_Correlation'] = pd.Series(rolling_corr[console], index=data.index)

        for r in dataframe_to_rows(data, index=False, header=True):
            ws.append(r)

    wb.remove(wb['Sheet'])  # Remove default sheet
    wb.save(f'{output_prefix}_analysis.xlsx')


# Main execution
def main():
    file_path = 'data/merged_dataset.csv'  # Replace with your actual file path
    output_prefix = 'ps5_ps4_platform_diffusion_vs_singlehome'
    var1 = 'Lifetime_Complete Singlehome'
    var2 = 'Platform_Diffusion_Global'
    window = 6  # Rolling window size (adjust as needed)

    # Load and filter data
    df = load_and_filter_data(file_path)

    # Plot time series and correlation
    plot_time_series_and_correlation(df, var1, var2, output_prefix, window)
    plot_interactive_time_series_and_correlation(df, var1, var2, output_prefix, window)

    # Export to Excel
    export_to_excel(df, var1, var2, output_prefix, window)

    print(f"\nAnalysis complete! Outputs saved with prefix: {output_prefix}")
    print("Files generated:")
    for console in ['PS5', 'PS4']:
        print(f"- {output_prefix}_{console}_time_series.png")
        print(f"- {output_prefix}_{console}_rolling_correlation.png")
        print(f"- {output_prefix}_{console}_time_series.html")
        print(f"- {output_prefix}_{console}_rolling_correlation.html")
    print(f"- {output_prefix}_analysis.xlsx")


if __name__ == "__main__":
    try:
        from openpyxl import Workbook
        from openpyxl.utils.dataframe import dataframe_to_rows
    except ImportError:
        print("Installing openpyxl for Excel export...")
        import os

        os.system('pip install openpyxl')
        from openpyxl import Workbook
        from openpyxl.utils.dataframe import dataframe_to_rows

    main()