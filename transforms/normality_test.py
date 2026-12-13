import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.api import OLS, add_constant
from datetime import datetime
import os


# === 1. Filter dataset based on user inputs ===
def filter_data(df, platforms, start_date, end_date, generations):
    print("Initial DataFrame shape:", df.shape)
    print("Columns in DataFrame:", df.columns.tolist())

    if 'Year' not in df.columns or 'Month' not in df.columns:
        raise ValueError("Dataset must contain 'Year' and 'Month' columns")
    df['Date'] = pd.to_datetime(df[['Year', 'Month']].assign(day=1))

    if platforms:
        if 'Console' not in df.columns:
            raise ValueError("Dataset must contain 'Console' column")
        print("Available Consoles:", df['Console'].unique())
        df = df[df['Console'].isin(platforms)]
        print("After platform filter shape:", df.shape)

    if start_date and end_date:
        start_date = pd.to_datetime(start_date)
        end_date = pd.to_datetime(end_date)
        df = df[(df['Date'] >= start_date) & (df['Date'] <= end_date)]
        print("After date filter shape:", df.shape)

    if generations:
        if 'Generation' not in df.columns:
            raise ValueError("Dataset must contain 'Generation' column")
        print("Available Generations:", df['Generation'].unique())
        df = df[df['Generation'].isin(generations)]
        print("After generation filter shape:", df.shape)

    return df


# === 2. Run 6 OLS models and export results in β/p table ===
def run_ols_models(df, model_specs, var_labels, output_dir="RegResults"):
    os.makedirs(output_dir, exist_ok=True)
    results = []

    for i, spec in enumerate(model_specs, 1):
        model_name = f"Model {i}"
        y = df[spec["dv"]]
        X = add_constant(df[spec["ivs"] + spec["controls"]])
        model = OLS(y, X).fit()

        for var in model.params.index:
            label = var_labels.get(var, var)
            results.append({
                "Variable": label,
                f"{model_name} β": model.params[var],
                f"{model_name} p": model.pvalues[var]
            })

    df_long = pd.DataFrame(results)
    df_summary = df_long.groupby("Variable", as_index=False).first()

    for i in range(2, len(model_specs) + 1):
        m = f"Model {i}"
        df_part = df_long[["Variable", f"{m} β", f"{m} p"]]
        df_summary = pd.merge(df_summary, df_part, on="Variable", how="left")

    # Save Excel
    excel_path = os.path.join(output_dir, "regression_summary_format.xlsx")
    df_summary.to_excel(excel_path, index=False)

    # Save LaTeX with significance stars
    def stars(p):
        if p < 0.001: return '***'
        elif p < 0.01: return '**'
        elif p < 0.05: return '*'
        else: return ''

    latex_df = df_summary.copy()
    for col in latex_df.columns:
        if "β" in col:
            p_col = col.replace("β", "p")
            latex_df[col] = latex_df.apply(lambda row: f"{row[col]:.4f}{stars(row[p_col])}", axis=1)
        elif "p" in col:
            latex_df[col] = latex_df[col].apply(lambda p: f"{p:.4f}")

    latex_path = os.path.join(output_dir, "regression_summary_format.tex")
    with open(latex_path, "w") as f:
        f.write(latex_df.to_latex(index=False, escape=False))

    print(f"✅ Saved Excel to {excel_path}")
    print(f"✅ Saved LaTeX to {latex_path}")


# === 3. Main logic ===
def main():
    dataset_path = 'data/US.xlsx'
    try:
        df = pd.read_excel(dataset_path)
    except FileNotFoundError:
        raise FileNotFoundError(f"Dataset file {dataset_path} not found")

    platforms = []
    start_date = '2006-11-01'
    end_date = '2024-12-31'
    generations = []

    # Filtered data
    df = filter_data(df, platforms, start_date, end_date, generations)

    # === Define Variables ===
    controls = [
        "Ln_Total_Games",
        "OnlineRatio",
        "MultiHomeRatio",
        "Ln_Age",
        "Ln_Age-Square",
        "Ln_Price",
        "Ln_Quality_Index"
    ]

    iv1 = "Ln_MP_On_SH"
    iv2 = "Ln_MP_On_MH"
    dv1 = "Ln_NA_sales"
    dv2 = "Platform_adoption_NA"

    model_specs = [
        {"dv": dv1, "ivs": [iv1], "controls": controls},
        {"dv": dv1, "ivs": [iv2], "controls": controls},
        {"dv": dv1, "ivs": [iv1, iv2], "controls": controls},
        {"dv": dv2, "ivs": [iv1], "controls": controls},
        {"dv": dv2, "ivs": [iv2], "controls": controls},
        {"dv": dv2, "ivs": [iv1, iv2], "controls": controls},
    ]

    var_labels = {
        iv1: "Online Multiplayer Singlehome",
        iv2: "Online Multiplayer Multihome",
        "Ln_Total_Games": "Total Games",
        "OnlineRatio": "Online Games Ratio",
        "MultiHomeRatio": "Multihome Games Ratio",
        "Ln_Age": "Age",
        "Ln_Age-Square": "Age²",
        "Ln_Price": "Price",
        "Ln_Quality_Index": "Quality Index",
        "Gen_7": "Generation Dummy: 7",
        "Gen_8": "Generation Dummy: 8",
        "Gen_9": "Generation Dummy: 9",
        "Holiday_True": "Month Dummy: Holiday",
        "Holiday_False": "Month Dummy: Normal",
        "Platform_PS5": "Platform Dummy: PS5",
        "Platform_XS": "Platform Dummy: XS",
        "Platform_PS4": "Platform Dummy: PS4",
        "Platform_XOne": "Platform Dummy: XOne",
        "Platform_WiiU": "Platform Dummy: WiiU",
        "Platform_PS3": "Platform Dummy: PS3",
        "Platform_X360": "Platform Dummy: X360",
        "Platform_Wii": "Platform Dummy: Wii"
    }

    # Run all models and export results
    run_ols_models(df, model_specs, var_labels)


if __name__ == '__main__':
    main()
