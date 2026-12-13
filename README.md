# Console platform econometrics

The analysis code for a study of home video game consoles: how the games on a platform (how many, how social they are, how many are on rival consoles too) relate to platform adoption over time.

It includes panel regressions with platform, region and time effects, quantile regressions, a sociability index built with PCA, network-effect estimates, lag selection for OLS models, placebo, stability and robustness checks, and the descriptive statistics and correlation tables behind them.

## What is in this repository

| Script | What it does | Reads | Writes |
|---|---|---|---|
| `descriptives/analysis_main.py` | Descriptive statistics, correlation matrices and heatmaps, overall and by region. | `data/merged_dataset.csv`, `data/your_dataset.csv` | `output/descriptive_statistics.csv`, `output/correlation_matrix.csv`, `output/correlation_heatmap_full.png` … |
| `descriptives/correlation.py` | Rolling correlations by console, as PNG and interactive HTML. | `data/merged_dataset.csv` | see script |
| `descriptives/descriptive_correlation.py` | Descriptive statistics and correlations by console and generation. | `data/merged_dataset_9_nonhandheld_3.csv` | see script |
| `descriptives/descriptive_stats.py` | Descriptive tables and distribution plots for the main variables. | `data/merged_dataset_9_nonhandheld.csv` | see script |
| `ols/ols_best_lag.py` | OLS with lagged predictors; picks the best lag for each variable and writes tables and plots. | `data/Ln_Final.xlsx`, `data/US.xlsx` | see script |
| `ols/ols_lag_lifetime.py` | Same lag models on lifetime measures. | `data/Ln_Final.xlsx`, `data/US.xlsx` | see script |
| `ols/regression_diagnostics.py` | Regression statistics and diagnostic figures by platform age. | see script | see script |
| `ols/regression_model.py` | Regressions on log outcomes with interactive Plotly charts. | `data/LifeTime_PlatformLevel_Small_17Nov_classified.xlsx` | see script |
| `ols/simple_regression.py` | OLS on a filtered sample (platforms, date range, generations) with plots. | `data/US.xlsx` | see script |
| `panel/01_preparation.py` | Loads the platform panel, checks it, imputes missing values and builds variables. | see script | `output/data_inspection.png` |
| `panel/02_econometric_models.py` | Main models: sociability index (PCA), panel regressions (linearmodels), quantile regressions, parallel-trends check, heterogeneity and robustness checks, each with figures. | `data/prepared_platform_sociability_data.csv` | `output/quantile_regression_coefficients.png`, `output/parallel_trends_check.png`, `output/robustness_alt_measures.png` … |
| `panel/03_falsification_and_figures.py` | Placebo and stability tests, marginal effects and competition heatmaps. Pass the data file with --data. | see script | `output/placebo_test_distribution.png`, `output/marginal_effects_plot.png`, `output/adoption_by_sociability_installedbase.png` … |
| `platform_dynamics/adoption.py` | Decay-adjusted installed base by region. | `data/EightPlatforms-Monthly-LifetimeSales.xlsx` | `output/Platform_Adoption_By_Region.xlsx` |
| `platform_dynamics/diffusion.py` | Platform adoption (diffusion) measures by region from monthly lifetime sales. | `data/EightPlatforms-Monthly-LifetimeSales.xlsx` | `output/Corrected_Platform_Adoption_Results.xlsx` |
| `platform_dynamics/network_effect.py` | Monthly and lifetime network-effect estimates per platform, and how they relate to multihoming. | `data/9_Platforms_2006_2025_Dated_2.csv`, `data/merged_dataset_9_nonhandheld_1.csv` | `output/platform_network_effects.csv`, `output/network_effect_vs_multihome.png` |
| `platform_dynamics/seasonality.py` | Adds seasonality variables to the panel (building the date from Year and Month if needed). | `data/merged_dataset_9_nonhandheld.xlsx` | `output/merged_dataset_9_nonhandheld_with_seasonality.xlsx` |
| `transforms/ln_plus_one.py` | ln(x + 1) of chosen columns. | `data/Ln_merged_dataset_8_nonhandheld_Complete.xlsx` | `output/Ln_transformed_selected_columns_with_id.xlsx` |
| `transforms/month_period.py` | Adds a yyyymm period column. | `data/US.xlsx` | `output/us2.xlsx` |
| `transforms/normal_check.py` | Skewness and normality check for every numeric column. | `data/merged_dataset_9_nonhandheld_3.csv` | `output/normalization_analysis_results.csv` |
| `transforms/normality_test.py` | Six OLS models on filtered data, exported as coefficient and p-value tables (Excel and LaTeX). | `data/US.xlsx` | see script |
| `transforms/year_season.py` | Adds a year-season column (1 = Jan to Mar, 4 = Oct to Dec). | `data/US.xlsx` | `output/us2.xlsx` |

`data/` is where you put input files and `output/` is where results go. Neither folder's contents are uploaded to GitHub.

## Requirements

- Python 3.10 or newer
- Install the packages: `pip install -r requirements.txt`

## Input data and where to get it

The input is the platform-by-month panel built by the `console-games-panel` repository (for example `data/US.xlsx` for the US market, or the merged panels for all regions). `samples/input_platform_month_US.csv` shows the columns: platform, date, generation, age, sales, games released, cumulative counts, quality and sociability measures, and their logs.

## How to run

```bash
python panel/01_preparation.py
python panel/02_econometric_models.py
python panel/03_falsification_and_figures.py --data data/your_prepared_panel.csv
python ols/ols_best_lag.py
python platform_dynamics/network_effect.py
```
Tables go to `output/` as Excel or CSV (some also as LaTeX), and figures as PNG or interactive HTML.

## Sample input and output

The `samples/` folder shows what the files look like:

- `samples/input_platform_month_US.csv`: first rows of the US platform-by-month panel
- `samples/output_heterogeneity_region.png`: effect by region, from the heterogeneity checks (real figure)
- `samples/output_network_effect_vs_multihome.png`: network effect against multihoming share (real figure)
- `samples/output_platform_network_effects.csv`: network-effect estimates per platform (real output)

## Licence

MIT. See `LICENSE`.
