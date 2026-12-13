import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from linearmodels import PanelOLS, RandomEffects, IV2SLS
from linearmodels.panel import compare
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
import random
from scipy import stats
import itertools


# Assuming df is your panel dataset with MultiIndex (platform, region, time)
# If not already formatted as panel data, you'll need to set this up:
# df = df.set_index(['Platform_ID', 'Region', 'Time'])

def load_and_prepare_data(file_path='sample_platform_data.csv'):
    """
    Load and prepare the dataset for analysis
    """
    # Load data
    df = pd.read_csv(file_path)

    # Convert date columns to datetime if needed
    if 'Date' in df.columns:
        df['Date'] = pd.to_datetime(df['Date'])

    # Create panel data MultiIndex
    df = df.set_index(['Platform_ID', 'Region', 'Time'])

    # Create lagged variables if not already present
    if 'IB_lag1' not in df.columns:
        df['IB_lag1'] = df.groupby(level=['Platform_ID', 'Region'])['Installed_Base'].shift(1)

    # Create interaction terms
    df['PSI_x_IB'] = df['Platform_Sociability_Index'] * df['IB_lag1']

    return df


def run_baseline_model(df):
    """
    Run the baseline panel regression model to use as reference
    """
    # Define exogenous variables
    exog_vars = ['IB_lag1', 'Platform_Sociability_Index',
                 'Platform_Price', 'Platform_Age_Months', 'Holiday_Season_Flag']

    # Set up model formula
    formula = 'Platform_Adoption_Rate ~ ' + ' + '.join(exog_vars)

    # Estimate model with entity and time fixed effects
    model = PanelOLS.from_formula(
        formula=formula,
        data=df,
        entity_effects=True,
        time_effects=True
    )

    # Fit model
    results = model.fit(cov_type='clustered', cluster_entity=True)

    return results


def run_iv_model(df):
    """
    Run the IV-2SLS model
    """
    # Define dependent variable
    dep_var = df['Platform_Adoption_Rate']

    # Define exogenous variables
    exog_vars = ['IB_lag1', 'Platform_Price', 'Platform_Age_Months', 'Holiday_Season_Flag']
    exog = sm.add_constant(df[exog_vars])

    # Define endogenous variable
    endog = df[['Platform_Sociability_Index']]

    # Define instruments (assuming you have these in your dataset)
    instruments = ['Component_Price_Index', 'SDK_Major_Update', 'PSI_lag2']

    # Check if instruments exist, otherwise use lagged PSI as instrument
    for inst in instruments:
        if inst not in df.columns:
            print(f"Warning: Instrument {inst} not found. Using alternative.")

    # Fall back to available instruments
    available_instruments = [i for i in instruments if i in df.columns]

    # If no predefined instruments are available, create a lagged PSI if not already present
    if not available_instruments:
        if 'PSI_lag1' not in df.columns:
            df['PSI_lag1'] = df.groupby(level=['Platform_ID', 'Region'])['Platform_Sociability_Index'].shift(1)
        available_instruments = ['PSI_lag1']

    # Run IV regression
    model = IV2SLS(
        dependent=dep_var,
        exog=exog,
        endog=endog,
        instruments=df[available_instruments]
    )

    # Fit model
    results = model.fit(cov_type='robust')

    return results, available_instruments


# FALSIFICATION TESTS

def placebo_treatment_test(df, n_iterations=100):
    """
    Conduct placebo tests by randomly assigning the treatment (PSI)
    to verify causal mechanisms
    """
    # Store original PSI values
    original_psi = df['Platform_Sociability_Index'].copy()

    # Storage for placebo coefficients
    placebo_coefficients = []
    placebo_pvalues = []

    # Run placebo iterations
    for i in range(n_iterations):
        # Create a random permutation of PSI while preserving panel structure
        df['Platform_Sociability_Index'] = df.groupby(level=['Platform_ID', 'Region'])[
            'Platform_Sociability_Index'].transform(
            lambda x: np.random.permutation(x)
        )

        # Run baseline model with placebo treatment
        placebo_results = run_baseline_model(df)

        # Store coefficient and p-value for PSI
        placebo_coef = placebo_results.params['Platform_Sociability_Index']
        placebo_pval = placebo_results.pvalues['Platform_Sociability_Index']

        placebo_coefficients.append(placebo_coef)
        placebo_pvalues.append(placebo_pval)

    # Restore original PSI values
    df['Platform_Sociability_Index'] = original_psi

    # Run original model for comparison
    original_results = run_baseline_model(df)
    original_coef = original_results.params['Platform_Sociability_Index']
    original_pval = original_results.pvalues['Platform_Sociability_Index']

    # Calculate what percentage of placebo effects are larger than the actual effect
    if original_coef > 0:
        pct_larger = np.mean(np.array(placebo_coefficients) >= original_coef) * 100
    else:
        pct_larger = np.mean(np.array(placebo_coefficients) <= original_coef) * 100

    # Plot distribution of placebo coefficients
    plt.figure(figsize=(12, 6))
    plt.hist(placebo_coefficients, bins=20, alpha=0.7, color='skyblue')
    plt.axvline(x=original_coef, color='red', linestyle='--', linewidth=2,
                label=f'Actual PSI Coefficient: {original_coef:.4f}')
    plt.title('Distribution of Placebo PSI Coefficients')
    plt.xlabel('Coefficient Value')
    plt.ylabel('Frequency')
    plt.legend()
    plt.text(0.7, 0.85, f'Percentage of placebo effects larger \nthan actual effect: {pct_larger:.2f}%',
             transform=plt.gca().transAxes, bbox=dict(facecolor='white', alpha=0.8))
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('output/placebo_test_distribution.png', dpi=300)
    plt.close()

    return {
        'original_coefficient': original_coef,
        'original_pvalue': original_pval,
        'placebo_coefficients': placebo_coefficients,
        'placebo_pvalues': placebo_pvalues,
        'pct_larger_than_actual': pct_larger
    }


def data_split_stability_test(df, split_vars=None):
    """
    Test model stability by running it on different splits of the data
    """
    if split_vars is None:
        split_vars = ['Generation', 'Region', 'Year']

    results_by_split = {}

    # Run baseline model for reference
    baseline_results = run_baseline_model(df)
    baseline_coef = baseline_results.params['Platform_Sociability_Index']

    # For each split variable
    for split_var in split_vars:
        if split_var not in df.columns and split_var not in df.index.names:
            print(f"Warning: Split variable {split_var} not found in data.")
            continue

        # Reset index if needed to access the split variable
        if split_var in df.index.names:
            temp_df = df.reset_index()
        else:
            temp_df = df.copy()

        # Get unique values of the split variable
        unique_values = temp_df[split_var].unique()

        # Store results for this split variable
        split_results = {}

        # Run model for each value of the split variable
        for value in unique_values:
            # Create subset of data
            if split_var in df.index.names:
                subset = df.xs(value, level=split_var, drop_level=False)
            else:
                subset = df[df[split_var] == value]

            # Skip if subset is too small
            if len(subset) < 30:  # Minimum sample size threshold
                print(f"Subset for {split_var}={value} too small (n={len(subset)}). Skipping.")
                continue

            try:
                # Run model on subset
                subset_results = run_baseline_model(subset)

                # Store coefficient and confidence interval
                coef = subset_results.params['Platform_Sociability_Index']
                ci_lower = coef - 1.96 * subset_results.std_errors['Platform_Sociability_Index']
                ci_upper = coef + 1.96 * subset_results.std_errors['Platform_Sociability_Index']
                pvalue = subset_results.pvalues['Platform_Sociability_Index']

                split_results[value] = {
                    'coefficient': coef,
                    'ci_lower': ci_lower,
                    'ci_upper': ci_upper,
                    'pvalue': pvalue,
                    'n_obs': subset_results.nobs
                }
            except Exception as e:
                print(f"Error running model for {split_var}={value}: {e}")

        results_by_split[split_var] = split_results

    # Visualize results for each split variable
    for split_var, results in results_by_split.items():
        if not results:
            continue

        # Extract data for plotting
        values = list(results.keys())
        coeffs = [results[val]['coefficient'] for val in values]
        ci_lower = [results[val]['ci_lower'] for val in values]
        ci_upper = [results[val]['ci_upper'] for val in values]
        pvalues = [results[val]['pvalue'] for val in values]
        n_obs = [results[val]['n_obs'] for val in values]

        # Convert values to strings for plotting
        values = [str(val) for val in values]

        # Create figure
        plt.figure(figsize=(10, 6))

        # Plot coefficients and confidence intervals
        plt.errorbar(values, coeffs, yerr=[np.array(coeffs) - np.array(ci_lower),
                                           np.array(ci_upper) - np.array(coeffs)],
                     fmt='o', capsize=5, ecolor='black', markersize=8,
                     markerfacecolor='blue', markeredgecolor='black')

        # Add horizontal line for baseline coefficient
        plt.axhline(y=baseline_coef, color='red', linestyle='--',
                    label=f'Full Sample: {baseline_coef:.4f}')

        # Add text labels with p-values and sample sizes
        for i, (val, coef, pval, n) in enumerate(zip(values, coeffs, pvalues, n_obs)):
            significance = ""
            if pval < 0.01:
                significance = "***"
            elif pval < 0.05:
                significance = "**"
            elif pval < 0.1:
                significance = "*"

            plt.text(i, coef + (0.1 if coef > 0 else -0.1),
                     f"p={pval:.3f}{significance}\nn={n}",
                     ha='center', va='bottom' if coef > 0 else 'top',
                     fontsize=8)

        # Formatting
        plt.title(f'PSI Coefficient Stability by {split_var}')
        plt.xlabel(split_var)
        plt.ylabel('PSI Coefficient')
        plt.grid(alpha=0.3)
        plt.legend()
        plt.xticks(rotation=45 if len(values) > 5 else 0)
        plt.tight_layout()
        plt.savefig(f'stability_test_{split_var}.png', dpi=300)
        plt.close()

    return results_by_split


# VISUALIZATION FUNCTIONS

def marginal_effects_plot(df):
    """
    Create marginal effects plots showing how sociability impact varies by installed base
    """
    # Run model with interaction term
    formula = ('Platform_Adoption_Rate ~ IB_lag1 + Platform_Sociability_Index + '
               'PSI_x_IB + Platform_Price + Platform_Age_Months + Holiday_Season_Flag')

    # Estimate model with entity and time fixed effects
    model = PanelOLS.from_formula(
        formula=formula,
        data=df,
        entity_effects=True,
        time_effects=True
    )

    # Fit model
    results = model.fit(cov_type='clustered', cluster_entity=True)

    # Get coefficients for marginal effect calculation
    beta_psi = results.params['Platform_Sociability_Index']
    beta_interaction = results.params['PSI_x_IB']

    # Get standard errors
    se_psi = results.std_errors['Platform_Sociability_Index']
    se_interaction = results.std_errors['PSI_x_IB']

    # Calculate range of installed base values for plotting
    ib_min = df['IB_lag1'].quantile(0.05)  # 5th percentile
    ib_max = df['IB_lag1'].quantile(0.95)  # 95th percentile
    ib_range = np.linspace(ib_min, ib_max, 100)

    # Calculate marginal effect and confidence intervals across IB range
    marginal_effects = []
    ci_lower = []
    ci_upper = []

    for ib in ib_range:
        # Marginal effect: beta_PSI + beta_interaction * IB
        effect = beta_psi + beta_interaction * ib

        # Standard error for the marginal effect (using delta method)
        # SE(effect) = sqrt(var(beta_PSI) + ib^2 * var(beta_interaction) + 2*ib*cov(beta_PSI, beta_interaction))
        # For simplicity, we'll assume zero covariance between coefficients
        se_effect = np.sqrt(se_psi ** 2 + (ib ** 2) * se_interaction ** 2)

        # 95% confidence intervals
        ci_l = effect - 1.96 * se_effect
        ci_u = effect + 1.96 * se_effect

        marginal_effects.append(effect)
        ci_lower.append(ci_l)
        ci_upper.append(ci_u)

    # Create figure
    plt.figure(figsize=(12, 6))

    # Plot marginal effect and confidence intervals
    plt.plot(ib_range, marginal_effects, 'b-', linewidth=2, label='Marginal Effect of PSI')
    plt.fill_between(ib_range, ci_lower, ci_upper, alpha=0.3, color='blue',
                     label='95% Confidence Interval')

    # Add horizontal line at y=0 to show significance
    plt.axhline(y=0, color='red', linestyle='--', alpha=0.7)

    # Add vertical lines at percentiles with labels
    percentiles = [0.1, 0.25, 0.5, 0.75, 0.9]
    for p in percentiles:
        p_value = df['IB_lag1'].quantile(p)
        plt.axvline(x=p_value, color='gray', linestyle=':', alpha=0.5)
        plt.text(p_value, max(marginal_effects) * 0.9, f'{int(p * 100)}th\npercentile',
                 ha='center', va='center', bbox=dict(facecolor='white', alpha=0.7))

    # Add annotations for significant/insignificant regions
    significant_regions = []
    current_sig = ci_lower[0] > 0 or ci_upper[0] < 0
    start_idx = 0

    for i in range(1, len(ib_range)):
        is_sig = ci_lower[i] > 0 or ci_upper[i] < 0
        if is_sig != current_sig:
            significant_regions.append((start_idx, i - 1, current_sig))
            start_idx = i
            current_sig = is_sig

    significant_regions.append((start_idx, len(ib_range) - 1, current_sig))

    for start, end, is_sig in significant_regions:
        if end - start > 5:  # Only annotate if region is large enough
            mid = (start + end) // 2
            x_pos = ib_range[mid]
            y_pos = marginal_effects[mid]
            offset = (max(marginal_effects) - min(marginal_effects)) * 0.1

            if is_sig:
                if y_pos > 0:
                    plt.text(x_pos, y_pos + offset, 'Significant\nPositive Effect',
                             ha='center', color='green', fontweight='bold',
                             bbox=dict(facecolor='white', alpha=0.7))
                else:
                    plt.text(x_pos, y_pos - offset, 'Significant\nNegative Effect',
                             ha='center', color='red', fontweight='bold',
                             bbox=dict(facecolor='white', alpha=0.7))
            else:
                plt.text(x_pos, offset if y_pos < 0 else -offset, 'Not\nSignificant',
                         ha='center', color='gray', fontweight='bold',
                         bbox=dict(facecolor='white', alpha=0.7))

    # Formatting
    plt.title('Marginal Effect of Platform Sociability Index on Adoption Rate\nConditional on Installed Base Size',
              fontsize=14)
    plt.xlabel('Installed Base (Lagged)', fontsize=12)
    plt.ylabel('Effect on Platform Adoption Rate', fontsize=12)
    plt.grid(alpha=0.3)
    plt.legend(loc='best')
    plt.tight_layout()

    # Add model statistics as text
    model_stats = (f"Model Statistics:\n"
                   f"R² = {results.rsquared:.3f}\n"
                   f"PSI coefficient = {beta_psi:.4f} (p={results.pvalues['Platform_Sociability_Index']:.3f})\n"
                   f"Interaction coefficient = {beta_interaction:.4f} (p={results.pvalues['PSI_x_IB']:.3f})")

    plt.figtext(0.02, 0.02, model_stats, fontsize=9,
                bbox=dict(facecolor='white', alpha=0.8))

    plt.savefig('output/marginal_effects_plot.png', dpi=300)
    plt.close()

    return {
        'installed_base_range': ib_range,
        'marginal_effects': marginal_effects,
        'ci_lower': ci_lower,
        'ci_upper': ci_upper,
        'model_results': results
    }


def platform_competition_heatmap(df):
    """
    Generate heatmaps of platform competition over time
    """
    # Check if we have necessary data
    required_vars = ['Platform_Name', 'Region', 'Time', 'Platform_Adoption_Rate', 'Market_Share']

    # If Market_Share isn't available, try to compute it
    if 'Market_Share' not in df.columns:
        if 'Platform_Adoption_Rate' in df.columns and 'Total_Market_Size' in df.columns:
            # Reset index to access all columns
            temp_df = df.reset_index()
            temp_df['Market_Share'] = temp_df['Platform_Adoption_Rate'] / temp_df['Total_Market_Size'] * 100
            # Set index back
            df = temp_df.set_index(['Platform_ID', 'Region', 'Time'])
        else:
            print("Warning: Market_Share not available and cannot be computed. Using Platform_Adoption_Rate instead.")
            df['Market_Share'] = df['Platform_Adoption_Rate']

    # Prepare data for heatmap
    # Reset index to access all columns
    plot_df = df.reset_index()

    # Ensure we have platform names
    if 'Platform_Name' not in plot_df.columns:
        plot_df['Platform_Name'] = plot_df['Platform_ID']

    # Get time periods as strings for better labeling
    if isinstance(plot_df['Time'].iloc[0], pd.Timestamp):
        plot_df['Time_Label'] = plot_df['Time'].dt.strftime('%Y-%m')
    else:
        plot_df['Time_Label'] = plot_df['Time'].astype(str)

    # Create heatmaps for each region
    regions = plot_df['Region'].unique()

    for region in regions:
        region_df = plot_df[plot_df['Region'] == region]

        # Pivot data for heatmap
        heatmap_data = region_df.pivot_table(
            values='Market_Share',
            index='Platform_Name',
            columns='Time_Label',
            aggfunc='mean'
        )

        # Fill NaN values with zeros
        heatmap_data = heatmap_data.fillna(0)

        # Sort platforms by generation if available
        if 'Generation' in region_df.columns:
            # Get average generation for each platform
            platform_gen = region_df.groupby('Platform_Name')['Generation'].first()
            # Sort platforms by generation
            sorted_platforms = platform_gen.sort_values().index
            heatmap_data = heatmap_data.reindex(sorted_platforms)

        # Create figure
        plt.figure(figsize=(16, 8))

        # Create heatmap
        sns.heatmap(heatmap_data, annot=True, cmap='YlGnBu', fmt='.1f',
                    linewidths=0.5, cbar_kws={'label': 'Market Share (%)'})

        # Formatting
        plt.title(f'Platform Competition Heatmap - {region}', fontsize=16)
        plt.xlabel('Time', fontsize=12)
        plt.ylabel('Platform', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()

        plt.savefig(f'platform_competition_heatmap_{region}.png', dpi=300)
        plt.close()

    # Create a heatmap of sociability vs. adoption rate
    # First create bins for both variables
    plot_df['PSI_Bin'] = pd.qcut(plot_df['Platform_Sociability_Index'],
                                 q=5, labels=False, duplicates='drop')
    plot_df['IB_Bin'] = pd.qcut(plot_df['IB_lag1'],
                                q=5, labels=False, duplicates='drop')

    # Create pivot table with average adoption rate
    adoption_heatmap = plot_df.pivot_table(
        values='Platform_Adoption_Rate',
        index='PSI_Bin',
        columns='IB_Bin',
        aggfunc='mean'
    )

    # Create figure
    plt.figure(figsize=(10, 8))

    # Create heatmap
    sns.heatmap(adoption_heatmap, annot=True, cmap='viridis', fmt='.2f',
                linewidths=0.5, cbar_kws={'label': 'Average Adoption Rate'})

    # Get bin edges for labels
    psi_bins = pd.qcut(plot_df['Platform_Sociability_Index'],
                       q=5, duplicates='drop')
    ib_bins = pd.qcut(plot_df['IB_lag1'],
                      q=5, duplicates='drop')

    # Create bin labels
    psi_labels = [f"{b.left:.2f}-{b.right:.2f}" for b in psi_bins.cat.categories]
    ib_labels = [f"{b.left:.0f}-{b.right:.0f}" for b in ib_bins.cat.categories]

    # Apply labels
    plt.yticks(np.arange(len(psi_labels)) + 0.5, psi_labels)
    plt.xticks(np.arange(len(ib_labels)) + 0.5, ib_labels, rotation=45)

    # Formatting
    plt.title('Adoption Rate by Platform Sociability and Installed Base', fontsize=16)
    plt.xlabel('Installed Base (Binned)', fontsize=12)
    plt.ylabel('Platform Sociability Index (Binned)', fontsize=12)
    plt.tight_layout()

    plt.savefig('output/adoption_by_sociability_installedbase.png', dpi=300)
    plt.close()

    return {"regions_analyzed": regions}


def generate_generation_transition_plot(df):
    """
    Create a plot showing how platform sociability affects adoption during generation transitions
    """
    # Check if we have generation transition indicators
    required_vars = ['Next_Generation_Active', 'Previous_Generation_Active']
    missing_vars = [var for var in required_vars if var not in df.columns]

    if missing_vars:
        print(f"Warning: Missing variables for generation transition plot: {missing_vars}")
        # Try to create these variables if possible
        if 'Generation' in df.columns:
            # Reset index to work with the data
            temp_df = df.reset_index()

            # Create generation transition indicators
            temp_df['Next_Generation_Active'] = temp_df.groupby(['Time', 'Region']).apply(
                lambda x: x['Generation'] < x['Generation'].max()
            ).reset_index(level=[0, 1], drop=True)

            temp_df['Previous_Generation_Active'] = temp_df.groupby(['Time', 'Region']).apply(
                lambda x: x['Generation'] > x['Generation'].min()
            ).reset_index(level=[0, 1], drop=True)

            # Set index back
            df = temp_df.set_index(['Platform_ID', 'Region', 'Time'])
        else:
            print("Error: Cannot create generation transition indicators without Generation variable.")
            return None

    # Create categories for analysis
    df['Transition_Category'] = np.nan

    # Both generations active (transition period)
    mask_transition = (df['Next_Generation_Active'] == True) & (df['Previous_Generation_Active'] == True)
    df.loc[mask_transition, 'Transition_Category'] = 'Transition'

    # Only current generation active (stable period)
    mask_stable = (df['Next_Generation_Active'] == False) & (df['Previous_Generation_Active'] == False)
    df.loc[mask_stable, 'Transition_Category'] = 'Stable'

    # Early in lifecycle (previous gen still active, no next gen yet)
    mask_early = (df['Next_Generation_Active'] == False) & (df['Previous_Generation_Active'] == True)
    df.loc[mask_early, 'Transition_Category'] = 'Early'

    # Late in lifecycle (next gen already active, no previous gen)
    mask_late = (df['Next_Generation_Active'] == True) & (df['Previous_Generation_Active'] == False)
    df.loc[mask_late, 'Transition_Category'] = 'Late'

    # Run separate models for each transition category
    categories = df['Transition_Category'].dropna().unique()
    coefficients = []
    ci_lower = []
    ci_upper = []

    for category in categories:
        subset = df[df['Transition_Category'] == category]

        # Skip if subset is too small
        if len(subset) < 30:
            print(f"Skipping {category} category due to small sample size (n={len(subset)})")
            continue

        try:
            # Run model on subset
            subset_results = run_baseline_model(subset)

            # Extract PSI coefficient and confidence interval
            coef = subset_results.params['Platform_Sociability_Index']
            stderr = subset_results.std_errors['Platform_Sociability_Index']
            lower = coef - 1.96 * stderr
            upper = coef + 1.96 * stderr

            # Store results
            coefficients.append(coef)
            ci_lower.append(lower)
            ci_upper.append(upper)

            print(f"Category: {category}, PSI Coefficient: {coef:.4f}, 95% CI: [{lower:.4f}, {upper:.4f}]")
        except Exception as e:
            print(f"Error analyzing {category} category: {e}")
            # Add placeholder values
            coefficients.append(np.nan)
            ci_lower.append(np.nan)
            ci_upper.append(np.nan)

    # Create bar plot
    if len(categories) > 0 and not all(np.isnan(coefficients)):
        # Filter out categories with NaN coefficients
        valid_indices = ~np.isnan(coefficients)
        plot_categories = [cat for i, cat in enumerate(categories) if valid_indices[i]]
        plot_coefficients = [coef for i, coef in enumerate(coefficients) if valid_indices[i]]
        plot_ci_lower = [ci for i, ci in enumerate(ci_lower) if valid_indices[i]]
        plot_ci_upper = [ci for i, ci in enumerate(ci_upper) if valid_indices[i]]

        # Calculate error bar heights
        yerr_lower = [coef - lower for coef, lower in zip(plot_coefficients, plot_ci_lower)]
        yerr_upper = [upper - coef for coef, upper in zip(plot_coefficients, plot_ci_upper)]

        # Create figure
        plt.figure(figsize=(12, 6))

        # Create bar plot with error bars
        bars = plt.bar(plot_categories, plot_coefficients, alpha=0.7, color='skyblue')
        plt.errorbar(plot_categories, plot_coefficients,
                     yerr=[yerr_lower, yerr_upper],
                     fmt='none', ecolor='black', capsize=5)

        # Add a horizontal line at y=0
        plt.axhline(y=0, color='gray', linestyle='--', alpha=0.7)

        # Add value labels on top of bars
        for i, bar in enumerate(bars):
            height = bar.get_height()
            sign = '+' if height > 0 else ''
            plt.text(bar.get_x() + bar.get_width()/2.,
                    height + (0.01 if height > 0 else -0.03),
                    f'{sign}{plot_coefficients[i]:.3f}',
                    ha='center', va='bottom' if height > 0 else 'top',
                    fontweight='bold')

            # Add significance markers
            p_value = subset_results.pvalues['Platform_Sociability_Index']
            significance = ""
            if p_value < 0.01:
                significance = "***"
            elif p_value < 0.05:
                significance = "**"
            elif p_value < 0.1:
                significance = "*"

            if significance:
                plt.text(bar.get_x() + bar.get_width()/2.,
                        height + (0.03 if height > 0 else -0.05),
                        significance,
                        ha='center', va='bottom' if height > 0 else 'top',
                        fontsize=12)

        # Formatting
        plt.title('Effect of Platform Sociability on Adoption Rate\nAcross Platform Lifecycle Stages',
                fontsize=14)
        plt.xlabel('Platform Lifecycle Stage', fontsize=12)
        plt.ylabel('PSI Coefficient (Effect on Adoption Rate)', fontsize=12)
        plt.grid(alpha=0.3, axis='y')

        # Add annotation explaining lifecycle stages
        annotation = (
            "Lifecycle Stages:\n"
            "Early: Previous generation active, no next generation\n"
            "Stable: Only current generation active\n"
            "Transition: Both previous and next generations active\n"
            "Late: Next generation active, no previous generation"
        )
        plt.figtext(0.02, 0.02, annotation, fontsize=9,
                   bbox=dict(facecolor='white', alpha=0.8))

        # Add significance level legend
        significance_legend = (
            "Significance levels:\n"
            "*** p<0.01\n"
            "** p<0.05\n"
            "* p<0.1"
        )
        plt.figtext(0.85, 0.15, significance_legend, fontsize=9,
                   bbox=dict(facecolor='white', alpha=0.8))

        plt.tight_layout()
        plt.savefig('output/generation_transition_effects.png', dpi=300)
        plt.close()

        return {
            'categories': plot_categories,
            'coefficients': plot_coefficients,
            'ci_lower': plot_ci_lower,
            'ci_upper': plot_ci_upper
        }
    else:
        print("Error: Not enough valid data to create generation transition plot.")
        return None

def run_complete_analysis(data_file='sample_platform_data.csv'):
    """
    Run the complete suite of analyses and visualizations
    """
    # Load and prepare data
    df = load_and_prepare_data(data_file)

    # Run baseline model
    baseline_results = run_baseline_model(df)
    print("\n=== Baseline Model Results ===")
    print(baseline_results.summary)

    # Run IV model
    iv_results, instruments = run_iv_model(df)
    print("\n=== IV Model Results ===")
    print(iv_results.summary)
    print(f"Instruments used: {instruments}")

    # Run falsification tests
    print("\n=== Running Placebo Tests ===")
    placebo_results = placebo_treatment_test(df, n_iterations=50)

    # Run stability tests
    print("\n=== Running Stability Tests ===")
    stability_results = data_split_stability_test(df)

    # Generate visualizations
    print("\n=== Generating Marginal Effects Plot ===")
    marginal_effects = marginal_effects_plot(df)

    print("\n=== Generating Platform Competition Heatmap ===")
    competition_results = platform_competition_heatmap(df)

    print("\n=== Generating Generation Transition Plot ===")
    transition_results = generate_generation_transition_plot(df)

    print("\n=== Analysis Complete ===")
    return {
        'baseline_results': baseline_results,
        'iv_results': iv_results,
        'placebo_results': placebo_results,
        'stability_results': stability_results,
        'marginal_effects': marginal_effects,
        'competition_results': competition_results,
        'transition_results': transition_results
    }

# If script is run directly, execute the full analysis
if __name__ == "__main__":
    import argparse

    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Run platform sociability analysis')
    parser.add_argument('--data', type=str, default='sample_platform_data.csv',
                       help='Path to data file (CSV format)')
    args = parser.parse_args()

    # Run analysis
    results = run_complete_analysis(args.data)