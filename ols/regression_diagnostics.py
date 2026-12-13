import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import seaborn as sns
import numpy as np
import logging
import os
from datetime import datetime
from statsmodels.nonparametric.smoothers_lowess import lowess
from scipy import stats
from scipy import norm
import traceback

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Define dependent and independent variables
dependent_columns = ['Ln(Lifetime-To-Date)']
independent_columns = [
    'Ln_Lifetime_NumberOfGames', 'Ln_Lifetime_SingleHome', 'Ln_Lifetime_MultiHome',
    'Ln_Lifetime_Online', 'Ln_Lifetime_Offline', 'Ln_Lifetime_SingleTotal',
    'Ln_Lifetime_CoupleTotal', 'Ln_Lifetime_MultiTotal', 'Ln_Lifetime_NotSingleTotal',
    'Ln_Lifetime_SH.SP.OF', 'Ln_Lifetime_SH.SP.ON', 'Ln_Lifetime_SH.CP.OF',
    'Ln_Lifetime_SH.CP.ON', 'Ln_Lifetime_SH.MP.OF', 'Ln_Lifetime_SH.MP.ON',
    'Ln_Lifetime_SH.NSP.OF', 'Ln_Lifetime_SH.NSP.ON', 'Ln_Lifetime_MH.SP.OF',
    'Ln_Lifetime_MH.SP.ON', 'Ln_Lifetime_MH.CP.OF', 'Ln_Lifetime_MH.CP.ON',
    'Ln_Lifetime_MH.MP.OF', 'Ln_Lifetime_MH.MP.ON', 'Ln_Lifetime_MH.NSP.OF',
    'Ln_Lifetime_MH.NSP.ON'
]


def set_scientific_style():
    """Set matplotlib parameters for scientific plotting."""
    plt.style.use('seaborn-whitegrid')
    plt.rcParams.update({
        'figure.figsize': (20, 12),
        'axes.linewidth': 2,
        'axes.grid': True,
        'grid.linestyle': '--',
        'grid.alpha': 0.6,
        'font.size': 14,
        'axes.labelsize': 18,
        'axes.titlesize': 22,
        'xtick.labelsize': 14,
        'ytick.labelsize': 14,
        'legend.fontsize': 14,
        'legend.frameon': True,
        'legend.framealpha': 0.9,
        'figure.dpi': 400,
        'text.usetex': True  # Use LaTeX for more sophisticated font rendering
    })


def load_data(file_path):
    """Load and validate the data."""
    logger.info(f"Loading data from {file_path}")
    try:
        df = pd.read_excel(file_path)
        required_columns = dependent_columns + independent_columns + ['Age', 'Generation', 'Platform Name']
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            raise ValueError(f"Missing required columns: {missing_columns}")
        logger.info(f"Successfully loaded {len(df)} rows of data")
        return df
    except Exception as e:
        logger.error(f"Error loading data: {str(e)}")
        raise


def filter_by_age(df, start_age=None, end_age=None):
    """Filter data by age range with validation."""
    original_count = len(df)
    if start_age is not None:
        df = df[df['Age'] >= start_age]
    if end_age is not None:
        df = df[df['Age'] <= end_age]
    filtered_count = len(df)
    logger.info(f"Filtered {original_count - filtered_count} rows by age range: {start_age} to {end_age}")
    return df


def calculate_statistics(data, x, y):
    """Calculate comprehensive statistics for variables."""
    if len(data) < 2:
        return None

    try:
        stats_dict = {
            'correlation': stats.pearsonr(data[x], data[y])[0],
            'p_value': stats.pearsonr(data[x], data[y])[1],
            'mean_x': np.mean(data[x]),
            'mean_y': np.mean(data[y]),
            'std_x': np.std(data[x]),
            'std_y': np.std(data[y]),
            'n': len(data)
        }

        # Calculate regression statistics
        slope, intercept, r_value, p_value, std_err = stats.linregress(data[x], data[y])
        stats_dict.update({
            'slope': slope,
            'intercept': intercept,
            'r_squared': r_value ** 2,
            'std_error': std_err
        })

        return stats_dict
    except Exception as e:
        logger.warning(f"Error calculating statistics: {str(e)}")
        return None


def plot_enhanced_charts(df, dependent_columns, independent_columns, output_dir, start_age=None, end_age=None):
    """Create enhanced scientific charts with comprehensive statistical analysis."""
    logger.info("Starting to plot enhanced scientific charts...")

    # Set the scientific style
    set_scientific_style()

    # Filter by age
    df = filter_by_age(df, start_age, end_age)
    df['Generation'] = df['Generation'].fillna('Unknown')

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Use a colorblind-friendly palette with distinct colors
    colors = sns.color_palette("colorblind", n_colors=20)
    line_styles = ['-', '--', '-.', ':']

    with PdfPages(os.path.join(output_dir, f'enhanced_scientific_charts_{timestamp}.pdf')) as pdf:
        # 1. Generation Level Analysis
        logger.info("Creating Generation Level charts...")
        generations = df['Generation'].unique()

        for dep_var in dependent_columns:
            for ind_var in independent_columns:
                fig = plt.figure(figsize=(16, 12))
                gs = plt.GridSpec(2, 2, height_ratios=[3, 1])

                # Main plot
                ax_main = fig.add_subplot(gs[0, :])

                # Statistics subplot
                ax_stats = fig.add_subplot(gs[1, 0])
                ax_hist = fig.add_subplot(gs[1, 1])

                for gen, color, ls in zip(generations, colors, line_styles):
                    gen_data = df[df['Generation'] == gen]

                    if len(gen_data) > 1:
                        # Calculate statistics
                        stats_dict = calculate_statistics(gen_data, dep_var, ind_var)

                        # Create age bins and calculate statistics
                        gen_data['Age_Bin'] = pd.cut(gen_data['Age'], bins=20)
                        gen_stats = gen_data.groupby('Age_Bin').agg({
                            dep_var: ['mean', 'std', 'count'],
                            ind_var: ['mean', 'std']
                        }).reset_index()

                        # Calculate confidence intervals
                        ci_level = 0.95
                        z_score = stats.norm.ppf((1 + ci_level) / 2)

                        age_mid = gen_stats['Age_Bin'].apply(lambda x: x.mid)
                        y_mean = gen_stats[(dep_var, 'mean')]
                        y_std = gen_stats[(dep_var, 'std')]
                        y_count = gen_stats[(dep_var, 'count')]

                        ci_lower = y_mean - z_score * y_std / np.sqrt(y_count)
                        ci_upper = y_mean + z_score * y_std / np.sqrt(y_count)

                        # Plot main trend
                        lowess_result = lowess(y_mean, age_mid, frac=0.6)
                        ax_main.plot(lowess_result[:, 0], lowess_result[:, 1],
                                     label=f'{gen} (n={len(gen_data)})',
                                     color=color,
                                     linestyle=ls,
                                     linewidth=2)

                        # Add confidence intervals
                        ax_main.fill_between(age_mid,
                                             ci_lower,
                                             ci_upper,
                                             color=color,
                                             alpha=0.2)

                        # Add statistical annotations
                        if stats_dict:
                            stats_text = (
                                f'{gen}:\n'
                                f'R² = {stats_dict["r_squared"]:.3f}\n'
                                f'Corr = {stats_dict["correlation"]:.3f}\n'
                                f'p = {stats_dict["p_value"]:.2e}'
                            )
                            ax_stats.text(0.1, 0.1 + generations.tolist().index(gen) * 0.2,
                                          stats_text,
                                          transform=ax_stats.transAxes)

                        # Add histogram
                        ax_hist.hist(gen_data[dep_var],
                                     bins=20,
                                     alpha=0.5,
                                     color=color,
                                     label=gen)

                # Customize main plot
                ax_main.set_title(f'Relationship: {dep_var} vs {ind_var}\nby Generation with 95% CI',
                                  pad=20)
                ax_main.set_xlabel('Age (years)', labelpad=10)
                ax_main.set_ylabel(dep_var, labelpad=10)
                ax_main.grid(True, linestyle='--', alpha=0.7)

                # Customize stats plot
                ax_stats.set_title('Statistical Summary')
                ax_stats.axis('off')

                # Customize histogram
                ax_hist.set_title('Distribution')
                ax_hist.set_xlabel(dep_var)
                ax_hist.set_ylabel('Frequency')

                # Add legend
                legend = ax_main.legend(title='Generation',
                                        bbox_to_anchor=(1.05, 1),
                                        loc='upper left',
                                        frameon=True)
                legend.get_frame().set_facecolor('white')
                legend.get_frame().set_alpha(0.8)

                plt.tight_layout()
                pdf.savefig(fig, bbox_inches='tight')
                plt.close(fig)

        # 2. Platform Level Analysis
        logger.info("Creating Platform Level charts...")
        platforms = df['Platform Name'].unique()

        for dep_var in dependent_columns:
            for ind_var in independent_columns:
                fig = plt.figure(figsize=(16, 12))
                gs = plt.GridSpec(2, 2, height_ratios=[3, 1])

                # Main plot
                ax_main = fig.add_subplot(gs[0, :])

                # Statistics subplot
                ax_stats = fig.add_subplot(gs[1, 0])
                ax_hist = fig.add_subplot(gs[1, 1])

                for platform, color, ls in zip(platforms, colors, line_styles):
                    platform_data = df[df['Platform Name'] == platform]

                    if len(platform_data) > 1:
                        # Calculate statistics
                        stats_dict = calculate_statistics(platform_data, dep_var, ind_var)

                        # Create age bins and calculate statistics
                        platform_data['Age_Bin'] = pd.cut(platform_data['Age'], bins=20)
                        platform_stats = platform_data.groupby('Age_Bin').agg({
                            dep_var: ['mean', 'std', 'count'],
                            ind_var: ['mean', 'std']
                        }).reset_index()

                        # Calculate confidence intervals
                        ci_level = 0.95
                        z_score = stats.norm.ppf((1 + ci_level) / 2)

                        age_mid = platform_stats['Age_Bin'].apply(lambda x: x.mid)
                        y_mean = platform_stats[(dep_var, 'mean')]
                        y_std = platform_stats[(dep_var, 'std')]
                        y_count = platform_stats[(dep_var, 'count')]

                        ci_lower = y_mean - z_score * y_std / np.sqrt(y_count)
                        ci_upper = y_mean + z_score * y_std / np.sqrt(y_count)

                        # Plot main trend
                        lowess_result = lowess(y_mean, age_mid, frac=0.6)
                        ax_main.plot(lowess_result[:, 0], lowess_result[:, 1],
                                     label=f'{platform} (n={len(platform_data)})',
                                     color=color,
                                     linestyle=ls,
                                     linewidth=2)

                        # Add confidence intervals
                        ax_main.fill_between(age_mid,
                                             ci_lower,
                                             ci_upper,
                                             color=color,
                                             alpha=0.2)

                        # Add statistical annotations
                        if stats_dict:
                            stats_text = (
                                f'{platform}:\n'
                                f'R² = {stats_dict["r_squared"]:.3f}\n'
                                f'Corr = {stats_dict["correlation"]:.3f}\n'
                                f'p = {stats_dict["p_value"]:.2e}'
                            )
                            ax_stats.text(0.1, 0.1 + platforms.tolist().index(platform) * 0.2,
                                          stats_text,
                                          transform=ax_stats.transAxes)

                        # Add histogram
                        ax_hist.hist(platform_data[dep_var],
                                     bins=20,
                                     alpha=0.5,
                                     color=color,
                                     label=platform)

                # Customize main plot
                ax_main.set_title(f'Relationship: {dep_var} vs {ind_var}\nby Platform with 95% CI',
                                  pad=20)
                ax_main.set_xlabel('Age (years)', labelpad=10)
                ax_main.set_ylabel(dep_var, labelpad=10)
                ax_main.grid(True, linestyle='--', alpha=0.7)

                # Customize stats plot
                ax_stats.set_title('Statistical Summary')
                ax_stats.axis('off')

                # Customize histogram
                ax_hist.set_title('Distribution')
                ax_hist.set_xlabel(dep_var)
                ax_hist.set_ylabel('Frequency')

                # Add legend
                legend = ax_main.legend(title='Platform',
                                        bbox_to_anchor=(1.05, 1),
                                        loc='upper left',
                                        frameon=True)
                legend.get_frame().set_facecolor('white')
                legend.get_frame().set_alpha(0.8)

                plt.tight_layout()
                pdf.savefig(fig, bbox_inches='tight')
                plt.close(fig)

        # 3. Total Level Analysis
        logger.info("Creating Total Level charts...")
        for dep_var in dependent_columns:
            for ind_var in independent_columns:
                fig = plt.figure(figsize=(16, 12))
                gs = plt.GridSpec(2, 2, height_ratios=[3, 1])

                # Main plot
                ax_main = fig.add_subplot(gs[0, :])

                # Statistics subplot
                ax_stats = fig.add_subplot(gs[1, 0])
                ax_hist = fig.add_subplot(gs[1, 1])

                # Use total data
                if len(df) > 1:
                    # Calculate statistics
                    stats_dict = calculate_statistics(df, dep_var, ind_var)

                    # Create age bins and calculate statistics
                    df['Age_Bin'] = pd.cut(df['Age'], bins=20)
                    total_stats = df.groupby('Age_Bin').agg({
                        dep_var: ['mean', 'std', 'count'],
                        ind_var: ['mean', 'std']
                    }).reset_index()

                    # Calculate confidence intervals
                    ci_level = 0.95
                    z_score = stats.norm.ppf((1 + ci_level) / 2)

                    age_mid = total_stats['Age_Bin'].apply(lambda x: x.mid)
                    y_mean = total_stats[(dep_var, 'mean')]
                    y_std = total_stats[(dep_var, 'std')]
                    y_count = total_stats[(dep_var, 'count')]

                    ci_lower = y_mean - z_score * y_std / np.sqrt(y_count)
                    ci_upper = y_mean + z_score * y_std / np.sqrt(y_count)

                    # Plot main trend
                    lowess_result = lowess(y_mean, age_mid, frac=0.6)
                    ax_main.plot(lowess_result[:, 0], lowess_result[:, 1],
                                 label=f'Total (n={len(df)})',
                                 color='black',
                                 linestyle='-',
                                 linewidth=2)

                    # Add confidence intervals
                    ax_main.fill_between(age_mid,
                                         ci_lower,
                                         ci_upper,
                                         color='black',
                                         alpha=0.2)

                    # Add statistical annotations
                    if stats_dict:
                        stats_text = (
                            f'Total:\n'
                            f'R² = {stats_dict["r_squared"]:.3f}\n'
                            f'Corr = {stats_dict["correlation"]:.3f}\n'
                            f'p = {stats_dict["p_value"]:.2e}'
                        )
                        ax_stats.text(0.1, 0.5,
                                      stats_text,
                                      transform=ax_stats.transAxes)

                    # Add histogram
                    ax_hist.hist(df[dep_var],
                                 bins=20,
                                 alpha=0.5,
                                 color='black',
                                 label='Total')

                # Customize main plot
                ax_main.set_title(f'Relationship: {dep_var} vs {ind_var}\nTotal Data with 95% CI',
                                  pad=20)
                ax_main.set_xlabel('Age (years)', labelpad=10)
                ax_main.set_ylabel(dep_var, labelpad=10)
                ax_main.grid(True, linestyle='--', alpha=0.7)

                # Customize stats plot
                ax_stats.set_title('Statistical Summary')
                ax_stats.axis('off')

                # Customize histogram
                ax_hist.set_title('Distribution')
                ax_hist.set_xlabel(dep_var)
                ax_hist.set_ylabel('Frequency')

                # Add legend
                legend = ax_main.legend(title='Total',
                                        bbox_to_anchor=(1.05, 1),
                                        loc='upper left',
                                        frameon=True)
                legend.get_frame().set_facecolor('white')
                legend.get_frame().set_alpha(0.8)

                plt.tight_layout()
                pdf.savefig(fig, bbox_inches='tight')
                plt.close(fig)


def main():
    file_path = '/path/to/your/data.xlsx'
    output_dir = '/path/to/output/'
    os.makedirs(output_dir, exist_ok=True)

    start_age = 0
    end_age = 50

    try:
        # Load and process data
        df = load_data(file_path)

        # Create enhanced charts
        plot_enhanced_charts(df, dependent_columns, independent_columns, output_dir, start_age, end_age)

    except Exception as e:
        logger.error(f"An error occurred: {str(e)}")
        traceback.print_exc()


if __name__ == "__main__":
    main()
