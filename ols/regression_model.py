import pandas as pd
import numpy as np
import statsmodels.api as sm
import statsmodels.formula.api as smf
import plotly.express as px
import plotly.io as pio

# Load dataset
df = pd.read_excel("data/LifeTime_PlatformLevel_Small_17Nov_classified.xlsx")

# Convert Date column to datetime
df['Date'] = pd.to_datetime(df['Date'])

# Log-transform dependent variables
df['Ln_Monthly_Sales'] = df['Monthly Sales'].apply(lambda x: np.log(x) if x > 0 else 0)
df['Ln_Total_Sales'] = df['Lifetime-To-Date'].apply(lambda x: np.log(x) if x > 0 else 0)


def run_adoption_regression(data):
    formula = "Ln_Monthly_Sales ~ N_AVE_SingleTotal + N_AVE_MultiTotal + N_AVE_CoupleTotal + \
               N_AVE_MultiHome + N_AVE_Online + N_AVE_InternetBased + \
               N_AVE_MultiHome * N_AVE_Online + N_AVE_SingleTotal * N_AVE_InternetBased + \
               Price + Age + NumberOfGames + C(`Platform Name`) + C(Region) + C(Year) + C(Month)"
    model = smf.ols(formula, data=data).fit(cov_type='cluster', cov_kwds={'groups': data['Platform Name']})
    print(model.summary())


run_adoption_regression(df)


def run_spillover_regression(data):
    formula = "Ln_Total_Sales ~ N_AVE_MultiHome * N_AVE_MultiHome + N_AVE_SingleTotal * N_AVE_SingleTotal + \
               SH.NSP.ON + MH.NSP.ON + Price + Age + NumberOfGames + C(`Platform Name`) + C(Year)"
    model = smf.ols(formula, data=data).fit()
    print(model.summary())


run_spillover_regression(df)


# Interactive Visualization
def create_interactive_visualizations(data):
    fig = px.line(data, x='Date', y='Ln_Monthly_Sales', color='Platform Name', title='Monthly Sales Trend')
    pio.write_html(fig, file='monthly_sales_trend.html', auto_open=True)

    fig2 = px.scatter(data, x='Ln_Total_Sales', y='N_AVE_MultiHome', color='Platform Name',
                      title='MultiHome vs Total Sales')
    pio.write_html(fig2, file='multihome_vs_sales.html', auto_open=True)


create_interactive_visualizations(df)