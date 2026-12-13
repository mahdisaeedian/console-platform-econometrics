import pandas as pd

# Load the Excel file
file_path = "data/US.xlsx"
df = pd.read_excel(file_path)

# Convert 'date' column to datetime and extract yyyymm
df['MonthPeriod'] = pd.to_datetime(df['Date'], format='%m/%d/%Y').dt.strftime('%Y%m')

# Save to a new Excel file
output_path = "output/us2.xlsx"
df.to_excel(output_path, index=False)

print("Saved with 'MonthPeriod' column to:", output_path)
