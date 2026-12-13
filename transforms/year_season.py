import pandas as pd

# Load the Excel file
file_path = "data/US.xlsx"
df = pd.read_excel(file_path)

# Convert 'Date' column to datetime
df['Date'] = pd.to_datetime(df['Date'], format='%m/%d/%Y')

# Create YearSeason: 1=Winter (Jan-Mar), 2=Spring (Apr-Jun), 3=Summer (Jul-Sep), 4=Fall (Oct-Dec)
df['YearSeason'] = df['Date'].dt.year.astype(str) + ((df['Date'].dt.month - 1) // 3 + 1).astype(str)

# Save to a new Excel file
output_path = "output/us2.xlsx"
df.to_excel(output_path, index=False)

print("Saved with 'YearSeason' column to:", output_path)
