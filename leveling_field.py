import pandas as pd
# Sample dataset
data = {
    "Age": [22, 25, 30, 35, 40],
    "Salary": [25000, 40000, 60000, 80000, 120000]
}
df = pd.DataFrame(data)
print("Original Data:")
print(df)
# standardization
from sklearn.preprocessing import StandardScaler
scaler_standard = StandardScaler()
standardized_data = scaler_standard.fit_transform(df)
df_standardized = pd.DataFrame(standardized_data, columns=df.columns)
print("\nStandardized Data (Mean=0, Std=1):")
print(df_standardized)
# normalization
from sklearn.preprocessing import MinMaxScaler
scaler_minmax = MinMaxScaler()
normalized_data = scaler_minmax.fit_transform(df)
df_normalized = pd.DataFrame(normalized_data, columns=df.columns)
print("\nNormalized Data (0 to 1 range):")
print(df_normalized)