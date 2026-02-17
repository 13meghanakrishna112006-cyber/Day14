import pandas as pd
# Sample dataset
data = {
    "Transmission": ["Automatic", "Manual", "Automatic", "Manual", "Automatic"],
    "Color": ["Red", "Blue", "Green", "Red", "Blue"]
}
df = pd.DataFrame(data)
print("Original Data:")
print(df)

# Label Encoding → Transmission (Binary)
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
df["Transmission_Encoded"] = le.fit_transform(df["Transmission"])
print("\nAfter Label Encoding:")
print(df)

# One-Hot Encoding → Color (Nominal)
df = pd.get_dummies(df, columns=["Color"], drop_first=True)
print("\nAfter One-Hot Encoding:")
print(df)