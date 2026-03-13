import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

df = pd.read_csv('../Crop_Categories_EDA/Cereals_Data.csv')
print(f"Initial dataset shape: {df.shape}")

yield_cols = [col for col in df.columns if "YIELD" in col]
print(f"Found {len(yield_cols)} yield columns.")

scaler = StandardScaler()
yield_scaled = scaler.fit_transform(df[yield_cols])
yield_scaled_df = pd.DataFrame(yield_scaled, columns=yield_cols)

df["CPI"] = yield_scaled_df.mean(axis=1)

pca = PCA(n_components=1)
df["CPI_PCA"] = pca.fit_transform(yield_scaled_df)
print("SUCCESS")
