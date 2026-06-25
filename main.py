import io
import os
import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

warnings.simplefilter(action="ignore", category=FutureWarning)
warnings.simplefilter(action="ignore", category=UserWarning)
warnings.simplefilter(action="ignore", category=DeprecationWarning)
warnings.simplefilter(action="ignore", category=SyntaxWarning)
warnings.simplefilter(action="ignore", category=RuntimeWarning)

# Set the style for the plots
plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams["figure.figsize"] = (10, 6)
plt.rcParams["axes.titlesize"] = 14
plt.rcParams["axes.labelsize"] = 12
plt.rcParams["xtick.labelsize"] = 11
plt.rcParams["ytick.labelsize"] = 11
plt.rcParams["legend.fontsize"] = 12
plt.rcParams["legend.title_fontsize"] = 12

# Set the display options
pd.set_option("display.max_colwidth", None)
pd.set_option("display.max_columns", None)

# Create the output directories
os.makedirs("output", exist_ok=True)
os.makedirs("output/EDA", exist_ok=True)
os.makedirs("output/models", exist_ok=True)

# Load the Dataset
df = pd.read_csv("data/dataset_original.csv", low_memory=False)

# Capture df.info() output
# buffer = io.StringIO()
# df.info(buf=buffer)
# info_str = buffer.getvalue()

# print("=== HEAD ===\n")
# print(df.head(5))
# print("\n")
# print("=== SHAPE ===\n")
# print(df.shape)
# print("\n")
# print("=== INFO ===\n")
# print(df.info())
# print("\n")
# print("=== DESCRIBE ===\n")
# print(df.describe(include="all"))
# print("\n")
# print("=== Null Values ===\n")
# print(df.isnull().sum())
# print("\n")
# print("=== Duplicated Values ===\n")
# print(df.duplicated().sum())

# with open("output/dataset_info.txt", "w") as f:
#     f.write("=== HEAD ===\n")
#     f.write(df.head(5).to_string())
#     f.write("\n\n")
#     f.write("=== SHAPE ===\n")
#     f.write(str(df.shape))
#     f.write("\n\n")
#     f.write("=== INFO ===\n")
#     f.write(info_str)
#     f.write("\n")
#     f.write("=== DESCRIBE ===\n")
#     f.write(df.describe(include="all").to_string())
#     f.write("\n\n")
#     f.write("=== Null Values ===\n")
#     f.write(df.isnull().sum().to_string())
#     f.write("\n\n")
#     f.write("=== Duplicated Values ===\n")
#     f.write(str(df.duplicated().sum()))

# Dropping the Duplicated Values
df.drop_duplicates(inplace=True)
print("=== Duplicated Values after dropping duplicates ===\n")
print(df.duplicated().sum())
print("=== SHAPE after dropping duplicates ===\n")
print(df.shape)
print("\n")
# print("=== INFO after dropping duplicates ===\n")
# print(df.info())

# Heatmap for null values
sns.heatmap(df.isnull(), cbar=False, cmap="Blues", yticklabels=False)
plt.title("Null Values Heatmap (1)")
plt.savefig("output/EDA/null_values_heatmap(1).png")

# Dropping Un-necessary columns
df.drop(columns=["date_created", "date_last_seen", "color_slug"], inplace=True)

numerical_columns = df.select_dtypes(include=[np.number]).columns
print("Numerical Columns:\n")
print(numerical_columns)
print("\n")

categorical_columns = df.select_dtypes(include=["object", "category"]).columns
print("\nCategorical Columns:\n")
print(categorical_columns)
print("\n")

# Drop the columns with more than 50% null values
# df.drop(columns=df.columns[df.isnull().sum() > len(df) * 0.5], inplace=True)

# Heatmap for null values
sns.heatmap(df.isnull(), cbar=False, cmap="Blues", yticklabels=False)
plt.title("Null Values Heatmap (2)")
plt.savefig("output/EDA/null_values_heatmap(2).png")

