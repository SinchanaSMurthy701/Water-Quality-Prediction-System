# data_preprocessing.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split

# 1. Load the Data
df = pd.read_csv('water_quality_data.csv') # Assuming the file is named this
print("="*50)
print("1. DATA LOADING")
print("="*50)
print("Original Data Shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())
print("\nColumn Names:")
print(df.columns.tolist())
print("\nData Types:")
print(df.dtypes)

# 2. Initial Exploration & Missing Values Analysis
print("\n" + "="*50)
print("2. MISSING VALUE ANALYSIS")
print("="*50)
print("Null values per column:")
print(df.isnull().sum())
print(f"\nTotal Null Values: {df.isnull().sum().sum()}")

# 3. Handle Missing Values
print("\n" + "="*50)
print("3. HANDLING MISSING VALUES")
print("="*50)

# Strategy: Fill missing values with the median of each column.
# The median is robust to outliers, which are common in environmental data.
fill_dict = {
    'ph': df['ph'].median(),
    'Sulfate': df['Sulfate'].median(),
    'Trihalomethanes': df['Trihalomethanes'].median()
}
# Note: Ensure the column name is 'Sulfate' and not 'sulphate'. Adjust if needed.
# If your column is named 'sulphate', use 'sulphate': df['sulphate'].median()

df_filled = df.fillna(value=fill_dict)
print("Missing values after imputation:", df_filled.isnull().sum().sum())

# 4. Exploratory Data Analysis (EDA)
print("\n" + "="*50)
print("4. EXPLORATORY DATA ANALYSIS (EDA)")
print("="*50)

# 4a. Check the balance of the target variable 'potability'
plt.figure(figsize=(8, 5))
df_filled['Potability'].value_counts().plot(kind='bar', color=['skyblue', 'salmon'])
plt.title('Distribution of Target Variable (Potability)')
plt.xlabel('Potability (0: Not Potable, 1: Potable)')
plt.ylabel('Count')
plt.xticks(rotation=0)
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.savefig('target_distribution.png')
plt.close()

print("Target Variable Distribution:")
print(df_filled['Potability'].value_counts())
print(f"\nBaseline Accuracy (always predicting majority class): {df_filled['Potability'].value_counts().max() / len(df_filled) * 100:.2f}%")

# 4b. Plot distributions of all features
df_filled.hist(bins=30, figsize=(20, 15), edgecolor='black')
plt.suptitle('Distribution of All Features', fontsize=16)
plt.tight_layout(rect=[0, 0, 1, 0.96]) # Adjust layout to make room for suptitle
plt.savefig('feature_distributions.png')
plt.close()

# 4c. Check for outliers using boxplots
plt.figure(figsize=(20, 10))
df_filled.boxplot(rot=45)
plt.title('Boxplots of Features to Identify Outliers')
plt.tight_layout()
plt.savefig('outliers_boxplot.png')
plt.close()

# 4d. Correlation Matrix (Relationship between features and target)
plt.figure(figsize=(12, 8))
# Calculate correlation matrix
corr_matrix = df_filled.corr()
# Create a mask for the upper triangle to avoid redundancy
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
# Plot the heatmap
sns.heatmap(corr_matrix, mask=mask, annot=True, cmap='coolwarm', center=0, fmt='.2f', square=True, cbar_kws={"shrink": .8})
plt.title('Feature Correlation Matrix (Lower Triangle)')
plt.tight_layout()
plt.savefig('correlation_heatmap.png')
plt.close()

# 5. Prepare Data for Machine Learning
print("\n" + "="*50)
print("5. PREPARING DATA FOR MACHINE LEARNING")
print("="*50)

# Separate Features (X) and Target (y)
X = df_filled.drop('Potability', axis=1) # Get all columns except the target
y = df_filled['Potability'] # Get only the target column

print("Features (X) shape:", X.shape)
print("Target (y) shape:", y.shape)

# Perform Train-Test Split
# We use stratification (stratify=y) to ensure the class ratio is preserved in both train and test sets.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print(f"\nTraining set size: {X_train.shape[0]}")
print(f"Testing set size: {X_test.shape[0]}")
print("\nClass distribution in Training set:")
print(y_train.value_counts(normalize=True))
print("\nClass distribution in Testing set:")
print(y_test.value_counts(normalize=True))

# 6. Save the Processed Datasets
# This allows us to load them easily in the next step (model_training.py)
X_train.to_csv('X_train.csv', index=False)
X_test.to_csv('X_test.csv', index=False)
y_train.to_csv('y_train.csv', index=False)
y_test.to_csv('y_test.csv', index=False)

# Also save the fully processed dataframe for reference
df_filled.to_csv('processed_water_data.csv', index=False)

print("\n" + "="*50)
print("PREPROCESSING COMPLETE!")
print("="*50)
print("Saved Files:")
print("- X_train.csv: Training features")
print("- X_test.csv: Testing features")
print("- y_train.csv: Training target")
print("- y_test.csv: Testing target")
print("- processed_water_data.csv: Fully processed dataset")
print("\nVisualizations Saved:")
print("- target_distribution.png")
print("- feature_distributions.png")
print("- outliers_boxplot.png")
print("- correlation_heatmap.png")