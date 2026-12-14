# DTS 202 - Data Engineering Lab Assessment

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from ucimlrepo import fetch_ucirepo

# Load the Student Performance Dataset
student_data = fetch_ucirepo(id=320)

# Extract features and target
X = student_data.data.features
y = student_data.data.targets

# Combine into one DataFrame
df = pd.concat([X, y], axis=1)

print("DATASET LOADED SUCCESSFULLY!")
print("\nFirst five records:")
print(df.head())

print("\nDataset dimensions:")
print(df.shape)

print("\nColumn names and data types:")
print(df.info())

# =====================================
# STEP 2: EXPLORATORY DATA ANALYSIS
# =====================================

print("\n========== DATA EXPLORATION ==========")

# Dataset dimensions
print("\nDataset Shape:")
print(df.shape)

# Column names
print("\nDataset Columns:")
print(df.columns.tolist())

# Missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Duplicate records
print("\nDuplicate Records:")
print(df.duplicated().sum())

# Numerical descriptive statistics
print("\nDescriptive Statistics:")
print(df.describe())

# Create Pass/Fail target
# Assumption: A final grade of 10 or above (out of 20) is a pass.
df["Pass_Fail"] = np.where(df["G3"] >= 10, "Pass", "Fail")

# Pass/Fail distribution
print("\nPass/Fail Distribution:")
print(df["Pass_Fail"].value_counts())

# Visualisation 1: Pass/Fail distribution
plt.figure(figsize=(6, 4))
sns.countplot(data=df, x="Pass_Fail")
plt.title("Student Pass/Fail Distribution")
plt.xlabel("Performance")
plt.ylabel("Number of Students")
plt.tight_layout()
plt.show()

# Visualisation 2: Study time and final grade
plt.figure(figsize=(7, 4))
sns.boxplot(data=df, x="studytime", y="G3")
plt.title("Study Time vs Final Grade")
plt.xlabel("Weekly Study Time")
plt.ylabel("Final Grade")
plt.tight_layout()
plt.show()

# Visualisation 3: Absences and final grade
plt.figure(figsize=(7, 4))
sns.scatterplot(data=df, x="absences", y="G3", hue="Pass_Fail")
plt.title("Absences vs Final Grade")
plt.xlabel("Number of Absences")
plt.ylabel("Final Grade")
plt.tight_layout()
plt.show()

print("\nDATA EXPLORATION COMPLETED!")

# =====================================
# STEP 3: DATA CLEANING
# =====================================

print("\n========== DATA CLEANING ==========")

# Remove duplicate records
df = df.drop_duplicates()

# Fill missing numerical values with median
numerical_columns = df.select_dtypes(include=np.number).columns

for column in numerical_columns:
    df[column] = df[column].fillna(df[column].median())

# Fill missing categorical values with mode
categorical_columns = df.select_dtypes(include="object").columns

for column in categorical_columns:
    if df[column].isnull().any():
        df[column] = df[column].fillna(df[column].mode()[0])

# Handle outliers in absences using IQR
Q1 = df["absences"].quantile(0.25)
Q3 = df["absences"].quantile(0.75)
IQR = Q3 - Q1

lower_limit = Q1 - 1.5 * IQR
upper_limit = Q3 + 1.5 * IQR

df["absences"] = df["absences"].clip(lower_limit, upper_limit)

# Ensure grades remain within the valid 0–20 range
for column in ["G1", "G2", "G3"]:
    df[column] = df[column].clip(0, 20)

print("\nRemaining missing values:")
print(df.isnull().sum().sum())

print("\nRemaining duplicate records:")
print(df.duplicated().sum())

print("\nDATA CLEANING COMPLETED!")

# =====================================
# STEP 4: FEATURE ENGINEERING
# =====================================

# Grade Category
df["Grade_Category"] = pd.cut(
    df["G3"],
    bins=[-1, 9, 14, 20],
    labels=["Low", "Medium", "High"]
)

# Attendance Status
df["Attendance_Status"] = np.where(
    df["absences"] <= 10,
    "Regular",
    "Irregular"
)

# Study Load
df["Study_Load"] = df["studytime"] / (df["failures"] + 1)

# Display engineered features
print("\n========== FEATURE ENGINEERING ==========")

print(df[[
    "G3",
    "Grade_Category",
    "absences",
    "Attendance_Status",
    "studytime",
    "failures",
    "Study_Load"
]].head(10))

print("\nGrade Category Distribution:")
print(df["Grade_Category"].value_counts())

print("\nAttendance Status Distribution:")
print(df["Attendance_Status"].value_counts())

print("\nFEATURE ENGINEERING COMPLETED!")

# =====================================
# STEP 5: DATA TRANSFORMATION
# =====================================

from sklearn.preprocessing import LabelEncoder, StandardScaler

# Encode categorical columns
df_encoded = df.copy()

label_encoders = {}

for column in df_encoded.select_dtypes(include=["object", "category"]).columns:
    encoder = LabelEncoder()
    df_encoded[column] = encoder.fit_transform(df_encoded[column].astype(str))
    label_encoders[column] = encoder

# Scale numerical columns
scaler = StandardScaler()

numerical_columns = df_encoded.select_dtypes(include=np.number).columns

df_encoded[numerical_columns] = scaler.fit_transform(
    df_encoded[numerical_columns]
)

print("\n========== DATA TRANSFORMATION ==========")

print("\nTransformed Dataset:")
print(df_encoded.head())

print("\nAll columns are now numeric:")
print(df_encoded.dtypes)

print("\nDATA TRANSFORMATION COMPLETED!")

# =====================================
# STEP 6: PREPARE DATA FOR MODELLING
# =====================================

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Separate features and target
X = df.drop(columns=["G3", "Pass_Fail", "Grade_Category"])
y = df["Pass_Fail"]

# Identify numerical and categorical columns
numerical_features = X.select_dtypes(include=np.number).columns
categorical_features = X.select_dtypes(include="object").columns

# Create preprocessing steps
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numerical_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ]
)

# Split dataset into 70% training and 30% testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

print("\n========== DATA SPLITTING ==========")

print("Training records:", X_train.shape[0])
print("Testing records:", X_test.shape[0])

print("\nDATA PREPARATION COMPLETED!")

# =====================================
# STEP 7: MODEL TRAINING AND EVALUATION
# =====================================

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Define the models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42)
}

results = {}

print("\n========== MODEL EVALUATION ==========")

for name, model in models.items():

    # Create a pipeline
    pipeline = Pipeline([
        ("preprocessing", preprocessor),
        ("model", model)
    ])

    # Train the model
    pipeline.fit(X_train, y_train)

    # Make predictions
    predictions = pipeline.predict(X_test)

    # Calculate accuracy
    accuracy = accuracy_score(y_test, predictions)
    results[name] = accuracy

    print(f"\n{name}")
    print("Accuracy:", round(accuracy * 100, 2), "%")

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    print("\nClassification Report:")
    print(classification_report(y_test, predictions))

# Compare model performance
print("\n========== MODEL COMPARISON ==========")

for name, accuracy in results.items():
    print(f"{name}: {accuracy * 100:.2f}%")

best_model = max(results, key=results.get)

print("\nBest Performing Model:", best_model)
print("MODEL TRAINING AND EVALUATION COMPLETED!")

# =====================================
# STEP 8: MODEL COMPARISON VISUALISATION
# =====================================

plt.figure(figsize=(8, 5))

plt.bar(results.keys(), results.values())

plt.title("Comparison of Machine Learning Models")
plt.xlabel("Machine Learning Models")
plt.ylabel("Accuracy")
plt.ylim(0, 1)

plt.tight_layout()
plt.show()

print("\nMODEL COMPARISON VISUALISATION COMPLETED!")