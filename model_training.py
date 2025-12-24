"""
OBESITY LEVEL PREDICTION - MODEL TRAINING SCRIPT
================================================
Script ini untuk training 2 model:
1. Decision Tree Classifier
2. Random Forest Classifier

Dataset: Obesity Levels Dataset dari Kaggle
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pickle
import os
import warnings
warnings.filterwarnings('ignore')

print("="*70)
print("🚀 OBESITY LEVEL PREDICTION - MODEL TRAINING")
print("="*70)

# ========================================
# 1. LOAD DATASET
# ========================================
print("\n📂 Step 1: Loading Dataset...")
try:
    df = pd.read_csv('ObesityDataSet_raw_and_data_sinthetic.csv')
    print(f"✅ Dataset loaded successfully!")
    print(f"   - Total rows: {df.shape[0]:,}")
    print(f"   - Total columns: {df.shape[1]}")
except FileNotFoundError:
    print("❌ ERROR: Dataset tidak ditemukan!")
    print("   Pastikan file 'ObesityDataSet_raw_and_data_sinthetic.csv' ada di folder ini")
    exit()

# ========================================
# 2. EXPLORATORY DATA ANALYSIS
# ========================================
print("\n📊 Step 2: Dataset Overview")
print("\nColumn Names and Types:")
print(df.dtypes)

print("\n🎯 Target Variable Distribution:")
print(df['NObeyesdad'].value_counts().sort_index())

print("\n🔍 Missing Values Check:")
print(df.isnull().sum().sum(), "missing values found")

print("\n📈 Basic Statistics (Numeric Columns):")
print(df.describe())

# ========================================
# 3. DATA PREPROCESSING
# ========================================
print("\n🔧 Step 3: Data Preprocessing...")

# Identify categorical and numerical columns
categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()

print(f"\n   Categorical columns: {len(categorical_cols)}")
print(f"   Numerical columns: {len(numerical_cols)}")

# Initialize label encoders dictionary
label_encoders = {}

# Encode categorical features (except target)
print("\n   Encoding categorical features...")
for col in categorical_cols:
    if col != 'NObeyesdad':
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le
        print(f"   ✓ Encoded: {col}")

# Encode target variable separately
print("\n   Encoding target variable (NObeyesdad)...")
target_encoder = LabelEncoder()
df['NObeyesdad_encoded'] = target_encoder.fit_transform(df['NObeyesdad'])

print(f"\n   Target Classes: {list(target_encoder.classes_)}")

# ========================================
# 4. TRAIN-TEST SPLIT
# ========================================
print("\n📊 Step 4: Splitting Data...")

# Features and target
X = df.drop(['NObeyesdad', 'NObeyesdad_encoded'], axis=1)
y = df['NObeyesdad_encoded']

# Split with stratification to maintain class distribution
X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2, 
    random_state=42, 
    stratify=y
)

print(f"   Training set: {X_train.shape[0]} samples ({X_train.shape[0]/len(df)*100:.1f}%)")
print(f"   Testing set: {X_test.shape[0]} samples ({X_test.shape[0]/len(df)*100:.1f}%)")

# ========================================
# 5. CREATE MODELS FOLDER
# ========================================
print("\n📁 Step 5: Creating models folder...")
if not os.path.exists('models'):
    os.makedirs('models')
    print("   ✓ Folder 'models' created")
else:
    print("   ✓ Folder 'models' already exists")

# ========================================
# 6. TRAIN DECISION TREE MODEL
# ========================================
print("\n" + "="*70)
print("🌳 Step 6: Training DECISION TREE MODEL")
print("="*70)

dt_model = DecisionTreeClassifier(
    max_depth=15,
    min_samples_split=10,
    min_samples_leaf=5,
    random_state=42,
    criterion='gini'
)

print("\n   Training in progress...")
dt_model.fit(X_train, y_train)

# Predictions
dt_train_pred = dt_model.predict(X_train)
dt_test_pred = dt_model.predict(X_test)

# Accuracy
dt_train_acc = accuracy_score(y_train, dt_train_pred)
dt_test_acc = accuracy_score(y_test, dt_test_pred)

print(f"\n   ✅ Training completed!")
print(f"   📊 Training Accuracy: {dt_train_acc*100:.2f}%")
print(f"   📊 Testing Accuracy: {dt_test_acc*100:.2f}%")

# Cross-validation
print("\n   🔄 Running 5-Fold Cross-Validation...")
dt_cv_scores = cross_val_score(dt_model, X, y, cv=5, scoring='accuracy')
print(f"   📊 CV Accuracy: {dt_cv_scores.mean()*100:.2f}% (+/- {dt_cv_scores.std()*100:.2f}%)")

# Classification report
print("\n   📋 Classification Report:")
print(classification_report(y_test, dt_test_pred, 
                          target_names=target_encoder.classes_,
                          zero_division=0))

# Save model
with open('models/dt_model.pkl', 'wb') as f:
    pickle.dump(dt_model, f)
print("\n   💾 Model saved: models/dt_model.pkl")

# ========================================
# 7. TRAIN RANDOM FOREST MODEL
# ========================================
print("\n" + "="*70)
print("🌲 Step 7: Training RANDOM FOREST MODEL")
print("="*70)

rf_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=15,
    min_samples_split=10,
    min_samples_leaf=5,
    random_state=42,
    n_jobs=-1
)

print("\n   Training in progress...")
rf_model.fit(X_train, y_train)

# Predictions
rf_train_pred = rf_model.predict(X_train)
rf_test_pred = rf_model.predict(X_test)

# Accuracy
rf_train_acc = accuracy_score(y_train, rf_train_pred)
rf_test_acc = accuracy_score(y_test, rf_test_pred)

print(f"\n   ✅ Training completed!")
print(f"   📊 Training Accuracy: {rf_train_acc*100:.2f}%")
print(f"   📊 Testing Accuracy: {rf_test_acc*100:.2f}%")

# Cross-validation
print("\n   🔄 Running 5-Fold Cross-Validation...")
rf_cv_scores = cross_val_score(rf_model, X, y, cv=5, scoring='accuracy')
print(f"   📊 CV Accuracy: {rf_cv_scores.mean()*100:.2f}% (+/- {rf_cv_scores.std()*100:.2f}%)")

# Classification report
print("\n   📋 Classification Report:")
print(classification_report(y_test, rf_test_pred,
                          target_names=target_encoder.classes_,
                          zero_division=0))

# Save model
with open('models/rf_model.pkl', 'wb') as f:
    pickle.dump(rf_model, f)
print("\n   💾 Model saved: models/rf_model.pkl")

# ========================================
# 8. FEATURE IMPORTANCE
# ========================================
print("\n" + "="*70)
print("📈 Step 8: Analyzing Feature Importance")
print("="*70)

# Get feature importance from Random Forest
feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': rf_model.feature_importances_
}).sort_values('Importance', ascending=False)

print("\n   Top 10 Most Important Features:")
print(feature_importance.head(10).to_string(index=False))

# Save feature importance
feature_importance.to_csv('models/feature_importance.csv', index=False)
print("\n   💾 Feature importance saved: models/feature_importance.csv")

# ========================================
# 9. SAVE ENCODERS
# ========================================
print("\n" + "="*70)
print("💾 Step 9: Saving Encoders")
print("="*70)

# Save label encoders
with open('models/label_encoders.pkl', 'wb') as f:
    pickle.dump(label_encoders, f)
print("   ✓ Label encoders saved")

# Save target encoder
with open('models/target_encoder.pkl', 'wb') as f:
    pickle.dump(target_encoder, f)
print("   ✓ Target encoder saved")

# ========================================
# 10. MODEL COMPARISON
# ========================================
print("\n" + "="*70)
print("🏆 Step 10: MODEL COMPARISON")
print("="*70)

comparison_df = pd.DataFrame({
    'Model': ['Decision Tree', 'Random Forest'],
    'Training Accuracy': [f"{dt_train_acc*100:.2f}%", f"{rf_train_acc*100:.2f}%"],
    'Testing Accuracy': [f"{dt_test_acc*100:.2f}%", f"{rf_test_acc*100:.2f}%"],
    'CV Score': [f"{dt_cv_scores.mean()*100:.2f}%", f"{rf_cv_scores.mean()*100:.2f}%"]
})

print("\n")
print(comparison_df.to_string(index=False))

# Determine best model
if rf_test_acc > dt_test_acc:
    best_model = "Random Forest"
    best_acc = rf_test_acc
else:
    best_model = "Decision Tree"
    best_acc = dt_test_acc

print(f"\n✨ Best Model: {best_model} with {best_acc*100:.2f}% accuracy")

# ========================================
# 11. SUMMARY
# ========================================
print("\n" + "="*70)
print("✅ TRAINING COMPLETED SUCCESSFULLY!")
print("="*70)

print("\n📁 Files Generated:")
print("   ✓ models/dt_model.pkl (Decision Tree Model)")
print("   ✓ models/rf_model.pkl (Random Forest Model)")
print("   ✓ models/label_encoders.pkl (Feature Encoders)")
print("   ✓ models/target_encoder.pkl (Target Encoder)")
print("   ✓ models/feature_importance.csv (Feature Analysis)")

print("\n🚀 Next Step:")
print("   Run the web app: streamlit run app.py")

print("\n" + "="*70)