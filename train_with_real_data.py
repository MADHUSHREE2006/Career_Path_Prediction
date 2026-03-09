"""
Train Hybrid Model with Real Student Data
Uses extracted data from Excel files
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from xgboost import XGBClassifier
from sklearn.neural_network import MLPClassifier
import joblib
import os
import json
import shap
import matplotlib.pyplot as plt
import seaborn as sns

# Create directories
os.makedirs('models_real', exist_ok=True)
os.makedirs('results_real', exist_ok=True)
os.makedirs('visualizations_real', exist_ok=True)

def engineer_features(df):
    """Create derived features for enhanced prediction"""
    df = df.copy()
    
    # Academic progression metrics
    df['avg_cgpa'] = df[['sem1_cgpa', 'sem2_cgpa', 'sem3_cgpa', 'sem4_cgpa', 'sem5_cgpa', 'sem6_cgpa']].mean(axis=1)
    df['cgpa_trend'] = df['sem6_cgpa'] - df['sem1_cgpa']
    df['cgpa_std'] = df[['sem1_cgpa', 'sem2_cgpa', 'sem3_cgpa', 'sem4_cgpa', 'sem5_cgpa', 'sem6_cgpa']].std(axis=1)
    
    # Experience composite scores
    df['total_experience'] = df['internships'] + df['research_papers'] + df['hackathons']
    df['academic_focus'] = df['research_papers'] * 2 + df['certifications']
    df['practical_focus'] = df['internships'] * 2 + df['projects'] + df['hackathons']
    
    # Skill balance
    df['skill_balance'] = abs(df['technical_skills'] - df['soft_skills'])
    df['overall_competency'] = (df['technical_skills'] + df['soft_skills'] + df['leadership']) / 3
    
    # Holistic score
    df['holistic_score'] = (
        df['avg_cgpa'] * 10 + 
        df['total_experience'] * 5 + 
        df['overall_competency'] * 3 + 
        df['aptitude_score'] * 0.5
    )
    
    return df

print("="*70)
print("TRAINING WITH REAL STUDENT DATA")
print("="*70)

# Load real data
print("\n[1/8] Loading real student data...")
if not os.path.exists('real_student_data.csv'):
    print("ERROR: real_student_data.csv not found!")
    print("Please run: python extract_real_data.py first")
    exit(1)

df = pd.read_csv('real_student_data.csv')
print(f"✓ Loaded {len(df)} student records")

# Engineer features
print("\n[2/8] Engineering features...")
df = engineer_features(df)

# Remove student_id column
if 'student_id' in df.columns:
    df = df.drop('student_id', axis=1)

print(f"✓ Total features: {len(df.columns) - 1}")

# Prepare features and target
feature_cols = [col for col in df.columns if col != 'career_path']
X = df[feature_cols]
y = df['career_path']

print(f"\nCareer Path Distribution:")
print(y.value_counts())

# Encode labels
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

print(f"\nTrain set: {len(X_train)} samples")
print(f"Test set: {len(X_test)} samples")

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\n[3/8] Training Random Forest model...")
rf_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=20,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)
rf_model.fit(X_train_scaled, y_train)
rf_score = rf_model.score(X_test_scaled, y_test)
print(f"✓ Random Forest Accuracy: {rf_score:.4f}")

print("\n[4/8] Training XGBoost model...")
xgb_model = XGBClassifier(
    n_estimators=200,
    max_depth=10,
    learning_rate=0.1,
    random_state=42,
    eval_metric='mlogloss'
)
xgb_model.fit(X_train_scaled, y_train)
xgb_score = xgb_model.score(X_test_scaled, y_test)
print(f"✓ XGBoost Accuracy: {xgb_score:.4f}")

print("\n[5/8] Training Neural Network model...")
nn_model = MLPClassifier(
    hidden_layer_sizes=(128, 64, 32),
    activation='relu',
    solver='adam',
    max_iter=200,
    random_state=42,
    early_stopping=True,
    validation_fraction=0.2
)
nn_model.fit(X_train_scaled, y_train)
nn_score = nn_model.score(X_test_scaled, y_test)
print(f"✓ Neural Network Accuracy: {nn_score:.4f}")

print("\n[6/8] Creating Hybrid Ensemble model...")
ensemble_model = VotingClassifier(
    estimators=[
        ('rf', rf_model),
        ('xgb', xgb_model)
    ],
    voting='soft',
    weights=[0.5, 0.5]
)
ensemble_model.fit(X_train_scaled, y_train)
ensemble_score = ensemble_model.score(X_test_scaled, y_test)
print(f"✓ Hybrid Ensemble Accuracy: {ensemble_score:.4f}")

# Cross-validation
print("\n[7/8] Performing cross-validation...")
cv = StratifiedKFold(n_splits=min(5, len(np.unique(y_train))), shuffle=True, random_state=42)
cv_scores = cross_val_score(ensemble_model, X_train_scaled, y_train, cv=cv, scoring='accuracy')
print(f"✓ CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

# Detailed evaluation
print("\n[8/8] Generating evaluation metrics...")
y_pred = ensemble_model.predict(X_test_scaled)
y_pred_proba = ensemble_model.predict_proba(X_test_scaled)

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=label_encoder.classes_))

print("\nConfusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(cm)

# Calculate metrics
results = {
    'model_comparison': {
        'Random Forest': float(rf_score),
        'XGBoost': float(xgb_score),
        'Neural Network': float(nn_score),
        'Hybrid Ensemble': float(ensemble_score)
    },
    'cross_validation': {
        'mean': float(cv_scores.mean()),
        'std': float(cv_scores.std()),
        'scores': cv_scores.tolist()
    },
    'test_accuracy': float(ensemble_score),
    'f1_score': float(f1_score(y_test, y_pred, average='weighted')),
    'dataset_info': {
        'total_samples': len(df),
        'train_samples': len(X_train),
        'test_samples': len(X_test),
        'num_features': len(feature_cols),
        'career_distribution': y.value_counts().to_dict()
    }
}

# Save results
with open('results_real/model_performance.json', 'w') as f:
    json.dump(results, f, indent=4)

# SHAP analysis
print("\n[BONUS] Generating SHAP explanations...")
try:
    explainer = shap.TreeExplainer(rf_model)
    shap_values = explainer.shap_values(X_test_scaled[:min(100, len(X_test_scaled))])
    
    plt.figure(figsize=(12, 8))
    shap.summary_plot(shap_values, X_test.iloc[:min(100, len(X_test))], 
                     feature_names=feature_cols, show=False, 
                     class_names=label_encoder.classes_)
    plt.tight_layout()
    plt.savefig('visualizations_real/shap_summary.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ SHAP analysis completed")
except Exception as e:
    print(f"⚠️  SHAP analysis skipped: {str(e)}")

# Feature importance
print("\n[ANALYSIS] Feature Importance...")
feature_importance = pd.DataFrame({
    'feature': feature_cols,
    'rf_importance': rf_model.feature_importances_,
    'xgb_importance': xgb_model.feature_importances_
})
feature_importance['avg_importance'] = (feature_importance['rf_importance'] + 
                                       feature_importance['xgb_importance']) / 2
feature_importance = feature_importance.sort_values('avg_importance', ascending=False)

print("\nTop 10 Most Important Features:")
print(feature_importance.head(10).to_string(index=False))

feature_importance.to_csv('results_real/feature_importance.csv', index=False)

# Visualizations
fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# Model comparison
ax1 = axes[0, 0]
models = list(results['model_comparison'].keys())
scores = list(results['model_comparison'].values())
colors = ['#667eea', '#764ba2', '#f093fb', '#4facfe']
bars = ax1.bar(models, scores, color=colors, alpha=0.8)
ax1.set_ylabel('Accuracy', fontsize=12)
ax1.set_title('Model Performance Comparison (Real Data)', fontsize=14, fontweight='bold')
ax1.set_ylim(max(0.5, min(scores) - 0.1), 1.0)
for bar in bars:
    height = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2., height,
             f'{height:.4f}', ha='center', va='bottom', fontsize=10)
plt.setp(ax1.xaxis.get_majorticklabels(), rotation=15, ha='right')

# Confusion matrix
ax2 = axes[0, 1]
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax2,
            xticklabels=label_encoder.classes_,
            yticklabels=label_encoder.classes_)
ax2.set_ylabel('True Label', fontsize=12)
ax2.set_xlabel('Predicted Label', fontsize=12)
ax2.set_title('Confusion Matrix', fontsize=14, fontweight='bold')

# Feature importance
ax3 = axes[1, 0]
top_features = feature_importance.head(10)
y_pos = np.arange(len(top_features))
ax3.barh(y_pos, top_features['avg_importance'], alpha=0.8, color='#667eea')
ax3.set_yticks(y_pos)
ax3.set_yticklabels(top_features['feature'])
ax3.set_xlabel('Importance', fontsize=12)
ax3.set_title('Top 10 Feature Importance', fontsize=14, fontweight='bold')
ax3.invert_yaxis()

# Career distribution
ax4 = axes[1, 1]
career_counts = y.value_counts()
colors_pie = ['#667eea', '#764ba2', '#f093fb']
ax4.pie(career_counts.values, labels=career_counts.index, autopct='%1.1f%%',
        colors=colors_pie, startangle=90)
ax4.set_title('Career Path Distribution', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig('visualizations_real/comprehensive_analysis.png', dpi=300, bbox_inches='tight')
plt.close()

# Save models
print("\n[SAVING] Saving models and artifacts...")
joblib.dump(ensemble_model, 'models_real/hybrid_ensemble_model.pkl')
joblib.dump(rf_model, 'models_real/random_forest_model.pkl')
joblib.dump(xgb_model, 'models_real/xgboost_model.pkl')
joblib.dump(nn_model, 'models_real/neural_network_model.pkl')
joblib.dump(scaler, 'models_real/scaler.pkl')
joblib.dump(label_encoder, 'models_real/label_encoder.pkl')
joblib.dump(feature_cols, 'models_real/feature_columns.pkl')

print("\n" + "="*70)
print("TRAINING COMPLETE WITH REAL DATA!")
print("="*70)
print(f"\n✓ Hybrid Ensemble Accuracy: {ensemble_score:.4f}")
print(f"✓ Cross-Validation Score: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
print(f"✓ F1-Score (Weighted): {results['f1_score']:.4f}")
print(f"\n✓ Models saved in 'models_real/' directory")
print(f"✓ Results saved in 'results_real/' directory")
print(f"✓ Visualizations saved in 'visualizations_real/' directory")
print("\nDataset Information:")
print(f"  • Total Students: {len(df)}")
print(f"  • Features Used: {len(feature_cols)}")
print(f"  • Real CGPA Data: Yes")
print(f"  • Career Paths: {len(label_encoder.classes_)}")
print("="*70)
