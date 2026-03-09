from flask import Flask, render_template, request, jsonify, send_file
import pandas as pd
import numpy as np
import joblib
import os
import json
import shap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import io
import base64
from datetime import datetime
from fpdf import FPDF
app = Flask(__name__)

# Create directories for unique features
os.makedirs('student_history', exist_ok=True)
os.makedirs('reports', exist_ok=True)

# Career requirements database
CAREER_REQUIREMENTS = {
    'Placement': {
        'technical_skills': 8,
        'soft_skills': 7,
        'internships': 2,
        'projects': 3,
        'certifications': 3,
        'avg_cgpa': 7.5,
        'hackathons': 2
    },
    'Higher Studies': {
        'technical_skills': 7,
        'soft_skills': 6,
        'research_papers': 2,
        'avg_cgpa': 8.5,
        'certifications': 2,
        'projects': 2,
        'internships': 1
    },
    'Entrepreneurship': {
        'leadership': 8,
        'soft_skills': 8,
        'projects': 4,
        'hackathons': 3,
        'technical_skills': 7,
        'avg_cgpa': 7.0,
        'internships': 1
    }
}

# Load models and artifacts - try real data models first, then synthetic
MODEL_DIRS = ['models_real', 'models']

ensemble_model = None
scaler = None
label_encoder = None
feature_cols = None
rf_model = None

for model_dir in MODEL_DIRS:
    MODEL_PATH = f'{model_dir}/hybrid_ensemble_model.pkl'
    SCALER_PATH = f'{model_dir}/scaler.pkl'
    LABEL_ENCODER_PATH = f'{model_dir}/label_encoder.pkl'
    FEATURE_COLS_PATH = f'{model_dir}/feature_columns.pkl'
    RF_MODEL_PATH = f'{model_dir}/random_forest_model.pkl'
    
    if all(os.path.exists(p) for p in [MODEL_PATH, SCALER_PATH, LABEL_ENCODER_PATH, FEATURE_COLS_PATH]):
        print(f"Loading models from {model_dir}/")
        ensemble_model = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        label_encoder = joblib.load(LABEL_ENCODER_PATH)
        feature_cols = joblib.load(FEATURE_COLS_PATH)
        if os.path.exists(RF_MODEL_PATH):
            rf_model = joblib.load(RF_MODEL_PATH)
        print(f"✓ Models loaded successfully from {model_dir}/")
        break

if ensemble_model is None:
    print("ERROR: No trained models found!")
    print("Please run: python train_with_real_data.py")
    print("Or run: python hybrid_model.py")

def engineer_features_single(data):
    """Engineer features for a single prediction"""
    df = pd.DataFrame([data])
    
    # Academic progression metrics
    cgpa_cols = ['sem1_cgpa', 'sem2_cgpa', 'sem3_cgpa', 'sem4_cgpa', 'sem5_cgpa', 'sem6_cgpa']
    df['avg_cgpa'] = df[cgpa_cols].mean(axis=1)
    df['cgpa_trend'] = df['sem6_cgpa'] - df['sem1_cgpa']
    df['cgpa_std'] = df[cgpa_cols].std(axis=1)
    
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
    
    return df[feature_cols].values[0]

def calculate_confidence_metrics(probabilities):
    """Calculate uncertainty and confidence metrics"""
    max_prob = np.max(probabilities)
    entropy = -np.sum(probabilities * np.log(probabilities + 1e-10))
    max_entropy = -np.log(1.0 / len(probabilities))
    normalized_entropy = entropy / max_entropy
    
    return {
        'confidence': float(max_prob),
        'uncertainty': float(normalized_entropy),
        'confidence_level': 'High' if max_prob > 0.7 else 'Medium' if max_prob > 0.5 else 'Low'
    }

def generate_shap_explanation(features_scaled, feature_values):
    """Generate SHAP explanation for individual prediction"""
    if rf_model is None:
        # Return feature importance based on values if SHAP not available
        explanations = []
        for i in range(min(5, len(feature_cols))):
            explanations.append({
                'feature': feature_cols[i],
                'value': float(feature_values[i]),
                'impact': float(abs(feature_values[i]))
            })
        return explanations
    
    try:
        explainer = shap.TreeExplainer(rf_model)
        shap_values = explainer.shap_values(features_scaled.reshape(1, -1))
        
        # Get top 5 influential features
        if isinstance(shap_values, list):
            # Multi-class output - sum across classes
            shap_values_array = np.array(shap_values)
            shap_values_sum = np.abs(shap_values_array).sum(axis=0).flatten()
        else:
            shap_values_sum = np.abs(shap_values).flatten()
        
        top_indices = np.argsort(shap_values_sum)[-5:][::-1]
        
        explanations = []
        for idx in top_indices:
            explanations.append({
                'feature': feature_cols[int(idx)],
                'value': float(feature_values[int(idx)]),
                'impact': float(shap_values_sum[int(idx)])
            })
        
        return explanations
    except Exception as e:
        print(f"SHAP error: {e}")
        # Fallback to simple feature importance
        explanations = []
        for i in range(min(5, len(feature_cols))):
            explanations.append({
                'feature': feature_cols[i],
                'value': float(feature_values[i]),
                'impact': float(abs(feature_values[i]))
            })
        return explanations

@app.route('/')
def index():
    return render_template('professional_index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        
        # Get optional student ID for history tracking
        student_id = data.get('student_id', f"student_{datetime.now().strftime('%Y%m%d%H%M%S')}")
        
        # Extract base features
        base_features = {
            'sem1_cgpa': float(data['sem1_cgpa']),
            'sem2_cgpa': float(data['sem2_cgpa']),
            'sem3_cgpa': float(data['sem3_cgpa']),
            'sem4_cgpa': float(data['sem4_cgpa']),
            'sem5_cgpa': float(data['sem5_cgpa']),
            'sem6_cgpa': float(data['sem6_cgpa']),
            'internships': int(data['internships']),
            'research_papers': int(data['research_papers']),
            'hackathons': int(data['hackathons']),
            'certifications': int(data['certifications']),
            'projects': int(data['projects']),
            'technical_skills': int(data['technical_skills']),
            'soft_skills': int(data['soft_skills']),
            'leadership': int(data['leadership']),
            'extracurricular': int(data['extracurricular']),
            'aptitude_score': int(data['aptitude_score'])
        }
        
        # Engineer features
        features = engineer_features_single(base_features)
        
        # Scale features
        features_scaled = scaler.transform([features])
        
        # Predict
        prediction_encoded = ensemble_model.predict(features_scaled)[0]
        prediction = label_encoder.inverse_transform([prediction_encoded])[0]
        probabilities = ensemble_model.predict_proba(features_scaled)[0]
        
        # Create probability dict
        prob_dict = {label_encoder.classes_[i]: float(probabilities[i]) 
                     for i in range(len(label_encoder.classes_))}
        
        # Calculate confidence metrics
        confidence_metrics = calculate_confidence_metrics(probabilities)
        
        # Generate SHAP explanations
        explanations = generate_shap_explanation(features_scaled[0], features)
        
        # Generate recommendations
        recommendations = generate_advanced_recommendations(
            prediction, base_features, prob_dict, confidence_metrics
        )
        
        # Calculate derived metrics
        avg_cgpa = np.mean([base_features[f'sem{i}_cgpa'] for i in range(1, 7)])
        cgpa_trend = base_features['sem6_cgpa'] - base_features['sem1_cgpa']
        
        # UNIQUE FEATURES
        # 1. Skill Gap Analysis
        skill_gaps = analyze_skill_gaps(base_features, prediction)
        
        # 2. Career Roadmap
        roadmap = generate_career_roadmap(prediction, base_features)
        
        # 3. Peer Comparison
        peer_comparison = get_peer_comparison(base_features, prediction)
        
        result = {
            'prediction': prediction,
            'probabilities': prob_dict,
            'confidence_metrics': confidence_metrics,
            'recommendations': recommendations,
            'explanations': explanations,
            'derived_metrics': {
                'avg_cgpa': round(avg_cgpa, 2),
                'cgpa_trend': round(cgpa_trend, 2),
                'total_experience': base_features['internships'] + base_features['research_papers'] + base_features['hackathons']
            },
            # Unique features
            'skill_gaps': skill_gaps,
            'career_roadmap': roadmap,
            'peer_comparison': peer_comparison,
            'student_id': student_id
        }
        
        # Save to history
        prediction_count = save_prediction_history(student_id, base_features, result)
        result['prediction_count'] = prediction_count
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 400

def generate_advanced_recommendations(prediction, features, probabilities, confidence):
    """Generate advanced recommendations with confidence-aware guidance"""
    recommendations = []
    avg_cgpa = np.mean([features[f'sem{i}_cgpa'] for i in range(1, 7)])
    
    # Confidence-based recommendations
    if confidence['confidence_level'] == 'Low':
        recommendations.append("⚠️ Low prediction confidence detected. Consider developing skills in multiple areas to keep options open.")
    
    if prediction == 'Placement':
        recommendations.append("🎯 Focus on technical interview preparation (DSA, system design)")
        recommendations.append("📝 Build a strong resume highlighting projects and internships")
        
        if features['internships'] < 2:
            recommendations.append("💼 Complete at least 2 quality internships before final year")
        if features['technical_skills'] < 7:
            recommendations.append("💻 Strengthen technical skills through competitive programming")
        if features['projects'] < 3:
            recommendations.append("🚀 Work on 3-4 industry-relevant projects")
        
        # Check alternative paths
        if probabilities.get('Higher Studies', 0) > 0.3:
            recommendations.append("📚 Alternative: You also show potential for higher studies (consider GRE prep)")
            
    elif prediction == 'Higher Studies':
        recommendations.append("📖 Prepare for GRE/GATE exams (target: 320+/750+)")
        recommendations.append("🔬 Focus on research publications and academic projects")
        
        if features['research_papers'] < 1:
            recommendations.append("📄 Publish at least 1-2 research papers in reputed conferences")
        if avg_cgpa < 8.5:
            recommendations.append("📈 Aim for CGPA > 8.5 for top university admissions")
        if features['certifications'] < 3:
            recommendations.append("🎓 Complete relevant MOOCs and certifications")
        
        recommendations.append("✉️ Build relationships with professors for strong recommendation letters")
        
        if probabilities.get('Placement', 0) > 0.3:
            recommendations.append("💼 Backup: Keep placement preparation as backup option")
            
    elif prediction == 'Entrepreneurship':
        recommendations.append("💡 Develop business acumen and management skills")
        recommendations.append("🤝 Network with startup ecosystems and find mentors")
        
        if features['projects'] < 3:
            recommendations.append("🛠️ Work on innovative, market-ready projects")
        if features['leadership'] < 7:
            recommendations.append("👥 Take leadership roles in clubs and organize events")
        if features['hackathons'] < 3:
            recommendations.append("🏆 Participate in hackathons to validate ideas")
        
        recommendations.append("🏢 Consider startup incubation programs and pitch competitions")
        recommendations.append("💰 Learn about funding, business models, and market analysis")
        
        if probabilities.get('Placement', 0) > 0.25:
            recommendations.append("💼 Safety net: Gain industry experience through placement first")
    
    return recommendations

def analyze_skill_gaps(features, prediction):
    """Analyze skill gaps compared to career requirements"""
    requirements = CAREER_REQUIREMENTS[prediction]
    gaps = []
    strengths = []
    
    # Calculate average CGPA
    avg_cgpa = np.mean([features[f'sem{i}_cgpa'] for i in range(1, 7)])
    
    # Check each requirement
    for skill, required_value in requirements.items():
        if skill == 'avg_cgpa':
            current_value = avg_cgpa
        elif skill in features:
            current_value = features[skill]
        else:
            continue
        
        gap = required_value - current_value
        
        if gap > 0:
            gaps.append({
                'skill': skill.replace('_', ' ').title(),
                'current': round(current_value, 1),
                'required': required_value,
                'gap': round(gap, 1),
                'percentage': round((current_value / required_value) * 100, 1)
            })
        else:
            strengths.append({
                'skill': skill.replace('_', ' ').title(),
                'current': round(current_value, 1),
                'required': required_value,
                'excess': round(abs(gap), 1)
            })
    
    return {'gaps': gaps, 'strengths': strengths}

def generate_career_roadmap(prediction, features):
    """Generate a career roadmap with milestones"""
    avg_cgpa = np.mean([features[f'sem{i}_cgpa'] for i in range(1, 7)])
    
    roadmaps = {
        'Placement': [
            {'phase': 'Immediate (Next 3 months)', 'tasks': [
                'Complete 1 major project',
                'Start DSA practice (LeetCode/HackerRank)',
                'Update resume and LinkedIn profile',
                'Apply for internships'
            ]},
            {'phase': 'Short-term (3-6 months)', 'tasks': [
                'Complete internship',
                'Build 2-3 portfolio projects',
                'Practice system design',
                'Attend coding competitions'
            ]},
            {'phase': 'Final Year', 'tasks': [
                'Apply to target companies',
                'Prepare for technical interviews',
                'Network with alumni',
                'Attend placement drives'
            ]}
        ],
        'Higher Studies': [
            {'phase': 'Immediate (Next 3 months)', 'tasks': [
                'Research universities and programs',
                'Start GRE/GATE preparation',
                'Identify potential research areas',
                'Connect with professors'
            ]},
            {'phase': 'Short-term (3-6 months)', 'tasks': [
                'Take GRE/GATE exam',
                'Work on research paper',
                'Prepare SOP and LORs',
                'Apply for scholarships'
            ]},
            {'phase': 'Final Year', 'tasks': [
                'Submit university applications',
                'Prepare for interviews',
                'Complete thesis/project',
                'Secure funding/assistantship'
            ]}
        ],
        'Entrepreneurship': [
            {'phase': 'Immediate (Next 3 months)', 'tasks': [
                'Validate business idea',
                'Build MVP/prototype',
                'Join startup incubator',
                'Network with entrepreneurs'
            ]},
            {'phase': 'Short-term (3-6 months)', 'tasks': [
                'Participate in pitch competitions',
                'Build founding team',
                'Develop business plan',
                'Seek mentorship'
            ]},
            {'phase': 'Final Year', 'tasks': [
                'Launch beta product',
                'Acquire first customers',
                'Apply for funding',
                'Register company'
            ]}
        ]
    }
    
    return roadmaps.get(prediction, [])

def save_prediction_history(student_id, data, result):
    """Save prediction to student history"""
    history_file = f'student_history/{student_id}.json'
    
    record = {
        'timestamp': datetime.now().isoformat(),
        'input_data': data,
        'prediction': result['prediction'],
        'confidence': result['confidence_metrics'],
        'probabilities': result['probabilities']
    }
    
    # Load existing history
    if os.path.exists(history_file):
        with open(history_file, 'r') as f:
            history = json.load(f)
    else:
        history = []
    
    history.append(record)
    
    # Save updated history
    with open(history_file, 'w') as f:
        json.dump(history, f, indent=2)
    
    return len(history)

def get_peer_comparison(features, prediction):
    """Compare with similar students (anonymized)"""
    # Load historical data
    all_predictions = []
    
    if os.path.exists('student_history'):
        for filename in os.listdir('student_history'):
            if filename.endswith('.json'):
                with open(f'student_history/{filename}', 'r') as f:
                    history = json.load(f)
                    if history:
                        all_predictions.append(history[-1])  # Latest prediction
    
    if len(all_predictions) < 5:
        return None
    
    # Calculate statistics
    avg_cgpa = np.mean([features[f'sem{i}_cgpa'] for i in range(1, 7)])
    
    same_career = [p for p in all_predictions if p['prediction'] == prediction]
    
    if len(same_career) < 3:
        return None
    
    # Calculate peer averages
    peer_cgpas = []
    peer_internships = []
    peer_projects = []
    
    for p in same_career:
        data = p['input_data']
        peer_cgpa = np.mean([data[f'sem{i}_cgpa'] for i in range(1, 7)])
        peer_cgpas.append(peer_cgpa)
        peer_internships.append(data.get('internships', 0))
        peer_projects.append(data.get('projects', 0))
    
    return {
        'total_peers': len(same_career),
        'avg_cgpa': round(np.mean(peer_cgpas), 2),
        'avg_internships': round(np.mean(peer_internships), 1),
        'avg_projects': round(np.mean(peer_projects), 1),
        'your_cgpa': round(avg_cgpa, 2),
        'your_internships': features['internships'],
        'your_projects': features['projects'],
        'cgpa_percentile': round((sum(1 for x in peer_cgpas if x < avg_cgpa) / len(peer_cgpas)) * 100, 1)
    }

@app.route('/analytics')
def analytics():
    """Serve analytics dashboard"""
    return render_template('analytics.html')

@app.route('/api/model_performance')
def model_performance():
    """Return model performance metrics"""
    try:
        with open('results/model_performance.json', 'r') as f:
            data = json.load(f)
        return jsonify(data)
    except:
        return jsonify({'error': 'Performance data not available'}), 404

if __name__ == '__main__':
    app.run(debug=True, port=5001)
