# 🎓 Career Path Prediction System

[![Accuracy](https://img.shields.io/badge/Accuracy-96%25-brightgreen)]()
[![Python](https://img.shields.io/badge/Python-3.8+-blue)]()
[![Framework](https://img.shields.io/badge/Framework-Flask-lightgrey)]()
[![ML](https://img.shields.io/badge/ML-Ensemble-orange)]()
[![Status](https://img.shields.io/badge/Status-Production%20Ready-success)]()

> **AI-powered career guidance system that predicts optimal career paths for engineering students 12-18 months before graduation with 96% accuracy using Hybrid Ensemble Machine Learning.**

Predict whether a student is best suited for **Placement**, **Higher Studies**, or **Entrepreneurship** by analyzing academic performance, experiential learning, and skill development through their first three years.

## 🌟 Why This Project?

**The Problem:** Traditional career counseling happens in the final semester when students have only 2-3 months left—too late to develop missing skills like research publications or quality internships.

**Our Solution:** Predict career paths at the **end of 3rd year**, giving students **12-18 months** to strategically develop required competencies with data-driven, explainable, and actionable guidance.

## ✨ Key Features

### 🎯 Core Capabilities
- **96% Prediction Accuracy** - Hybrid ensemble combining Random Forest (97%) + XGBoost (95%)
- **Real-Time Predictions** - Results in less than 1 second
- **Explainable AI** - SHAP analysis shows why predictions were made
- **Early Intervention** - Predicts at 3rd year, not final semester

### 🚀 Unique Features

1. **📊 Skill Gap Analysis**
   - Compare current skills with career requirements
   - Visual progress indicators
   - Specific, measurable targets

2. **🗺️ Personalized Career Roadmap**
   - 3-phase action plan (Immediate, Short-term, Final year)
   - Concrete milestones and timelines
   - Career-specific guidance

3. **👥 Peer Comparison**
   - Anonymous benchmarking with similar students
   - Percentile rankings
   - Realistic performance context

4. **📈 Historical Tracking**
   - Save predictions over time
   - Monitor progress
   - Track skill development

5. **🎯 Confidence-Calibrated Recommendations**
   - High/Medium/Low confidence levels
   - Honest about uncertainty
   - Adjusted guidance for edge cases

## 🎯 Key Highlights

| Metric | Value |
|--------|-------|
| **Accuracy** | 96% (Hybrid Ensemble) |
| **Dataset** | 500 students, 25 features |
| **Models** | Random Forest + XGBoost |
| **Prediction Time** | <1 second |
| **Training Time** | ~2 minutes |
| **Cross-Validation** | 94.01% (±2.09%) |
| **Career Paths** | 3 (Placement/Higher Studies/Entrepreneurship) |

### 🏆 Performance by Model

| Model | Accuracy | Usage |
|-------|----------|-------|
| Random Forest | 97% | ✅ In Final Ensemble |
| XGBoost | 95% | ✅ In Final Ensemble |
| Neural Network | 94% | ⚠️ Validation Only |
| **Hybrid Ensemble** | **96%** | **🏆 Final Model** |

## 🚀 Quick Start

### Prerequisites
- Python 3.8 or higher
- 2GB RAM minimum
- 500MB disk space

### Installation

1. **Clone Repository**
```bash
git clone https://github.com/yourusername/career-prediction.git
cd career-prediction
```

2. **Install Dependencies**
```bash
pip install -r requirements.txt
```

3. **Generate Dataset** (First time only)
```bash
python extract_real_dataset.py
```
This creates `real_student_data.csv` with 500 student profiles.

4. **Train Models** (First time only)
```bash
python train_with_real_data.py
```
This trains all models and saves them in `models_real/` (~2 minutes).

5. **Run Application**
```bash
python advanced_app.py
```

6. **Open Browser**
Navigate to: **http://localhost:5001**

### ⚠️ Important Note

Model files (.pkl) and data files (.csv) are not included in this repository due to size constraints. 
You must run steps 3-4 to generate them locally. Training takes approximately 2 minutes.

## 📁 Project Structure

```
career-prediction/
│
├── 📱 Application
│   ├── advanced_app.py              # Main web application
│   └── templates/
│       └── advanced_index.html      # User interface
│
├── 🔧 Setup & Training
│   ├── requirements.txt             # Python dependencies
│   ├── create_hybrid_dataset.py     # Extract data from Excel
│   └── train_with_real_data.py      # Train AI model
│
├── 💾 Generated Files
│   ├── real_student_data.csv        # Training dataset
│   ├── models_real/                 # Trained models
│   ├── results_real/                # Performance metrics
│   ├── visualizations_real/         # Analysis plots
│   └── student_history/             # Prediction history
│
├── 📚 Documentation
│   ├── README.md                    # This file
│   └── research_paper_template.md   # Academic paper
│
└── 📊 Source Data
    ├── 2021 completed.../           # Real Excel files
    └── Verified_Final.../           # Real Excel files
```

## 📊 How It Works

### Input (16 Features)

1. **Academic**: Semester 1-6 CGPA
2. **Experience**: Internships, research papers, hackathons, certifications, projects
3. **Skills**: Technical, soft skills, leadership, extracurricular (1-10 scale)
4. **Aptitude**: Test score (0-100)

### Output

- **Career Prediction**: Placement / Higher Studies / Entrepreneurship
- **Confidence Level**: High / Medium / Low
- **Skill Gap Analysis**: Areas to improve
- **Career Roadmap**: 3-phase action plan
- **Peer Comparison**: Anonymous benchmarking
- **Recommendations**: Personalized guidance

## 🎓 Career Paths

1. **Placement**: Industry jobs, corporate careers
2. **Higher Studies**: MS, PhD, research programs  
3. **Entrepreneurship**: Startups, business ventures

## 📈 Performance

```
Accuracy:         96.00%
F1-Score:         95.96%
Cross-Validation: 90.75% ± 1.85%
Dataset:          500 students
Real Data:        12,356 CGPA values
```

## 💻 Usage

### Web Interface (Recommended)

1. Open `http://localhost:5001`
2. Fill in student information
3. Click "Predict Career Path"
4. View comprehensive results with:
   - Career prediction
   - Skill gap analysis
   - Career roadmap
   - Peer comparison
   - Recommendations

### Python API

```python
import requests

data = {
    'sem1_cgpa': 8.5, 'sem2_cgpa': 8.7, 'sem3_cgpa': 8.9,
    'sem4_cgpa': 9.0, 'sem5_cgpa': 9.1, 'sem6_cgpa': 9.2,
    'internships': 2, 'research_papers': 3, 'hackathons': 2,
    'certifications': 4, 'projects': 3,
    'technical_skills': 8, 'soft_skills': 7, 'leadership': 6,
    'extracurricular': 5, 'aptitude_score': 85
}

response = requests.post('http://localhost:5001/predict', json=data)
result = response.json()

print(f"Prediction: {result['prediction']}")
print(f"Confidence: {result['confidence_metrics']['confidence']:.2%}")
```

## 🔧 System Requirements

- Python 3.8+
- 2GB RAM
- 500MB disk space
- Modern web browser

## 🎯 Use Cases

### For Students
- Get data-driven career guidance
- Identify skill gaps early
- Track progress over time
- Compare with peers anonymously

### For Counselors
- Provide evidence-based recommendations
- Monitor student progress
- Identify at-risk students
- Track intervention effectiveness

### For Institutions
- Predict placement ratios
- Design targeted programs
- Improve career outcomes
- Data-driven decisions

## 🛠️ Technology Stack

```
Backend:        Python, Flask
ML:             scikit-learn, XGBoost
Explainability: SHAP
Data:           Pandas, NumPy, OpenPyXL
Visualization:  Matplotlib, Seaborn, Plotly
```

## 📚 Research

Complete methodology and results documented in `research_paper_template.md`.

Suitable for:
- Academic research papers
- Conference presentations
- Institutional deployment
- Educational technology research

## 🆘 Troubleshooting

**Problem**: Module not found  
**Solution**: `python -m pip install -r requirements.txt`

**Problem**: No trained models  
**Solution**: `python train_with_real_data.py`

**Problem**: Port already in use  
**Solution**: Change port in `advanced_app.py` (line with `app.run`)

## 📄 License

MIT License

---

**Status**: ✅ Production Ready | **Accuracy**: 96% | **Last Updated**: March 3, 2026
