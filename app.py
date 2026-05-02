from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import pickle
import os
import json

app = Flask(__name__)
CORS(app)

# Global variables
rf_model = None
gb_model = None
label_encoders = {}
feature_columns = []
model_comparison = {}

def calculate_bmi(weight_kg, height_cm):
    """Calculate BMI from weight and height"""
    height_m = height_cm / 100
    return weight_kg / (height_m ** 2)

def preprocess_data(df):
    """Preprocess the dataset"""
    print("Preprocessing data...")
    
    # Handle target variable - convert to binary
    df['Are you Diabetic?'] = df['Are you Diabetic?'].replace({'Yes': 1, 'No': 0})
    df['Are you Diabetic?'] = pd.to_numeric(df['Are you Diabetic?'], errors='coerce')
    
    # Drop rows with missing target
    df = df.dropna(subset=['Are you Diabetic?'])
    
    # Fill missing family history with 'None'
    df['Family Diabetic history'] = df['Family Diabetic history'].fillna('None')
    
    # Simplify family history - check if any family member has diabetes
    df['Has_Family_History'] = df['Family Diabetic history'].apply(
        lambda x: 'Yes' if x != 'None' and str(x).lower() not in ['no', 'none', 'na'] else 'No'
    )
    
    # Calculate BMI
    df['BMI'] = df.apply(lambda row: calculate_bmi(row['Weight (in kg)'], row['Height (in cm)']), axis=1)
    
    # Simplify medical history
    df['Has_Medical_History'] = df['Any medical history you have (fill NO any if no such) '].apply(
        lambda x: 'No' if str(x).lower() in ['no', 'no any', 'na', 'not any', 'never', 'none'] else 'Yes'
    )
    
    return df

def train_models():
    """Train both Random Forest and Gradient Boosting models"""
    global rf_model, gb_model, label_encoders, feature_columns, model_comparison
    
    try:
        print("=" * 60)
        print("TRAINING DIABETES PREDICTION MODELS")
        print("=" * 60)
        
        # Load the dataset
        df = pd.read_csv('Diabetes_dataset.csv')
        print(f"✓ Dataset loaded: {len(df)} rows")
        
        # Preprocess data
        df = preprocess_data(df)
        print(f"✓ After preprocessing: {len(df)} rows")
        
        # Select features for the model
        feature_columns = [
            'Age (in years)',
            'Gender',
            'Has_Family_History',
            'Frequency of junk food consumed',
            'Frequency of Exercise',
            'Smoke/Drugs/Alcohol',
            'Average sleep hours',
            'BMI',
            'Has_Medical_History',
            'How frequent you travel?'
        ]
        
        X = df[feature_columns].copy()
        y = df['Are you Diabetic?']
        
        # Encode categorical variables
        categorical_cols = X.select_dtypes(include=['object']).columns
        
        for col in categorical_cols:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
            label_encoders[col] = le
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"\nTraining set: {len(X_train)} samples")
        print(f"Testing set: {len(X_test)} samples")
        print("\n" + "=" * 60)
        
        # ==========================================
        # ALGORITHM 1: RANDOM FOREST
        # ==========================================
        print("\n🌲 TRAINING RANDOM FOREST CLASSIFIER")
        print("-" * 60)
        
        rf_model = RandomForestClassifier(
            n_estimators=100,
            max_depth=15,
            min_samples_split=5,
            random_state=42,
            class_weight='balanced',
            n_jobs=-1
        )
        
        rf_model.fit(X_train, y_train)
        
        # Random Forest Predictions
        rf_train_pred = rf_model.predict(X_train)
        rf_test_pred = rf_model.predict(X_test)
        
        # Random Forest Metrics
        rf_train_acc = accuracy_score(y_train, rf_train_pred)
        rf_test_acc = accuracy_score(y_test, rf_test_pred)
        rf_precision = precision_score(y_test, rf_test_pred, average='weighted', zero_division=0)
        rf_recall = recall_score(y_test, rf_test_pred, average='weighted', zero_division=0)
        rf_f1 = f1_score(y_test, rf_test_pred, average='weighted', zero_division=0)
        
        # Cross-validation for Random Forest
        rf_cv_scores = cross_val_score(rf_model, X, y, cv=5, scoring='accuracy')
        
        print(f"Training Accuracy:   {rf_train_acc:.4f} ({rf_train_acc*100:.2f}%)")
        print(f"Testing Accuracy:    {rf_test_acc:.4f} ({rf_test_acc*100:.2f}%)")
        print(f"Precision:           {rf_precision:.4f}")
        print(f"Recall:              {rf_recall:.4f}")
        print(f"F1-Score:            {rf_f1:.4f}")
        print(f"Cross-Val Accuracy:  {rf_cv_scores.mean():.4f} (±{rf_cv_scores.std():.4f})")
        
        # ==========================================
        # ALGORITHM 2: GRADIENT BOOSTING
        # ==========================================
        print("\n🚀 TRAINING GRADIENT BOOSTING CLASSIFIER")
        print("-" * 60)
        
        gb_model = GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=5,
            min_samples_split=5,
            random_state=42,
            subsample=0.8
        )
        
        gb_model.fit(X_train, y_train)
        
        # Gradient Boosting Predictions
        gb_train_pred = gb_model.predict(X_train)
        gb_test_pred = gb_model.predict(X_test)
        
        # Gradient Boosting Metrics
        gb_train_acc = accuracy_score(y_train, gb_train_pred)
        gb_test_acc = accuracy_score(y_test, gb_test_pred)
        gb_precision = precision_score(y_test, gb_test_pred, average='weighted', zero_division=0)
        gb_recall = recall_score(y_test, gb_test_pred, average='weighted', zero_division=0)
        gb_f1 = f1_score(y_test, gb_test_pred, average='weighted', zero_division=0)
        
        # Cross-validation for Gradient Boosting
        gb_cv_scores = cross_val_score(gb_model, X, y, cv=5, scoring='accuracy')
        
        print(f"Training Accuracy:   {gb_train_acc:.4f} ({gb_train_acc*100:.2f}%)")
        print(f"Testing Accuracy:    {gb_test_acc:.4f} ({gb_test_acc*100:.2f}%)")
        print(f"Precision:           {gb_precision:.4f}")
        print(f"Recall:              {gb_recall:.4f}")
        print(f"F1-Score:            {gb_f1:.4f}")
        print(f"Cross-Val Accuracy:  {gb_cv_scores.mean():.4f} (±{gb_cv_scores.std():.4f})")
        
        # ==========================================
        # MODEL COMPARISON
        # ==========================================
        print("\n" + "=" * 60)
        print("📊 MODEL COMPARISON")
        print("=" * 60)
        
        model_comparison = {
            'Random Forest': {
                'train_accuracy': float(rf_train_acc),
                'test_accuracy': float(rf_test_acc),
                'precision': float(rf_precision),
                'recall': float(rf_recall),
                'f1_score': float(rf_f1),
                'cv_mean': float(rf_cv_scores.mean()),
                'cv_std': float(rf_cv_scores.std())
            },
            'Gradient Boosting': {
                'train_accuracy': float(gb_train_acc),
                'test_accuracy': float(gb_test_acc),
                'precision': float(gb_precision),
                'recall': float(gb_recall),
                'f1_score': float(gb_f1),
                'cv_mean': float(gb_cv_scores.mean()),
                'cv_std': float(gb_cv_scores.std())
            }
        }
        
        # Determine best model
        if rf_test_acc > gb_test_acc:
            best_model = "Random Forest"
            diff = (rf_test_acc - gb_test_acc) * 100
        else:
            best_model = "Gradient Boosting"
            diff = (gb_test_acc - rf_test_acc) * 100
        
        print(f"\n{'Metric':<25} {'Random Forest':<20} {'Gradient Boosting':<20}")
        print("-" * 65)
        print(f"{'Training Accuracy':<25} {rf_train_acc*100:>18.2f}% {gb_train_acc*100:>18.2f}%")
        print(f"{'Testing Accuracy':<25} {rf_test_acc*100:>18.2f}% {gb_test_acc*100:>18.2f}%")
        print(f"{'Precision':<25} {rf_precision:>18.4f} {gb_precision:>18.4f}")
        print(f"{'Recall':<25} {rf_recall:>18.4f} {gb_recall:>18.4f}")
        print(f"{'F1-Score':<25} {rf_f1:>18.4f} {gb_f1:>18.4f}")
        print(f"{'Cross-Val Mean':<25} {rf_cv_scores.mean():>18.4f} {gb_cv_scores.mean():>18.4f}")
        
        print(f"\n🏆 BEST MODEL: {best_model} (by {diff:.2f}%)")
        
        model_comparison['best_model'] = best_model
        model_comparison['difference'] = float(diff)
        
        # Save models
        with open('rf_model.pkl', 'wb') as f:
            pickle.dump(rf_model, f)
        with open('gb_model.pkl', 'wb') as f:
            pickle.dump(gb_model, f)
        with open('label_encoders.pkl', 'wb') as f:
            pickle.dump(label_encoders, f)
        with open('feature_columns.pkl', 'wb') as f:
            pickle.dump(feature_columns, f)
        with open('model_comparison.json', 'w') as f:
            json.dump(model_comparison, f, indent=2)
        
        print("\n✓ Models saved successfully!")
        print("  - rf_model.pkl (Random Forest)")
        print("  - gb_model.pkl (Gradient Boosting)")
        print("  - label_encoders.pkl")
        print("  - feature_columns.pkl")
        print("  - model_comparison.json")
        print("=" * 60)
        
        return True
        
    except Exception as e:
        print(f"\n❌ Error training models: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

def load_models():
    """Load the trained models"""
    global rf_model, gb_model, label_encoders, feature_columns, model_comparison
    
    try:
        if os.path.exists('rf_model.pkl') and os.path.exists('gb_model.pkl'):
            with open('rf_model.pkl', 'rb') as f:
                rf_model = pickle.load(f)
            with open('gb_model.pkl', 'rb') as f:
                gb_model = pickle.load(f)
            with open('label_encoders.pkl', 'rb') as f:
                label_encoders = pickle.load(f)
            with open('feature_columns.pkl', 'rb') as f:
                feature_columns = pickle.load(f)
            with open('model_comparison.json', 'r') as f:
                model_comparison = json.load(f)
            
            print("✓ Models loaded successfully!")
            print(f"  Best Model: {model_comparison.get('best_model', 'Unknown')}")
            return True
        else:
            print("No saved models found. Training new models...")
            return train_models()
    except Exception as e:
        print(f"Error loading models: {str(e)}")
        return train_models()

@app.route('/api/predict', methods=['POST'])
def predict():
    """Predict diabetes risk using both models"""
    try:
        data = request.json
        
        # Calculate BMI from weight and height
        bmi = calculate_bmi(float(data['weight']), float(data['height']))
        
        # Determine family history
        has_family_history = 'Yes' if data['familyHistory'] != 'None' else 'No'
        
        # Determine medical history
        has_medical_history = 'No' if data['medicalHistory'].lower() in ['no', 'none', 'na'] else 'Yes'
        
        # Prepare input data
        input_data = {
            'Age (in years)': int(data['age']),
            'Gender': data['gender'],
            'Has_Family_History': has_family_history,
            'Frequency of junk food consumed': data['junkFood'],
            'Frequency of Exercise': data['exercise'],
            'Smoke/Drugs/Alcohol': data['smoking'],
            'Average sleep hours': data['sleep'],
            'BMI': bmi,
            'Has_Medical_History': has_medical_history,
            'How frequent you travel?': data['travel']
        }
        
        # Create DataFrame
        input_df = pd.DataFrame([input_data])
        
        # Encode categorical variables
        for col in input_df.select_dtypes(include=['object']).columns:
            if col in label_encoders:
                le = label_encoders[col]
                try:
                    input_df[col] = le.transform(input_df[col].astype(str))
                except:
                    input_df[col] = 0
        
        # ==========================================
        # RANDOM FOREST PREDICTION
        # ==========================================
        rf_prediction = rf_model.predict(input_df)[0]
        rf_probability = rf_model.predict_proba(input_df)[0]
        rf_diabetes_prob = rf_probability[1] * 100
        
        # ==========================================
        # GRADIENT BOOSTING PREDICTION
        # ==========================================
        gb_prediction = gb_model.predict(input_df)[0]
        gb_probability = gb_model.predict_proba(input_df)[0]
        gb_diabetes_prob = gb_probability[1] * 100
        
        # ==========================================
        # ENSEMBLE DECISION (Average of both)
        # ==========================================
        avg_probability = (rf_diabetes_prob + gb_diabetes_prob) / 2
        ensemble_prediction = 1 if avg_probability >= 50 else 0
        
        # Determine risk level
        if avg_probability >= 70:
            risk_level = 'High'
        elif avg_probability >= 40:
            risk_level = 'Moderate'
        else:
            risk_level = 'Low'
        
        # Generate message
        if ensemble_prediction == 1:
            message = (
                f"Based on analysis from both Random Forest and Gradient Boosting models, "
                f"you have a {avg_probability:.1f}% probability of diabetes risk ({risk_level} risk level). "
                f"We strongly recommend consulting with a healthcare professional for "
                f"proper testing, evaluation, and guidance."
            )
        else:
            message = (
                f"Based on analysis from both Random Forest and Gradient Boosting models, "
                f"you have a {avg_probability:.1f}% probability of diabetes risk ({risk_level} risk level). "
                f"While your current risk appears lower, maintaining a healthy lifestyle "
                f"with regular exercise, balanced diet, and routine health check-ups "
                f"remains important for prevention."
            )
        
        # Prepare response
        result = {
            'isDiabetic': bool(ensemble_prediction),
            'probability': round(avg_probability, 1),
            'riskLevel': risk_level,
            'message': message,
            'bmi': round(bmi, 1),
            'modelDetails': {
                'randomForest': {
                    'prediction': bool(rf_prediction),
                    'probability': round(rf_diabetes_prob, 1)
                },
                'gradientBoosting': {
                    'prediction': bool(gb_prediction),
                    'probability': round(gb_diabetes_prob, 1)
                },
                'ensemble': {
                    'prediction': bool(ensemble_prediction),
                    'probability': round(avg_probability, 1)
                }
            }
        }
        
        return jsonify(result), 200
        
    except Exception as e:
        print(f"Prediction error: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({
            'error': 'Prediction failed',
            'details': str(e)
        }), 500

@app.route('/api/comparison', methods=['GET'])
def get_comparison():
    """Get model comparison statistics"""
    return jsonify(model_comparison), 200

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'rf_model_loaded': rf_model is not None,
        'gb_model_loaded': gb_model is not None,
        'best_model': model_comparison.get('best_model', 'Unknown')
    }), 200

@app.route('/api/retrain', methods=['POST'])
def retrain():
    """Retrain both models"""
    try:
        success = train_models()
        if success:
            return jsonify({
                'message': 'Both models retrained successfully',
                'comparison': model_comparison
            }), 200
        else:
            return jsonify({'error': 'Training failed'}), 500
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    print("\n" + "=" * 60)
    print("DIABETES PREDICTION API - DUAL ALGORITHM SYSTEM")
    print("Algorithms: Random Forest + Gradient Boosting")
    print("=" * 60)
    
    # Load or train models
    load_models()
    
    print("\n✓ API is ready!")
    print("  Access at: http://localhost:5000")
    print("  Endpoints:")
    print("    - POST /api/predict (Make predictions)")
    print("    - GET  /api/comparison (Compare models)")
    print("    - GET  /api/health (Check status)")
    print("    - POST /api/retrain (Retrain models)")
    print("=" * 60 + "\n")
    
    # Run Flask app
    app.run(debug=True, host='0.0.0.0', port=5000)
