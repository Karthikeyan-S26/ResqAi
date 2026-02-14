"""
RAPID-100 Model Training Script
================================
Trains the emergency classification NLP model using Scikit-learn.
Uses TF-IDF vectorization + Random Forest classifier for robust performance.
"""

import json
import pickle
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib

# Paths
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)

# ============================================================================
# TEXT PREPROCESSING
# ============================================================================

def preprocess_text(text: str) -> str:
    """
    Clean and preprocess text for classification.
    Handles noise markers and normalizes text.
    """
    import re
    
    # Convert to lowercase
    text = text.lower()
    
    # Remove noise markers like [background noise], [static], etc.
    text = re.sub(r'\[.*?\]', '', text)
    
    # Remove extra punctuation but keep basic structure
    text = re.sub(r'[^\w\s\'\-]', ' ', text)
    
    # Normalize whitespace
    text = ' '.join(text.split())
    
    return text

# ============================================================================
# DATA LOADING
# ============================================================================

def load_dataset(filepath: str = None) -> tuple:
    """Load dataset from JSON file."""
    if filepath is None:
        filepath = DATA_DIR / "emergency_calls_dataset.json"
    
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    texts = [preprocess_text(item['text']) for item in data]
    categories = [item['category'] for item in data]
    severities = [item['severity'] for item in data]
    
    return texts, categories, severities

# ============================================================================
# MODEL TRAINING
# ============================================================================

def create_category_classifier() -> Pipeline:
    """
    Create the emergency category classification pipeline.
    Uses TF-IDF + Random Forest for good accuracy with noisy text.
    """
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 3),  # Unigrams, bigrams, trigrams
            min_df=2,
            max_df=0.95,
            sublinear_tf=True  # Apply sublinear tf scaling
        )),
        ('classifier', RandomForestClassifier(
            n_estimators=200,
            max_depth=20,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
            class_weight='balanced'
        ))
    ])
    return pipeline

def create_severity_classifier() -> Pipeline:
    """
    Create the severity classification pipeline.
    Uses Gradient Boosting for ordinal-like prediction.
    """
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(
            max_features=3000,
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.95
        )),
        ('classifier', GradientBoostingClassifier(
            n_estimators=150,
            max_depth=5,
            learning_rate=0.1,
            random_state=42
        ))
    ])
    return pipeline

def train_models(texts: list, categories: list, severities: list) -> tuple:
    """Train both category and severity classification models."""
    
    print("\n" + "=" * 60)
    print("🧠 Training Emergency Category Classifier")
    print("=" * 60)
    
    # Split data for category classifier
    X_train, X_test, y_train, y_test = train_test_split(
        texts, categories, test_size=0.2, random_state=42, stratify=categories
    )
    
    # Train category classifier
    category_clf = create_category_classifier()
    category_clf.fit(X_train, y_train)
    
    # Evaluate category classifier
    y_pred = category_clf.predict(X_test)
    print("\n📊 Category Classification Results:")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # Cross-validation for category
    cv_scores = cross_val_score(category_clf, texts, categories, cv=5)
    print(f"\n5-Fold Cross-Validation Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    
    print("\n" + "=" * 60)
    print("🚨 Training Severity Classifier")
    print("=" * 60)
    
    # Split data for severity classifier
    X_train_sev, X_test_sev, y_train_sev, y_test_sev = train_test_split(
        texts, severities, test_size=0.2, random_state=42
    )
    
    # Train severity classifier
    severity_clf = create_severity_classifier()
    severity_clf.fit(X_train_sev, y_train_sev)
    
    # Evaluate severity classifier
    y_pred_sev = severity_clf.predict(X_test_sev)
    print("\n📊 Severity Classification Results:")
    print(f"Accuracy: {accuracy_score(y_test_sev, y_pred_sev):.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test_sev, y_pred_sev))
    
    return category_clf, severity_clf

def save_models(category_clf: Pipeline, severity_clf: Pipeline):
    """Save trained models to disk."""
    
    # Save category classifier
    category_path = MODELS_DIR / "category_classifier.joblib"
    joblib.dump(category_clf, category_path)
    print(f"\n✅ Saved category classifier: {category_path}")
    
    # Save severity classifier
    severity_path = MODELS_DIR / "severity_classifier.joblib"
    joblib.dump(severity_clf, severity_path)
    print(f"✅ Saved severity classifier: {severity_path}")
    
    # Save model metadata
    metadata = {
        "category_classes": ["accident", "medical", "fire", "crime"],
        "severity_classes": [1, 2, 3, 4, 5],
        "severity_labels": {
            "1": "Low",
            "2": "Moderate",
            "3": "High",
            "4": "Severe",
            "5": "Critical"
        }
    }
    
    metadata_path = MODELS_DIR / "model_metadata.json"
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"✅ Saved model metadata: {metadata_path}")

def test_predictions(category_clf: Pipeline, severity_clf: Pipeline):
    """Test models with sample emergency calls."""
    
    test_cases = [
        "There's been a terrible car accident on MG Road. People are bleeding.",
        "My father is having a heart attack! He can't breathe!",
        "Fire! The building is burning! People trapped inside!",
        "Someone broke into my house! They have a knife!",
        "En amma mayangi vizhundhanga. Ambulance anuppunga please.",
        "Vandi ottu accident near bus stand. Romba mosam.",
        "Thee pudichiruchu building la. Help pannunga fast!",
        "[background noise] small accident [static] minor injury",
    ]
    
    print("\n" + "=" * 60)
    print("🧪 Testing Model Predictions")
    print("=" * 60)
    
    severity_labels = {1: "Low", 2: "Moderate", 3: "High", 4: "Severe", 5: "Critical"}
    
    for text in test_cases:
        processed = preprocess_text(text)
        category = category_clf.predict([processed])[0]
        severity = severity_clf.predict([processed])[0]
        
        # Get confidence scores
        cat_proba = max(category_clf.predict_proba([processed])[0])
        
        print(f"\n📞 Input: \"{text[:60]}...\"")
        print(f"   ➜ Category: {category.upper()} (confidence: {cat_proba:.2%})")
        print(f"   ➜ Severity: {severity} - {severity_labels[severity]}")

# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("🚨 RAPID-100 Model Training")
    print("=" * 60)
    
    # Check if dataset exists
    dataset_path = DATA_DIR / "emergency_calls_dataset.json"
    if not dataset_path.exists():
        print("❌ Dataset not found! Running dataset generator first...")
        import subprocess
        subprocess.run(["python", "generate_dataset.py"])
    
    # Load dataset
    print("\n📂 Loading dataset...")
    texts, categories, severities = load_dataset()
    print(f"   Loaded {len(texts)} samples")
    
    # Train models
    category_clf, severity_clf = train_models(texts, categories, severities)
    
    # Save models
    save_models(category_clf, severity_clf)
    
    # Test predictions
    test_predictions(category_clf, severity_clf)
    
    print("\n" + "=" * 60)
    print("✅ Model training complete!")
    print(f"📂 Models saved in: {MODELS_DIR}")
    print("=" * 60)
