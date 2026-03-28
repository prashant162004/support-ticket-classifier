import os
import joblib

# Paths to saved models relative to the project root
MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models')
CATEGORY_MODEL_PATH = os.path.join(MODEL_DIR, 'best_category_model.pkl')
PRIORITY_MODEL_PATH = os.path.join(MODEL_DIR, 'best_priority_model.pkl')
VECTORIZER_PATH = os.path.join(MODEL_DIR, 'vectorizer.pkl')

def load_models():
    """Load the trained models and vectorizer from disk."""
    if not (os.path.exists(CATEGORY_MODEL_PATH) and os.path.exists(PRIORITY_MODEL_PATH) and os.path.exists(VECTORIZER_PATH)):
        raise FileNotFoundError("Saved models or vectorizer not found. Please run the model_training.ipynb first.")
        
    category_model = joblib.load(CATEGORY_MODEL_PATH)
    priority_model = joblib.load(PRIORITY_MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    
    return category_model, priority_model, vectorizer

def predict_ticket(text):
    """
    Predict the category and priority for a given support ticket text.
    """
    category_model, priority_model, vectorizer = load_models()
    
    # Transform text using the loaded vectorizer
    X_input = vectorizer.transform([text])
    
    # Predict
    category_pred = category_model.predict(X_input)[0]
    priority_pred = priority_model.predict(X_input)[0]
    
    return {
        "Category": category_pred,
        "Priority": priority_pred
    }
