import nbformat as nbf
import os

nb = nbf.v4.new_notebook()

# Code cell block logic that trains models
cells = []

# Title & Description
cells.append(nbf.v4.new_markdown_cell("# NLP Support Ticket Classification and Priority Prediction\nThis notebook demonstrates a full end-to-end NLP pipeline for text preprocessing, feature engineering, and training various ML models for classification."))

# Global imports
cells.append(nbf.v4.new_code_cell("""import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
import nltk
import string
import sys
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
try:
    nltk.download('punkt_tab')
except:
    pass
"""))

# Data Loading
cells.append(nbf.v4.new_code_cell("""# Load the dataset
df = pd.read_csv('../data/customer_support_tickets.csv')

# Combine Title and Description
if 'Ticket Subject' in df.columns and 'Ticket Description' in df.columns:
    df['text'] = df['Ticket Subject'].fillna('') + " " + df['Ticket Description'].fillna('')
else:
    print("Required columns are missing!")

# Remove missing targets
df.dropna(subset=['Ticket Type', 'Ticket Priority'], inplace=True)

# Select and rename columns
df = df[['text', 'Ticket Type', 'Ticket Priority']]
df.rename(columns={'Ticket Type': 'category', 'Ticket Priority': 'priority'}, inplace=True)

df.head()
"""))

# Preprocessing
cells.append(nbf.v4.new_code_cell("""# Text Preprocessing
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

def preprocess_text(text):
    if not isinstance(text, str): return ""
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    tokens = word_tokenize(text)
    tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]
    return " ".join(tokens)

# This might take a bit of time for a large dataset
print("Preprocessing text...")
df['processed_text'] = df['text'].apply(preprocess_text)
print("Done!")
"""))

# Feature engineering
cells.append(nbf.v4.new_code_cell("""X = df['processed_text']
y_cat = df['category']
y_prio = df['priority']

X_train, X_test, y_cat_train, y_cat_test, y_prio_train, y_prio_test = train_test_split(
    X, y_cat, y_prio, test_size=0.2, random_state=42
)

# Test TF-IDF and BoW automatically
print("Evaluating Vectorizers (TF-IDF vs Bag of Words)...")
tfidf = TfidfVectorizer(max_features=5000)
bow = CountVectorizer(max_features=5000)

X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

X_train_bow = bow.fit_transform(X_train)
X_test_bow = bow.transform(X_test)

lr_tfidf = LogisticRegression(max_iter=1000)
lr_tfidf.fit(X_train_tfidf, y_cat_train)
f1_tfidf = f1_score(y_cat_test, lr_tfidf.predict(X_test_tfidf), average='weighted')

lr_bow = LogisticRegression(max_iter=1000)
lr_bow.fit(X_train_bow, y_cat_train)
f1_bow = f1_score(y_cat_test, lr_bow.predict(X_test_bow), average='weighted')

print(f"TF-IDF F1-Score: {f1_tfidf:.4f}")
print(f"BoW F1-Score:    {f1_bow:.4f}")

if f1_tfidf >= f1_bow:
    print("\\nSelected: TF-IDF")
    X_train_vec, X_test_vec = X_train_tfidf, X_test_tfidf
    vectorizer = tfidf
else:
    print("\\nSelected: Bag of Words")
    X_train_vec, X_test_vec = X_train_bow, X_test_bow
    vectorizer = bow
"""))

# Train and Compare Models
cells.append(nbf.v4.new_code_cell("""# Define Models
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000),
    'Naive Bayes': MultinomialNB(),
    'Random Forest': RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1),
    'SVM': SVC(kernel='linear', probability=True, random_state=42),
    'Decision Tree': DecisionTreeClassifier(random_state=42),
    # For large datasets, reducing n_estimators on GradientBoosting saves time
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=20, random_state=42)
}

def evaluate_models(y_train, y_test, target_name):
    # We will compute results and save models
    results, trained_models = [], {}
    for name, model in models.items():
        print(f"Training {name} for {target_name}...")
        model.fit(X_train_vec, y_train)
        y_pred = model.predict(X_test_vec)
        
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        
        results.append({'Model': name, 'Accuracy': acc, 'Precision': prec, 'Recall': rec, 'F1-Score': f1})
        trained_models[name] = model
        
    return pd.DataFrame(results), trained_models

print("Evaluating Category Models...")
cat_res_df, cat_models = evaluate_models(y_cat_train, y_cat_test, "Category")

print("\\nEvaluating Priority Models...")
prio_res_df, prio_models = evaluate_models(y_prio_train, y_prio_test, "Priority")
"""))

# Display best models
cells.append(nbf.v4.new_code_cell("""# Model Selection
display("Category Results:", cat_res_df.sort_values('F1-Score', ascending=False))
display("Priority Results:", prio_res_df.sort_values('F1-Score', ascending=False))

best_cat_name = cat_res_df.loc[cat_res_df['F1-Score'].idxmax(), 'Model']
best_prio_name = prio_res_df.loc[prio_res_df['F1-Score'].idxmax(), 'Model']

best_cat_model = cat_models[best_cat_name]
best_prio_model = prio_models[best_prio_name]

print(f"\\nAutomatically Selected Best Category Model: {best_cat_name}")
print(f"Automatically Selected Best Priority Model: {best_prio_name}")
"""))

# Visualizations
cells.append(nbf.v4.new_code_cell("""# Visualizations
plt.figure(figsize=(15, 6))
plt.subplot(1, 2, 1)
sns.barplot(data=cat_res_df.sort_values('F1-Score', ascending=False), x='F1-Score', y='Model')
plt.title('Category Models - F1 Score')

plt.subplot(1, 2, 2)
sns.barplot(data=prio_res_df.sort_values('F1-Score', ascending=False), x='F1-Score', y='Model')
plt.title('Priority Models - F1 Score')
plt.tight_layout()
plt.show()

# Confusion Matrix
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

cat_preds = best_cat_model.predict(X_test_vec)
sns.heatmap(confusion_matrix(y_cat_test, cat_preds), annot=True, fmt='d', cmap='Blues', ax=axes[0], 
            xticklabels=best_cat_model.classes_, yticklabels=best_cat_model.classes_)
axes[0].set_title(f'Category Confusion Matrix ({best_cat_name})')

prio_preds = best_prio_model.predict(X_test_vec)
sns.heatmap(confusion_matrix(y_prio_test, prio_preds), annot=True, fmt='d', cmap='Greens', ax=axes[1],
            xticklabels=best_prio_model.classes_, yticklabels=best_prio_model.classes_)
axes[1].set_title(f'Priority Confusion Matrix ({best_prio_name})')

plt.tight_layout()
plt.show()

# Class Distribution
fig, axes = plt.subplots(1, 2, figsize=(15, 5))
df['category'].value_counts().plot(kind='bar', ax=axes[0], color='skyblue')
axes[0].set_title('Category Class Distribution')
df['priority'].value_counts().plot(kind='bar', ax=axes[1], color='lightgreen')
axes[1].set_title('Priority Class Distribution')
plt.tight_layout()
plt.show()
"""))

# Saving models
cells.append(nbf.v4.new_code_cell("""# Save best models using Joblib
import os
os.makedirs('../models', exist_ok=True)

joblib.dump(best_cat_model, '../models/best_category_model.pkl')
joblib.dump(best_prio_model, '../models/best_priority_model.pkl')
joblib.dump(vectorizer, '../models/vectorizer.pkl')

print("Models and Vectorizer saved successfully!")
"""))

nb.cells = cells

# Ensure notebook directory exists
os.makedirs('notebook', exist_ok=True)
with open('notebook/model_training.ipynb', 'w', encoding='utf-8') as f:
    nbf.write(nb, f)

print("Notebook notebook/model_training.ipynb generated successfully!")
