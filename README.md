# 🎫 Support Ticket Classifier

An End-to-End NLP Machine Learning pipeline and Streamlit web application designed to automatically classify customer support tickets into their respective **Categories** and **Priority levels**.

---

## 📖 Project Overview
Customer support teams spend countless hours manually triaging incoming tickets. This project aims to automate that preliminary step using Natural Language Processing (NLP). By examining the subject and description of a ticket, the system uses trained machine learning models to instantly predict the appropriate ticket category and the required priority level.

## ✨ Features
- **Automated Categorization**: Uses NLP to classify tickets into categories (e.g., Technical issue, Billing inquiry, Refund request).
- **Intelligent Prioritization**: Assigns a priority level (e.g., Low, Medium, High, Critical) based on the ticket's text.
- **Model Comparison**: Automatically evaluates TF-IDF and Bag of Words alongside 6 different classifying algorithms (Logistic Regression, Random Forest, SVM, Naive Bayes, Decision Tree, Gradient Boosting) to select the best performer.
- **Beautiful UI**: An interactive Streamlit web interface to instantly test predictions.
- **Detailed Analytics**: Jupyter notebook pipeline includes confusion matrices, performance comparisons, and data distribution visualizations.

## 🛠️ Tech Stack
- **Language**: Python 3.9+
- **Data Manipulation**: Pandas, NumPy
- **Machine Learning**: Scikit-Learn
- **Natural Language Processing**: NLTK (WordNet, Stopwords, Tokenization)
- **Web Interface**: Streamlit
- **Model Serialization**: Joblib
- **Data Visualization**: Matplotlib, Seaborn

---

## 🚀 How to Run Locally

### 1. Clone the repository
```bash
git clone https://github.com/prashant162004/support-ticket-classifier.git
cd support-ticket-classifier
```

### 2. Install Dependencies
Make sure you have Python installed, then run:
```bash
pip install -r requirements.txt
```

### 3. Provide the Dataset
Place the dataset inside the `data/` folder:
- `data/customer_support_tickets.csv`

### 4. Train the Models (Optional)
If you wish to train the models yourself, open and execute the Jupyter notebook:
```bash
jupyter notebook notebook/model_training.ipynb
```
*Note: This will output `best_category_model.pkl`, `best_priority_model.pkl`, and `vectorizer.pkl` into the `models/` directory.*

### 5. Start the Web Application
Once the models are generated, launch the Streamlit frontend:
```bash
streamlit run app.py
```
This will open up an interactive UI in your browser at `http://localhost:8501`.

---

## 📸 Screenshots
*(Insert Screenshots Here)*

*Example of the Streamlit Interface:*
![Streamlit App Placeholder](https://via.placeholder.com/800x400.png?text=Streamlit+App+Interface)

*Example of the Confusion Matrix:*
![Evaluation Placeholder](https://via.placeholder.com/800x350.png?text=Model+Training+Evaluation)

---

## 🤝 Contributing
Contributions, issues, and feature requests are welcome! Feel free to check the [issues page](https://github.com/prashant162004/support-ticket-classifier/issues).

## 📝 License
This project is [MIT](https://choosealicense.com/licenses/mit/) licensed.
