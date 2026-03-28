import streamlit as st
import sys
import os

# Add src to python path to import utils
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
from utils import predict_ticket

st.set_page_config(page_title="Support Ticket Classifier", page_icon="🎫", layout="centered")

st.title("🎫 Support Ticket Classifier")
st.write("Automatically classify support tickets into Categories and Priorities using Machine Learning.")

st.markdown("---")

subject = st.text_input("Ticket Subject", placeholder="Enter the subject of the ticket...")
description = st.text_area("Ticket Description", placeholder="Enter the detailed description...", height=150)

if st.button("Predict 🚀"):
    if not subject.strip() and not description.strip():
        st.warning("Please enter either a subject or a description.")
    else:
        # The notebook model combines them this way
        text = subject + " " + description
        
        with st.spinner("Analyzing ticket..."):
            try:
                prediction = predict_ticket(text)
                
                st.success("Prediction Complete!")
                
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Predicted Category", prediction["Category"])
                with col2:
                    st.metric("Predicted Priority", prediction["Priority"])
                    
            except FileNotFoundError:
                st.error("Model files not found. Have you run the model_training.ipynb notebook yet?")
            except Exception as e:
                st.error(f"An error occurred during prediction: {str(e)}")
