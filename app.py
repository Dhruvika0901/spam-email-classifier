import streamlit as st
import joblib
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Set page configuration
st.set_page_config(
    page_title="Spam Email Classifier",
    page_icon="📧",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .prediction-box {
        padding: 20px;
        border-radius: 10px;
        margin: 20px 0;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    .spam {
        background-color: #ffcccc;
        border-left: 5px solid #ff4b4b;
    }
    .ham {
        background-color: #ccffcc;
        border-left: 5px solid #4caf50;
    }
    .probability-bar {
        height: 20px;
        border-radius: 10px;
        margin: 10px 0;
    }
</style>
""", unsafe_allow_html=True)

class SpamClassifierApp:
    def __init__(self):
        self.model = None
        self.vectorizer = None
        self.load_model()
    
    def load_model(self):
        """Load the trained model and vectorizer"""
        try:
            model_data = joblib.load('spam_classifier_model.joblib')
            self.model = model_data['model']
            self.vectorizer = model_data['vectorizer']
            return True
        except Exception as e:
            st.error(f"Error loading model: {e}")
            return False
    
    def preprocess_text(self, text):
        """Preprocess input text for prediction"""
        try:
            # Convert to lowercase
            text = text.lower()
            
            # Remove special characters and digits
            text = re.sub(r'[^a-zA-Z\s]', '', text)
            
            # Simple tokenization (avoid NLTK issues)
            tokens = text.split()
            
            # Remove stopwords
            stop_words = set(stopwords.words('english'))
            tokens = [token for token in tokens if token not in stop_words]
            
            # Stemming
            stemmer = PorterStemmer()
            tokens = [stemmer.stem(token) for token in tokens]
            
            return ' '.join(tokens)
        except Exception as e:
            print(f"Error in preprocessing: {e}")
            return text.lower().strip()
    
    def predict(self, text):
        """Make prediction on input text"""
        if not self.model or not self.vectorizer:
            return None
        
        # Preprocess the text
        cleaned_text = self.preprocess_text(text)
        
        # Transform using the saved vectorizer
        text_vectorized = self.vectorizer.transform([cleaned_text])
        
        # Predict
        prediction = self.model.predict(text_vectorized)[0]
        prediction_proba = self.model.predict_proba(text_vectorized)[0]
        
        # Convert to human-readable format
        result = {
            'text': text,
            'prediction': 'spam' if prediction == 1 else 'ham',
            'confidence': float(max(prediction_proba)),
            'probabilities': {
                'ham': float(prediction_proba[0]),
                'spam': float(prediction_proba[1])
            }
        }
        
        return result
    
    def display_prediction(self, result):
        """Display prediction results in a user-friendly format"""
        if result['prediction'] == 'spam':
            st.markdown(f"""
            <div class="prediction-box spam">
                <h2>🚫 SPAM DETECTED</h2>
                <p><strong>Confidence:</strong> {result['confidence']:.2%}</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="prediction-box ham">
                <h2>✅ LEGITIMATE EMAIL</h2>
                <p><strong>Confidence:</strong> {result['confidence']:.2%}</p>
            </div>
            """, unsafe_allow_html=True)
        
        # Display probability bars
        st.subheader("Prediction Probabilities")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric("Ham Probability", f"{result['probabilities']['ham']:.2%}")
            st.progress(result['probabilities']['ham'])
        
        with col2:
            st.metric("Spam Probability", f"{result['probabilities']['spam']:.2%}")
            st.progress(result['probabilities']['spam'])
    
    def run(self):
        """Run the Streamlit application"""
        st.markdown('<h1 class="main-header">📧 Spam Email Classifier</h1>', unsafe_allow_html=True)
        
        # Sidebar
        st.sidebar.title("About")
        st.sidebar.info("""
        This app uses machine learning to classify emails as spam or legitimate (ham).
        
        **How it works:**
        1. Enter email text in the input box
        2. The model analyzes the text
        3. Get instant classification results
        """)
        
        # Main content
        st.header("Email Classification")
        
        # Input options
        input_method = st.radio(
            "Choose input method:",
            ["Type text", "Load example"]
        )
        
        text_input = ""
        
        if input_method == "Type text":
            text_input = st.text_area(
                "Enter email text:",
                height=200,
                placeholder="Paste the email content here..."
            )
        else:
            example_options = {
                "Spam Example": "WINNER!! You have been selected for a free $1000 gift card! Click here to claim now!!!",
                "Ham Example": "Hi John, just checking in about our meeting tomorrow at 3 PM. Please bring the project documents."
            }
            selected_example = st.selectbox("Choose an example:", list(example_options.keys()))
            text_input = example_options[selected_example]
            st.text_area("Email text:", text_input, height=200)
        
        # Predict button
        if st.button("Classify Email", type="primary"):
            if text_input.strip():
                with st.spinner("Analyzing text..."):
                    result = self.predict(text_input)
                
                if result:
                    self.display_prediction(result)
                else:
                    st.error("Prediction failed. Please try again.")
            else:
                st.warning("Please enter some text to classify.")

# Run the app
if __name__ == "__main__":
    app = SpamClassifierApp()
    if app.load_model():
        app.run()
    else:
        st.error("Failed to load the model. Please train the model first by running train_model.py")