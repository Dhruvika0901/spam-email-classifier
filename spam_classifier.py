import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize

# Scikit-learn imports
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, confusion_matrix, classification_report, 
                             roc_curve, auc, RocCurveDisplay)
from sklearn.pipeline import Pipeline

# Model saving
import joblib
import pickle

# Set style for visualizations
plt.style.use('ggplot')
sns.set_palette("husl")

class SpamEmailClassifier:
    """A comprehensive spam email classification system"""
    
    def __init__(self):
        """Initialize the classifier with default parameters"""
        self.df = None
        self.vectorizer = None
        self.models = {}
        self.best_model = None
        self.X_train, self.X_test, self.y_train, self.y_test = None, None, None, None
        
    def load_data(self, file_path=None):
        """Load spam/ham dataset
        
        Args:
            file_path (str): Path to dataset file. If None, uses sample data.
        """
        try:
            if file_path:
                self.df = pd.read_csv(file_path)
            else:
                # Try to download SMS Spam Collection dataset
                try:
                    import requests
                    import zipfile
                    import io
                    
                    print("Downloading SMS Spam Collection dataset...")
                    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip"
                    response = requests.get(url)
                    zip_file = zipfile.ZipFile(io.BytesIO(response.content))
                    
                    # Read the CSV file
                    with zip_file.open('SMSSpamCollection') as f:
                        self.df = pd.read_csv(f, sep='\t', header=None, names=['label', 'text'])
                    
                    print("SMS Spam Collection dataset loaded successfully!")
                    
                except Exception as download_error:
                    print(f"Download failed: {download_error}")
                    # Fallback to sample data
                    sample_data = {
                        'text': [
                            'WIN FREE PRIZE MONEY NOW!!! Click here to claim',
                            'Meeting scheduled for tomorrow at 3 PM',
                            'URGENT: Your account needs verification',
                            'Hi John, how are you doing today?',
                            'Limited time offer: 50% discount on all products'
                        ],
                        'label': ['spam', 'ham', 'spam', 'ham', 'spam']
                    }
                    self.df = pd.DataFrame(sample_data)
                    print("Using sample data for demonstration")
            
            # Ensure label consistency
            self.df['label'] = self.df['label'].str.lower()
            
            print(f"Dataset loaded with {len(self.df)} records")
            print(f"Class distribution:\n{self.df['label'].value_counts()}")
            
        except Exception as e:
            print(f"Error loading data: {e}")
            # Fallback to sample data
            sample_data = {
                'text': [
                    'WIN FREE PRIZE MONEY NOW!!! Click here to claim',
                    'Meeting scheduled for tomorrow at 3 PM',
                    'URGENT: Your account needs verification',
                    'Hi John, how are you doing today?',
                    'Limited time offer: 50% discount on all products'
                ],
                'label': ['spam', 'ham', 'spam', 'ham', 'spam']
            }
            self.df = pd.DataFrame(sample_data)
            print("Using sample data for demonstration")
    
    def explore_data(self):
        """Perform exploratory data analysis"""
        print("=== EXPLORATORY DATA ANALYSIS ===\n")
        
        # Basic info
        print("Dataset Info:")
        print(self.df.info())
        print("\nFirst 5 rows:")
        print(self.df.head())
        
        # Class distribution
        plt.figure(figsize=(10, 5))
        
        plt.subplot(1, 2, 1)
        class_counts = self.df['label'].value_counts()
        plt.pie(class_counts, labels=class_counts.index, autopct='%1.1f%%')
        plt.title('Class Distribution')
        
        # Text length analysis
        plt.subplot(1, 2, 2)
        self.df['text_length'] = self.df['text'].apply(len)
        sns.histplot(data=self.df, x='text_length', hue='label', kde=True)
        plt.title('Text Length Distribution by Class')
        plt.tight_layout()
        plt.show()
        
        # Summary statistics
        print("\nText Length Statistics by Class:")
        print(self.df.groupby('label')['text_length'].describe())
    
    def preprocess_text(self, text):
        """Preprocess text data: cleaning, tokenization, stemming/lemmatization
        
        Args:
            text (str): Input text to preprocess
            
        Returns:
            str: Preprocessed text
        """
        try:
            # Convert to lowercase
            text = text.lower()
            
            # Remove URLs
            text = re.sub(r'http\S+', '', text)
            
            # Remove special characters but keep some punctuation that might indicate spam
            text = re.sub(r'[^a-zA-Z\s!?]', '', text)
            
            # Remove extra whitespace
            text = re.sub(r'\s+', ' ', text).strip()
            
            # Simple tokenization
            tokens = text.split()
            
            # Remove stopwords
            stop_words = set(stopwords.words('english'))
            tokens = [token for token in tokens if token not in stop_words]
            
            # Keep words that are typical spam indicators
            spam_indicators = {'free', 'win', 'prize', 'money', 'urgent', 'click', 'now', 'limited', 'offer', 'discount'}
            tokens = [token for token in tokens if token not in spam_indicators or len(token) > 2]
            
            # Stemming
            stemmer = PorterStemmer()
            tokens = [stemmer.stem(token) for token in tokens]
            
            return ' '.join(tokens)
            
        except Exception as e:
            print(f"Error in preprocessing: {e}")
            return text.lower().strip()
    
    def preprocess_text(self, text):
        """Preprocess text data with better spam detection features"""
        try:
            # Convert to lowercase
            text = text.lower()
            
            # Count spam indicators before cleaning (for feature engineering)
            spam_indicators = ['free', 'win', 'prize', 'money', 'urgent', 'click', 'now', 
                            'limited', 'offer', 'discount', 'cash', 'reward', 'bonus',
                            'guaranteed', 'risk-free', 'winner', 'selected', 'congratulations']
            
            # Check for ALL CAPS words (common in spam)
            all_caps_words = [word for word in text.split() if word.isupper() and len(word) > 2]
            all_caps_count = len(all_caps_words)
            
            # Check for excessive punctuation
            exclamation_count = text.count('!')
            question_count = text.count('?')
            
            # Remove URLs
            text = re.sub(r'http\S+', '', text)
            
            # Remove special characters but keep some punctuation
            text = re.sub(r'[^a-zA-Z\s!?]', '', text)
            
            # Remove extra whitespace
            text = re.sub(r'\s+', ' ', text).strip()
            
            # Simple tokenization
            tokens = text.split()
            
            # Remove stopwords but keep spam indicators
            stop_words = set(stopwords.words('english'))
            tokens = [token for token in tokens if token not in stop_words or token in spam_indicators]
            
            # Add spam indicator features as additional tokens
            for indicator in spam_indicators:
                if indicator in text:
                    tokens.append(f'spam_indicator_{indicator}')
            
            # Add punctuation features
            if exclamation_count > 2:
                tokens.append('multiple_exclamations')
            if question_count > 2:
                tokens.append('multiple_questions')
            if all_caps_count > 1:
                tokens.append('all_caps_words')
            
            # Stemming
            stemmer = PorterStemmer()
            tokens = [stemmer.stem(token) for token in tokens]
            
            return ' '.join(tokens)
            
        except Exception as e:
            print(f"Error in preprocessing: {e}")
            return text.lower().strip()
    
    def create_features(self, vectorizer_type='tfidf'):
        """Convert text to numerical features using vectorization
        
        Args:
            vectorizer_type (str): 'tfidf' or 'count' for vectorization method
        """
        print(f"Creating features using {vectorizer_type} vectorizer...")
        
        # Choose vectorizer
        if vectorizer_type.lower() == 'tfidf':
            self.vectorizer = TfidfVectorizer(
                max_features=5000,
                ngram_range=(1, 2),
                stop_words='english'
            )
        else:
            self.vectorizer = CountVectorizer(
                max_features=5000,
                ngram_range=(1, 2),
                stop_words='english'
            )
        
        # Fit and transform the text data
        X = self.vectorizer.fit_transform(self.df['cleaned_text'])
        y = self.df['label_numeric']
        
        # Split the data
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"Feature creation completed! Shape: {X.shape}")
    
    def train_models(self):
        """Train multiple machine learning models"""
        print("=== MODEL TRAINING ===\n")
        
        # Define models to train
        models = {
            'Naive Bayes': MultinomialNB(),
            'Logistic Regression': LogisticRegression(
                max_iter=1000, 
                random_state=42,
                class_weight='balanced'
            ),
            'SVM': SVC(
                kernel='linear',
                probability=True,
                random_state=42,
                class_weight='balanced'
            )
        }
        
        # Train each model
        for name, model in models.items():
            print(f"Training {name}...")
            
            # Cross-validation
            cv = StratifiedKFold(n_splits=5)
            cv_scores = cross_val_score(model, self.X_train, self.y_train, 
                                      cv=cv, scoring='accuracy')
            
            # Train on full training set
            model.fit(self.X_train, self.y_train)
            
            # Store model and scores
            self.models[name] = {
                'model': model,
                'cv_mean_accuracy': cv_scores.mean(),
                'cv_std_accuracy': cv_scores.std()
            }
            
            print(f"  Cross-val Accuracy: {cv_scores.mean():.3f} (±{cv_scores.std():.3f})")
    
    def evaluate_models(self):
        """Evaluate all trained models and select the best one"""
        print("\n=== MODEL EVALUATION ===\n")
        
        results = []
        
        for name, model_info in self.models.items():
            model = model_info['model']
            
            # Predictions
            y_pred = model.predict(self.X_test)
            y_pred_proba = model.predict_proba(self.X_test)[:, 1] if hasattr(model, 'predict_proba') else None
            
            # Calculate metrics
            accuracy = accuracy_score(self.y_test, y_pred)
            precision = precision_score(self.y_test, y_pred)
            recall = recall_score(self.y_test, y_pred)
            f1 = f1_score(self.y_test, y_pred)
            
            # Store results
            results.append({
                'Model': name,
                'Accuracy': accuracy,
                'Precision': precision,
                'Recall': recall,
                'F1-Score': f1,
                'CV Accuracy': model_info['cv_mean_accuracy']
            })
            
            # Print results
            print(f"{name}:")
            print(f"  Accuracy:  {accuracy:.3f}")
            print(f"  Precision: {precision:.3f}")
            print(f"  Recall:    {recall:.3f}")
            print(f"  F1-Score:  {f1:.3f}")
            print()
        
        # Create results dataframe
        results_df = pd.DataFrame(results)
        print("Comparative Model Performance:")
        print(results_df.round(3))
        
        # Select best model based on F1-score
        best_model_idx = results_df['F1-Score'].idxmax()
        self.best_model = self.models[results_df.loc[best_model_idx, 'Model']]['model']
        best_model_name = results_df.loc[best_model_idx, 'Model']
        
        print(f"\nBest model: {best_model_name} (F1-Score: {results_df.loc[best_model_idx, 'F1-Score']:.3f})")
        
        return results_df
    
    def create_visualizations(self):
        """Create comprehensive visualizations"""
        print("\n=== DATA VISUALIZATIONS ===\n")
        
        # 1. Word Clouds for spam and ham
        self._create_wordclouds()
        
        # 2. Confusion Matrix for best model
        self._plot_confusion_matrix()
        
        # 3. ROC Curve
        self._plot_roc_curve()
    
    def _create_wordclouds(self):
        """Generate word clouds for spam and ham messages"""
        print("Generating Word Clouds...")
        
        # Separate spam and ham messages
        spam_text = ' '.join(self.df[self.df['label'] == 'spam']['cleaned_text'])
        ham_text = ' '.join(self.df[self.df['label'] == 'ham']['cleaned_text'])
        
        plt.figure(figsize=(15, 7))
        
        # Spam word cloud
        plt.subplot(1, 2, 1)
        wordcloud_spam = WordCloud(
            width=600, 
            height=400, 
            background_color='white',
            colormap='Reds'
        ).generate(spam_text)
        plt.imshow(wordcloud_spam)
        plt.title('Spam Messages Word Cloud')
        plt.axis('off')
        
        # Ham word cloud
        plt.subplot(1, 2, 2)
        wordcloud_ham = WordCloud(
            width=600, 
            height=400, 
            background_color='white',
            colormap='Blues'
        ).generate(ham_text)
        plt.imshow(wordcloud_ham)
        plt.title('Ham Messages Word Cloud')
        plt.axis('off')
        
        plt.tight_layout()
        plt.show()
    
    def _plot_confusion_matrix(self):
        """Plot confusion matrix for the best model"""
        if self.best_model is None:
            print("No best model selected yet.")
            return
        
        y_pred = self.best_model.predict(self.X_test)
        cm = confusion_matrix(self.y_test, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Ham', 'Spam'], 
                   yticklabels=['Ham', 'Spam'])
        plt.title('Confusion Matrix - Best Model')
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        plt.show()
    
    def _plot_roc_curve(self):
        """Plot ROC curve for the best model"""
        if self.best_model is None or not hasattr(self.best_model, 'predict_proba'):
            print("ROC curve not available for this model.")
            return
        
        y_pred_proba = self.best_model.predict_proba(self.X_test)[:, 1]
        fpr, tpr, _ = roc_curve(self.y_test, y_pred_proba)
        roc_auc = auc(fpr, tpr)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                label=f'ROC curve (AUC = {roc_auc:.2f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC) Curve')
        plt.legend(loc="lower right")
        plt.show()
    
    def save_model(self, filename='spam_classifier_model.joblib'):
        """Save the best model and vectorizer
        
        Args:
            filename (str): Name of the file to save the model
        """
        if self.best_model is None or self.vectorizer is None:
            print("No model or vectorizer to save.")
            return
        
        # Create a dictionary with both model and vectorizer
        model_data = {
            'model': self.best_model,
            'vectorizer': self.vectorizer,
            'feature_names': self.vectorizer.get_feature_names_out()
        }
        
        # Save using joblib
        joblib.dump(model_data, filename)
        print(f"Model saved as {filename}")
    
    def load_model(self, filename='spam_classifier_model.joblib'):
        """Load a saved model
        
        Args:
            filename (str): Name of the file to load the model from
        """
        try:
            model_data = joblib.load(filename)
            self.best_model = model_data['model']
            self.vectorizer = model_data['vectorizer']
            print(f"Model loaded from {filename}")
        except Exception as e:
            print(f"Error loading model: {e}")
    
    def predict_text(self, text):
        """Predict whether a given text is spam or ham
        
        Args:
            text (str): Input text to classify
            
        Returns:
            dict: Prediction results with confidence scores
        """
        if self.best_model is None or self.vectorizer is None:
            print("Please train or load a model first.")
            return None
        
        # Preprocess the text
        cleaned_text = self.preprocess_text(text)
        
        # Transform using the saved vectorizer
        text_vectorized = self.vectorizer.transform([cleaned_text])
        
        # Predict
        prediction = self.best_model.predict(text_vectorized)[0]
        prediction_proba = self.best_model.predict_proba(text_vectorized)[0]
        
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