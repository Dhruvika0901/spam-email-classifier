import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import joblib
import re
import requests
import zipfile
import io

def train_final_model():
    print("=== FINAL IMPROVED MODEL ===")
    
    # Load data
    try:
        print("Downloading dataset...")
        url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip"
        response = requests.get(url)
        zip_file = zipfile.ZipFile(io.BytesIO(response.content))
        
        with zip_file.open('SMSSpamCollection') as f:
            df = pd.read_csv(f, sep='\t', header=None, names=['label', 'text'])
        
        print("Dataset loaded successfully!")
        
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        return
    
    df['label'] = df['label'].str.lower()
    df['label_numeric'] = df['label'].map({'ham': 0, 'spam': 1})
    
    # Enhanced preprocessing specifically for spam detection
    def enhanced_preprocess(text):
        text = text.lower()
        
        # Keep numbers and currency symbols (spam often has prices)
        text = re.sub(r'[^a-zA-Z0-9\s$£€!?]', '', text)
        
        # Add spam indicators as features
        spam_indicators = [
            'free', 'win', 'prize', 'money', 'cash', 'reward', 'bonus',
            'urgent', 'important', 'alert', 'warning', 'verify',
            'click', 'now', 'today', 'immediately', 'instant',
            'limited', 'offer', 'discount', 'sale', 'deal',
            'guarantee', 'risk-free', 'winner', 'selected', 'congrat',
            'only', 'just', 'act now', 'don\'t miss', 'last chance'
        ]
        
        processed_text = text
        
        # Add spam indicator tags
        for indicator in spam_indicators:
            if indicator in text:
                processed_text += f" spam_keyword_{indicator}"
        
        # Add punctuation features
        if text.count('!') > 1:
            processed_text += " multiple_exclamation"
        if text.count('?') > 1:
            processed_text += " multiple_question"
        if text.count('$') > 0:
            processed_text += " contains_dollar"
        
        # Add ALL CAPS detection
        all_caps_words = [word for word in text.split() if word.isupper() and len(word) > 2]
        if len(all_caps_words) > 0:
            processed_text += " all_caps_present"
        
        return processed_text
    
    df['processed_text'] = df['text'].apply(enhanced_preprocess)
    
    # Vectorize with more features
    vectorizer = TfidfVectorizer(
        max_features=3000,
        ngram_range=(1, 3),  # Include trigrams
        stop_words='english',
        min_df=2,  # Ignore terms that appear in only 1 document
        max_df=0.8  # Ignore terms that appear in more than 80% of documents
    )
    
    X = vectorizer.fit_transform(df['processed_text'])
    y = df['label_numeric']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Train model with better parameters
    model = LogisticRegression(
        max_iter=2000,
        class_weight={0: 1, 1: 3},  # Give more weight to spam class
        random_state=42,
        C=0.5,
        solver='liblinear'
    )
    
    model.fit(X_train, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    print(f"Accuracy: {accuracy:.3f}")
    print(f"Precision: {precision:.3f}")
    print(f"Recall: {recall:.3f}")
    print(f"F1-Score: {f1:.3f}")
    
    # Test on our problem messages
    print("\n=== TESTING PROBLEM MESSAGES ===")
    problem_messages = [
        "URGENT: Your account needs verification immediately",
        "Earn $5000 weekly working from home, no experience needed",
        "Limited time offer: 80% discount on all products!!!"
    ]
    
    for msg in problem_messages:
        processed = enhanced_preprocess(msg)
        vectorized = vectorizer.transform([processed])
        prediction = model.predict(vectorized)[0]
        proba = model.predict_proba(vectorized)[0]
        print(f"'{msg}' -> {'SPAM' if prediction == 1 else 'HAM'} "
              f"(SPAM: {proba[1]:.2%}, HAM: {proba[0]:.2%})")
    
    # Save
    model_data = {
        'model': model,
        'vectorizer': vectorizer
    }
    
    joblib.dump(model_data, 'spam_classifier_model.joblib')
    print("✓ Final improved model saved!")

if __name__ == "__main__":
    train_final_model()