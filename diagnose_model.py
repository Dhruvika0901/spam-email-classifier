from spam_classifier import SpamEmailClassifier
import joblib

def diagnose_model():
    print("=== MODEL DIAGNOSIS ===")
    
    # Test some obvious spam messages
    test_spam_messages = [
        "WIN FREE PRIZE MONEY NOW!!! Click here to claim",
        "URGENT: Your account needs verification immediately",
        "You've won a $1000 gift card! Click NOW to claim",
        "Earn $5000 weekly working from home, no experience needed",
        "Limited time offer: 80% discount on all products!!!"
    ]
    
    # Test some obvious ham messages
    test_ham_messages = [
        "Meeting scheduled for tomorrow at 3 PM in conference room",
        "Hi John, how are you doing today?",
        "Please review the attached document and provide feedback",
        "Lunch tomorrow at 12:30? Let me know if that works",
        "Project update: The deliverables are on track for Friday"
    ]
    
    # Load the model
    try:
        model_data = joblib.load('spam_classifier_model.joblib')
        model = model_data['model']
        vectorizer = model_data['vectorizer']
        print("✓ Model loaded successfully")
    except:
        print("✗ Model not found. Please train first.")
        return
    
    # Test spam messages
    print("\n=== TESTING SPAM MESSAGES ===")
    for i, message in enumerate(test_spam_messages, 1):
        cleaned_text = message.lower()
        text_vectorized = vectorizer.transform([cleaned_text])
        prediction = model.predict(text_vectorized)[0]
        prediction_proba = model.predict_proba(text_vectorized)[0]
        
        print(f"{i}. {message}")
        print(f"   Prediction: {'SPAM' if prediction == 1 else 'HAM'}")
        print(f"   Confidence: {max(prediction_proba):.2%}")
        print(f"   Probabilities: HAM {prediction_proba[0]:.2%}, SPAM {prediction_proba[1]:.2%}")
        print()
    
    # Test ham messages
    print("=== TESTING HAM MESSAGES ===")
    for i, message in enumerate(test_ham_messages, 1):
        cleaned_text = message.lower()
        text_vectorized = vectorizer.transform([cleaned_text])
        prediction = model.predict(text_vectorized)[0]
        prediction_proba = model.predict_proba(text_vectorized)[0]
        
        print(f"{i}. {message}")
        print(f"   Prediction: {'SPAM' if prediction == 1 else 'HAM'}")
        print(f"   Confidence: {max(prediction_proba):.2%}")
        print(f"   Probabilities: HAM {prediction_proba[0]:.2%}, SPAM {prediction_proba[1]:.2%}")
        print()

if __name__ == "__main__":
    diagnose_model()