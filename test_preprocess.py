from spam_classifier import SpamEmailClassifier

def test_preprocessing():
    print("=== TESTING PREPROCESSING ===")
    
    classifier = SpamEmailClassifier()
    classifier.load_data()
    
    # Test preprocessing on a single sample first
    sample_text = "WIN FREE PRIZE MONEY NOW!!! Click here to claim"
    print(f"Original text: {sample_text}")
    
    processed_text = classifier.preprocess_text(sample_text)
    print(f"Processed text: {processed_text}")
    
    print("✓ Preprocessing test completed successfully!")

if __name__ == "__main__":
    test_preprocessing()