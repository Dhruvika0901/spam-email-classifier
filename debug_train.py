from spam_classifier import SpamEmailClassifier

def debug_training():
    print("=== DEBUG TRAINING ===")
    
    # Step 1: Initialize
    print("1. Initializing classifier...")
    classifier = SpamEmailClassifier()
    
    # Step 2: Load data
    print("2. Loading data...")
    classifier.load_data()
    
    # Step 3: Preprocess
    print("3. Preprocessing data...")
    classifier.preprocess_data()
    
    # Step 4: Create features
    print("4. Creating features...")
    classifier.create_features()
    
    # Step 5: Train models
    print("5. Training models...")
    classifier.train_models()
    
    # Step 6: Evaluate
    print("6. Evaluating models...")
    classifier.evaluate_models()
    
    # Step 7: Save model
    print("7. Saving model...")
    classifier.save_model()
    
    print("=== TRAINING COMPLETED SUCCESSFULLY ===")

if __name__ == "__main__":
    debug_training()