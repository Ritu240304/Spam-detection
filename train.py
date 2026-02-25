"""
Training Module for Spam Detection System

This module contains the complete ML pipeline:
- Data loading and preprocessing
- Feature extraction using TF-IDF
- Model training with Multinomial Naive Bayes
- Model evaluation and saving
"""

import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from preprocessing import clean_text

def load_data():
    """
    Load the SMS Spam Collection dataset
    
    Returns:
        tuple: (messages, labels)
    """
    try:
        # Load the dataset
        df = pd.read_csv('dataset/SMSSpamCollection', sep='\t', header=None, names=['label', 'message'])
        
        print(f"Dataset shape: {df.shape}")
        print(f"Class distribution:\n{df['label'].value_counts()}")
        
        # Convert labels to binary (not_spam=0, spam=1)
        df['label'] = df['label'].map({'ham': 0, 'spam': 1})
        
        # Check for any missing values
        if df.isnull().sum().sum() > 0:
            print("Warning: Missing values found. Dropping rows with missing values.")
            df = df.dropna()
        
        return df['message'], df['label']
    except FileNotFoundError:
        print("Error: Dataset file not found. Please ensure 'dataset/SMSSpamCollection' exists.")
        return None, None
    except Exception as e:
        print(f"Error loading data: {e}")
        return None, None

def preprocess_data(messages):
    """
    Preprocess all messages with error handling
    
    Args:
        messages (pd.Series): Raw messages
        
    Returns:
        pd.Series: Preprocessed messages
    """
    try:
        print("Preprocessing messages...")
        
        # Handle empty or None values
        messages = messages.fillna('')
        
        # Apply preprocessing with error handling
        preprocessed_messages = messages.apply(lambda x: clean_text(str(x)) if x else '')
        
        # Remove empty messages after preprocessing
        mask = preprocessed_messages.str.strip() != ''
        preprocessed_messages = preprocessed_messages[mask]
        
        print(f"Messages after preprocessing: {len(preprocessed_messages)}")
        
        return preprocessed_messages
    except Exception as e:
        print(f"Error in preprocessing: {e}")
        return messages

def extract_features(X_train, X_test):
    """
    Extract TF-IDF features from text data
    
    Args:
        X_train (pd.Series): Training messages
        X_test (pd.Series): Test messages
        
    Returns:
        tuple: (X_train_tfidf, X_test_tfidf, vectorizer)
    """
    print("Extracting TF-IDF features...")
    
    # Initialize TF-IDF Vectorizer
    vectorizer = TfidfVectorizer(
        max_features=5000,        # Use top 5000 features
        ngram_range=(1, 2),       # Use unigrams and bigrams
        min_df=2,                 # Ignore terms that appear in less than 2 documents
        max_df=0.95               # Ignore terms that appear in more than 95% of documents
    )
    
    # Fit and transform training data
    X_train_tfidf = vectorizer.fit_transform(X_train)
    
    # Transform test data
    X_test_tfidf = vectorizer.transform(X_test)
    
    print(f"Feature matrix shape - Training: {X_train_tfidf.shape}")
    print(f"Feature matrix shape - Test: {X_test_tfidf.shape}")
    
    return X_train_tfidf, X_test_tfidf, vectorizer

def train_model(X_train, y_train):
    """
    Train Multinomial Naive Bayes classifier
    
    Args:
        X_train (sparse matrix): Training features
        y_train (pd.Series): Training labels
        
    Returns:
        MultinomialNB: Trained model
    """
    print("Training Multinomial Naive Bayes model...")
    
    # Initialize and train the model
    model = MultinomialNB(alpha=0.1)  # Laplace smoothing parameter
    model.fit(X_train, y_train)
    
    print("Model training completed!")
    
    return model

def evaluate_model(model, X_test, y_test):
    """
    Evaluate the trained model
    
    Args:
        model: Trained model
        X_test (sparse matrix): Test features
        y_test (pd.Series): Test labels
        
    Returns:
        dict: Evaluation metrics
    """
    print("Evaluating model...")
    
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    print(f"\nModel Performance Metrics:")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")
    
    # Print detailed classification report
    print(f"\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Not Spam', 'Spam']))
    
    # Generate confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    
    # Plot confusion matrix
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Not Spam', 'Spam'], 
                yticklabels=['Not Spam', 'Spam'])
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'confusion_matrix': cm
    }

def save_model(model, vectorizer):
    """
    Save the trained model and vectorizer with error handling
    
    Args:
        model: Trained model
        vectorizer: Fitted TF-IDF vectorizer
    """
    try:
        print("Saving model and vectorizer...")
        
        # Save the model
        with open('model.pkl', 'wb') as f:
            pickle.dump(model, f)
        
        # Save the vectorizer
        with open('vectorizer.pkl', 'wb') as f:
            pickle.dump(vectorizer, f)
        
        print("Model and vectorizer saved successfully!")
    except Exception as e:
        print(f"Error saving model: {e}")

def main():
    """
    Main training pipeline with error handling
    """
    print("=" * 50)
    print("SPAM DETECTION MODEL TRAINING")
    print("=" * 50)
    
    # Load data
    messages, labels = load_data()
    
    if messages is None or labels is None:
        print("Failed to load data. Exiting.")
        return None, None, None
    
    # Preprocess data
    preprocessed_messages = preprocess_data(messages)
    
    if len(preprocessed_messages) == 0:
        print("No valid messages after preprocessing. Exiting.")
        return None, None, None
    
    # Align labels with preprocessed messages
    labels = labels[preprocessed_messages.index]
    
    # Split data into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        preprocessed_messages, labels, 
        test_size=0.2, 
        random_state=42, 
        stratify=labels
    )
    
    print(f"\nData split:")
    print(f"Training set: {len(X_train)} samples")
    print(f"Test set: {len(X_test)} samples")
    
    # Extract features
    X_train_tfidf, X_test_tfidf, vectorizer = extract_features(X_train, X_test)
    
    # Train model
    model = train_model(X_train_tfidf, y_train)
    
    # Evaluate model
    metrics = evaluate_model(model, X_test_tfidf, y_test)
    
    # Save model and vectorizer
    save_model(model, vectorizer)
    
    print("\n" + "=" * 50)
    print("TRAINING COMPLETED SUCCESSFULLY!")
    print("=" * 50)
    
    return model, vectorizer, metrics

if __name__ == "__main__":
    model, vectorizer, metrics = main()
