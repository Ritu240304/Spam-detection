"""
Text Preprocessing Module for Spam Detection

This module contains functions for preprocessing text data including:
- Converting to lowercase
- Removing punctuation
- Removing stopwords
- Tokenization
"""

import re
import string
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# Download required NLTK data (run once)
import nltk
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab')

def preprocess_text(text):
    """
    Preprocess text by applying multiple cleaning steps
    
    Args:
        text (str): Input text to preprocess
        
    Returns:
        str: Preprocessed text
    """
    # Convert to lowercase
    text = text.lower()
    
    # Remove punctuation
    text = remove_punctuation(text)
    
    # Remove stopwords
    text = remove_stopwords(text)
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text

def remove_punctuation(text):
    """
    Remove punctuation from text
    
    Args:
        text (str): Input text
        
    Returns:
        str: Text without punctuation
    """
    # Create translation table to remove punctuation
    translator = str.maketrans('', '', string.punctuation)
    return text.translate(translator)

def remove_stopwords(text):
    """
    Remove stopwords from text
    
    Args:
        text (str): Input text
        
    Returns:
        str: Text without stopwords
    """
    # Get English stopwords
    stop_words = set(stopwords.words('english'))
    
    # Tokenize text
    words = word_tokenize(text)
    
    # Filter out stopwords
    filtered_words = [word for word in words if word not in stop_words]
    
    # Join back to string
    return ' '.join(filtered_words)

def tokenize_text(text):
    """
    Tokenize text into words
    
    Args:
        text (str): Input text
        
    Returns:
        list: List of tokens
    """
    return word_tokenize(text)

def clean_text(text):
    """
    Comprehensive text cleaning function
    
    Args:
        text (str): Input text
        
    Returns:
        str: Cleaned text
    """
    # Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    
    # Remove email addresses
    text = re.sub(r'\S+@\S+', '', text)
    
    # Remove numbers
    text = re.sub(r'\d+', '', text)
    
    # Remove special characters (except spaces)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    
    # Apply preprocessing
    text = preprocess_text(text)
    
    return text

if __name__ == "__main__":
    # Example usage
    sample_text = "Hello! This is a SAMPLE text with punctuation, numbers 123, and STOPWORDS."
    print("Original text:", sample_text)
    print("Preprocessed text:", preprocess_text(sample_text))
    print("Cleaned text:", clean_text(sample_text))
