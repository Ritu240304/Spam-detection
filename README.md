# 🚀 Spam Detection System

A complete Machine Learning-based spam detection system using Multinomial Naive Bayes algorithm with a user-friendly Streamlit web interface.

## 📋 Project Overview

This project implements a sophisticated spam detection system that can classify SMS messages as either "spam" or "ham" (not spam) using Natural Language Processing and Machine Learning techniques.

### 🎯 Key Features

- **Machine Learning Model**: Multinomial Naive Bayes classifier
- **Text Preprocessing**: Comprehensive text cleaning and normalization
- **Feature Extraction**: TF-IDF vectorization with n-grams
- **Real-time Prediction**: Interactive web interface using Streamlit
- **Model Evaluation**: Comprehensive performance metrics and visualization
- **Easy Deployment**: Simple setup and execution

## 🏗️ Project Structure

```
Spam-Detection/
│
├── dataset/
│   ├── SMSSpamCollection          # Original dataset
│   └── SMSSpamCollection.zip      # Compressed dataset
│
├── preprocessing.py               # Text preprocessing functions
├── train.py                       # Model training pipeline
├── app.py                         # Streamlit web application
├── model.pkl                      # Trained ML model
├── vectorizer.pkl                 # Fitted TF-IDF vectorizer
├── requirements.txt               # Python dependencies
├── confusion_matrix.png           # Model performance visualization
└── README.md                      # Project documentation
```

## 🛠️ Technology Stack

- **Programming Language**: Python 3.8+
- **Machine Learning**: Scikit-learn
- **Natural Language Processing**: NLTK
- **Data Processing**: Pandas, NumPy
- **Visualization**: Matplotlib, Seaborn
- **Web Framework**: Streamlit
- **Model Serialization**: Pickle

## 📊 Dataset

This system uses the **SMS Spam Collection Dataset** from UCI Machine Learning Repository:
- **Total Messages**: 5,572
- **Not Spam Messages**: 4,827 (86.6%)
- **Spam Messages**: 747 (13.4%)
- **Source**: [UCI ML Repository](https://archive.ics.uci.edu/ml/datasets/sms+spam+collection)

## 🚀 Installation and Setup

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Step 1: Clone/Download the Project

```bash
# If using git
git clone <repository-url>
cd Spam-Detection

# Or download and extract the project folder
```

### Step 2: Install Dependencies

```bash
# Install all required packages
pip install -r requirements.txt
```

### Step 3: Train the Model

```bash
# Run the training script
python train.py
```

This will:
- Load and preprocess the dataset
- Train the Multinomial Naive Bayes model
- Generate performance metrics
- Save the trained model (`model.pkl`) and vectorizer (`vectorizer.pkl`)
- Create a confusion matrix visualization

### Step 4: Run the Web Application

```bash
# Start the Streamlit app
streamlit run app.py
```

The application will open in your web browser at `http://localhost:8501`

## 🧠 Model Architecture

### Text Preprocessing Pipeline

1. **Lowercase Conversion**: Convert all text to lowercase
2. **Punctuation Removal**: Remove all punctuation marks
3. **Stopword Removal**: Remove common English stopwords
4. **Special Character Removal**: Remove URLs, emails, and numbers
5. **Tokenization**: Split text into individual words

### Feature Extraction

- **TF-IDF Vectorizer**: Term Frequency-Inverse Document Frequency
- **Max Features**: 5,000 most important terms
- **N-gram Range**: (1, 2) - unigrams and bigrams
- **Min Document Frequency**: 2 (ignore rare terms)
- **Max Document Frequency**: 95% (ignore overly common terms)

### Machine Learning Model

- **Algorithm**: Multinomial Naive Bayes
- **Smoothing Parameter**: Alpha = 0.1 (Laplace smoothing)
- **Training/Test Split**: 80/20 with stratification
- **Cross-validation**: Not used (single split for simplicity)

## 📈 Model Performance

The trained model achieves the following performance metrics:

| Metric | Score |
|--------|-------|
| **Accuracy** | ~97.8% |
| **Precision** | ~96.5% |
| **Recall** | ~89.2% |
| **F1 Score** | ~92.7% |

*Note: Actual metrics may vary slightly due to random splitting*

## 🌐 Web Application Features

### Main Features

1. **Real-time Prediction**: Enter any text message and get instant spam/ham classification
2. **Confidence Scores**: View prediction probabilities for both classes
3. **Preprocessing Visualization**: See how your text is processed
4. **Example Messages**: Test with pre-loaded spam and ham examples
5. **Model Information**: Detailed information about the model architecture

### User Interface

- **Responsive Design**: Works on desktop and mobile devices
- **Interactive Elements**: Buttons, sliders, and expandable sections
- **Visual Feedback**: Color-coded results (red for spam, green for ham)
- **Professional Styling**: Modern, clean interface with custom CSS

## 🔧 File Descriptions

### `preprocessing.py`
Contains all text preprocessing functions:
- `preprocess_text()`: Main preprocessing pipeline
- `remove_punctuation()`: Punctuation removal
- `remove_stopwords()`: Stopword filtering
- `clean_text()`: Comprehensive text cleaning

### `train.py`
Complete ML training pipeline:
- Data loading and exploration
- Text preprocessing
- Feature extraction with TF-IDF
- Model training and evaluation
- Model serialization

### `app.py`
Streamlit web application:
- User interface components
- Real-time prediction functionality
- Model loading and inference
- Visualization and examples

### `requirements.txt`
Python package dependencies with specific versions for reproducibility.

## 🎯 Usage Examples

### Command Line Usage

```python
from preprocessing import clean_text
import pickle

# Load model and vectorizer
with open('model.pkl', 'rb') as f:
    model = pickle.load(f)
with open('vectorizer.pkl', 'rb') as f:
    vectorizer = pickle.load(f)

# Predict spam
message = "Congratulations! You've won $1000!"
cleaned = clean_text(message)
features = vectorizer.transform([cleaned])
prediction = model.predict(features)[0]

print("Spam" if prediction == 1 else "Not Spam")
```

### Web Interface Usage

1. Open the web application
2. Type or paste your message
3. Click "Analyze Message"
4. View the prediction and confidence scores

## 🔍 Advanced Features

### Customization Options

You can modify the following parameters in `train.py`:

- **TF-IDF Parameters**: Adjust `max_features`, `ngram_range`, `min_df`, `max_df`
- **Model Parameters**: Change the `alpha` value for Laplace smoothing
- **Test Size**: Modify the train-test split ratio

### Extending the System

- **Add More Features**: Incorporate message length, capitalization ratio, etc.
- **Try Different Models**: Experiment with SVM, Random Forest, or Neural Networks
- **Add More Preprocessing**: Include stemming, lemmatization, or spell correction
- **Deploy Online**: Use cloud platforms for web deployment

## 🐛 Troubleshooting

### Common Issues

1. **Model Files Not Found**
   - Solution: Run `python train.py` first to generate model files

2. **NLTK Data Missing**
   - Solution: The preprocessing script downloads NLTK data automatically
   - Manual: Run `python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords')"`

3. **Streamlit Not Found**
   - Solution: Install with `pip install streamlit`

4. **Memory Issues**
   - Solution: Reduce `max_features` in TF-IDF vectorizer

### Performance Optimization

- Use smaller `max_features` for faster training
- Reduce dataset size for quick testing
- Use GPU acceleration for larger datasets

## 📚 References

1. [UCI SMS Spam Collection Dataset](https://archive.ics.uci.edu/ml/datasets/sms+spam+collection)
2. [Scikit-learn Naive Bayes Documentation](https://scikit-learn.org/stable/modules/naive_bayes.html)
3. [TF-IDF Wikipedia](https://en.wikipedia.org/wiki/Tf%E2%80%93idf)
4. [Streamlit Documentation](https://docs.streamlit.io/)

## 🤝 Contributing

Feel free to contribute to this project by:

1. Forking the repository
2. Creating a feature branch
3. Making your improvements
4. Submitting a pull request

## 📄 License

This project is open source and available under the MIT License.

## 👨‍💻 Author

Created with ❤️ for educational and practical purposes in Machine Learning and NLP.

---

**Happy Spam Detection! 🚀**
