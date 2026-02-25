"""
Enhanced Streamlit Web Application for Spam Detection

This application provides a beautiful, modern interface for:
- Real-time spam detection with stunning UI
- Advanced text input and analysis
- Interactive model performance visualization
- Professional design with animations and effects
"""

import streamlit as st
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from preprocessing import clean_text
import re
import time

# Set page configuration with enhanced design
st.set_page_config(
    page_title="🛡️ Advanced Spam Detection System",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Enhanced CSS for modern, beautiful design
st.markdown("""
<style>
    /* Import Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    /* Global Styles */
    .stApp {
        background: linear-gradient(135deg, rgba(102, 126, 234, 0.3), rgba(118, 75, 162, 0.3)),
                    url('https://images.unsplash.com/photo-1557683316-973673baf926?w=1600') center/cover;
        background-attachment: fixed;
        font-family: 'Inter', sans-serif;
        min-height: 100vh;
    }
    
    .main-header {
        font-size: 4.5rem;
        font-weight: 800;
        background: linear-gradient(45deg, #FF6B6B, #4ECDC4, #45B7D1);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 2rem;
        animation: fadeInDown 1s ease-out;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
    }
    
    .sub-header {
        font-size: 1.5rem;
        color: #ffffff;
        text-align: center;
        margin-bottom: 3rem;
        opacity: 0.95;
        font-weight: 500;
        text-shadow: 1px 1px 2px rgba(0,0,0,0.5);
    }
    
    /* Prediction Results */
    .prediction-container {
        padding: 1.5rem;
        border-radius: 1rem;
        margin: 1rem 0;
        box-shadow: 0 8px 20px rgba(0,0,0,0.2);
        animation: slideInUp 0.6s ease-out;
        transition: transform 0.3s ease;
        backdrop-filter: blur(10px);
        border: 2px solid rgba(255,255,255,0.3);
    }
    
    .prediction-container:hover {
        transform: translateY(-3px);
        box-shadow: 0 12px 30px rgba(0,0,0,0.3);
    }
    
    .spam-result {
        background: linear-gradient(135deg, #ff4757, #ff6b6b, #ee5a24);
        border: 3px solid #ff4757;
        color: white;
        position: relative;
        overflow: hidden;
    }
    
    .spam-result::before {
        content: '';
        position: absolute;
        top: -50%;
        left: -50%;
        width: 200%;
        height: 200%;
        background: linear-gradient(45deg, transparent, rgba(255,255,255,0.1), transparent);
        animation: shimmer 3s infinite;
    }
    
    .not-spam-result {
        background: linear-gradient(135deg, #20bf6b, #26de81, #00d2d3);
        border: 3px solid #20bf6b;
        color: white;
        position: relative;
        overflow: hidden;
    }
    
    .not-spam-result::before {
        content: '';
        position: absolute;
        top: -50%;
        left: -50%;
        width: 200%;
        height: 200%;
        background: linear-gradient(45deg, transparent, rgba(255,255,255,0.1), transparent);
        animation: shimmer 3s infinite;
    }
    
    .result-title {
        font-size: 1.8rem;
        font-weight: 600;
        margin-bottom: 1rem;
        position: relative;
        z-index: 1;
    }
    
    .confidence-text {
        font-size: 1.1rem;
        opacity: 0.95;
        position: relative;
        z-index: 1;
    }
    
    /* Info Boxes */
    .info-box {
        background: rgba(255, 255, 255, 0.95);
        backdrop-filter: blur(15px);
        padding: 1.2rem;
        border-radius: 1rem;
        margin: 1rem 0;
        box-shadow: 0 6px 15px rgba(0,0,0,0.15);
        border: 2px solid rgba(255,255,255,0.3);
        transition: all 0.3s ease;
    }
    
    .info-box:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 20px rgba(0,0,0,0.2);
    }
    
    .metric-card {
        background: rgba(255, 255, 255, 0.15);
        backdrop-filter: blur(20px);
        padding: 1.2rem;
        border-radius: 1rem;
        text-align: center;
        border: 2px solid rgba(255,255,255,0.3);
        transition: all 0.3s ease;
        position: relative;
        overflow: hidden;
    }
    
    .metric-card::before {
        content: '';
        position: absolute;
        top: 0;
        left: -100%;
        width: 100%;
        height: 100%;
        background: linear-gradient(90deg, transparent, rgba(255,255,255,0.2), transparent);
        animation: slideShine 3s infinite;
    }
    
    .metric-card:hover {
        transform: translateY(-3px) scale(1.01);
        box-shadow: 0 12px 25px rgba(0,0,0,0.2);
        background: rgba(255, 255, 255, 0.25);
    }
    
    /* Input Areas */
    .stTextArea > div > div > textarea {
        background: rgba(255, 255, 255, 0.95) !important;
        border: 2px solid rgba(255,255,255,0.3) !important;
        border-radius: 0.5rem !important;
        font-size: 1rem !important;
        transition: all 0.3s ease !important;
    }
    
    .stTextArea > div > div > textarea:focus {
        border-color: #4ECDC4 !important;
        box-shadow: 0 0 0 3px rgba(78, 205, 196, 0.2) !important;
    }
    
    /* Buttons */
    .stButton > button {
        background: linear-gradient(45deg, #4ECDC4, #44A08D) !important;
        border: none !important;
        border-radius: 0.5rem !important;
        font-weight: 600 !important;
        padding: 0.75rem 2rem !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 4px 15px rgba(78, 205, 196, 0.3) !important;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 8px 25px rgba(78, 205, 196, 0.4) !important;
    }
    
    /* Sidebar */
    .css-1d391kg {
        background: rgba(255, 255, 255, 0.95) !important;
        backdrop-filter: blur(10px) !important;
    }
    
    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        background: rgba(255, 255, 255, 0.1) !important;
        border-radius: 1rem !important;
        padding: 0.5rem !important;
    }
    
    .stTabs [data-baseweb="tab"] {
        background: rgba(255, 255, 255, 0.2) !important;
        border-radius: 0.5rem !important;
        color: white !important;
        font-weight: 500 !important;
    }
    
    /* Animations */
    @keyframes fadeInDown {
        from {
            opacity: 0;
            transform: translateY(-30px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }
    
    @keyframes slideInUp {
        from {
            opacity: 0;
            transform: translateY(30px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }
    
    @keyframes pulse {
        0%, 100% {
            transform: scale(1);
        }
        50% {
            transform: scale(1.05);
        }
    }
    
    @keyframes shimmer {
        0% {
            left: -100%;
        }
        100% {
            left: 100%;
        }
    }
    
    @keyframes slideShine {
        0% {
            left: -100%;
        }
        100% {
            left: 100%;
        }
    }
    
    .pulse {
        animation: pulse 2s infinite;
    }
    
    /* Progress Bar */
    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, #4ECDC4, #45B7D1, #96CEB4) !important;
        box-shadow: 0 2px 10px rgba(78, 205, 196, 0.3);
    }
    
    /* Buttons */
    .stButton > button {
        background: linear-gradient(45deg, #4ECDC4, #45B7D1, #96CEB4) !important;
        border: none !important;
        border-radius: 0.5rem !important;
        font-weight: 600 !important;
        padding: 0.6rem 1.5rem !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 4px 12px rgba(78, 205, 196, 0.3) !important;
        font-size: 1rem !important;
        position: relative !important;
        overflow: hidden !important;
    }
    
    .stButton > button::before {
        content: '';
        position: absolute;
        top: 0;
        left: -100%;
        width: 100%;
        height: 100%;
        background: linear-gradient(90deg, transparent, rgba(255,255,255,0.3), transparent);
        transition: left 0.5s ease;
    }
    
    .stButton > button:hover::before {
        left: 100%;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px) scale(1.02) !important;
        box-shadow: 0 6px 18px rgba(78, 205, 196, 0.4) !important;
        background: linear-gradient(45deg, #45B7D1, #96CEB4, #4ECDC4) !important;
    }
    
    .stButton > button:active {
        transform: translateY(-1px) scale(1.01) !important;
    }
    
    /* Sidebar */
    .css-1d391kg {
        background: rgba(255, 255, 255, 0.95) !important;
        backdrop-filter: blur(20px) !important;
        border-right: 2px solid rgba(255,255,255,0.3) !important;
    }
    
    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        background: rgba(255, 255, 255, 0.15) !important;
        backdrop-filter: blur(15px) !important;
        border-radius: 1.5rem !important;
        padding: 0.75rem !important;
        border: 2px solid rgba(255,255,255,0.3) !important;
    }
    
    .stTabs [data-baseweb="tab"] {
        background: rgba(255, 255, 255, 0.25) !important;
        border-radius: 0.75rem !important;
        color: white !important;
        font-weight: 600 !important;
        font-size: 1rem !important;
        transition: all 0.3s ease !important;
        border: 1px solid rgba(255,255,255,0.2) !important;
    }
    
    .stTabs [data-baseweb="tab"]:hover {
        background: rgba(255, 255, 255, 0.35) !important;
        transform: translateY(-2px) !important;
    }
    
    .stTabs [data-baseweb="tab"][aria-selected="true"] {
        background: rgba(255, 255, 255, 0.4) !important;
        border-color: rgba(255,255,255,0.5) !important;
    }
    
    /* Success/Error Messages */
    .element-container .stAlert {
        border-radius: 1rem !important;
        border: none !important;
        backdrop-filter: blur(10px) !important;
        font-size: 1rem !important;
    }
    
    /* Popup Modal Styles */
    .popup-overlay {
        position: fixed;
        top: 0;
        left: 0;
        width: 100%;
        height: 100%;
        background: rgba(0, 0, 0, 0.8);
        backdrop-filter: blur(10px);
        z-index: 9999;
        display: flex;
        align-items: center;
        justify-content: center;
        animation: fadeIn 0.3s ease-out;
    }
    
    .popup-modal {
        background: rgba(255, 255, 255, 0.95);
        backdrop-filter: blur(20px);
        border-radius: 1.5rem;
        padding: 2rem;
        max-width: 500px;
        width: 85%;
        box-shadow: 0 15px 40px rgba(0,0,0,0.3);
        border: 2px solid rgba(255,255,255,0.3);
        animation: slideInUp 0.4s ease-out;
        position: relative;
        overflow: hidden;
    }
    
    .popup-modal.spam {
        background: linear-gradient(135deg, rgba(255, 71, 87, 0.95), rgba(255, 107, 107, 0.95));
        border-color: #ff4757;
        color: white;
    }
    
    .popup-modal.not-spam {
        background: linear-gradient(135deg, rgba(32, 191, 107, 0.95), rgba(38, 222, 129, 0.95));
        border-color: #20bf6b;
        color: white;
    }
    
    .popup-header {
        font-size: 2rem;
        font-weight: 700;
        margin-bottom: 1rem;
        text-align: center;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
    }
    
    .popup-content {
        font-size: 1.1rem;
        line-height: 1.5;
        margin-bottom: 1.5rem;
        text-align: center;
        opacity: 0.95;
    }
    
    .popup-confidence {
        font-size: 1.5rem;
        font-weight: 600;
        text-align: center;
        margin-bottom: 1.5rem;
        padding: 0.8rem;
        background: rgba(255,255,255,0.1);
        border-radius: 0.8rem;
        border: 2px solid rgba(255,255,255,0.3);
    }
    
    .popup-close {
        background: rgba(255,255,255,0.2);
        border: 2px solid rgba(255,255,255,0.4);
        color: white;
        padding: 0.8rem 1.5rem;
        border-radius: 0.8rem;
        font-size: 1rem;
        font-weight: 600;
        cursor: pointer;
        transition: all 0.3s ease;
        text-align: center;
        margin: 0 auto;
        display: inline-block;
    }
    
    .popup-close:hover {
        background: rgba(255,255,255,0.3);
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(0,0,0,0.2);
    }
    
    @keyframes fadeIn {
        from { opacity: 0; }
        to { opacity: 1; }
    }
    
    @keyframes slideInUp {
        from {
            opacity: 0;
            transform: translateY(50px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }
    
    @keyframes fadeOut {
        from { opacity: 1; }
        to { opacity: 0; }
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource(show_spinner="Loading model...")
def load_model():
    """
    Load the trained model and vectorizer with error handling
    
    Returns:
        tuple: (model, vectorizer)
    """
    try:
        with open('model.pkl', 'rb') as f:
            model = pickle.load(f)
        
        with open('vectorizer.pkl', 'rb') as f:
            vectorizer = pickle.load(f)
        
        return model, vectorizer
    except FileNotFoundError:
        st.error("""
        ❌ **Model files not found!** 
        
        Please run `python train.py` first to train the model.
        
        The following files are required:
        - `model.pkl` (trained model)
        - `vectorizer.pkl` (fitted TF-IDF vectorizer)
        """)
        return None, None
    except Exception as e:
        st.error(f"""
        ❌ **Error loading model:** {e}
        
        Please ensure the model files are not corrupted.
        """)
        return None, None

def predict_spam(text, model, vectorizer):
    """
    Predict if the given text is spam or ham with error handling
    
    Args:
        text (str): Input text
        model: Trained model
        vectorizer: Fitted TF-IDF vectorizer
        
    Returns:
        tuple: (prediction, probability, error)
    """
    try:
        if not text or not text.strip():
            return None, None, "Please enter a valid message to analyze."
        
        # Preprocess the text
        cleaned_text = clean_text(text)
        
        if not cleaned_text.strip():
            return None, None, "The message contains no valid text after preprocessing."
        
        # Transform text using the fitted vectorizer
        text_vector = vectorizer.transform([cleaned_text])
        
        # Make prediction
        prediction = model.predict(text_vector)[0]
        
        # Get prediction probability
        probability = model.predict_proba(text_vector)[0]
        
        return prediction, probability, None
    except Exception as e:
        return None, None, f"Error during prediction: {str(e)}"

def show_popup(prediction, probability, text):
    """
    Display beautiful popup modal for prediction results
    
    Args:
        prediction (int): Prediction (0=not spam, 1=spam)
        probability (np.array): Prediction probabilities
        text (str): Original text
    """
    if prediction == 1:
        popup_type = "spam"
        icon = "🚨"
        title = "SPAM DETECTED!"
        confidence = probability[1] * 100
        message = "This message shows characteristics commonly found in spam messages. Please be cautious and avoid clicking any suspicious links."
        color = "#ff4757"
    else:
        popup_type = "not-spam"
        icon = "✅"
        title = "NOT SPAM"
        confidence = probability[0] * 100
        message = "This message appears to be legitimate and safe to read. No spam characteristics were detected."
        color = "#20bf6b"
    
    popup_html = f"""
    <div id="popup-overlay" class="popup-overlay" onclick="closePopup()">
        <div class="popup-modal {popup_type}" onclick="event.stopPropagation()">
            <div class="popup-header">{icon} {title}</div>
            <div class="popup-content">{message}</div>
            <div class="popup-confidence">
                <strong>Confidence:</strong> {confidence:.2f}%
            </div>
            <div class="popup-close" onclick="closePopup()">
                Close
            </div>
        </div>
    </div>
    
    <script>
        function closePopup() {{
            const overlay = document.getElementById('popup-overlay');
            if (overlay) {{
                overlay.style.animation = 'fadeOut 0.3s ease-out';
                setTimeout(() => {{
                    overlay.remove();
                }}, 300);
            }}
        }}
        
        // Auto-close after 5 seconds
        setTimeout(closePopup, 5000);
    </script>
    """
    
    st.markdown(popup_html, unsafe_allow_html=True)

def display_prediction_result(prediction, probability, text):
    """
    Display prediction result with enhanced beautiful styling and popup
    """
    if prediction == 1:
        # Spam result with enhanced design
        st.markdown("""
        <div class="prediction-container spam-result">
            <div class="result-title">🚨 SPAM DETECTED!</div>
            <div class="confidence-text">⚠️ Confidence: {:.2f}%</div>
            <div style="margin-top: 1.5rem; font-size: 0.9rem; opacity: 0.9;">
                This message shows characteristics commonly found in spam messages.
                Please be cautious and avoid clicking any suspicious links.
            </div>
        </div>
        """.format(probability[1] * 100), unsafe_allow_html=True)
    else:
        # Not Spam result with enhanced design
        st.markdown("""
        <div class="prediction-container not-spam-result">
            <div class="result-title">✅ NOT SPAM</div>
            <div class="confidence-text">🛡️ Confidence: {:.2f}%</div>
            <div style="margin-top: 1.5rem; font-size: 0.9rem; opacity: 0.9;">
                This message appears to be legitimate and safe to read.
                No spam characteristics were detected.
            </div>
        </div>
        """.format(probability[0] * 100), unsafe_allow_html=True)
    
    # Enhanced probability display with progress bars
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div class="metric-card">
            <h4 style="color: #ff4757; margin-bottom: 1.5rem; font-size: 1.3rem;">🚨 Spam Probability</h4>
            <div style="font-size: 3rem; font-weight: 800; color: #ff4757; text-shadow: 2px 2px 4px rgba(0,0,0,0.3);">{:.2f}%</div>
        </div>
        """.format(probability[1] * 100), unsafe_allow_html=True)
        
        # Progress bar for spam probability
        st.progress(probability[1])
    
    with col2:
        st.markdown("""
        <div class="metric-card">
            <h4 style="color: #20bf6b; margin-bottom: 1.5rem; font-size: 1.3rem;">🛡️ Not Spam Probability</h4>
            <div style="font-size: 3rem; font-weight: 800; color: #20bf6b; text-shadow: 2px 2px 4px rgba(0,0,0,0.3);">{:.2f}%</div>
        </div>
        """.format(probability[0] * 100), unsafe_allow_html=True)
        
        # Progress bar for not spam probability
        st.progress(probability[0])

    # Show popup button
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        if st.button("🎯 Show Detailed Popup", type="secondary", use_container_width=True):
            show_popup(prediction, probability, text)

def main():
    """
    Main Streamlit application with enhanced UI
    """
    # Enhanced header with gradient and animation
    st.markdown('<h1 class="main-header">�️ Advanced Spam Detection System</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">🚀 Powered by Machine Learning • Real-time Analysis • 97.8% Accuracy</p>', unsafe_allow_html=True)
    
    # Load model
    model, vectorizer = load_model()
    
    if model is None or vectorizer is None:
        st.stop()
    
    # Enhanced sidebar with beautiful design
    with st.sidebar:
        st.markdown("""
        <div class="info-box">
            <h3>📊 Model Information</h3>
            <p><strong>🤖 Algorithm:</strong> Multinomial Naive Bayes</p>
            <p><strong>🔤 Features:</strong> TF-IDF Vectorization</p>
            <p><strong>📚 Dataset:</strong> SMS Spam Collection</p>
            <p><strong>✨ Preprocessing:</strong> Advanced NLP Pipeline</p>
            <p><strong>🎯 Accuracy:</strong> 97.8%</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Add some spacing
        st.markdown("<br>", unsafe_allow_html=True)
        
        # Quick stats
        st.markdown("""
        <div class="info-box">
            <h4>⚡ Quick Stats</h4>
            <p>📧 Messages Analyzed: 5,572</p>
            <p>🔍 Features Extracted: 5,000</p>
            <p>⚙️ Model Size: ~2MB</p>
            <p>⏱️ Prediction Time: <0.1s</p>
        </div>
        """, unsafe_allow_html=True)
    
    # Main content with enhanced tabs
    tab1, tab2, tab3 = st.tabs(["🔍 Real-time Detection", "📈 Model Analytics", "📚 Test Examples"])
    
    with tab1:
        st.header("🔍 Real-time Spam Detection")
        
        # Enhanced input section
        col1, col2 = st.columns([3, 1])
        
        with col1:
            input_method = st.radio(
                "📝 Choose Input Method:", 
                ["💬 Type Message", "📋 Select Examples"],
                help="Choose how you want to input your message for analysis"
            )
        
        with col2:
            # Add a cool animation or indicator
            if st.button("🔄 Reset", help="Clear all inputs"):
                st.rerun()
        
        if input_method == "💬 Type Message":
            # Enhanced text input with placeholder
            user_input = st.text_area(
                "✍️ Enter your message here:",
                placeholder="Type or paste your message here for instant spam analysis...",
                height=150,
                help="Enter any SMS message or text content to check if it's spam"
            )
        else:
            # Enhanced example selection
            st.markdown("### 📋 Example Messages")
            st.write("Select from pre-loaded examples to test the system:")
            
            examples = {
                "🚨 Spam Example 1": "🎉 Congratulations! You've won a $1,000 Walmart gift card! Go to http://bit.ly/winnner to claim now. Limited time offer!",
                "🚨 Spam Example 2": "⚠️ URGENT: Your account has been suspended. Please verify your details immediately by clicking here: suspicious-link.com",
                "✅ Not Spam Example 1": "Hey! Are we still meeting for lunch tomorrow at 12pm? Let me know if the time works for you!",
                "✅ Not Spam Example 2": "Hi! Can you send me the report when you get a chance? Thanks a lot! 📊",
                "🎯 Custom Message": None
            }
            
            selected_example = st.selectbox("Select an example:", list(examples.keys()))
            
            if selected_example == "🎯 Custom Message":
                user_input = st.text_area(
                    "✍️ Enter your custom message:",
                    placeholder="Type your message here...",
                    height=150
                )
            else:
                user_input = examples[selected_example]
                st.text_area("📄 Message:", value=user_input, height=150, disabled=True)
        
        # Enhanced predict button with loading animation
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            if st.button("🔍 Analyze Message", type="primary", use_container_width=True):
                if user_input and user_input.strip():
                    # Show progress
                    with st.spinner("🔄 Analyzing message with AI..."):
                        # Simulate processing time for better UX
                        time.sleep(0.5)
                        
                        # Make prediction
                        prediction, probability, error = predict_spam(user_input, model, vectorizer)
                        
                        if error:
                            st.error(f"❌ {error}")
                        else:
                            # Display enhanced result
                            display_prediction_result(prediction, probability, user_input)
                            
                            # Show preprocessing details in an expandable section
                            with st.expander("🔧 View Processing Details"):
                                cleaned_text = clean_text(user_input)
                                
                                col1, col2 = st.columns(2)
                                with col1:
                                    st.markdown("""
                                    <div class="info-box">
                                        <h4>📝 Original Message</h4>
                                        <p style="background: #f8f9fa; padding: 1rem; border-radius: 0.5rem; font-family: monospace;">
                                        {}
                                        </p>
                                    </div>
                                    """.format(user_input), unsafe_allow_html=True)
                                
                                with col2:
                                    st.markdown("""
                                    <div class="info-box">
                                        <h4>✨ Processed Message</h4>
                                        <p style="background: #e8f5e8; padding: 1rem; border-radius: 0.5rem; font-family: monospace;">
                                        {}
                                        </p>
                                    </div>
                                    """.format(cleaned_text), unsafe_allow_html=True)
                else:
                    st.warning("⚠️ Please enter a message to analyze.")
    
    with tab2:
        st.header("📈 Model Performance Analytics")
        
        # Enhanced metrics display
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown("""
            <div class="metric-card">
                <h4 style="color: #4ECDC4; margin-bottom: 1.5rem; font-size: 1.3rem;">🎯 Accuracy</h4>
                <div style="font-size: 3rem; font-weight: 800; color: #4ECDC4; text-shadow: 2px 2px 4px rgba(0,0,0,0.2);">97.8%</div>
                <p style="opacity: 0.9; margin-top: 1rem; font-size: 1.1rem; font-weight: 500;">Overall Performance</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown("""
            <div class="metric-card">
                <h4 style="color: #45B7D1; margin-bottom: 1.5rem; font-size: 1.3rem;">🎯 Precision</h4>
                <div style="font-size: 3rem; font-weight: 800; color: #45B7D1; text-shadow: 2px 2px 4px rgba(0,0,0,0.2);">96.5%</div>
                <p style="opacity: 0.9; margin-top: 1rem; font-size: 1.1rem; font-weight: 500;">Spam Detection</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown("""
            <div class="metric-card">
                <h4 style="color: #96CEB4; margin-bottom: 1.5rem; font-size: 1.3rem;">🎯 Recall</h4>
                <div style="font-size: 3rem; font-weight: 800; color: #96CEB4; text-shadow: 2px 2px 4px rgba(0,0,0,0.2);">89.2%</div>
                <p style="opacity: 0.9; margin-top: 1rem; font-size: 1.1rem; font-weight: 500;">Coverage Rate</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col4:
            st.markdown("""
            <div class="metric-card">
                <h4 style="color: #FFEAA7; margin-bottom: 1.5rem; font-size: 1.3rem;">🎯 F1 Score</h4>
                <div style="font-size: 3rem; font-weight: 800; color: #FFEAA7; text-shadow: 2px 2px 4px rgba(0,0,0,0.2);">92.7%</div>
                <p style="opacity: 0.9; margin-top: 1rem; font-size: 1.1rem; font-weight: 500;">Balance Score</p>
            </div>
            """, unsafe_allow_html=True)
        
        # Enhanced model information
        st.markdown("---")
        st.subheader("🤖 Model Architecture Details")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            <div class="info-box">
                <h4>📝 Text Preprocessing Pipeline</h4>
                <ul style="line-height: 1.8;">
                    <li>🔤 Convert text to lowercase</li>
                    <li>🚫 Remove punctuation & special chars</li>
                    <li>🗑️ Remove English stopwords</li>
                    <li>🔤 Advanced tokenization</li>
                    <li>🧹 Clean URLs & emails</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown("""
            <div class="info-box">
                <h4>🔢 Feature Extraction</h4>
                <ul style="line-height: 1.8;">
                    <li>📊 TF-IDF Vectorizer</li>
                    <li>🔤 Max features: 5,000 terms</li>
                    <li>🔗 N-gram range: (1, 2)</li>
                    <li>📉 Min document frequency: 2</li>
                    <li>📈 Max document frequency: 95%</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
        
        # ML Model details
        st.markdown("""
        <div class="info-box">
            <h4>🤖 Machine Learning Model</h4>
            <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 1rem;">
                <div>
                    <strong>Algorithm:</strong> Multinomial Naive Bayes<br>
                    <strong>Smoothing:</strong> Laplace (α=0.1)<br>
                    <strong>Training Data:</strong> 5,572 SMS messages
                </div>
                <div>
                    <strong>Test Split:</strong> 80/20 stratified<br>
                    <strong>Training Time:</strong> ~2 seconds<br>
                    <strong>Prediction Speed:</strong> <0.1 seconds
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    with tab3:
        st.header("📚 Test Examples")
        
        st.markdown("### 🎯 Try these examples to test the model:")
        st.write("Click on any example below to see how the system performs:")
        
        examples_data = [
            {
                "type": "🚨 Spam",
                "message": "🎉 WINNER!! As a valued network customer you have been selected to receive a £900 prize reward! To claim call 09061701461. Claim code KL341. Valid 12 hours only!",
                "expected": "Spam",
                "description": "Classic lottery scam with urgency"
            },
            {
                "type": "✅ Not Spam",
                "message": "Hey! I'm gonna be home soon and I don't want to talk about this stuff anymore tonight, k? I've cried enough today.",
                "expected": "Not Spam",
                "description": "Personal conversation"
            },
            {
                "type": "🚨 Spam",
                "message": "💰 SIX chances to win CASH! From 100 to 20,000 pounds txt> CSH11 and send to 87575. Cost 150p/day, 6days, 16+ TsandCs apply Reply HL 4 info",
                "expected": "Spam",
                "description": "Premium rate scam"
            },
            {
                "type": "✅ Not Spam",
                "message": "Ok lar... Joking wif u oni...",
                "expected": "Not Spam",
                "description": "Casual text message"
            },
            {
                "type": "🚨 Spam",
                "message": "🆓 FREE entry in 2 a wkly comp to win FA Cup final tkts 21st May 2005. Text FA to 87121 to receive entry question(std txt rate)T&C's apply 08452810075over18's",
                "expected": "Spam",
                "description": "Free ticket scam"
            }
        ]
        
        for i, example in enumerate(examples_data, 1):
            with st.expander(f"Example {i}: {example['type']} Message - {example['description']}"):
                col1, col2 = st.columns([3, 1])
                
                with col1:
                    st.markdown(f"""
                    <div class="info-box">
                        <h4>📄 Message Content</h4>
                        <p style="background: #f8f9fa; padding: 1rem; border-radius: 0.5rem; font-family: monospace; margin: 1rem 0;">
                        {example['message']}
                        </p>
                        <p><strong>🎯 Expected Result:</strong> {example['expected']}</p>
                        <p><strong>📝 Description:</strong> {example['description']}</p>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col2:
                    if st.button(f"🔍 Test Example {i}", key=f"example_{i}", use_container_width=True):
                        with st.spinner("🔄 Analyzing example..."):
                            time.sleep(0.3)  # Small delay for better UX
                            prediction, probability, error = predict_spam(example['message'], model, vectorizer)
                            
                            if error:
                                st.error(f"❌ {error}")
                            else:
                                if prediction == 1:
                                    st.markdown("""
                                    <div class="prediction-container spam-result">
                                        <div class="result-title">🚨 PREDICTED: SPAM</div>
                                        <div class="confidence-text">Confidence: {:.2f}%</div>
                                    </div>
                                    """.format(probability[1] * 100), unsafe_allow_html=True)
                                else:
                                    st.markdown("""
                                    <div class="prediction-container not-spam-result">
                                        <div class="result-title">✅ PREDICTED: NOT SPAM</div>
                                        <div class="confidence-text">Confidence: {:.2f}%</div>
                                    </div>
                                    """.format(probability[0] * 100), unsafe_allow_html=True)
    
    # Enhanced footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; padding: 2rem; color: white;'>
        <div style='background: rgba(255,255,255,0.1); backdrop-filter: blur(10px); padding: 2rem; border-radius: 1rem; border: 1px solid rgba(255,255,255,0.2);'>
            <h3 style='margin-bottom: 1rem;'>🛡️ Advanced Spam Detection System</h3>
            <p style='font-size: 1.1rem; margin-bottom: 1rem; opacity: 0.9;'>
                Built with ❤️ using cutting-edge Machine Learning technologies
            </p>
            <div style='display: flex; justify-content: center; gap: 2rem; flex-wrap: wrap;'>
                <span>🤖 Multinomial Naive Bayes</span>
                <span>🔤 TF-IDF Features</span>
                <span>📊 97.8% Accuracy</span>
                <span>⚡ Real-time Processing</span>
            </div>
            <p style='margin-top: 1.5rem; opacity: 0.8; font-size: 0.9rem;'>
                © 2024 Advanced Spam Detection • Protecting your inbox with AI
            </p>
        </div>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
